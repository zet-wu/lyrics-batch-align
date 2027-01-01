"""Batch production and explicit, non-overwriting archive writes."""
from collections import defaultdict
import shutil
from pathlib import Path

from .handoff import digest, read, save
from .multilingual import config_digest
from .scan import _collect_pre_map, _norm_key, index_lock, load_index, save_index


def selected(job, ids):
    manifest = read(job / "manifest.json")
    if ids is None:
        return manifest
    missing = set(ids) - {m["song_id"] for m in manifest}
    if missing or not ids:
        raise ValueError(f"Check song IDs: {sorted(missing)}")
    return [m for m in manifest if m["song_id"] in ids]


def produce(args):
    """Use one resident backend per stage. Re-decode whenever a snapshot changes."""
    from .multi_align import produce_group
    from .game_notes import run_game_batch
    from .gpu_batch import stage1_separate_vocals, stage2_align_models, stage3_fuse_and_export

    job = args.job_dir.resolve()
    if (job / "locations.json").exists():
        expected = read(job / "locations.json")["music_source"]
        if str(args.music_source.resolve()) != expected:
            raise ValueError("Check the music source in locations.json")
    routes = read(job / "vocal_routes.json") if (job / "vocal_routes.json").exists() else {}
    groups = defaultdict(list)
    multilingual = defaultdict(list)
    skipped = []
    for m in selected(job, args.song_ids):
        sid = m["song_id"]
        prep = job / "prep" / f"{sid}_snapshot.json"
        if not prep.exists():
            skipped.append(sid)
            continue
        snapshot = read(prep)
        if not snapshot.get("is_japanese") and not snapshot.get("route"):
            skipped.append(sid)
            continue
        if snapshot.get("source_digest") != digest(job / "cleaned_songs" / f"{sid}.json"):
            raise ValueError(f"{sid}: run prep --force after editing lyrics")
        if not (args.music_source / m["rel_path"]).is_file():
            raise FileNotFoundError(m["rel_path"])
        if snapshot.get("unannotated_kanji"):
            raise ValueError(f"{sid}: resolve unannotated kanji before alignment")
        if snapshot.get("route"):
            if snapshot["config_digest"] != config_digest(job):
                raise ValueError(f"{sid}: language rules changed, run prep --force")
            previous = job / "align_diag" / f"{sid}_diag.json"
            draft = job / "archive_stage" / Path(m["rel_path"]).with_suffix(".ttml")
            if draft.is_file() and (not previous.exists() or digest(draft) != read(previous).get("draft_digest")):
                raise ValueError(f"{sid}: move the edited or split draft aside before producing again")
            multilingual[snapshot["route"]].append(sid)
            continue
        route = routes.get(sid, {})
        run = Path(route["exp_dir"]).resolve() if route.get("route", "bs") != "bs" else job
        if run != job and (run / "prep").resolve() != (job / "prep").resolve():
            raise ValueError(f"{sid}: check selected vocal route in vocal_routes.json")
        groups[run].append(sid)
    if not groups and not multilingual:
        raise ValueError("No prepared songs. Check prep results and language.")
    if groups and not args.game_dir:
        raise ValueError("Japanese alignment requires --game-dir")
    archive = job / "archive_stage"
    archive.mkdir(exist_ok=True)
    results = []
    (job / "align_diag").mkdir(exist_ok=True)
    for route, ids in multilingual.items():
        stage1_separate_vocals(args.music_source.resolve(), job, args.bs_dir, ids, args.device,
                               precise=True, mono16=args.bs_input == "mono16")
        results.append(produce_group(job, args, ids, route))
    for run, ids in groups.items():
        if run == job:
            stage1_separate_vocals(args.music_source.resolve(), job, args.bs_dir, ids, args.device)
        for sid in ids:
            if not (run / "vocals_cache" / f"{sid}.flac").is_file():
                raise FileNotFoundError(f"{sid}: missing vocals in {run}")
        run_game_batch(run, args.game_dir, song_ids=ids, device=args.device)
        stage2_align_models(run, args.models_root, song_ids=ids, device=args.device,
                            acoustic_cache_dir=run / "acoustics", force=True)
        result = stage3_fuse_and_export(archive, run, args.models_root, song_ids=ids)
        if result["errors"] or result["exported"] != len(ids):
            raise RuntimeError(result)
        for sid in ids:
            diag = read(run / "align_diag" / f"{sid}_diag.json")
            if diag["source_digest"] != digest(job / "cleaned_songs" / f"{sid}.json"):
                raise ValueError(f"{sid}: lyrics changed during alignment")
            save(job / "align_diag" / f"{sid}_diag.json", diag)
        results.append(result)
    return {"results": results, "skipped": skipped, "archive_stage": str(archive)}


def confirm(job, ids, reason):
    """Record a listening or text decision for exactly this revision."""
    if not reason.strip():
        raise ValueError("Explain the review decision")
    path = job / "decisions.json"
    decisions = read(path) if path.exists() else {}
    for m in selected(job, ids):
        sid = m["song_id"]
        clean = job / "cleaned_songs" / f"{sid}.json"
        if not read(clean).get("can_preview"):
            raise ValueError(f"{sid}: fix structural errors first")
        decisions[sid] = {"source_digest": digest(clean), "config_digest": config_digest(job),
                          "reason": reason.strip()}
    save(path, decisions)
    return {"confirmed": ids}


def archive_job(job, archive, ids=None, write=False):
    """Validate the entire selection before creating any files. Never replace existing work."""
    from server.publish import validate_output_ttml

    if (job / "locations.json").exists():
        expected = read(job / "locations.json")["lyrics_archive"]
        if str(archive.resolve()) != expected:
            raise ValueError("Check the job archive in locations.json")
    decisions = read(job / "decisions.json") if (job / "decisions.json").exists() else {}
    staged = job / "archive_stage"
    index = archive / "index.json"
    planned = {}
    targets = set()
    with index_lock(index):
        data = load_index(index)
        pre = {**_collect_pre_map(archive / "pre" / "human-align"),
               **_collect_pre_map(archive / "pre" / "no-review")}
        for m in selected(job, ids):
            sid, rel = m["song_id"], m["rel_path"]
            row = data["tracks"][rel]
            clean = job / "cleaned_songs" / f"{sid}.json"
            diag = read(job / "align_diag" / f"{sid}_diag.json")
            current = digest(clean)
            if "config_digest" in diag:
                if diag["config_digest"] != config_digest(job):
                    raise ValueError(f"{sid}: language rules changed, realignment required")
                review = job / "align_diag" / f"{sid}_review.json"
                if review.exists() and read(review).get("unresolved"):
                    raise ValueError(f"{sid}: unresolved timing errors")
            decision = decisions.get(sid, {})
            approved = (decision.get("source_digest") == current
                        and decision.get("config_digest") == config_digest(job))
            if diag.get("source_digest") != current or (read(clean).get("status") != "ok" and not approved):
                raise ValueError(f"{sid}: review or realignment required")
            path = Path(rel).with_suffix(".ttml")
            if path.is_absolute() or ".." in path.parts or diag["archive_path"] != path.as_posix():
                raise ValueError(f"{sid}: invalid archive path")
            src, dest = staged / path, archive / path
            if not dest.resolve().is_relative_to(archive.resolve()) or not src.resolve().is_relative_to(staged.resolve()):
                raise ValueError(f"{sid}: path outside archive")
            if (dest.exists() or dest in targets or row.get("archive_path") or row.get("source_missing")
                    or row.get("status") not in {"cleaned", "clean_review", "pending"}
                    or _norm_key(Path(rel).name) in pre or _norm_key(row.get("title", "")) in pre):
                raise FileExistsError(f"{sid}: check source and existing work for {rel}")
            if row.get("clean_file") and Path(row["clean_file"]).resolve() != clean.resolve():
                raise ValueError(f"{sid}: library points to another job")
            validate_output_ttml(src)
            targets.add(dest)
            planned[sid] = (src, dest, row, diag)
        if write:
            for src, dest, row, diag in planned.values():
                dest.parent.mkdir(parents=True, exist_ok=True)
                with src.open("rb") as source, dest.open("xb") as output:
                    shutil.copyfileobj(source, output)
                if digest(dest) != digest(src):
                    raise IOError(dest)
                row.update({k: diag[k] for k in ("tier_final", "status", "metrics", "archive_path")})
                row["language"] = diag.get("language", "ja")
                save_index(index, data)
    return {"written": write, "files": {k: str(v[1]) for k, v in planned.items()}}
