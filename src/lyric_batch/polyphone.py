"""Review pronunciation by exact occurrence before splitting display lines."""
import argparse
import json
import re
from pathlib import Path

from .handoff import DEFAULT_REMOTE_ROOT, begin_review, digest, package_rows, read, save
from .languages import load_profiles, pronunciation, review_change
from .multilingual import config_digest, overrides
from .review_notes import collect_notes, review_rows

STAGE = "polyphone"
HEADER = "每行一个待核读音。按原顺序逐项返回 JSON，不省略保留项。"


def paths(job, sid):
    return job / "cleaned_songs" / f"{sid}.json", job / "prep" / f"{sid}_snapshot.json"


def profiles_for(job):
    path = job / "languages.toml"
    return load_profiles(path) if path.is_file() else {}


def pack(job, *, sessions=1, chunk_size=60, upload=None, include_all=False, focus="",
         remote_root=DEFAULT_REMOTE_ROOT):
    profiles = profiles_for(job)
    requests = {"sound": [], "tone": []}
    targets, snapshots = {}, {}
    notes = collect_notes(job, before=STAGE)
    for m in read(job / "manifest.json"):
        sid = m["song_id"]
        clean, path = paths(job, sid)
        if not path.exists():
            continue
        prep = read(path)
        if not prep.get("route"):
            continue
        if prep["source_digest"] != digest(clean) or prep["config_digest"] != config_digest(job):
            raise ValueError(f"{sid}: run prep --force first")
        targets[sid] = clean
        snapshots[sid] = digest(path)
        for li, line in enumerate(prep["lines"], 1):
            for wi, unit in enumerate(line["units"], 1):
                old, lang = unit["reading"], unit["language"]
                choices = unit["alternatives"]
                if not old or unit["locked"] or unit["kind"] == "ja" or not (choices or include_all):
                    continue
                kind = "sound" if not choices or any(
                    review_change(old, value, lang, profiles=profiles) == "realign" for value in choices
                ) else "tone"
                requests[kind].append(dict(id=f"{sid}-L{li}W{wi}", song_id=sid, line=li, word=wi,
                    start=unit["start"], body=line["text"], surface=unit["surface"], old=old,
                    language=lang, candidates=choices, prior_notes=notes.get(sid, [])))
    if not any(requests.values()):
        return {"files": 0}
    count = package_rows(job, STAGE, {k: (HEADER, v) for k, v in requests.items()},
                         sessions=sessions, chunk_size=chunk_size, focus=focus, upload=upload, targets=targets,
                         remote_root=remote_root)
    save(job / STAGE / "snapshots.json", snapshots)
    return {"files": count, **{k: len(v) for k, v in requests.items()}}


def patch(line, unit, value):
    fixed = overrides(line)
    start = unit["start"]
    fixed[start] = dict(fixed.get(start, {}), surface=unit["surface"],
                        reading=value, language=unit["language"])
    line["ruby"] = []
    for i, ruby in sorted(fixed.items()):
        matches = [m.start() for m in re.finditer(re.escape(ruby["surface"]), line["text"])]
        ruby["occurrence"] = matches.index(i) + 1
        line["ruby"].append(ruby)


def apply(job, download=None, remote_root=DEFAULT_REMOTE_ROOT):
    groups = begin_review(job, STAGE, download, remote_root=remote_root)
    profiles = profiles_for(job)
    expected = {}
    results = {}
    for group in groups:
        for path in (group / "input").glob("*.txt"):
            for line in path.read_text(encoding="utf-8").splitlines()[1:]:
                row = json.loads(line)
                expected[row["id"]] = row
        for reply in review_rows(group):
            results[reply["id"]] = reply
    if results.keys() != expected.keys():
        raise ValueError("Incomplete pronunciation review")
    snapshots = read(job / STAGE / "snapshots.json")
    pending = {}
    rerun = set()
    suspect = []
    for rid, row in expected.items():
        reply = results[rid]
        if reply.get("status") == "keep":
            continue
        if reply.get("status") == "suspect":
            suspect.append(rid)
            continue
        new = reply.get("new")
        if (reply.get("status") != "change" or reply.get("old") != row["old"]
                or not isinstance(new, str) or not new.strip() or not any(c.isalpha() for c in new)):
            raise ValueError(f"{rid}: invalid pronunciation change or old reading")
        sid = row["song_id"]
        clean, path = paths(job, sid)
        if sid not in pending:
            pending[sid] = read(clean), read(path)
        song, prep = pending[sid]
        if digest(path) != snapshots[sid] or prep["config_digest"] != config_digest(job):
            raise ValueError(f"{sid}: preparation changed after packing")
        line = song["lines"][row["line"]-1]
        unit = prep["lines"][row["line"]-1]["units"][row["word"]-1]
        if (unit["locked"] or unit["reading"] != row["old"] or unit["surface"] != row["surface"]
                or unit["start"] != row["start"] or line["text"] != row["body"]):
            raise ValueError(f"{rid}: locked or changed")
        value = new.strip()
        if review_change(row["old"], value, row["language"], profiles=profiles) == "realign":
            rerun.add(sid)
        patch(line, unit, value)
        info = pronunciation(value, row["language"], profiles)
        unit.update(reading=value, model=info["mms_input"], roman=info["roman"], alternatives=[])
    updated = []
    for sid, (song, prep) in pending.items():
        clean, path = paths(job, sid)
        diag = job / "align_diag" / f"{sid}_diag.json"
        previous = read(diag) if diag.exists() else None
        if previous:
            draft = job / "archive_stage" / previous["archive_path"]
            if (not draft.exists() or digest(draft) != previous.get("draft_digest")):
                raise ValueError(f"{sid}: keep the edited or split draft, review separately")
            if previous["source_digest"] != prep["source_digest"] or previous.get("config_digest") != prep["config_digest"]:
                rerun.add(sid)
    for sid, (song, prep) in pending.items():
        clean, path = paths(job, sid)
        save(clean, song)
        prep["source_digest"] = digest(clean)
        save(path, prep)
        diag = job / "align_diag" / f"{sid}_diag.json"
        if not diag.exists():
            rerun.add(sid)
        elif sid not in rerun:
            from .multi_align import save_draft
            previous = read(diag)
            save_draft(job, prep, previous["times"], previous["metrics"])
            updated.append(sid)
    report = dict(checked=len(results), updated_display=updated, produce=sorted(rerun), suspect=suspect)
    save(job / STAGE / "apply_report.json", report)
    collect_notes(job)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="lyric-batch polyphone")
    sub = parser.add_subparsers(dest="action", required=True)
    make = sub.add_parser("pack")
    receive = sub.add_parser("apply")
    for command in (make, receive):
        command.add_argument("--job-dir", required=True, type=Path)
        command.add_argument("--rclone-remote", default="gdrive")
        command.add_argument("--remote-root", default=DEFAULT_REMOTE_ROOT)
    make.add_argument("--sessions", type=int, default=1)
    make.add_argument("--chunk-size", type=int, default=60)
    make.add_argument("--all-readings", action="store_true")
    make.add_argument("--focus", default="")
    make.add_argument("--upload", action="store_true")
    receive.add_argument("--download", action="store_true")
    args = parser.parse_args(argv)
    if args.action == "pack":
        report = pack(args.job_dir, sessions=args.sessions, chunk_size=args.chunk_size, focus=args.focus,
                      include_all=args.all_readings, upload=args.rclone_remote if args.upload else None,
                      remote_root=args.remote_root)
    else:
        report = apply(args.job_dir, args.rclone_remote if args.download else None, remote_root=args.remote_root)
    print(json.dumps(report, ensure_ascii=False, indent=2))
