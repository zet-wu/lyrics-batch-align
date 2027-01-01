"""CLI entrypoint for lyric-batch."""
from __future__ import annotations

import argparse
import json
import os
import sys
from importlib import import_module
from pathlib import Path

from .align_batch import align_job
from .clean_io import pack_batches, pull_and_verify
from .prep_cpu import prep_job, run_prep_with_temp_studio
from . import handoff
from .scan import load_index, scan_library


def _resolve_path(arg_val: str | None, env_key: str) -> Path:
    val = arg_val or os.getenv(env_key)
    if not val:
        raise SystemExit(f"Missing required path: pass flag or set {env_key}")
    return Path(val).expanduser().resolve()


def main() -> None:
    try:
        _main()
    except (ValueError, OSError, ModuleNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc


def _main() -> None:
    modules = {
        "report": ("report", "Summarize alignment grades and listening priorities"),
        "polyphone": ("polyphone", "Review ambiguous or manually supplied pronunciations"),
        "reading": ("reading_audit", "Prepare or apply Japanese reading reviews"),
        "split": ("line_split", "Prepare or apply display line breaks"),
        "emissions": ("emissions", "Cache full-song RomajiASR readings"),
        "rescue": ("demucs_rescue", "Compare alternate vocals for difficult passages"),
        "transliterate": ("transliterate", "Add timed romanization to a copy of an existing TTML"),
        "romanize": ("romanize", "Merge timed romanization from Studio"),
        "language": ("languages", "Inspect pronunciation, display and alignment forms"),
    }
    if len(sys.argv) > 1 and sys.argv[1] in modules:
        name, _ = modules[sys.argv[1]]
        try:
            module = import_module("." + name, __package__)
        except ModuleNotFoundError as exc:
            raise SystemExit(f"Missing {exc.name}. See README for the full Studio environment.") from exc
        module.main(sys.argv[2:])
        return
    parser = argparse.ArgumentParser(prog="lyric-batch", description="Lazulite Lyrics Batch Align")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name, (_, description) in modules.items():
        sub.add_parser(name, help=description)
    info = sub.add_parser("job", help="Show missing files, local review prompts and reports")
    info.add_argument("--job-dir", type=Path, required=True)
    decision = sub.add_parser("confirm", help="Record a review decision for the current cleaned text")
    decision.add_argument("--job-dir", required=True, type=Path)
    decision.add_argument("--song-ids", nargs="+", required=True)
    decision.add_argument("--reason", required=True)
    prod = sub.add_parser("produce", help="Align prepared songs into archive_stage")
    for arg in ("job-dir", "music-source", "models-root", "bs-dir"):
        prod.add_argument("--" + arg, type=Path, required=True)
    prod.add_argument("--game-dir", type=Path, help="Required only for the Japanese pipeline")
    prod.add_argument("--bs-input", choices=("stereo", "mono16"), default="stereo",
                      help="Input to BS for multilingual songs: 44.1 kHz stereo or 16 kHz mono")
    prod.add_argument("--demucs-dir", type=Path, help="Compare a second vocal source for multilingual songs")
    prod.add_argument("--device", default="cuda")
    prod.add_argument("--song-ids", nargs="+")
    archive = sub.add_parser("archive", help="Validate staged results, optionally copy them to the library")
    archive.add_argument("--job-dir", required=True, type=Path)
    archive.add_argument("--lyrics-archive", required=True, type=Path)
    archive.add_argument("--song-ids", nargs="+")
    archive.add_argument("--write", action="store_true")
    p_scan = sub.add_parser("scan", help="Scan music-source and lyrics-archive to update index.json")
    p_scan.add_argument("--dry-run", action="store_true")
    p_scan.add_argument("--music-source", default=None)
    p_scan.add_argument("--lyrics-archive", default=None)

    p_pack = sub.add_parser("pack", help="Pack pending vocal songs into batches for local or web review")
    p_pack.add_argument("--music-source", default=None)
    p_pack.add_argument("--lyrics-archive", default=None)
    p_pack.add_argument("--work-root", default="runs/clean")
    p_pack.add_argument("--job", required=True)
    selection = p_pack.add_mutually_exclusive_group()
    selection.add_argument("--folder")
    selection.add_argument("--folders", nargs="+")
    selection.add_argument(
        "--session",
        action="append",
        dest="sessions",
        help="Repeatable session definition: name:folder1,folder2",
    )
    p_pack.add_argument("--include-untagged", action="store_true",
                        help="Include manually verified untagged vocals in the specified folders")
    p_pack.add_argument("--fetched-lyrics", type=Path, help="Directory of song_id.lrc files for this selection")
    p_pack.add_argument("--batch-size", type=int, default=37)
    p_pack.add_argument("--rclone-remote", default="gdrive")
    p_pack.add_argument("--focus", default="", help="Additional review instructions for this job")
    p_pack.add_argument("--language", help="Language code for the selection, e.g. ja or yue")
    p_pack.add_argument("--max-bytes", type=int, help="Approximate byte limit per file, keeping songs together")
    p_pack.add_argument("--upload", action="store_true")

    p_pull = sub.add_parser("pull", help="Verify local replies or download them with --download")
    p_pull.add_argument("--lyrics-archive", default=None)
    p_pull.add_argument("--work-root", default="runs/clean")
    p_pull.add_argument("--job", required=True)
    p_pull.add_argument("--rclone-remote", default="gdrive")
    transfer = p_pull.add_mutually_exclusive_group()
    transfer.add_argument("--download", action="store_true")
    transfer.add_argument("--skip-download", action="store_true", help=argparse.SUPPRESS)

    p_status = sub.add_parser("status", help="Show summary from lyrics-archive/index.json")
    p_status.add_argument("--lyrics-archive", default=None)
    p_status.add_argument("--folder", default=None)

    p_prep = sub.add_parser("prep", help="Prepare words and readings for the selected languages")
    p_prep.add_argument("--dictionary-root", type=Path, help="Studio dictionaries directory with active.json")
    p_prep.add_argument("--english-dictionary", type=Path, help="Karatimer english.tsv.gz")
    p_prep.add_argument("--lyrics-archive", default=None)
    p_prep.add_argument("--work-root", default="runs/clean")
    p_prep.add_argument("--job", required=True)
    p_prep.add_argument("--studio-url", default="http://127.0.0.1:18000")
    p_prep.add_argument("--mcp-url", default="http://127.0.0.1:18174/mcp")
    p_prep.add_argument("--song-ids", nargs="*", default=None)
    p_prep.add_argument("--studio-root", type=Path, help="Launch an isolated Studio and MCP from this checkout")
    p_prep.add_argument("--preview-pending", action="store_true")
    p_prep.add_argument("--force", action="store_true")

    p_align = sub.add_parser("align", help="Run batch Studio fusion alignment & acoustic tiering")
    p_align.add_argument("--music-source", default=None)
    p_align.add_argument("--lyrics-archive", default=None)
    p_align.add_argument("--work-root", default="runs/clean")
    p_align.add_argument("--job", required=True)
    p_align.add_argument("--studio-url", default="http://127.0.0.1:18000")
    p_align.add_argument("--mcp-url", default="http://127.0.0.1:18174/mcp")
    p_align.add_argument("--song-ids", nargs="*", default=None)
    p_align.add_argument("--limit", type=int, default=None)
    p_align.add_argument("--keep-project", action="store_true")

    args = parser.parse_args()

    if hasattr(args, "job"):
        handoff.component(args.job)
        if args.cmd in {"pull", "prep", "align"}:
            locations = Path(args.work_root) / args.job / "locations.json"
            if not args.lyrics_archive and not os.getenv("LYRICS_ARCHIVE_DIR") and locations.is_file():
                args.lyrics_archive = handoff.read(locations)["lyrics_archive"]
    if args.cmd == "job":
        print(json.dumps(handoff.status(args.job_dir), ensure_ascii=False, indent=2))
    elif args.cmd == "confirm":
        from .production import confirm
        print(json.dumps(confirm(args.job_dir, args.song_ids, args.reason), ensure_ascii=False))
    elif args.cmd in {"produce", "archive"}:
        from .production import produce, archive_job
        res = produce(args) if args.cmd == "produce" else archive_job(
            args.job_dir, args.lyrics_archive, args.song_ids, args.write)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "scan":
        ms = _resolve_path(args.music_source, "MUSIC_SOURCE_DIR")
        la = _resolve_path(args.lyrics_archive, "LYRICS_ARCHIVE_DIR")
        data = scan_library(ms, la, dry_run=args.dry_run)
        print(json.dumps(data["summary"], ensure_ascii=False, indent=2))
    elif args.cmd == "pack":
        job = Path(args.work_root) / args.job
        if job.exists() and any(job.iterdir()):
            raise SystemExit(f"Job already in use: {job}. Choose a new job name.")
        ms = _resolve_path(args.music_source, "MUSIC_SOURCE_DIR")
        la = _resolve_path(args.lyrics_archive, "LYRICS_ARCHIVE_DIR")
        session_groups = None
        if args.sessions:
            session_groups = []
            for spec in args.sessions:
                sname, sep, flist = spec.partition(":")
                if not sep or not sname.strip() or not flist.strip():
                    raise SystemExit(f"Invalid --session spec (expected name:f1,f2): {spec!r}")
                session_groups.append((sname.strip(), [x.strip() for x in flist.split(",") if x.strip()]))
        res = pack_batches(
            music_source=ms,
            lyrics_archive=la,
            work_root=Path(args.work_root).resolve(),
            job_name=args.job,
            folder=args.folder, folders=args.folders, include_untagged=args.include_untagged,
            fetched_lyrics=args.fetched_lyrics,
            batch_size=args.batch_size,
            rclone_remote=args.rclone_remote,
            upload=args.upload,
            session_groups=session_groups, focus=args.focus, language=args.language, max_bytes=args.max_bytes,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "pull":
        la = _resolve_path(args.lyrics_archive, "LYRICS_ARCHIVE_DIR")
        res = pull_and_verify(
            lyrics_archive=la,
            work_root=Path(args.work_root).resolve(),
            job_name=args.job,
            rclone_remote=args.rclone_remote,
            skip_download=not args.download,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "status":
        la = _resolve_path(args.lyrics_archive, "LYRICS_ARCHIVE_DIR")
        data = load_index(la / "index.json")
        if args.folder:
            from collections import Counter
            tracks = [t for t in data.get("tracks", {}).values() if t.get("folder") == args.folder]
            print(json.dumps({
                "folder": args.folder,
                "total": len(tracks),
                "statuses": dict(Counter(t.get("status") for t in tracks)),
            }, ensure_ascii=False, indent=2))
        else:
            print(json.dumps(data.get("summary", {}), ensure_ascii=False, indent=2))
    elif args.cmd == "prep":
        la = _resolve_path(args.lyrics_archive, "LYRICS_ARCHIVE_DIR")
        options = dict(lyrics_archive=la, work_root=Path(args.work_root).resolve(), job_name=args.job,
                       song_ids=args.song_ids, force=args.force, preview_pending=args.preview_pending,
                       dictionary_root=args.dictionary_root, english_dictionary=args.english_dictionary)
        if args.studio_root:
            res = run_prep_with_temp_studio(studio_root=args.studio_root.resolve(), **options)
        else:
            res = prep_job(studio_url=args.studio_url, mcp_url=args.mcp_url, **options)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if res["errors"]:
            raise SystemExit(1)
    elif args.cmd == "align":
        ms = _resolve_path(args.music_source, "MUSIC_SOURCE_DIR")
        la = _resolve_path(args.lyrics_archive, "LYRICS_ARCHIVE_DIR")
        res = align_job(
            music_source=ms,
            lyrics_archive=la,
            work_root=Path(args.work_root).resolve(),
            job_name=args.job,
            studio_url=args.studio_url,
            mcp_url=args.mcp_url,
            song_ids=args.song_ids,
            limit=args.limit,
            keep_project=args.keep_project,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
