"""Scan music-source and lyrics-archive to maintain lyrics-archive/index.json."""
from __future__ import annotations

import json
import os
import re
from contextlib import contextmanager, nullcontext
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .tags import read_track_info

AUDIO_EXTS = {".m4a", ".flac", ".mp3", ".ogg", ".opus", ".wav"}


def _norm_key(name: str) -> str:
    stem = os.path.splitext(name)[0]
    stem = re.sub(r"^\d{2,3}\s*[-_.]\s*", "", stem)
    return re.sub(r"[\s_\-・〜～!！?？()（）'’`\".,。，]", "", stem).lower()


def _collect_pre_map(pre_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not pre_dir.is_dir():
        return out
    for fn in sorted(os.listdir(pre_dir)):
        if fn.endswith(".ttml"):
            out[_norm_key(fn)] = fn
    return out


def load_index(index_path: Path) -> dict[str, Any]:
    if index_path.is_file():
        return json.loads(index_path.read_text(encoding="utf-8"))
    return {
        "schema_version": 1,
        "updated_at": "",
        "summary": {},
        "tracks": {},
    }


def _summarize(data: dict[str, Any]) -> None:
    tracks: dict[str, Any] = data.get("tracks", {})
    status_counts = Counter(t.get("status", "unknown") for t in tracks.values())
    vt_counts = Counter(t.get("vocal_type") or "<missing>" for t in tracks.values())
    data["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    data["summary"] = {
        "total_audio": len(tracks),
        "missing_sources": sum(bool(t.get("source_missing")) for t in tracks.values()),
        "vocal_types": dict(sorted(vt_counts.items())),
        "statuses": dict(sorted(status_counts.items())),
    }


def save_index(index_path: Path, data: dict[str, Any]) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    _summarize(data)
    tmp = index_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, index_path)


@contextmanager
def index_lock(index_path: Path):
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with index_path.with_suffix(".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def scan_library(music_source: Path, lyrics_archive: Path, *, dry_run: bool = False) -> dict[str, Any]:
    if not music_source.is_dir():
        raise NotADirectoryError(music_source)
    index = lyrics_archive / "index.json"
    with nullcontext() if dry_run else index_lock(index):
        return _scan(music_source, lyrics_archive, dry_run)


def _scan(music_source: Path, lyrics_archive: Path, dry_run: bool) -> dict[str, Any]:
    index_path = lyrics_archive / "index.json"
    data = load_index(index_path)
    tracks: dict[str, dict[str, Any]] = data.setdefault("tracks", {})

    human_map = _collect_pre_map(lyrics_archive / "pre" / "human-align")
    norev_map = _collect_pre_map(lyrics_archive / "pre" / "no-review")

    seen: set[str] = set()
    for dirpath, _, filenames in os.walk(music_source):
        for fn in sorted(filenames):
            ext = os.path.splitext(fn)[1].lower()
            if ext not in AUDIO_EXTS:
                continue
            full_path = os.path.join(dirpath, fn)
            info = read_track_info(full_path, str(music_source))
            rel = info.rel_path
            seen.add(rel)

            prev = tracks.get(rel, {})
            prev_status = prev.get("status")

            # Check mirrored archive TTML first
            mirrored_ttml_rel = os.path.splitext(rel)[0] + ".ttml"
            mirrored_ttml_path = lyrics_archive / mirrored_ttml_rel

            nk_title = _norm_key(info.title)
            nk_fn = _norm_key(info.filename)
            human_match = human_map.get(nk_title) or human_map.get(nk_fn)
            norev_match = norev_map.get(nk_title) or norev_map.get(nk_fn)

            status = prev_status
            archive_path = prev.get("archive_path")

            if prev_status in {"human_done", "gpt_no_review"}:
                pass
            elif mirrored_ttml_path.is_file() and prev_status in {None, "pending", "untagged_vocal_type"}:
                status, archive_path = "existing_ttml", mirrored_ttml_rel
            elif info.vocal_type == "instrumental":
                status = "skip_instrumental"
            elif info.vocal_type is None:
                status = prev_status or "untagged_vocal_type"
            else:
                # vocal track
                if human_match:
                    status = "human_done"
                    archive_path = f"pre/human-align/{human_match}"
                elif mirrored_ttml_path.is_file() and prev_status in {
                    "aligned_t0", "aligned_t1", "aligned_t2_partial", "human_done"
                }:
                    status = prev_status
                    archive_path = mirrored_ttml_rel
                elif norev_match and prev_status in {None, "pending", "gpt_no_review"}:
                    status = "gpt_no_review"
                    archive_path = f"pre/no-review/{norev_match}"
                elif prev_status in {None, "skip_instrumental", "untagged_vocal_type"}:
                    status = "pending"

            tracks[rel] = {
                **prev,
                "rel_path": rel,
                "folder": info.folder,
                "title": info.title,
                "artist_raw": info.artist_raw,
                "artists_suggested": info.artists_suggested,
                "album": info.album,
                "duration_s": info.duration_s,
                "vocal_type": info.vocal_type,
                "lyric_kind": info.lyric_kind,
                "has_credits_tags": bool(info.lyricist or info.composer or info.arranger),
                "status": status,
                "archive_path": archive_path,
                "tier_pre": prev.get("tier_pre"),
                "tier_final": prev.get("tier_final"),
                "clean_file": prev.get("clean_file"),
                "metrics": prev.get("metrics", {}),
            }

            tracks[rel].pop("source_missing", None)

    for rel in tracks.keys() - seen:
        tracks[rel]["source_missing"] = True
    if dry_run:
        _summarize(data)
    else:
        save_index(index_path, data)
    return data


def update_tracks(index_path: Path, changes: dict[str, dict[str, Any]]) -> None:
    """Serialize batch writers and re-read the current index inside the lock."""
    if not changes:
        return
    with index_lock(index_path):
        latest = load_index(index_path)
        for rel, fields in changes.items():
            row = latest["tracks"][rel]
            if row.get("status") in {"human_done", "gpt_no_review", "existing_ttml"}:
                continue
            if (row.get("archive_path") or str(row.get("status")).startswith(("aligned_", "degraded_"))) and "clean_file" in fields:
                continue
            if ("clean_file" in fields and row.get("clean_file")
                    and Path(row["clean_file"]).resolve() != Path(fields["clean_file"]).resolve()):
                raise ValueError(f"{rel}: another job already supplied cleaned lyrics")
            row.update(fields)
        save_index(index_path, latest)
