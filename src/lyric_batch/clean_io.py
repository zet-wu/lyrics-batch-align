"""Prepare local lyric review files and verify returned edits."""
from __future__ import annotations

import json
import re
import subprocess
import unicodedata
from pathlib import Path
from typing import Any

from .scan import _collect_pre_map, _norm_key, load_index, save_index, update_tracks
from . import handoff
from .review_notes import collect_notes, input_name, result_files
from .tags import read_track_info

_TS_RE = re.compile(r"^\s*\[(\d{1,2}:\d{2}(?:\.\d{1,3})?)\]\s*(.*)$")
_MULTI_TS_PREFIX_RE = re.compile(r"^((?:\[\d{1,2}:\d{2}(?:\.\d{1,3})?\])+)(.*)$")
_SINGLE_TS_RE = re.compile(r"\[(\d{1,2}:\d{2}(?:\.\d{1,3})?)\]")
_TAG_RE = re.compile(r"^\s*\[(ti|ar|al|by|offset|词|詞|曲|编|編|作词|作曲|编曲|演唱|总|total|kana):.*\]\s*$", re.I)
_OMIT_MARKERS = ("同上", "(略)", "（略）", "省略", "...同", "以下略")
_OVERLAP_HINT_RE = re.compile(
    r"duet|chorus|合唱|live|feat\.|&|＆|×|、|，|,",
    re.I,
)


def _is_overlap_candidate(info: Any) -> bool:
    if len(getattr(info, "artists_suggested", None) or []) >= 2:
        return True
    blob = " ".join(
        str(getattr(info, k, "") or "") for k in ("artist_raw", "title", "album")
    )
    return bool(_OVERLAP_HINT_RE.search(blob))


def _check_remote_duplicates(remote_dir: str) -> None:
    """Abort before downloading if Google Drive contains duplicate filenames in remote_dir."""
    proc = subprocess.run(
        ["rclone", "lsjson", remote_dir],
        capture_output=True,
        text=True,
        check=True,
    )
    items = json.loads(proc.stdout or "[]")
    by_name: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        if it.get("IsDir"):
            continue
        by_name.setdefault(str(it.get("Name") or ""), []).append(it)
    dups = {k: v for k, v in by_name.items() if len(v) > 1}
    if dups:
        detail = "; ".join(
            f"{name}: {[(x.get('ID'), x.get('ModTime')) for x in entries]}"
            for name, entries in sorted(dups.items())
        )
        raise RuntimeError(
            f"Duplicate remote files detected in {remote_dir} (refusing to overwrite): {detail}"
        )


def _expand_multi_timestamp_lrc(raw_lyrics: str) -> str:
    """Expand compressed multi-timestamp LRC lines like [00:42.29][01:53.25]text into sorted single-timestamp lines."""
    if not raw_lyrics.strip():
        return raw_lyrics
    header_lines: list[str] = []
    timed_lines: list[tuple[float, int, str]] = []
    has_multi = False
    for idx, line in enumerate(raw_lyrics.splitlines()):
        s = line.strip()
        if not s:
            continue
        m = _MULTI_TS_PREFIX_RE.match(s)
        if m:
            stamps = _SINGLE_TS_RE.findall(m.group(1))
            body = m.group(2)
            if len(stamps) > 1:
                has_multi = True
            for ts in stamps:
                mm, ss = ts.split(":", 1)
                sec = int(mm) * 60 + float(ss)
                timed_lines.append((sec, idx, f"[{ts}]{body}"))
        else:
            header_lines.append(s)
    if not has_multi:
        return raw_lyrics
    timed_lines.sort(key=lambda x: (x[0], x[1]))
    return "\n".join(header_lines + [x[2] for x in timed_lines])



def pack_batches(
    music_source: Path,
    lyrics_archive: Path,
    work_root: Path,
    job_name: str,
    folder: str | None = None,
    batch_size: int = 37,
    rclone_remote: str = "gdrive",
    upload: bool = False,
    include_existing: bool = False,
    folders: list[str] | None = None,
    include_untagged: bool = False,
    fetched_lyrics: Path | None = None,
    session_groups: list[tuple[str, list[str]]] | None = None,
    focus: str = "",
    language: str | None = None,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    handoff.component(job_name)
    if batch_size <= 0 or (max_bytes is not None and max_bytes <= 0):
        raise ValueError("Batch limits must be positive")
    index_path = lyrics_archive / "index.json"
    data = load_index(index_path)
    tracks = data.get("tracks", {})

    skip_statuses = (
        {"human_done", "gpt_no_review"}
        if include_existing
        else {"human_done", "gpt_no_review", "cleaned", "aligned_t0", "aligned_t1", "aligned_t2_partial"}
    )
    if not index_path.is_file():
        raise FileNotFoundError(f"Run scan first: {index_path}")
    if sum(bool(x) for x in (folder, folders, session_groups)) > 1:
        raise ValueError("Specify at most one of folder, folders, or session_groups")

    folder_to_session: dict[str, str] = {}
    ordered_folders: list[str] = []
    if session_groups:
        if len(set(name for name, _ in session_groups)) != len(session_groups):
            raise ValueError("Duplicate session name")
        for sess_name, flist in session_groups:
            handoff.component(sess_name)
            for fn in flist:
                if fn in folder_to_session:
                    raise ValueError(f"Duplicate folder in session_groups: {fn}")
                folder_to_session[fn] = sess_name
                ordered_folders.append(fn)
    elif folder:
        ordered_folders = [folder]
    elif folders:
        ordered_folders = list(folders)

    order = {name: i for i, name in enumerate(ordered_folders)}
    if include_untagged and not order:
        raise ValueError("Include untagged tracks only in explicitly selected folders")

    human_pre = _collect_pre_map(lyrics_archive / "pre" / "human-align")
    norev_pre = _collect_pre_map(lyrics_archive / "pre" / "no-review")
    skipped_pre_existing: list[dict[str, str]] = []

    selected: list[dict[str, Any]] = []
    for rel in sorted(tracks, key=lambda r: (order.get(tracks[r].get("folder"), len(order)), r)):
        t = tracks[rel]
        if t.get("source_missing") or (lyrics_archive / Path(rel).with_suffix(".ttml")).exists():
            continue
        if t.get("archive_path") or str(t.get("status")).startswith(("aligned_", "degraded_")):
            continue
        if order and t.get("folder") not in order:
            continue
        if include_untagged and not t.get("vocal_type") and t.get("status") == "untagged_vocal_type":
            info = read_track_info(str(music_source / rel), str(music_source))
            if info.vocal_type == "instrumental" or re.search(
                r"instrumental|off[ _-]*vocal|karaoke|カラオケ|伴奏|纯音乐", info.title, re.I
            ):
                continue
        elif t.get("vocal_type") != "vocal":
            continue
        if t.get("status") in skip_statuses:
            continue
        if t.get("status") not in {"pending", "pending_clean", "untagged_vocal_type"} and not include_existing:
            continue
        if not include_existing:
            rk = _norm_key(Path(rel).name)
            tk = _norm_key(str(t.get("title") or ""))
            hit = human_pre.get(rk) or human_pre.get(tk) or norev_pre.get(rk) or norev_pre.get(tk)
            if hit:
                skipped_pre_existing.append({"rel_path": rel, "pre_file": hit})
                continue
        selected.append(t)

    fetched_by_rel: dict[str, str] = {}
    if fetched_lyrics is not None and (fetched_lyrics / "by_rel.json").is_file():
        fetched_by_rel = json.loads((fetched_lyrics / "by_rel.json").read_text(encoding="utf-8"))

    job_dir = work_root / job_name
    if (job_dir / "manifest.json").exists() and (
        upload or (job_dir / "cleaned_songs").exists() or any(job_dir.glob("**/output/*"))
        or (job_dir / "sessions.json").exists() or session_groups
    ):
        raise FileExistsError(f"Job already in use: {job_dir}. Choose a new job name.")
    job_dir.mkdir(parents=True, exist_ok=True)
    remote_root = f"Lazulite-Lyric-Clean/{job_name}"

    def _build_song_block(
        sid: str, item: dict[str, Any], batch_name: str, session_name: str | None
    ) -> tuple[dict[str, Any], str]:
        rel = item["rel_path"]
        info = read_track_info(str(music_source / rel), str(music_source))
        lyrics = info.raw_lyrics
        kind = info.lyric_kind
        origin = "sidecar" if getattr(info, "sidecar", False) else "embedded"
        if not lyrics.strip():
            origin = "empty"
        if not lyrics.strip() and fetched_lyrics is not None:
            if rel in fetched_by_rel and str(fetched_by_rel[rel]).strip():
                lyrics = str(fetched_by_rel[rel])
                origin = "fetched"
                kind = "line_lrc" if _SINGLE_TS_RE.search(lyrics) else "plain_text"
            else:
                path = fetched_lyrics / f"{sid}.lrc"
                if path.is_file():
                    lyrics = path.read_text(encoding="utf-8-sig")
                    if lyrics.strip():
                        origin = "fetched"
                        kind = "line_lrc" if _SINGLE_TS_RE.search(lyrics) else "plain_text"
        raw = _expand_multi_timestamp_lrc(lyrics)
        source_lines = [line.strip() for line in raw.splitlines() if line.strip()]
        numbered = "\n".join(f"{i}|{line}" for i, line in enumerate(source_lines, 1))
        overlap_cand = _is_overlap_candidate(info)
        entry: dict[str, Any] = {
            "song_id": sid,
            "batch": batch_name,
            "rel_path": rel,
            "title": info.title,
            "artist_raw": info.artist_raw,
            "artists_suggested": info.artists_suggested,
            "duration_s": info.duration_s,
            "lyric_kind": kind,
            "origin": origin,
            "language": language or item.get("language"),
            "overlap_check": overlap_cand,
            "source_count": len(source_lines),
            "clean_version": 6,
            "raw_chars": len(lyrics),
            "raw_lines": len(lyrics.splitlines()) if lyrics.strip() else 0,
        }
        if session_name:
            entry["session"] = session_name
        block = [
            f"================ SONG {sid} ================",
            f"song_id: {sid}",
            f"language: {entry['language'] or 'auto'}",
            f"title: {info.title}",
            f"artist_raw: {info.artist_raw}",
            f"artists_suggested: {json.dumps(info.artists_suggested, ensure_ascii=False)}",
            f"album: {info.album}",
            f"duration_s: {info.duration_s}",
            f"lyricist_tag: {json.dumps(info.lyricist, ensure_ascii=False)}",
            f"composer_tag: {json.dumps(info.composer, ensure_ascii=False)}",
            f"arranger_tag: {json.dumps(info.arranger, ensure_ascii=False)}",
            f"lyric_kind: {kind}",
            f"source_count: {len(source_lines)}",
        ]
        if overlap_cand:
            block.append("overlap_check: true")
        block.extend([
            "--- RAW_LYRICS_BEGIN ---",
            numbered or ("<EMPTY_FETCH_WEB>" if fetched_lyrics is not None else "<EMPTY>"),
            "--- RAW_LYRICS_END ---",
            "",
        ])
        return entry, "\n".join(block)

    manifest: list[dict[str, Any]] = []
    batch_files: list[str] = []
    sessions_summary: list[dict[str, Any]] = []

    for sess_name, _ in session_groups or [(None, [])]:
        folder_path = job_dir / "sessions" / sess_name if sess_name else job_dir
        s_in = folder_path / "input"
        s_in.mkdir(parents=True, exist_ok=True)
        for old in s_in.glob("batch_*.txt"):
            old.unlink()
        sess_remote = remote_root + (f"/sessions/{sess_name}" if sess_name else "")
        tracks_here = [t for t in selected if folder_to_session.get(t.get("folder")) == sess_name]
        chunks = []
        size = 0
        for item in tracks_here:
            sid = f"S{len(manifest)+1:03d}"
            entry, block = _build_song_block(sid, item, "", sess_name)
            nbytes = len(block.encode("utf-8")) + 1
            if not chunks or len(chunks[-1]) >= batch_size or (max_bytes and size + nbytes > max_bytes):
                chunks.append([])
                size = 0
            entry["batch"] = f"batch_{len(chunks):02d}.txt"
            manifest.append(entry)
            chunks[-1].append(block)
            size += nbytes
        names = []
        for i, chunk in enumerate(chunks, 1):
            name = f"batch_{i:02d}.txt"
            names.append(name)
            batch_files.append(f"{sess_name}/{name}" if sess_name else name)
            (s_in / name).write_text("\n".join(chunk), encoding="utf-8")
        handoff.write_packet(folder_path, sess_remote, "clean", len(tracks_here), focus,
                             rclone_remote if upload else None)
        if sess_name:
            sessions_summary.append({"session": sess_name, "count": len(tracks_here),
                                     "batches": names, "remote_folder": f"{rclone_remote}:{sess_remote}"})
    if session_groups:
        handoff.save(job_dir / "sessions.json", sessions_summary)
    num_batches = len(batch_files)
    (job_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    handoff.save(job_dir / "locations.json", {"music_source": str(music_source.resolve()),
                                            "lyrics_archive": str(lyrics_archive.resolve())})
    res: dict[str, Any] = {
        "job_dir": str(job_dir),
        "remote_folder": f"{rclone_remote}:{remote_root}",
        "total_selected": len(selected),
        "num_batches": num_batches,
        "batch_files": batch_files,
        "uploaded": upload,
        "skipped_pre_existing": skipped_pre_existing,
        "overlap_candidates": sum(1 for m in manifest if m.get("overlap_check")),
    }
    if sessions_summary:
        res["sessions"] = sessions_summary
    return res


def _parse_json_lenient(text: str) -> list[dict[str, Any]]:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        fixed = s.replace("\u201c", '"').replace("\u201d", '"')
        return json.loads(fixed)


_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_KANJI_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff々〆ヶ]")


def is_japanese_lines(lines: list[dict[str, Any]]) -> bool:
    txt = "".join(str(l.get("text") or "") for l in lines)
    return len(_KANA_RE.findall(txt)) >= 10


def _shape_convert_strings(strings: list[str]) -> list[str]:
    """Use LazuliteStudio's built-in OpenCC Japanese Shinjitai shape conversion (known-only)."""
    if not strings or not any(_KANJI_RE.search(s) for s in strings):
        return list(strings)
    try:
        from server.shape_conversion import analyze_shapes
    except ImportError:
        return list(strings)
    rows = [{"id": str(i), "text": s} for i, s in enumerate(strings)]
    res = analyze_shapes(rows, "japanese")
    out: list[str] = []
    for row in res["rows"]:
        out.append("".join(c["value"] if c["status"] == "known" and c["value"] else c["original"] for c in row["cells"]))
    return out


_OCR_KATA_KANJI = {
    "一": "ー",
    "力": "カ",
    "工": "エ",
    "口": "ロ",
    "夕": "タ",
    "二": "ニ",
    "八": "ハ",
    "卜": "ト",
    "匕": "ヒ",
}
_KATA_NEIGHBOR_RE = re.compile(r"[\u30a1-\u30f6ー]")


def _to_hira(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if 0x30A1 <= ord(c) <= 0x30F6 else c for c in s)


def sanitize_redundant_and_ocr_ruby(song: dict[str, Any]) -> int:
    """Fix lookalike kanji used as katakana (e.g. ス一ツケ一ス with 一->ー) and drop redundant same-text ruby."""
    changed = 0
    for line in song.get("lines") or []:
        text = str(line.get("text") or "")
        rubies = line.get("ruby") or []
        if not text or not rubies:
            continue
        new_rubies: list[dict[str, Any]] = []
        pos = 0
        for rb in rubies:
            surf = str(rb.get("surface") or "")
            rd = str(rb.get("reading") or "")
            idx = text.find(surf, pos) if surf else -1
            if idx < 0:
                new_rubies.append(rb)
                continue
            # 1) Kanji lookalike OCR'd into katakana word (e.g. 一 with reading ー, or 卜 between katakana with reading と)
            repl = _OCR_KATA_KANJI.get(surf)
            if repl and _to_hira(rd) == _to_hira(repl):
                left_kata = idx > 0 and bool(_KATA_NEIGHBOR_RE.match(text[idx - 1]))
                right_kata = idx + 1 < len(text) and bool(_KATA_NEIGHBOR_RE.match(text[idx + 1]))
                if (surf == "一" and (left_kata or right_kata)) or (left_kata and right_kata):
                    text = text[:idx] + repl + text[idx + len(surf) :]
                    pos = idx + len(repl)
                    changed += 1
                    continue
            # 2) Redundant ruby identical to surface in kana (excluding iteration marks)
            if surf and surf not in {"ゝ", "ゞ", "ヽ", "ヾ"} and _to_hira(surf) == _to_hira(rd):
                pos = idx + len(surf)
                changed += 1
                continue
            pos = idx + len(surf)
            new_rubies.append(rb)
        if text != line.get("text"):
            line["text"] = text
        if len(new_rubies) != len(rubies):
            line["ruby"] = new_rubies
    return changed


def normalize_japanese_shapes(song: dict[str, Any]) -> int:
    """Normalize accidental Simplified/old kanji in Japanese lyrics using Studio's shape_conversion.

    Never touches `translation` and skips non-Japanese (Chinese/Cantonese/English) songs.
    Syncs `ruby[].surface` with the same conversion so ruby anchors stay exact.
    """
    lines = song.get("lines") or []
    if not is_japanese_lines(lines):
        return 0
    texts = [str(l.get("text") or "") for l in lines]
    bg_flat: list[tuple[int, int, str]] = []
    ruby_flat: list[tuple[int, int, str]] = []
    for li, l in enumerate(lines):
        for bi, bg in enumerate(l.get("bg_spans") or []):
            bg_flat.append((li, bi, str(bg)))
        for ri, rb in enumerate(l.get("ruby") or []):
            ruby_flat.append((li, ri, str(rb.get("surface") or "")))

    batch = texts + [x[2] for x in bg_flat] + [x[2] for x in ruby_flat]
    converted = _shape_convert_strings(batch)
    n_t = len(texts)
    n_b = len(bg_flat)
    changed = 0

    for li, new_txt in enumerate(converted[:n_t]):
        if new_txt != lines[li].get("text"):
            changed += sum(1 for a, b in zip(lines[li].get("text") or "", new_txt) if a != b)
            lines[li]["text"] = new_txt
    for (li, bi, _), new_bg in zip(bg_flat, converted[n_t : n_t + n_b]):
        lines[li]["bg_spans"][bi] = new_bg
    for (li, ri, _), new_surf in zip(ruby_flat, converted[n_t + n_b :]):
        if new_surf and new_surf in (lines[li].get("text") or ""):
            lines[li]["ruby"][ri]["surface"] = new_surf
    changed += sanitize_redundant_and_ocr_ruby(song)
    return changed


def _matches_source(text: str, original: str) -> bool:
    """Allow deleted annotations, punctuation changes, and Studio Japanese shape equivalence."""
    def letters(s: str):
        return (c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum())

    remaining = letters(original)
    if all(c in remaining for c in letters(text)):
        return True
    # Fallback: tolerate Simplified/old -> Japanese Shinjitai normalization via Studio shape_conversion
    conv = _shape_convert_strings([text, original])
    if conv != [text, original]:
        rem2 = letters(conv[1])
        return all(c in rem2 for c in letters(conv[0]))
    return False


def _restore_numbered_song(
    item: dict[str, Any], manifest: dict[str, Any], raw: str,
    expected_first: int | None = None,
) -> list[str]:
    """Resolve row references using the packed input. Never infer a timestamp from position."""
    item.update(title=manifest["title"], rel_path=manifest["rel_path"])
    source = {}
    web = raw == "<EMPTY_FETCH_WEB>" or item.get("source") == "web_fetched"
    if web and item.get("lines"):
        rows = item.get("source_lines")
        if (item.get("source") != "web_fetched" or not isinstance(rows, list)
                or not rows or not all(isinstance(r, str) and r.strip() for r in rows)
                or not re.match(r"https?://\S+", str(item.get("source_url", "")))):
            return ["missing_web_source"]
        source = {n: (None, row) for n, row in enumerate(rows, 1)}
    for n, row in enumerate([] if web or raw == "<EMPTY>" else raw.splitlines(), 1):
        prefix, sep, value = row.partition("|")
        if not sep or prefix != str(n):
            raise ValueError(f"Invalid packed input for {manifest['song_id']} at row {n}")
        match = _TS_RE.match(value)
        source[n] = (match[1], match[2].strip()) if match else (None, value)
    if not web and len(source) != manifest["source_count"]:
        raise ValueError(f"Input length changed for {manifest['song_id']}")

    issues = []
    used = set()

    def claim(src):
        if type(src) is not int or src not in source:
            issues.append(f"unknown_src:{src}")
            return None, ""
        if src in used:
            issues.append(f"duplicate_src:{src}")
        used.add(src)
        return source[src]

    if item.get("review_required"):
        issues.append("review_required")
    edits = []
    lines = []
    previous = 0
    for entry in item.get("lines") or []:
        block = "srcs" in entry
        refs = entry["srcs"] if block else [entry.get("src")]
        children = entry.get("lines") if block else [entry]
        if block and (not isinstance(refs, list) or not refs or not all(type(n) is int for n in refs)
                      or any(b != a + 1 for a, b in zip(refs, refs[1:]))
                      or not isinstance(children, list) or not children
                      or not all(isinstance(c, dict) for c in children)):
            issues.append("invalid_edit_block")
            continue
        originals = {}
        for src in refs:
            stamp, body = claim(src)
            if type(src) is int:
                if src <= previous:
                    issues.append(f"out_of_order:{src}")
                previous = src
                originals[src] = (stamp, body)
        original = "".join(row[1] for row in originals.values())
        anchor = 0
        for child in children:
            ref = child.get("anchor_src") if block else refs[0]
            if block:
                child["src"] = refs[0]
                child["srcs"] = refs
                if ref is not None:
                    if type(ref) is not int or ref not in refs or ref <= anchor:
                        issues.append(f"invalid_anchor:{ref}")
                        ref = None
                    else:
                        anchor = ref
            child["time"] = originals.get(ref, (None, ""))[0] if type(ref) is int else None
            lines.append((child, original, block))
        if block or entry.get("corrected"):
            after = "".join(c.get("text") or "" for c in children)
            edits.append({"srcs": refs, "before": list(originals.values()), "after": children})
            if (any(c.get("bg_spans") for c in children)
                    or re.sub(r"\s+", "", original) != re.sub(r"\s+", "", after)):
                issues.append(f"check_edit:{refs[0]}")
    item["lines"] = [line for line, _, _ in lines]
    if edits:
        item["edits"] = edits
    for stamp, _ in source.values():
        if stamp and manifest.get("clean_version") == 6:
            minutes, seconds = stamp.split(":")
            if float(seconds) >= 60 or int(minutes) * 60 + float(seconds) > (manifest.get("duration_s") or float("inf")) + 5:
                issues.append(f"check_duration:{stamp}")
                break
    for line, original, block in lines:
        src = line.get("src")
        text = line.get("text") or ""
        if not original or not (text.strip() or line.get("bg_spans")):
            issues.append(f"empty_lyric:{src}")
        elif text.strip() in {"...", "…", "……"} and not (line.get("ruby") or line.get("bg_spans")):
            issues.append(f"pause_marker:{src}")
        elif "【" in text and text.endswith("】") and not line.get("translation"):
            issues.append(f"check_translation:{src}")
        elif not block and not line.get("corrected") and (
            not _matches_source(text, original) or any(
                not _matches_source(bg, original) for bg in line.get("bg_spans") or []
            )
        ):
            issues.append(f"text_mismatch:{src}")
        if re.search(r"[一-龥]ー[ぁ-ゖァ-ヺ]+ー", text):
            issues.append(f"check_inline_reading:{src}")
        if line.get("translation"):
            from .ttml_builder import strip_outer_lrc_brackets

            cleaned_tr = strip_outer_lrc_brackets(str(line["translation"]))
            line["translation"] = cleaned_tr or None
            if cleaned_tr and (cleaned_tr.startswith("【") or cleaned_tr.endswith("】")):
                issues.append(f"check_translation_brackets:{src}")
        if line.get("translation_src") is not None:
            _, translation = claim(line["translation_src"])
            if not translation or not line.get("translation"):
                issues.append(f"missing_translation:{src}")
        pos = 0
        for ruby in line.get("ruby") or []:
            # Explicit offsets and split plans belong to validated reading review.
            ruby.pop("parts", None)
            if item.get("language") in (None, "ja") and not line.get("language") and not ruby.get("language"):
                ruby.pop("occurrence", None)
            surface = ruby.get("surface")
            idx = text.find(surface, pos) if surface else -1
            if "occurrence" in ruby and surface:
                starts = [m.start() for m in re.finditer(re.escape(surface), text)]
                n = ruby["occurrence"]
                idx = starts[n-1] if type(n) is int and 1 <= n <= len(starts) else -1
            if idx < 0 or not ruby.get("reading"):
                issues.append(f"invalid_ruby:{src}")
            else:
                pos = idx + len(surface)

    lines = item["lines"]
    for row in item.get("removed_lines") or []:
        row["time"], row["text"] = claim(row.get("src"))
        if row.get("reason") not in {"tag", "title_artist", "credit", "source", "marker", "empty", "other"}:
            issues.append(f"invalid_reason:{row.get('src')}")
        if row.get("reason") == "empty" and row["text"]:
            issues.append(f"nonempty_src:{row.get('src')}")
    missing = [n for n, (_, text) in source.items() if text and n not in used]
    if missing:
        issues.append("unaccounted_src:" + ",".join(map(str, missing)))

    opening = item.get("opening") or {}
    first = lines[0].get("src") if lines else None
    if ("first_src" not in opening or opening["first_src"] != first
            or isinstance(opening["first_src"], bool) or opening.get("review") is not False):
        issues.append("check_opening")
    if expected_first is not None and first != expected_first:
        issues.append(f"unexpected_first_src:{first},expected:{expected_first}")
    if item.get("status") != ("ok" if lines else "not_found"):
        issues.append("check_status")
    return issues


def pull_and_verify(
    lyrics_archive: Path,
    work_root: Path,
    job_name: str,
    rclone_remote: str = "gdrive",
    skip_download: bool = True,
) -> dict[str, Any]:
    job_dir = work_root / handoff.component(job_name)
    if not (job_dir / "manifest.json").is_file():
        raise FileNotFoundError(job_dir / "manifest.json")
    if (job_dir / "locations.json").exists():
        expected = handoff.read(job_dir / "locations.json")["lyrics_archive"]
        if str(lyrics_archive.resolve()) != expected:
            raise ValueError("Check the lyrics archive in locations.json before importing")
    cleaned_dir = job_dir / "cleaned_songs"
    cleaned_dir.mkdir(parents=True, exist_ok=True)

    input_dirs = []
    output_dirs = []
    for folder in handoff.packets(job_dir):
        remote = f"{rclone_remote}:Lazulite-Lyric-Clean/{folder.relative_to(work_root).as_posix()}/output"
        handoff.receive(folder, None if skip_download else remote)
        input_dirs.append(folder / "input")
        output_dirs.append(("" if folder == job_dir else folder.name, folder / "output"))

    # Load raw lyrics per song_id from input batches
    raw_by_sid: dict[str, str] = {}
    for idir in input_dirs:
        for bf in sorted(idir.glob("batch_*.txt")):
            raw_text = bf.read_text(encoding="utf-8")
            for m in re.finditer(
                r"================ SONG (S\d+) ================.*?--- RAW_LYRICS_BEGIN ---\n(.*?)\n--- RAW_LYRICS_END ---",
                raw_text,
                re.S,
            ):
                raw_by_sid[m.group(1)] = m.group(2)

    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest_by_sid = {m["song_id"]: m for m in manifest}
    # Optional independent annotations stay local and never change model output.
    reference_file = job_dir / "opening_reference.json"
    reference = json.loads(reference_file.read_text(encoding="utf-8")) if reference_file.is_file() else {}
    for sid, src in reference.items():
        if sid not in manifest_by_sid or type(src) is not int or not 1 <= src <= manifest_by_sid[sid]["source_count"]:
            raise ValueError(f"Invalid opening reference: {sid} {src!r}")

    index_path = lyrics_archive / "index.json"
    idx_data = load_index(index_path)
    tracks = idx_data.setdefault("tracks", {})

    report: dict[str, Any] = {
        "files_checked": [],
        "songs_ok": 0,
        "songs_not_found": 0,
        "songs_review": 0,
        "songs_warnings": [],
        "missing_songs": [],
    }
    seen_sids: set[str] = set()

    batches = []
    updates = {}
    collect_notes(job_dir)
    for sname, odir in output_dirs:
        for out_file in result_files(odir):
            raw_out = out_file.read_text(encoding="utf-8-sig")
            items = _parse_json_lenient(raw_out)
            if not isinstance(items, list) or not all(isinstance(row, dict) for row in items):
                raise ValueError(f"{out_file.name}: expected a JSON array of songs")
            label = f"{sname}/{out_file.name}" if sname else out_file.name
            report["files_checked"].append({"file": label, "count": len(items)})

            for item in items:
                sid = item.get("song_id")
                if sid not in manifest_by_sid or sid in seen_sids:
                    raise ValueError(f"{label}: unknown or duplicate song_id {sid!r}")
                record = manifest_by_sid[sid]
                if (record.get("session") or "") != sname or input_name(out_file) != record["batch"]:
                    raise ValueError(f"{label}: wrong batch for {sid}")
                seen_sids.add(sid)
            batches.append(items)

    if seen_sids != manifest_by_sid.keys():
        raise ValueError(f"Incomplete clean results: {sorted(manifest_by_sid.keys() - seen_sids)}")
    pending = {}
    for items in batches:
        for item in items:
            sid = item["song_id"]
            m_entry = manifest_by_sid[sid]
            item["language"] = m_entry.get("language") or item.get("language")
            numbered = "source_count" in m_entry
            warnings = _restore_numbered_song(item, m_entry, raw_by_sid[sid], reference.get(sid)) if numbered else []
            rel = m_entry["rel_path"]
            item["rel_path"] = rel
            status = item.get("status", "ok")
            lines = item.get("lines") or []
            removed = item.get("removed_lines") or []

            # Check omission markers
            for l in lines:
                txt = l.get("text") or ""
                spans = l.get("bg_spans") or []
                if not isinstance(spans, list) or not all(isinstance(bg, str) for bg in spans):
                    raise ValueError(f"{sid}: bg_spans must be an array of strings")
                if any(bg.strip() and bg.strip() in txt for bg in spans):
                    warnings.append(f"check_bg_duplicate:{l.get('src')}")
                if any(mk in txt for mk in _OMIT_MARKERS):
                    warnings.append(f"omission_marker:{txt[:30]}")

            # Check unaccounted raw lines when raw exists
            raw_body = raw_by_sid.get(sid, "")
            if not numbered and raw_body and not raw_body.startswith("<EMPTY"):
                clean_times = {l.get("time") for l in lines if l.get("time")}
                rem_times = {l.get("time") for l in removed if l.get("time")}
                rem_texts = {(l.get("text") or "").strip() for l in removed}
                clean_texts = {(l.get("text") or "").strip() for l in lines}
                trans_texts = {(l.get("translation") or "").strip() for l in lines if l.get("translation")}
                unaccounted = 0
                for rl in raw_body.splitlines():
                    rl_s = rl.strip()
                    if not rl_s or _TAG_RE.match(rl_s):
                        continue
                    mm = _TS_RE.match(rl_s)
                    if mm:
                        t, body = mm.group(1), mm.group(2).strip()
                        if not body:
                            continue
                        if t in clean_times or t in rem_times or body in rem_texts or body in clean_texts or body in trans_texts:
                            continue
                        unaccounted += 1
                    elif rl_s not in rem_texts and rl_s not in clean_texts:
                        unaccounted += 1
                if unaccounted > 0:
                    warnings.append(f"unaccounted_lines:{unaccounted}")

            if status != "not_found" and not (item.get("metadata") or {}).get("artists"):
                warnings.append("empty_metadata_artists")

            pre_tier = item.get("pre_tier")
            if status != "not_found" and pre_tier not in {"solo", "solo_with_bg", "multi_alternate", "multi_overlap"}:
                warnings.append(f"invalid_pre_tier:{pre_tier}")

            if numbered and warnings and not (status == "not_found" and not lines):
                item["status"] = status = "needs_review"

            # Normalize accidental Simplified/old kanji in Japanese lyrics via Studio shape_conversion
            item["can_preview"] = bool(lines) and not any(w.startswith(
                ("unknown_src", "duplicate_src", "unaccounted_src", "invalid_", "missing_web_source",
                 "check_status", "omission_marker", "out_of_order")
            ) for w in warnings)
            from .multilingual import is_multilingual
            if status in {"ok", "needs_review"} and not item.get("non_japanese") and not is_multilingual(item):
                shape_changes = normalize_japanese_shapes(item)
                if shape_changes:
                    item["shape_normalized_chars"] = shape_changes

            # Persist per-song cleaned JSON
            song_json_path = cleaned_dir / f"{sid}.json"
            if song_json_path.exists() and handoff.read(song_json_path) != item:
                raise ValueError(f"{sid}: existing cleaned lyrics differ. Review the changes in a new job.")
            pending[song_json_path] = item

            if status == "needs_review":
                report["songs_review"] += 1
            elif status == "not_found":
                report["songs_not_found"] += 1
            else:
                report["songs_ok"] += 1

            if warnings:
                report["songs_warnings"].append({"song_id": sid, "rel_path": rel, "warnings": warnings})

            if rel and rel in tracks:
                updates[rel] = {"tier_pre": pre_tier, "clean_file": str(song_json_path)}
                tracks[rel]["tier_pre"] = pre_tier
                tracks[rel]["clean_file"] = str(song_json_path)
                if tracks[rel]["status"] in {"untagged_vocal_type", "pending", "pending_clean", "clean_review", "cleaned", "clean_not_found"}:
                    tracks[rel]["status"] = {
                        "needs_review": "clean_review", "not_found": "clean_not_found"
                    }.get(status, "cleaned")
                    updates[rel]["status"] = tracks[rel]["status"]

    for path, item in pending.items():
        if not path.exists():
            handoff.save(path, item)

    update_tracks(index_path, updates)
    (job_dir / "verify_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
