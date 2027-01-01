"""Consolidated RomajiASR v1.0.0 reading anomaly scanner and Neon Task review packager/applier."""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from . import handoff
from lyric_batch.review_notes import collect_notes, review_rows

_TTML_NS = "http://www.w3.org/ns/ttml"
_TTM_NS = "http://www.w3.org/ns/ttml#metadata"
_TTS_NS = "http://www.w3.org/ns/ttml#styling"
_XML_ID = "{http://www.w3.org/XML/1998/namespace}id"


_FILE_HEADER = (
    "请结合上下文核查日语歌词实际唱法。focus 列出本行待核对词（词序从 1 起，括号内为当前注音），"
    "source_tag 为 guessed 表示本地兜底猜测的缺音词，heard 为声学自由解码参考（可能含邻行噪声）。"
    "逐条返回单行 JSON：id、status（保留/建议修改/无法确认/疑似错行）、"
    "changes（[{surface, occurrence, reading(和语/汉语平假名，外来语义训片假名)}]）、source、reason。禁止省略 id。\n"
)


def _parse_clock_ms(s: str | None) -> int | None:
    if not s:
        return None
    parts = s.split(":")
    if len(parts) == 3:
        return round((int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])) * 1000)
    if len(parts) == 2:
        return round((int(parts[0]) * 60 + float(parts[1])) * 1000)
    return round(float(parts[0]) * 1000)


def _extract_ttml_line_rows(p: ET.Element, line_num: int) -> list[dict[str, Any]]:
    """Extract ordered main-line timed leaf units (word_idx, surface, ruby_idx, text, interval)."""
    rows: list[dict[str, Any]] = []
    word_idx = 0
    for child in list(p):
        if child.tag != f"{{{_TTML_NS}}}span":
            continue
        role = child.get(f"{{{_TTM_NS}}}role") or ""
        if role in {"x-bg", "x-translation", "x-roman"}:
            continue
        word_idx += 1
        if child.get(f"{{{_TTS_NS}}}ruby") == "container":
            bases = [
                sub.text or ""
                for sub in child.iter(f"{{{_TTML_NS}}}span")
                if sub.get(f"{{{_TTS_NS}}}ruby") == "base"
            ]
            surface = "".join(bases)
            r_idx = 0
            for sub in child.iter(f"{{{_TTML_NS}}}span"):
                if sub.get(f"{{{_TTS_NS}}}ruby") == "text":
                    r_idx += 1
                    b_ms, e_ms = _parse_clock_ms(sub.get("begin")), _parse_clock_ms(sub.get("end"))
                    rows.append({
                        "line": line_num,
                        "word": word_idx,
                        "surface": surface,
                        "ruby": r_idx,
                        "text": sub.text or "",
                        "selected": [b_ms, e_ms] if (b_ms is not None and e_ms is not None) else None,
                    })
        else:
            txt = child.text or ""
            b_ms, e_ms = _parse_clock_ms(child.get("begin")), _parse_clock_ms(child.get("end"))
            rows.append({
                "line": line_num,
                "word": word_idx,
                "surface": txt,
                "ruby": 0,
                "text": txt,
                "selected": [b_ms, e_ms] if (b_ms is not None and e_ms is not None) else None,
            })
    return rows


def score_line_peaks(cache: Any, rows: list[dict[str, Any]]) -> list[float | None] | None:
    """Optimistic monotonic DP scoring each mora against original RomajiASR v1.0.0 emissions."""
    import numpy as np
    from lazulite.alignment.japanese.kana import is_kana_text
    from lazulite.alignment.japanese.mora import mora_text
    from lazulite.alignment.japanese.phonetics import _window

    tokens: list[tuple[int, list[int]]] = []
    for idx, r in enumerate(rows):
        if not is_kana_text(r["text"]):
            continue
        for name in mora_text(r["text"], cache.vocabulary).split():
            names = [name]
            if not r["ruby"]:
                names += {"ha": ["wa"], "he": ["e"], "wo": ["o"]}.get(name, [])
            if name in cache.vocabulary:
                tokens.append((idx, [cache.vocabulary[x] for x in names if x in cache.vocabulary]))
    if not tokens:
        return None
    bounds = [r["selected"] for r in rows if r["selected"] and None not in r["selected"]]
    if not bounds:
        return None
    left = max(0, min(a for a, _ in bounds) - 400)
    right = max(b for _, b in bounds) + 400
    indices, _ = _window(cache, left, right)
    if len(indices) < len(tokens):
        return None
    lp = cache.log_probabilities[indices].astype(float)
    t = (
        (indices * cache.frames.stride_samples + cache.frames.offset_samples)
        * 1000
        / cache.mapping.sample_rate
    )
    history = []
    cost = np.zeros(len(t))
    for i, ids in tokens:
        if not rows[i]["selected"] or None in rows[i]["selected"]:
            return None
        a, b = rows[i]["selected"]
        penalty = -lp[:, ids].max(axis=1)
        score = cost + penalty + np.maximum(0, np.maximum(a - t, t - b) - 300) / 50.0
        history.append((i, score, penalty))
        cost[1:] = np.minimum.accumulate(score[:-1])
        cost[0] = np.inf
    end = len(t)
    scores: list[float | None] = [None] * len(rows)
    for i, score, penalty in reversed(history):
        end = int(score[:end].argmin())
        scores[i] = max(scores[i] or 0.0, round(float(penalty[end]), 3))
    return scores


def assess_line_anomalies(rows: list[dict[str, Any]], scores: list[float | None]) -> list[dict[str, Any]]:
    keep = [i for i, s in enumerate(scores) if s is not None]
    out: list[dict[str, Any]] = []
    for k, i in enumerate(keep):
        if not rows[i]["ruby"]:
            continue
        ctx = keep[max(0, k - 1) : k + 2]
        near = [j for j in ctx if j != i and abs(rows[j]["word"] - rows[i]["word"]) <= 1]
        j = max(near, key=lambda idx: scores[idx] or 0.0, default=i)
        pair = [i, j] if i != j and (scores[j] or 0.0) >= 2.0 else [i]
        weak = sum(scores[q] or 0.0 for q in pair)
        others = [scores[q] or 0.0 for q in keep if q not in pair]
        out.append({
            "word": rows[i]["word"],
            "surface": rows[i]["surface"],
            "ruby": rows[i]["ruby"],
            "text": rows[i]["text"],
            "own": scores[i] or 0.0,
            "pair": weak,
            "anchors": sum(s < 1.61 for s in others),
            "outside": len(others),
        })
    return out


def _is_hit(x: dict[str, Any], limit: float = 9.0) -> bool:
    n = x["outside"]
    return x["own"] >= 3.0 and x["pair"] >= limit and x["anchors"] >= max(1, min(2, n), n / 2)


def load_emissions_cache(path):
    from lazulite.alignment.japanese.phonetics import load_emissions_cache as load
    return load(path)


def scan_and_package_readings(
    *,
    job_dir: Path,
    lyrics_archive: Path,
    romajiasr_full_dir: Path | None = None,
    rclone_remote: str = "gdrive",
    remote_root: str = handoff.DEFAULT_REMOTE_ROOT,
    upload: bool = False,
    chunk_size: int = 85,
    sessions: int = 1,
    focus: str = "",
    extra_flags_path: Path | None = None,
) -> dict[str, Any]:
    """Scan all Japanese songs (including T0) for RomajiASR reading anomalies, P0 guessed kanji, extra flags, and compound ruby."""
    from lazulite.alignment.japanese.kana import is_kanji
    from lazulite.alignment.japanese.phonetics import decode_window_phonetics

    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
    full_dir = romajiasr_full_dir or (job_dir / "romajiasr_full")
    out_dir = job_dir / "reading-review"
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = {}
    batch_focus = focus

    extra_by_song_line: dict[tuple[str, int], list[dict[str, Any]]] = {}
    if extra_flags_path and extra_flags_path.is_file():
        raw_flags = json.loads(extra_flags_path.read_text(encoding="utf-8"))
        for fl in raw_flags if isinstance(raw_flags, list) else []:
            sid_f = str(fl.get("song_id") or "")
            lnum_f = fl.get("line_number") or fl.get("line")
            if sid_f and lnum_f:
                extra_by_song_line.setdefault((sid_f, int(lnum_f)), []).append(fl)

    priority_items: list[dict[str, Any]] = []
    extra_items: list[dict[str, Any]] = []
    compounds = []
    compound_groups: dict[tuple[str, str], dict[str, Any]] = {}
    stats = {
        "songs_scanned": 0,
        "missing_cache": [],
        "priority_lines": 0,
        "extra_lines": 0,
        "guessed_lines": 0,
        "extra_flag_lines": 0,
        "compound_ruby_groups": 0,
    }

    routes = handoff.read(job_dir / "vocal_routes.json") if (job_dir / "vocal_routes.json").exists() else {}
    prior = collect_notes(job_dir, before="reading-review")
    for m in manifest:
        sid = m["song_id"]
        prep_file = job_dir / "prep" / f"{sid}_snapshot.json"
        diag_file = job_dir / "align_diag" / f"{sid}_diag.json"
        cache_file = full_dir / f"{sid}.npz"
        if not (prep_file.is_file() and diag_file.is_file()):
            continue
        prep = json.loads(prep_file.read_text(encoding="utf-8"))
        if prep.get("is_japanese") is False:
            continue
        diag = json.loads(diag_file.read_text(encoding="utf-8"))
        ttml_path = lyrics_archive / diag["archive_path"]
        targets[sid] = job_dir / "cleaned_songs" / f"{sid}.json"
        if not ttml_path.is_file():
            continue

        if not cache_file.is_file():
            stats["missing_cache"].append(sid)
            continue
        route = routes.get(sid, {})
        run = job_dir if route.get("route", "bs") == "bs" else Path(route["exp_dir"])
        marker = cache_file.with_suffix(".route")
        if marker.exists() and Path(marker.read_text().strip()).resolve() != (run / "vocals_cache" / f"{sid}.flac").resolve():
            raise ValueError(f"{sid}: vocal route changed, run emissions again")
        stats["songs_scanned"] += 1
        cache = load_emissions_cache(cache_file)
        root = ET.parse(ttml_path).getroot()
        ps = root.findall(f".//{{{_TTML_NS}}}body//{{{_TTML_NS}}}p")

        all_rows = [_extract_ttml_line_rows(p, i) for i, p in enumerate(ps, 1)]
        bodies = ["".join(r["surface"] for r in rows if r["ruby"] <= 1) for rows in all_rows]
        readings = []
        occurrences = {}
        for number, rows in enumerate(all_rows, 1):
            words = {}
            for r in rows:
                if r["ruby"]:
                    word = words.setdefault(r["word"], {"surface": r["surface"], "reading": ""})
                    word["reading"] += r["text"]
            readings.append(list(words.values()))
            for word in words.values():
                occurrences.setdefault(word["surface"], []).append([number, word["reading"]])

        guessed_by_lnum: dict[int, list[dict[str, Any]]] = {}
        for g in prep.get("guessed_readings") or []:
            guessed_by_lnum.setdefault(int(g["line_number"]), []).append(g)
        for u in prep.get("unannotated_kanji") or []:
            guessed_by_lnum.setdefault(int(u["line_number"]), []).append(
                {**u, "reading": "", "reason": "unannotated_kanji"}
            )

        for lnum, rows in enumerate(all_rows, 1):
            if not rows:
                continue
            # Collect residual multi-kanji compound ruby spans for pre-archive review
            by_w: dict[int, list[dict[str, Any]]] = {}
            for r in rows:
                if r["ruby"] > 0:
                    by_w.setdefault(r["word"], []).append(r)
            for w_rows in by_w.values():
                surf = w_rows[0]["surface"]
                if len(surf) >= 2 and all(is_kanji(c) for c in surf):
                    rd = "".join(r["text"] for r in w_rows)
                    if rd:
                        prefix = "".join(r["surface"] for r in rows
                                         if r["word"] < w_rows[0]["word"] and r["ruby"] <= 1)
                        compounds.append({
                            "id": f"C{len(compounds)+1:04d}", "song_id": sid, "song": m["title"],
                            "line": lnum, "word": w_rows[0]["word"], "body": bodies[lnum-1],
                            "surface": surf, "reading": rd, "occurrence": prefix.count(surf) + 1,
                            "prior_notes": prior.get(sid, []),
                        })
                        grp = compound_groups.setdefault(
                            (surf, rd),
                            {"surface": surf, "reading": rd, "count": 0, "songs": [], "example": ""},
                        )
                        grp["count"] += 1
                        if sid not in grp["songs"]:
                            grp["songs"].append(sid)
                        if not grp["example"]:
                            grp["example"] = "".join(r["surface"] for r in rows if r["ruby"] <= 1)

            timed_rows = [r for r in rows if r["selected"]]
            scores = score_line_peaks(cache, rows)
            anomalies = assess_line_anomalies(rows, scores) if scores else []

            prio_hits = [x for x in anomalies if _is_hit(x, 9.0) and any(is_kanji(c) for c in x["surface"])]
            extra_hits = [x for x in anomalies if _is_hit(x, 6.0) and any(is_kanji(c) for c in x["surface"])]
            g_list = guessed_by_lnum.get(lnum, [])
            f_list = extra_by_song_line.get((sid, lnum), [])

            if not (prio_hits or extra_hits or g_list or f_list):
                continue

            words = {x["word"] for x in (prio_hits + extra_hits)}
            body = "".join(r["surface"] for r in rows if r["ruby"] <= 1)
            focus: list[str] = []
            for w in sorted(words):
                sub = [r for r in rows if r["word"] == w]
                if sub:
                    focus.append(f"{w} {sub[0]['surface']}({''.join(r['text'] for r in sub)})")
            for g in g_list:
                tag = f"[guessed] {g['surface']}({g['reading']})"
                if tag not in focus:
                    focus.append(tag)
            for fl in f_list:
                tag = f"[flag] {fl.get('surface', '')}({fl.get('reading', '')})"
                if tag not in focus:
                    focus.append(tag)

            heard = ""
            if timed_rows:
                a = min(r["selected"][0] for r in timed_rows)
                b = max(r["selected"][1] for r in timed_rows)
                heard = decode_window_phonetics(cache, max(0, a - 320), b + 320)["decoded_romaji"]

            entry = {
                "id": f"{sid}-L{lnum}",
                "begin": ps[lnum-1].get("begin"),
                "prior_notes": prior.get(sid, []),
                "song": prep.get("title") or m["title"],
                "tier": diag.get("tier_final"),
                "source_tag": "guessed" if g_list else ("extra_flag" if f_list else "asr_anomaly"),
                "focus": focus,
                "body": body,
                "heard": heard,
                "previous": bodies[lnum-2] if lnum > 1 else None,
                "next": bodies[lnum] if lnum < len(bodies) else None,
                "ruby": readings[lnum-1],
                "repeats": {w["surface"]: occurrences[w["surface"]] for w in readings[lnum-1]
                            if len(occurrences[w["surface"]]) > 1},
            }
            if prio_hits or g_list or f_list:
                priority_items.append(entry)
                if g_list:
                    stats["guessed_lines"] += 1
                if f_list:
                    stats["extra_flag_lines"] += 1
            else:
                extra_items.append(entry)

    stats["priority_lines"] = len(priority_items)
    stats["extra_lines"] = len(extra_items)
    stats["compound_ruby_groups"] = len(compound_groups)
    stats["compound_positions"] = len(compounds)
    (out_dir / "compound_ruby_summary.json").write_text(
        json.dumps(
            sorted(compound_groups.values(), key=lambda x: (-x["count"], x["surface"], x["reading"])),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    sources = {
        "priority": (_FILE_HEADER, priority_items),
        "extra": (_FILE_HEADER, extra_items),
        "compound-ruby": ("逐处核对合注，按提示返回 keep/split/correct/suspect。", compounds),
    }
    stats["num_files"] = handoff.package_rows(job_dir, "reading-review", sources,
        sessions=sessions, chunk_size=chunk_size, focus=batch_focus, upload=rclone_remote if upload else None,
        targets=targets, remote_root=remote_root)
    handoff.save(out_dir / "scan_summary.json", stats)
    return stats


def valid_reading(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[ぁ-ゖゝゞァ-ヺー々ヽヾ]+", value))


def valid_parts(parts, surface, reading):
    return (isinstance(parts, list) and len(parts) >= 2 and all(
        isinstance(p, dict) and isinstance(p.get("surface"), str) and p["surface"]
        and valid_reading(p.get("reading")) for p in parts
    ) and "".join(p["surface"] for p in parts) == surface
        and "".join(p["reading"] for p in parts) == reading)


def _locate(text, surface, occurrence):
    if type(occurrence) is not int or occurrence < 1 or not surface:
        return -1
    return next((m.start() for i, m in enumerate(re.finditer(re.escape(surface), text), 1)
                 if i == occurrence), -1)


def apply_neon_reading_reviews(
    *,
    job_dir: Path,
    rclone_remote: str = "gdrive",
    remote_root: str = handoff.DEFAULT_REMOTE_ROOT,
    skip_download: bool = True,
) -> dict[str, Any]:
    """Pull reading-review outputs, validate IDs, and patch cleaned_songs ruby overrides cleanly."""
    rev_dir = job_dir / "reading-review"
    groups = handoff.begin_review(job_dir, "reading-review", None if skip_download else rclone_remote,
                                  remote_root=remote_root)
    # Collect expected IDs & guessed-tag metadata from input files
    inputs = {}
    expected_ids: list[str] = []
    guessed_meta_by_id: dict[str, list[tuple[str, str]]] = {}
    for f in sorted(p for group in groups for p in (group / "input").glob("*.txt")):
        for line in f.read_text(encoding="utf-8").splitlines()[1:]:
            if line.strip():
                obj = json.loads(line)
                rid = obj["id"]
                inputs[rid] = obj
                expected_ids.append(rid)
                if obj.get("source_tag") == "guessed":
                    pairs = []
                    for tok in obj.get("focus") or []:
                        m = re.match(r"^\[guessed\]\s*(.+?)\(([^()]+)\)$", str(tok).strip())
                        if m:
                            pairs.append((m.group(1), m.group(2)))
                    if pairs:
                        guessed_meta_by_id[rid] = pairs

    changes_by_song_line: dict[tuple[str, int], list[dict[str, Any]]] = {}
    confirmed_guesses_by_song_line: dict[tuple[str, int], list[tuple[str, str]]] = {}
    seen_ids: set[str] = set()
    flagged_other: list[dict[str, Any]] = []

    collect_notes(job_dir)
    for obj in (row for group in groups for row in review_rows(group)):
        rid = obj["id"]
        if rid in seen_ids:
            raise ValueError(f"duplicate id {rid}")
        seen_ids.add(rid)
        status = obj.get("status")
        source = inputs[rid]
        if rid.startswith("C"):
            if status == "keep":
                continue
            if status not in {"split", "correct"} or "song_id" not in source:
                flagged_other.append(obj)
                continue
            parts = obj.get("parts") or []
            rd = obj.get("reading") if status == "correct" else source["reading"]
            if (not valid_reading(rd) or (status == "split" and len(parts) < 2)
                    or (parts and not valid_parts(parts, source["surface"], rd))):
                flagged_other.append({**obj, "error": "invalid_compound"})
                continue
            key = source["song_id"], source["line"]
            changes_by_song_line.setdefault(key, []).append({
                "surface": source["surface"], "occurrence": source["occurrence"],
                "reading": rd, "parts": parts, "compound_id": rid, "body": source["body"],
            })
            continue
        if status not in {"建议修改", "保留", "无法确认", "疑似错行"} or (
                bool(obj.get("changes")) != (status == "建议修改")):
            raise ValueError(f"{rid}: inconsistent status or changes")
        sid, lpart = rid.split("-L", 1)
        lnum = int(lpart)
        if status == "建议修改" and obj.get("changes"):
            changes_by_song_line.setdefault((sid, lnum), []).extend(
                {"surface": ch.get("surface"), "occurrence": ch.get("occurrence", 1),
                 "reading": ch.get("reading"), "body": source.get("body")} for ch in obj["changes"]
            )
            if rid in guessed_meta_by_id:
                confirmed_guesses_by_song_line.setdefault((sid, lnum), []).extend(guessed_meta_by_id[rid])
        elif status == "保留" and rid in guessed_meta_by_id:
            confirmed_guesses_by_song_line.setdefault((sid, lnum), []).extend(guessed_meta_by_id[rid])
        elif status in {"疑似错行", "无法确认"}:
            flagged_other.append(obj)

    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError("Duplicate input IDs")
    missing = [x for x in expected_ids if x not in seen_ids]
    if missing:
        raise ValueError(f"Incomplete reading review, missing {len(missing)} ids: {missing[:5]}")
    cleaned_dir = job_dir / "cleaned_songs"
    touched_songs: set[str] = set()
    applied_changes = 0
    confirmed_guesses = 0
    skipped_changes: list[dict[str, Any]] = []

    all_keys = sorted(set(changes_by_song_line) | set(confirmed_guesses_by_song_line))
    for sid, lnum in all_keys:
        ch_list = changes_by_song_line.get((sid, lnum), [])
        cg_list = confirmed_guesses_by_song_line.get((sid, lnum), [])
        cpath = cleaned_dir / f"{sid}.json"
        if not cpath.is_file():
            skipped_changes.append({"sid": sid, "line": lnum, "reason": "missing_song"})
            continue
        song = json.loads(cpath.read_text(encoding="utf-8"))
        lines = song.get("lines") or []
        if not (1 <= lnum <= len(lines)):
            skipped_changes.append({"sid": sid, "line": lnum, "reason": "line_oob"})
            continue
        line = lines[lnum - 1]
        if song.get("locked") or line.get("locked") or any(r.get("locked") for r in line.get("ruby") or []):
            skipped_changes.append({"sid": sid, "line": lnum, "reason": "manual_lock"})
            continue
        text = str(line.get("text") or "")
        rubies = list(line.get("ruby") or [])

        # Build existing ruby intervals to cleanly replace overlapping old rubies
        spans = {}
        pos = 0
        for rb in rubies:
            surface = rb["surface"]
            start = (_locate(text, surface, rb["occurrence"]) if "occurrence" in rb
                     else text.find(surface, pos))
            if start < pos:
                skipped_changes.append({"sid": sid, "line": lnum, "reason": "invalid_existing_ruby"})
                break
            pos = start + len(surface)
            spans[start, pos] = rb
        if len(spans) != len(rubies):
            continue

        revised = {}
        changed_line = False
        for ch in sorted(ch_list, key=lambda c: bool(c.get("compound_id"))):
            surf = str(ch.get("surface") or "").strip()
            rd = ch.get("reading")
            occ = ch.get("occurrence", 1)
            start = _locate(text, surf, occ)
            end = start + len(surf)
            error = None
            if ch.get("body") and "".join(ch["body"].split()) != "".join(text.split()):
                error = "body_mismatch"
            elif start < 0 or not valid_reading(rd):
                error = "invalid_target_or_reading"
            elif any(a < end and b > start and (a < start or b > end) for a, b in spans):
                error = "partial_ruby_overlap"
            elif any(a < end and b > start and ((a, b) != (start, end) or r != rd)
                     for (a, b), r in revised.items()):
                error = "review_conflict"
            if error:
                skipped_changes.append({"sid": sid, "line": lnum, "change": ch, "reason": error})
                continue
            revised[start, end] = rd
            spans = {k: v for k, v in spans.items() if k[1] <= start or k[0] >= end}
            rb = {"surface": surf, "reading": rd, "occurrence": occ}
            if ch.get("compound_id") and ch.get("parts"):
                rb["parts"] = ch["parts"]
            spans[start, end] = rb
            changed_line = True
            applied_changes += 1

        for surf, rd in cg_list:
            if text.count(surf) != 1 or not valid_reading(rd):
                skipped_changes.append({"sid": sid, "line": lnum, "surface": surf, "reason": "ambiguous_guess"})
                continue
            start = text.index(surf)
            end = start + len(surf)
            if not any(a < end and b > start for a, b in spans):
                spans[start, end] = {"surface": surf, "reading": rd}
                changed_line = True
                confirmed_guesses += 1

        if changed_line:
            line["ruby"] = [spans[k] for k in sorted(spans)]
            cpath.write_text(json.dumps(song, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            touched_songs.add(sid)

    report = {
        "expected_ids": len(expected_ids),
        "seen_ids": len(seen_ids),
        "missing_ids": missing,
        "applied_changes": applied_changes,
        "confirmed_guesses": confirmed_guesses,
        "touched_songs": sorted(touched_songs),
        "skipped_changes": skipped_changes,
        "flagged_other": flagged_other,
    }
    (rev_dir / "apply_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="Original RomajiASR v1.0.0 reading anomaly scan & Neon review applier")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser("scan", help="Scan reading anomalies and pack Neon review inputs")
    p_scan.add_argument("--job-dir", required=True)
    p_scan.add_argument("--lyrics-archive", required=True)
    p_scan.add_argument("--romajiasr-cache-dir", required=True)
    p_scan.add_argument("--extra-flags", default=None)
    p_scan.add_argument("--chunk-size", type=int, default=60)
    p_scan.add_argument("--upload", action="store_true")

    p_scan.add_argument("--sessions", type=int, default=1)
    p_scan.add_argument("--focus", default="")
    p_scan.add_argument("--rclone-remote", default="gdrive")
    p_scan.add_argument("--remote-root", default=handoff.DEFAULT_REMOTE_ROOT)
    p_app = sub.add_parser("apply", help="Pull reading-review outputs and patch cleaned_songs")
    p_app.add_argument("--job-dir", required=True)
    p_app.add_argument("--rclone-remote", default="gdrive")
    p_app.add_argument("--remote-root", default=handoff.DEFAULT_REMOTE_ROOT)
    transfer = p_app.add_mutually_exclusive_group()
    transfer.add_argument("--download", action="store_true")
    transfer.add_argument("--skip-download", action="store_true", help=argparse.SUPPRESS)

    a = ap.parse_args(argv)
    if a.cmd == "scan":
        res = scan_and_package_readings(
            job_dir=Path(a.job_dir).resolve(),
            lyrics_archive=Path(a.lyrics_archive).resolve(),
            romajiasr_full_dir=Path(a.romajiasr_cache_dir).resolve(),
            extra_flags_path=Path(a.extra_flags).resolve() if a.extra_flags else None,
            chunk_size=a.chunk_size,
            upload=a.upload, sessions=a.sessions, focus=a.focus, rclone_remote=a.rclone_remote,
            remote_root=a.remote_root,
        )
    else:
        res = apply_neon_reading_reviews(
            job_dir=Path(a.job_dir).resolve(),
            skip_download=not a.download, rclone_remote=a.rclone_remote, remote_root=a.remote_root,
        )
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
