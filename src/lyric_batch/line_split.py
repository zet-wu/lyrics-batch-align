"""Overlong-line detection, Neon Task subagent packaging, and lossless TTML XML splitting."""
from __future__ import annotations

import copy
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from . import handoff
from lyric_batch.review_notes import collect_notes, review_rows

_TTML_NS = "http://www.w3.org/ns/ttml"
_TTM_NS = "http://www.w3.org/ns/ttml#metadata"
_TTS_NS = "http://www.w3.org/ns/ttml#styling"
_AMLL_NS = "http://www.example.com/ns/amll"
_ITUNES_NS = "http://music.apple.com/lyric-ttml-internal"
_XML_ID = "{http://www.w3.org/XML/1998/namespace}id"
_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"


_FILE_HEADER = (
    "按语法语义优先、已有空格[␣]与声学停顿[⏸/ms]次之拆分过长行。"
    "parts拼接(忽略拆点空格)须与text逐字完全一致；有translation时给出等长translations。"
    "每行输出单行JSON：{id, status(split/keep), parts, translations}，禁止省略id。\n"
)


def visual_len(s: str) -> float:
    return sum(0.5 if ord(c) < 128 else 1.0 for c in s)


def _is_space_only(text: str) -> bool:
    return bool(text) and all(unicodedata.category(ch) == "Zs" or ch in "\t\r\n\u2028\u2029\ufeff" for ch in text)


def _parse_clock_ms(s: str | None) -> int | None:
    if not s:
        return None
    parts = s.split(":")
    if len(parts) == 3:
        return round((int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])) * 1000)
    if len(parts) == 2:
        return round((int(parts[0]) * 60 + float(parts[1])) * 1000)
    return round(float(parts[0]) * 1000)


def _ms_to_clock(ms: int) -> str:
    ms = max(0, int(round(ms)))
    total_s, rem_ms = divmod(ms, 1000)
    mm, ss = divmod(total_s, 60)
    hh, mm = divmod(mm, 60)
    if hh > 0:
        return f"{hh:02d}:{mm:02d}:{ss:02d}.{rem_ms:03d}"
    return f"{mm:02d}:{ss:02d}.{rem_ms:03d}"


def _span_base_text(el: ET.Element) -> str:
    if el.get(f"{{{_TTS_NS}}}ruby") == "container":
        return "".join(
            sub.text or ""
            for sub in el.iter(f"{{{_TTML_NS}}}span")
            if sub.get(f"{{{_TTS_NS}}}ruby") == "base"
        )
    return el.text or ""


def _span_times_ms(el: ET.Element) -> tuple[int | None, int | None]:
    if el.get(f"{{{_TTS_NS}}}ruby") == "container":
        bs, es = [], []
        for sub in el.iter(f"{{{_TTML_NS}}}span"):
            if sub.get(f"{{{_TTS_NS}}}ruby") == "text":
                b, e = _parse_clock_ms(sub.get("begin")), _parse_clock_ms(sub.get("end"))
                if b is not None and e is not None:
                    bs.append(b)
                    es.append(e)
        if bs and es:
            return min(bs), max(es)
    return _parse_clock_ms(el.get("begin")), _parse_clock_ms(el.get("end"))


def _main_children(p: ET.Element) -> list[ET.Element]:
    out = []
    for ch in list(p):
        if ch.tag != f"{{{_TTML_NS}}}span":
            continue
        role = ch.get(f"{{{_TTM_NS}}}role") or ""
        if role in {"x-bg", "x-translation", "x-roman"}:
            continue
        out.append(ch)
    return out


def _annotate_line_with_pauses(children: list[ET.Element]) -> tuple[str, str]:
    """Return (plain_text, annotated_text_with_spaces_and_acoustic_pauses)."""
    plain_parts: list[str] = []
    ann_parts: list[str] = []
    prev_end: int | None = None
    pending_space = False

    for ch in children:
        txt = _span_base_text(ch)
        plain_parts.append(txt)
        if _is_space_only(txt):
            pending_space = True
            continue
        b_ms, e_ms = _span_times_ms(ch)
        gap_ms = (b_ms - prev_end) if (b_ms is not None and prev_end is not None) else 0
        if pending_space:
            ann_parts.append(f" [␣ {max(0, gap_ms)}ms] ")
            pending_space = False
        elif prev_end is not None and gap_ms >= 80:
            ann_parts.append(f" [⏸ {gap_ms}ms] ")
        ann_parts.append(txt)
        if e_ms is not None:
            prev_end = e_ms

    return "".join(plain_parts), "".join(ann_parts).strip()


def _serialize_unprefixed_ttml(root: ET.Element) -> str:
    """Serialize TTML using unprefixed default namespaces for TTML and iTunesMetadata."""
    import copy

    tree = copy.deepcopy(root)
    for prefix, uri in (
        ("tts", _TTS_NS),
        ("ttm", _TTM_NS),
        ("itunes", _ITUNES_NS),
        ("amll", _AMLL_NS),
    ):
        ET.register_namespace(prefix, uri)

    def _visit(node: ET.Element, default: str | None = None) -> None:
        if node.tag.startswith("{"):
            uri, local = node.tag[1:].split("}", 1)
            if uri in (_TTML_NS, _ITUNES_NS):
                node.tag = local
                if uri != default:
                    node.set("xmlns", uri)
                default = uri
        for child in node:
            _visit(child, default)

    _visit(tree)
    return ET.tostring(tree, encoding="unicode", xml_declaration=False)


def _read_itunes_translations(
    root: ET.Element,
) -> tuple[dict[str, str], dict[str, list[tuple[str | None, str]]], str]:
    """Read Studio/AMLL <itunes:translations> maps: main_map[p_key], bg_map[p_key], lang."""
    main_map: dict[str, str] = {}
    bg_map: dict[str, list[tuple[str | None, str]]] = {}
    lang = "zh-Hans"
    for tr in root.findall(f".//{{{_ITUNES_NS}}}translations/{{{_ITUNES_NS}}}translation"):
        if tr.get(_XML_LANG):
            lang = tr.get(_XML_LANG) or lang
        for tx in tr.findall(f"{{{_ITUNES_NS}}}text"):
            key = tx.get("for")
            if not key:
                continue
            main_parts: list[str] = []
            if tx.text:
                main_parts.append(tx.text)
            for child in list(tx):
                if child.get(f"{{{_TTM_NS}}}role") == "x-bg":
                    bg_val = "".join(child.itertext()).strip()
                    if bg_val:
                        bg_map.setdefault(key, []).append((child.get("for"), bg_val))
                else:
                    main_parts.append("".join(child.itertext()))
                if child.tail:
                    main_parts.append(child.tail)
            main_val = "".join(main_parts).strip()
            if main_val:
                main_map[key] = main_val
    return main_map, bg_map, lang


def package_overlong_lines(
    *,
    job_dir: Path,
    lyrics_archive: Path,
    min_visual_len: float = 15.0,
    chunk_size: int = 85,
    sessions: int = 1,
    focus: str = "",
    rclone_remote: str = "gdrive",
    remote_root: str = handoff.DEFAULT_REMOTE_ROOT,
    upload: bool = False,
) -> dict[str, Any]:
    """Find all main lines with visual_len > min_visual_len and pack for Neon Task subagent splitting."""
    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
    out_dir = job_dir / "line-split"
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = {}

    items: list[dict[str, Any]] = []
    songs_with_long = set()
    skipped_slash = 0
    with_trans = 0

    prior = collect_notes(job_dir, before="line-split")
    for m in manifest:
        sid = m["song_id"]
        diag_file = job_dir / "align_diag" / f"{sid}_diag.json"
        if not diag_file.is_file():
            continue
        diag = json.loads(diag_file.read_text(encoding="utf-8"))
        ttml_path = lyrics_archive / diag["archive_path"]
        targets[sid] = ttml_path
        if not ttml_path.is_file():
            continue
        root = ET.parse(ttml_path).getroot()
        head_trans, _, _ = _read_itunes_translations(root)
        ps = root.findall(f".//{{{_TTML_NS}}}body//{{{_TTML_NS}}}p")

        for lnum, p in enumerate(ps, 1):
            children = _main_children(p)
            if not children:
                continue
            plain, annotated = _annotate_line_with_pauses(children)
            plain_s = plain.strip()
            if not plain_s:
                continue
            # Skip simultaneous dual-lyrics overlap lines joined with '/' (e.g. S091)
            if "/" in plain_s and len(plain_s.split("/")) == 2 and visual_len(plain_s.split("/")[0]) >= 6 and visual_len(plain_s.split("/")[1]) >= 6:
                skipped_slash += 1
                continue
            vl = visual_len(plain_s)
            if vl <= min_visual_len:
                continue
            p_key = p.get(f"{{{_ITUNES_NS}}}key") or p.get(_XML_ID) or f"line-{lnum}"
            trans_txt = head_trans.get(p_key)
            if not trans_txt:
                trans_el = next(
                    (c for c in list(p) if c.tag == f"{{{_TTML_NS}}}span" and c.get(f"{{{_TTM_NS}}}role") == "x-translation"),
                    None,
                )
                trans_txt = "".join(trans_el.itertext()).strip() if trans_el is not None else None
            if trans_txt:
                with_trans += 1
            songs_with_long.add(sid)
            items.append({
                "id": f"{sid}-L{lnum}",
                "prior_notes": prior.get(sid, []),
                "song": diag.get("title") or m["title"],
                "visual_len": round(vl, 1),
                "text": plain_s,
                "begin": p.get("begin"),
                "keep_together": [_span_base_text(c) for c in children
                                  if c.get(f"{{{_TTS_NS}}}ruby") == "container" and len(_span_base_text(c)) > 1],
                "annotated": annotated,
                "translation": trans_txt or None,
            })

    num_files = handoff.package_rows(job_dir, "line-split", {"split": (_FILE_HEADER, items)},
        sessions=sessions, chunk_size=chunk_size, focus=focus, upload=rclone_remote if upload else None,
        targets=targets, width=min_visual_len, remote_root=remote_root)
    summary = {
        "min_visual_len": min_visual_len,
        "total_lines": len(items),
        "with_translation": with_trans,
        "songs_affected": len(songs_with_long),
        "num_files": num_files,
        "skipped_slash_overlap": skipped_slash,
    }
    (out_dir / "scan_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return summary


def split_p_element(
    p: ET.Element,
    parts: list[str],
    translations: list[str] | None = None,
) -> list[ET.Element] | None:
    """Losslessly split one TTML <p> into len(parts) <p> elements on exact child-span boundaries.

    Returns None if parts do not cleanly align with span boundaries (never corrupts ruby or timings).
    """
    if len(parts) < 2:
        return None
    main_ch = _main_children(p)
    if not main_ch:
        return None

    def _strip_ws(s: str) -> str:
        return "".join(ch for ch in s if not _is_space_only(ch))

    # Work on a mutable queue of spans so a plain non-ruby span (e.g. "?「") can be
    # split cleanly when a requested boundary falls inside it.
    spans: list[ET.Element] = [copy.deepcopy(ch) for ch in main_ch]
    groups: list[list[ET.Element]] = []
    idx = 0

    for raw_part in parts:
        target_nw = _strip_ws(raw_part)
        if not target_nw:
            return None
        # Skip leading space-only spans at part start
        while idx < len(spans) and _is_space_only(_span_base_text(spans[idx])):
            idx += 1
        grp: list[ET.Element] = []
        acc_nw = ""
        while idx < len(spans) and len(acc_nw) < len(target_nw):
            cur = spans[idx]
            cur_txt = _span_base_text(cur)
            cur_nw = _strip_ws(cur_txt)
            need = len(target_nw) - len(acc_nw)
            if (
                len(cur_nw) > need
                and cur.get(f"{{{_TTS_NS}}}ruby") != "container"
                and len(cur) == 0
                and target_nw[len(acc_nw) :] == cur_nw[:need]
            ):
                # Find raw char index in cur_txt matching `need` non-whitespace chars
                cut = 0
                seen_nw = 0
                for ci, ch_c in enumerate(cur_txt):
                    if not _is_space_only(ch_c):
                        seen_nw += 1
                    if seen_nw == need:
                        cut = ci + 1
                        break
                left_txt, right_txt = cur_txt[:cut], cur_txt[cut:]
                left_el = copy.deepcopy(cur)
                right_el = copy.deepcopy(cur)
                left_el.text = left_txt
                right_el.text = right_txt
                cb, ce = _span_times_ms(cur)
                if cb is not None and ce is not None and ce >= cb:
                    mid = cb + round((ce - cb) * (need / len(cur_nw)))
                    left_el.set("begin", _ms_to_clock(cb))
                    left_el.set("end", _ms_to_clock(mid))
                    right_el.set("begin", _ms_to_clock(mid))
                    right_el.set("end", _ms_to_clock(ce))
                grp.append(left_el)
                spans[idx] = right_el
                acc_nw += cur_nw[:need]
                break
            grp.append(cur)
            acc_nw += cur_nw
            idx += 1
            if acc_nw == target_nw:
                break
        # Trim trailing space-only spans inside grp
        while grp and _is_space_only(_span_base_text(grp[-1])):
            grp.pop()
        if _strip_ws("".join(_span_base_text(g) for g in grp)) != target_nw:
            return None
        groups.append(grp)

    # Remaining spans must be whitespace-only
    while idx < len(spans) and _is_space_only(_span_base_text(spans[idx])):
        idx += 1
    if idx != len(spans):
        return None

    # Collect non-main children (translation, x-bg)
    orig_trans = next(
        (c for c in list(p) if c.tag == f"{{{_TTML_NS}}}span" and c.get(f"{{{_TTM_NS}}}role") == "x-translation"),
        None,
    )
    trans_lang = orig_trans.get(_XML_LANG, "zh-CN") if orig_trans is not None else "zh-CN"
    orig_bgs = [c for c in list(p) if c.tag == f"{{{_TTML_NS}}}span" and c.get(f"{{{_TTM_NS}}}role") == "x-bg"]

    new_ps: list[ET.Element] = []
    part_bounds: list[tuple[int | None, int | None]] = []
    for gi, grp in enumerate(groups):
        np_el = ET.Element(p.tag)
        for k, v in p.attrib.items():
            if k not in {"begin", "end", _XML_ID, f"{{{_ITUNES_NS}}}key"}:
                np_el.set(k, v)
        bs, es = [], []
        for ch in grp:
            np_el.append(copy.deepcopy(ch))
            b, e = _span_times_ms(ch)
            if b is not None and e is not None:
                bs.append(b)
                es.append(e)
        if bs and es:
            pb, pe = min(bs), max(es)
            np_el.set("begin", _ms_to_clock(pb))
            np_el.set("end", _ms_to_clock(pe))
            part_bounds.append((pb, pe))
        else:
            part_bounds.append((None, None))
        if translations and gi < len(translations) and translations[gi] and str(translations[gi]).strip():
            t_el = ET.Element(f"{{{_TTML_NS}}}span")
            t_el.set(f"{{{_TTM_NS}}}role", "x-translation")
            t_el.set(_XML_LANG, trans_lang)
            t_el.text = str(translations[gi]).strip()
            np_el.append(t_el)
        new_ps.append(np_el)

    # Re-attach any x-bg spans to the matching part by time midpoint (or last part if untimed)
    for bg in orig_bgs:
        bb, be = _span_times_ms(bg)
        target_gi = len(new_ps) - 1
        if bb is not None:
            mid = (bb + (be or bb)) // 2
            best_dist = float("inf")
            for gi, (pb, pe) in enumerate(part_bounds):
                if pb is not None and pe is not None:
                    dist = 0 if pb <= mid <= pe else min(abs(mid - pb), abs(mid - pe))
                    if dist < best_dist:
                        best_dist = dist
                        target_gi = gi
        new_ps[target_gi].append(copy.deepcopy(bg))

    return new_ps


def _split_roman_track(root, original_keys, new_lines):
    """Move timed romanization with its parent spans, preserving custom spellings."""
    ns = "{" + _ITUNES_NS + "}"
    for track in root.iter(ns + "transliteration"):
        for old in list(track):
            key = old.get("for")
            if key not in original_keys:
                raise ValueError(f"Unknown romanization line: {key}")
            group = new_lines[original_keys.index(key)]
            if len(group) == 1:
                old.set("for", group[0].get(_XML_ID))
                continue
            if (old.text or "").strip() or not len(old):
                raise ValueError(f"{key}: split before adding untimed romanization")
            pieces = {}
            for child in old:
                bounds = _span_times_ms(child)
                matches = [p for p in group if bounds[0] is not None and bounds[1] is not None
                           and _parse_clock_ms(p.get("begin")) <= bounds[0]
                           and bounds[1] <= _parse_clock_ms(p.get("end"))]
                if len(matches) != 1:
                    raise ValueError(f"{key}: cannot match romanization to a split line")
                lid = matches[0].get(_XML_ID)
                pieces.setdefault(lid, ET.Element(old.tag, {**old.attrib, "for": lid})).append(child)
            index = list(track).index(old)
            track.remove(old)
            for n, part in enumerate(pieces.values()):
                part[-1].text = (part[-1].text or "").rstrip()
                track.insert(index + n, part)


def apply_line_splits(
    *,
    job_dir: Path,
    lyrics_archive: Path,
    rclone_remote: str = "gdrive",
    remote_root: str = handoff.DEFAULT_REMOTE_ROOT,
    skip_download: bool = True,
) -> dict[str, Any]:
    """Pull line-split outputs and losslessly split TTML <p> elements in lyrics_archive."""
    ET.register_namespace("", _TTML_NS)
    ET.register_namespace("ttm", _TTM_NS)
    ET.register_namespace("tts", _TTS_NS)
    ET.register_namespace("amll", _AMLL_NS)
    ET.register_namespace("itunes", _ITUNES_NS)

    ls_dir = job_dir / "line-split"
    groups = handoff.begin_review(job_dir, "line-split", None if skip_download else rclone_remote,
                                  lyrics_archive, remote_root=remote_root)
    requests = {}
    expected_ids: list[str] = []
    for f in sorted(p for group in groups for p in (group / "input").glob("*.txt")):
        for line in f.read_text(encoding="utf-8").splitlines()[1:]:
            if line.strip():
                request = json.loads(line)
                requests[request["id"]] = request
                expected_ids.append(request["id"])

    splits_by_song: dict[str, dict[int, dict[str, Any]]] = {}
    seen_ids: set[str] = set()
    kept_cnt = 0
    collect_notes(job_dir)
    for obj in (row for group in groups for row in review_rows(group)):
        rid = obj["id"]
        if rid in seen_ids:
            raise ValueError(f"duplicate id {rid}")
        seen_ids.add(rid)
        if obj.get("status") == "split" and isinstance(obj.get("parts"), list) and len(obj["parts"]) >= 2:
            source = requests[rid]
            parts = obj["parts"]
            tr = obj.get("translations")
            if not all(isinstance(part, str) and part.strip() for part in parts):
                raise ValueError(f"{rid}: invalid parts")
            if "".join("".join(parts).split()) != "".join(source["text"].split()):
                raise ValueError(f"{rid}: split changed text")
            if source.get("translation"):
                if not isinstance(tr, list) or len(tr) != len(parts) or not all(isinstance(x, str) for x in tr):
                    raise ValueError(f"{rid}: missing split translations")
            elif "translation" in source and tr is not None:
                raise ValueError(f"{rid}: unexpected translation")
            sid, lpart = rid.split("-L", 1)
            splits_by_song.setdefault(sid, {})[int(lpart)] = obj
        elif obj.get("status") == "keep":
            kept_cnt += 1
        else:
            raise ValueError(f"Invalid split result: {rid}")

    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError("Duplicate input IDs")
    missing = [x for x in expected_ids if x not in seen_ids]
    if missing:
        raise ValueError(f"Incomplete split results: {missing[:5]}")
    applied_splits = 0
    added_lines = 0
    skipped_splits: list[dict[str, Any]] = []
    touched_songs: list[str] = []

    line_numbers = {}
    for sid, line_map in sorted(splits_by_song.items()):
        diag_file = job_dir / "align_diag" / f"{sid}_diag.json"
        if not diag_file.is_file():
            continue
        diag = json.loads(diag_file.read_text(encoding="utf-8"))
        ttml_path = lyrics_archive / diag["archive_path"]
        if not ttml_path.is_file():
            continue
        root = ET.parse(ttml_path).getroot()
        div = root.find(f".//{{{_TTML_NS}}}body/{{{_TTML_NS}}}div")
        if div is None:
            continue
        head_trans, head_bg_trans, head_trans_lang = _read_itunes_translations(root)
        has_head_trans = bool(head_trans or head_bg_trans)
        orig_ps = [c for c in list(div) if c.tag == f"{{{_TTML_NS}}}p"]
        new_entries: list[tuple[ET.Element, str | None, list[tuple[str | None, str]]]] = []
        original_keys = [p.get(f"{{{_ITUNES_NS}}}key") or p.get(_XML_ID) or f"line-{i}"
                         for i, p in enumerate(orig_ps, 1)]
        changed_song = False

        for lnum, p in enumerate(orig_ps, 1):
            first_new = len(new_entries) + 1
            p_key = p.get(f"{{{_ITUNES_NS}}}key") or p.get(_XML_ID) or f"line-{lnum}"
            orig_ht = head_trans.get(p_key)
            orig_bgt = head_bg_trans.get(p_key, [])
            if lnum in line_map:
                spec = line_map[lnum]
                parts = [str(x) for x in spec["parts"]]
                trans = spec.get("translations")
                if trans is not None and (not isinstance(trans, list) or len(trans) != len(parts)):
                    trans = None
                # If translations are stored in <head><itunes:translations>, don't duplicate inline x-translation
                res = split_p_element(p, parts, None if has_head_trans else trans)
                if res is not None:
                    for gi, np_el in enumerate(res):
                        ht_val = (
                            str(trans[gi]).strip()
                            if (trans and gi < len(trans) and trans[gi])
                            else (orig_ht if gi == 0 else None)
                        )
                        part_bg_ids = [
                            c.get(_XML_ID)
                            for c in list(np_el)
                            if c.tag == f"{{{_TTML_NS}}}span" and c.get(f"{{{_TTM_NS}}}role") == "x-bg"
                        ]
                        part_bgt = [
                            item
                            for item in orig_bgt
                            if part_bg_ids and (item[0] in part_bg_ids or (item[0] is None and len(part_bg_ids) == 1))
                        ]
                        new_entries.append((np_el, ht_val if has_head_trans else None, part_bgt if has_head_trans else []))
                    applied_splits += 1
                    added_lines += len(res) - 1
                    changed_song = True
                else:
                    new_entries.append((p, orig_ht, orig_bgt))
                    skipped_splits.append({"id": spec["id"], "parts": parts, "reason": "boundary_mismatch"})
            else:
                new_entries.append((p, orig_ht, orig_bgt))

            line_numbers[f"{sid}-L{lnum}"] = list(range(first_new, len(new_entries) + 1))

        if changed_song:
            # Replace div children and cleanly re-number xml:id & itunes:key sequentially
            for c in list(div):
                div.remove(c)
            new_head_trans: list[tuple[str, str | None, list[tuple[str, str]]]] = []
            for idx_p, (np_el, ht_val, bgt_list) in enumerate(new_entries, 1):
                lid = f"line-{idx_p}"
                np_el.set(_XML_ID, lid)
                np_el.set(f"{{{_ITUNES_NS}}}key", lid)
                bgs = [
                    c for c in list(np_el)
                    if c.tag == f"{{{_TTML_NS}}}span" and c.get(f"{{{_TTM_NS}}}role") == "x-bg"
                ]
                bg_id_remap: dict[str, str] = {}
                new_bg_ids: list[str] = []
                for bi, bg_el in enumerate(bgs, 1):
                    old_bg_id = bg_el.get(_XML_ID)
                    new_bg_id = f"{lid}-bg" if len(bgs) == 1 else f"{lid}-bg-{bi}"
                    bg_el.set(_XML_ID, new_bg_id)
                    new_bg_ids.append(new_bg_id)
                    if old_bg_id:
                        bg_id_remap[old_bg_id] = new_bg_id
                div.append(np_el)
                mapped_bgt: list[tuple[str, str]] = []
                for bi, (old_bg_id, bg_text) in enumerate(bgt_list):
                    target_bg_id = (
                        bg_id_remap.get(old_bg_id)
                        if old_bg_id
                        else (new_bg_ids[bi] if bi < len(new_bg_ids) else None)
                    )
                    if not target_bg_id and len(new_bg_ids) == 1:
                        target_bg_id = new_bg_ids[0]
                    if target_bg_id:
                        mapped_bgt.append((target_bg_id, bg_text))
                if ht_val or mapped_bgt:
                    new_head_trans.append((lid, ht_val, mapped_bgt))
            _split_roman_track(root, original_keys, [
                [new_entries[n-1][0] for n in line_numbers[f"{sid}-L{i}"]]
                for i in range(1, len(orig_ps)+1)
            ])
            # Synchronously rebuild <itunes:translations> in a single <translation> track per language
            tr_container = root.find(f".//{{{_ITUNES_NS}}}translations")
            if tr_container is not None:
                for old_tr in list(tr_container):
                    tr_container.remove(old_tr)
                if new_head_trans:
                    tr_el = ET.SubElement(tr_container, f"{{{_ITUNES_NS}}}translation")
                    tr_el.set("type", "subtitle")
                    tr_el.set(_XML_LANG, head_trans_lang)
                    for lid, ht_val, mapped_bgt in new_head_trans:
                        if ht_val:
                            tx_el = ET.SubElement(tr_el, f"{{{_ITUNES_NS}}}text")
                            tx_el.set("for", lid)
                            tx_el.text = ht_val
                        for bg_id, bg_text in mapped_bgt:
                            tx_el = ET.SubElement(tr_el, f"{{{_ITUNES_NS}}}text")
                            tx_el.set("for", lid)
                            bg_span = ET.SubElement(tx_el, f"{{{_ITUNES_NS}}}span")
                            bg_span.set(f"{{{_TTM_NS}}}role", "x-bg")
                            bg_span.set("for", bg_id)
                            bg_span.text = bg_text
            ttml_path.write_text(_serialize_unprefixed_ttml(root) + "\n", encoding="utf-8")
            touched_songs.append(sid)

    report = {
        "expected_ids": len(expected_ids),
        "seen_ids": len(seen_ids),
        "missing_ids": missing,
        "kept_lines": kept_cnt,
        "applied_splits": applied_splits,
        "added_lines": added_lines,
        "touched_songs": touched_songs,
        "skipped_splits": skipped_splits,
    }
    handoff.save(ls_dir / "line_map.json", line_numbers)
    (ls_dir / "apply_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="Overlong-line Neon Task packager and lossless TTML XML splitter")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Scan overlong lines (visual_len > min_visual_len) and pack for Neon")
    p_pack.add_argument("--job-dir", required=True)
    p_pack.add_argument("--lyrics-archive", required=True)
    p_pack.add_argument("--min-visual-len", type=float, default=15.0)
    p_pack.add_argument("--chunk-size", type=int, default=85)
    p_pack.add_argument("--upload", action="store_true")

    p_pack.add_argument("--sessions", type=int, default=1)
    p_pack.add_argument("--focus", default="")
    p_pack.add_argument("--rclone-remote", default="gdrive")
    p_pack.add_argument("--remote-root", default=handoff.DEFAULT_REMOTE_ROOT)
    p_app = sub.add_parser("apply", help="Pull split outputs and losslessly split TTML <p> elements")
    p_app.add_argument("--job-dir", required=True)
    p_app.add_argument("--lyrics-archive", required=True)
    p_app.add_argument("--rclone-remote", default="gdrive")
    p_app.add_argument("--remote-root", default=handoff.DEFAULT_REMOTE_ROOT)
    transfer = p_app.add_mutually_exclusive_group()
    transfer.add_argument("--download", action="store_true")
    transfer.add_argument("--skip-download", action="store_true", help=argparse.SUPPRESS)

    a = ap.parse_args(argv)
    if a.cmd == "pack":
        res = package_overlong_lines(
            job_dir=Path(a.job_dir).resolve(),
            lyrics_archive=Path(a.lyrics_archive).resolve(),
            min_visual_len=a.min_visual_len,
            chunk_size=a.chunk_size,
            upload=a.upload, sessions=a.sessions, focus=a.focus, rclone_remote=a.rclone_remote,
            remote_root=a.remote_root,
        )
    else:
        res = apply_line_splits(
            job_dir=Path(a.job_dir).resolve(),
            lyrics_archive=Path(a.lyrics_archive).resolve(),
            skip_download=not a.download, rclone_remote=a.rclone_remote, remote_root=a.remote_root,
        )
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
