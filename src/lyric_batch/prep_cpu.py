"""Stage 0 (CPU): Text-only Studio prep (import TTML, segment words, Sudachi readings + gikun overrides, segment ruby)."""
from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from .clean_io import is_japanese_lines
from .compound_ruby import compound_parts
from .scan import load_index
from .handoff import digest
from .studio_client import StudioClient
from .ttml_builder import _format_lrc_time, build_initial_ttml, normalize_body_text

_KANJI_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff々〆ヶ]")
_KANA_HIRA_RE = re.compile(r"^[ぁ-ゖー゙゚]+$")
_KATA_CHAR_RE = re.compile(r"[\u30a1-\u30f6]")
_KANJI_KATA_RE = re.compile(r"([\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff々〆ヶ]+)([\u30a1-\u30f6]{1,4})")
_KANA_CHAR_RE = re.compile(r"[\u3041-\u3096\u30a1-\u30f6ー]")
_ITER_KANA_RE = re.compile(r"[ゝゞヽヾ]")
_DAKUTEN_MAP = dict(zip(
    "かきくけこさしすせそたちつてとはひふへほう",
    "がぎぐげござじずぜぞだぢづでどばびぶべぼゔ",
))


def _resolve_kana_iteration_marks(ltext: str, covered: dict[int, str]) -> list[dict[str, Any]]:
    """Deterministically annotate Japanese kana iteration marks (ゝゞヽヾ) so aligner and romanizer handle them."""
    if not _ITER_KANA_RE.search(ltext):
        return []
    spans: list[dict[str, Any]] = []
    for idx, ch in enumerate(ltext):
        if ch not in "ゝゞヽヾ" or idx in covered or idx == 0:
            continue
        prev = _to_hiragana(ltext[idx - 1])
        if not prev or not _valid_hira(prev):
            continue
        rd = _DAKUTEN_MAP.get(prev, prev) if ch in "ゞヾ" else prev
        spans.append({"base_start": idx, "base_end": idx + 1, "base": ch, "readings": [rd]})
    return spans


def _split_ruby_okurigana(base_start: int, surface: str, reading: str) -> list[dict[str, Any]]:
    """Strip matching leading/trailing hiragana/katakana okurigana and split clean internal kana anchors.

    Preserves cross-okurigana gikun (e.g. 痛み->シグナル), katakana script for loanword gikun,
    and archaic spelling (e.g. 還らむ->かえらん) intact.
    """
    raw_rd = reading.strip()
    rd = _to_hiragana(raw_rd)
    if not surface or not rd:
        return []
    has_kata = bool(_KATA_CHAR_RE.search(raw_rd))
    # If surface has no kanji (e.g. English gikun like Virtual->やすらぎ or sfz->スフォルツァンド), keep as-is
    if not _KANJI_RE.search(surface):
        return [{"base_start": base_start, "base_end": base_start + len(surface), "base": surface, "readings": [raw_rd]}]

    # 1. Strip matching leading kana (hiragana or katakana)
    a, b = 0, len(surface)
    ra, rb = 0, len(rd)
    while a < b and not _KANJI_RE.match(surface[a]) and _KANA_CHAR_RE.match(surface[a]):
        kh = _to_hiragana(surface[a])
        if rb - ra > len(kh) and rd[ra : ra + len(kh)] == kh:
            a += 1
            ra += len(kh)
        else:
            break

    # 2. Strip matching trailing kana (hiragana or katakana)
    while b > a and not _KANJI_RE.match(surface[b - 1]) and _KANA_CHAR_RE.match(surface[b - 1]):
        kh = _to_hiragana(surface[b - 1])
        if rb - ra > len(kh) and rd[rb - len(kh) : rb] == kh:
            b -= 1
            rb -= len(kh)
        else:
            break

    core = surface[a:b]
    core_rd = rd[ra:rb]
    core_raw_rd = raw_rd[ra:rb]
    core_start = base_start + a
    if not core or not core_rd or not _KANJI_RE.search(core):
        return [{"base_start": base_start, "base_end": base_start + len(surface), "base": surface, "readings": [raw_rd]}]

    # 3. Split clean internal kana anchors: alternating (kanji_run, kana_run, kanji_run, ...)
    parts = re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff々〆ヶ]+|[^\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff々〆ヶ]+", core)
    if len(parts) >= 3 and all(_KANA_CHAR_RE.fullmatch(p) or _KANJI_RE.search(p) for p in parts):
        # Match kana anchors strictly left-to-right inside core_rd; abort if ambiguous/unmatched
        anchors: list[tuple[int, int, str, bool]] = []  # (rel_start, rel_end, text, is_kanji)
        rel = 0
        for p in parts:
            anchors.append((rel, rel + len(p), p, bool(_KANJI_RE.search(p))))
            rel += len(p)

        # Build regex from parts: kanji -> (.+?), kana -> exact _to_hiragana(kana)
        regex_parts = ["(.+?)" if is_k else re.escape(_to_hiragana(p)) for _, _, p, is_k in anchors]
        m = re.fullmatch("".join(regex_parts), core_rd)
        if m:
            # Verify unambiguous: ensure every non-kanji anchor appears cleanly and matched kanji readings are non-empty
            kanji_rds = [core_raw_rd[m.start(gi) : m.end(gi)] for gi in range(1, len(m.groups()) + 1)]
            if all(k_rd for k_rd in kanji_rds):
                out: list[dict[str, Any]] = []
                ki = 0
                for rel_s, rel_e, p, is_k in anchors:
                    if is_k:
                        out.extend(_expand_known_compound_range(p, kanji_rds[ki], core_start + rel_s, core_start + rel_e, infer=False))
                        ki += 1
                if out:
                    return out

    # 4. Also check Studio's JmdictFurigana for per-character split of pure-kanji compounds (skip for katakana gikun)
    if not has_kata:
        try:
            from server import furigana
            idx_map = furigana.load_index()
            exact = idx_map.get((core, core_rd))
            if exact is not None and len(exact) > 1:
                out = []
                cur = core_start
                for p_base, p_rt in exact:
                    if _KANJI_RE.search(p_base):
                        out.append({"base_start": cur, "base_end": cur + len(p_base), "base": p_base, "readings": [p_rt]})
                    cur += len(p_base)
                if out:
                    return out
        except Exception:
            pass

    # A kanji fragment cut out of a stylized spelling is not a standalone compound.
    return _expand_known_compound_range(
        core, core_raw_rd, core_start, core_start + len(core), infer=core == surface
    )


@lru_cache(maxsize=1)
def _local_sudachi():
    from server.reading import SudachiReadingProposer
    proposer = SudachiReadingProposer()
    return proposer if proposer.available else None


@lru_cache(maxsize=1)
def _kanji_fallback_readings() -> dict[str, str]:
    """Build single-kanji most-frequent hiragana reading table from Studio's bundled JmdictFurigana."""
    from server import furigana
    index = furigana.load_index()
    counts: dict[str, Counter[str]] = {}
    for (_, _), parts in index.items():
        for base, rt in parts:
            if len(base) == 1 and _KANJI_RE.match(base) and rt and _KANA_HIRA_RE.match(rt):
                counts.setdefault(base, Counter())[rt] += 1
    return {ch: ctr.most_common(1)[0][0] for ch, ctr in counts.items()}


def _valid_hira(s: str) -> bool:
    return bool(s) and bool(_KANA_HIRA_RE.match(s))


def _rescue_katakana_okurigana(ltext: str, sudachi_ranges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rescue kanji + katakana okurigana (e.g. 帰ル, 始マル, 壊レタ, 突キ) via hiragana retry."""
    if not _KANJI_KATA_RE.search(ltext):
        return []
    proposer = _local_sudachi()
    if proposer is None:
        return []

    # Build temporary text converting katakana okurigana directly following kanji to hiragana
    chars = list(ltext)
    converted_mask = [False] * len(ltext)
    for m in _KANJI_KATA_RE.finditer(ltext):
        for i in range(m.start(2), m.end(2)):
            chars[i] = chr(ord(chars[i]) - 0x60)
            converted_mask[i] = True
    alt_text = "".join(chars)
    if alt_text == ltext:
        return []

    # Map original Sudachi reading per char index
    orig_covered: dict[int, tuple[int, int, str]] = {}
    for r in sudachi_ranges:
        bs, be, rd = r.get("base_start"), r.get("base_end"), str(r.get("reading") or "")
        if bs is not None and be is not None and rd:
            for k in range(int(bs), int(be)):
                orig_covered[k] = (int(bs), int(be), _to_hiragana(rd))

    # Check which spans actually merged into a single Sudachi token in alt_text
    with proposer._tokenizer_lock:
        alt_tokens = list(proposer._tokenizer.tokenize(alt_text, proposer._mode))
    merged_ranges: list[tuple[int, int]] = []
    for tok in alt_tokens:
        a, b = tok.begin(), tok.end()
        if any(converted_mask[k] for k in range(a, b)) and _KANJI_RE.search(ltext[a:b]):
            merged_ranges.append((a, b))
    if not merged_ranges:
        return []

    alt_props = proposer.propose([{"id": "alt", "text": alt_text}])
    rescued: list[dict[str, Any]] = []
    for prop in alt_props:
        a, b = prop.base_start, prop.base_end
        if not any(ma <= a and b <= mb for ma, mb in merged_ranges):
            continue
        base_orig = ltext[a:b]
        if not _KANJI_RE.search(base_orig):
            continue
        rd = _to_hiragana(prop.reading)
        if not _valid_hira(rd):
            continue
        # Strip trailing katakana from base_orig when its hiragana matches the tail of rd (keep katakana without ruby)
        while len(base_orig) > 1 and not _KANJI_RE.match(base_orig[-1]):
            tail_hira = _to_hiragana(base_orig[-1])
            if rd.endswith(tail_hira) and len(rd) > len(tail_hira):
                base_orig = base_orig[:-1]
                b -= 1
                rd = rd[: -len(tail_hira)]
            else:
                break
        if not _KANJI_RE.search(base_orig):
            continue
        # Adopt if any char in [a, b) was unannotated OR reading changed from original split
        orig_rd = "".join(orig_covered[k][2] for k in range(a, b) if k in orig_covered and orig_covered[k][0] == k)
        has_missing = any(_KANJI_RE.match(ltext[k]) and k not in orig_covered for k in range(a, b))
        if has_missing or orig_rd != rd:
            rescued.append({"base_start": a, "base_end": b, "base": base_orig, "readings": [rd]})
    return rescued


@lru_cache(maxsize=1)
def _iteration_bigram_readings() -> dict[str, str]:
    """Lookup table for X々 bigrams (e.g. 日々->び, 人々->びと, 時々->どき) from JmdictFurigana."""
    from server import furigana
    index = furigana.load_index()
    counts: dict[str, Counter[str]] = {}
    for (surf, rd), parts in index.items():
        if len(surf) == 2 and surf[1] == "々" and _valid_hira(rd):
            if len(parts) == 2 and parts[1][0] == "々" and _valid_hira(parts[1][1]):
                counts.setdefault(surf, Counter())[parts[1][1]] += 1
            elif len(rd) >= 2 and len(rd) % 2 == 0:
                counts.setdefault(surf, Counter())[rd[len(rd) // 2 :]] += 1
    return {bg: ctr.most_common(1)[0][0] for bg, ctr in counts.items()}


def _guess_single_kanji(ltext: str, pos: int, prev_reading: str | None = None) -> tuple[str | None, str]:
    """Fallback guess for a kanji left unannotated after Sudachi + katakana rescue + Neon ruby."""
    ch = ltext[pos]
    proposer = _local_sudachi()
    fallback = _kanji_fallback_readings()

    # 1. Handle iteration mark 々 by looking up bigram (日々->び, 人々->びと) or repeating previous reading
    if ch == "々" and pos > 0:
        bigram = ltext[pos - 1 : pos + 1]
        bg_map = _iteration_bigram_readings()
        if bigram in bg_map:
            return bg_map[bigram], "iteration_jmdict"
        if prev_reading and _valid_hira(prev_reading):
            return prev_reading, "iteration_repeat"

    # 2. Try Studio shape_conversion + Sudachi Mode A on single character
    candidates = [ch]
    try:
        from server.shape_conversion import analyze_shapes
        res = analyze_shapes([{"id": "0", "text": ch}], "japanese")
        c0 = res["rows"][0]["cells"][0]
        if c0.get("value") and c0["value"] != ch:
            candidates.append(c0["value"])
    except Exception:
        pass

    for cand in candidates:
        if proposer is not None:
            with proposer._tokenizer_lock:
                toks = list(proposer._tokenizer.tokenize(cand, proposer._mode_a))
            if len(toks) == 1:
                rd = _to_hiragana(toks[0].reading_form())
                if _valid_hira(rd):
                    return rd, "sudachi_single_char"
        if cand in fallback:
            return fallback[cand], "jmdict_freq_fallback"

    return None, "unresolved"


def map_draft_lines(song: dict[str, Any], draft_ttml: str) -> dict[str, dict]:
    """Bind each cleaned entry to its TTML paragraph, treating XML IDs as opaque."""
    def normalized(s):
        return "".join(normalize_body_text(s).split())

    def main_text(node):
        if node.get("{http://www.w3.org/ns/ttml#metadata}role") in {"x-bg", "x-translation", "x-roman"}:
            return ""
        if node.get("{http://www.w3.org/ns/ttml#styling}ruby") in {"text", "textContainer"}:
            return ""
        return (node.text or "") + "".join(main_text(c) + (c.tail or "") for c in node)

    result = {}
    paragraphs = ET.fromstring(draft_ttml).findall(".//{*}p")
    for n, (line, p) in enumerate(zip(song["lines"], paragraphs, strict=True), 1):
        lid = p.get("{http://www.w3.org/XML/1998/namespace}id")
        expected = "" if line.get("bg") else line.get("text", "")
        if not lid or lid in result or normalized(main_text(p)) != normalized(expected):
            raise ValueError(f"Draft text or ID mismatch at clean line {n} ({lid})")
        if _format_lrc_time(p.get("begin")) != _format_lrc_time(line.get("time")):
            raise ValueError(f"Draft time mismatch at clean line {n} ({lid})")
        result[lid] = {
            "line_number": n, "src": line.get("src"), "bg": bool(line.get("bg")),
            "background_ids": [
                s.get("{http://www.w3.org/XML/1998/namespace}id") for s in p
                if s.get("{http://www.w3.org/ns/ttml#metadata}role") == "x-bg"
            ],
        }
    return result


def _to_hiragana(s: str) -> str:
    return "".join(chr(ord(ch) - 0x60) if 0x30A1 <= ord(ch) <= 0x30F6 else ch for ch in s).strip()


# Known splittable Japanese compounds that Sudachi/JmdictFurigana sometimes keep merged
_KNOWN_CHAR_SPLITS: dict[tuple[str, str], list[tuple[str, str]]] = {
    ("羽撃", "はばた"): [("羽", "はば"), ("撃", "た")],
    ("景色", "けしき"): [("景", "け"), ("色", "しき")],
    ("微笑", "ほほえ"): [("微", "ほほ"), ("笑", "え")],
}


def _expand_known_compound_range(base: str, reading: str, b_start: int, b_end: int, *, infer: bool = True) -> list[dict[str, Any]]:
    key = (base, _to_hiragana(reading))
    parts = _KNOWN_CHAR_SPLITS.get(key) or (compound_parts(base, reading) if infer else ())
    if parts and (b_end - b_start) == len(base):
        out: list[dict[str, Any]] = []
        cur = b_start
        for ch, rd in parts:
            out.append({"base_start": cur, "base_end": cur + len(ch), "base": ch, "readings": [rd]})
            cur += len(ch)
        return out
    span: dict[str, Any] = {"base_start": int(b_start), "base_end": int(b_end), "readings": [str(reading)]}
    if base:
        span["base"] = str(base)
    return [span]


def _apply_readings_with_gikun(
    client: StudioClient, project_id: str, song: dict[str, Any]
) -> tuple[int, int, list[dict[str, Any]], list[dict[str, Any]]]:
    """1) Apply Sudachi per-character readings; 2) Rescue katakana-okurigana;
    3) Override true gikun from Neon ruby; 4) Fallback-guess any remaining unannotated kanji (P0)."""
    applied_total = 0
    gikun_total = 0
    guessed_readings: list[dict[str, Any]] = []
    unannotated_kanji: list[dict[str, Any]] = []
    is_jp = is_japanese_lines(song.get("lines") or [])

    # Map normalized main-line text -> FIFO queue of Neon ruby lists
    helium_by_text: dict[str, list[list[dict[str, Any]]]] = {}
    for l in song.get("lines") or []:
        t = normalize_body_text(str(l.get("text") or "").strip())
        if not t:
            continue
        helium_by_text.setdefault(t, []).append(l.get("ruby") or [])

    start_line = 1
    while True:
        res = client.call_tool(
            "analyze_japanese_reading",
            {"project_id": project_id, "start_line": start_line, "limit": 100},
        )
        lines = res.get("lines") or []
        if not lines:
            break

        sudachi_ops: list[dict[str, Any]] = []
        rescue_ops: list[dict[str, Any]] = []
        gikun_ops: list[dict[str, Any]] = []
        guess_ops: list[dict[str, Any]] = []

        for line in lines:
            lid = line.get("line_id")
            lnum = int(line.get("line_number") or 0)
            ltext = str(line.get("text") or "")
            ranges = line.get("ranges") or []
            if not lid:
                continue

            # Track covered char indices and readings for zero-unannotated-kanji guarantee
            covered: dict[int, str] = {}

            # Step 1: Collect Sudachi per-character reading spans (expanding known splittable compounds)
            sudachi_spans: list[dict[str, Any]] = []
            for rng in ranges:
                b_start = rng.get("base_start")
                b_end = rng.get("base_end")
                reading = rng.get("reading")
                base = rng.get("base")
                if b_start is None or b_end is None or not reading:
                    continue
                expanded = _expand_known_compound_range(str(base or ""), str(reading), int(b_start), int(b_end))
                sudachi_spans.extend(expanded)
                for sp in expanded:
                    for k in range(sp["base_start"], sp["base_end"]):
                        covered[k] = sp["readings"][0]

            if sudachi_spans:
                sudachi_ops.append({"mode": "set_line_spans", "line_id": lid, "spans": sudachi_spans})

            # Step 1b: Rescue katakana okurigana (e.g. 帰ル, 始マル, 壊レタ, 突キ) and kana iteration marks (ゝゞヽヾ)
            rescued_spans: list[dict[str, Any]] = []
            if is_jp and ltext:
                rescued_spans = _rescue_katakana_okurigana(ltext, ranges)
                iter_spans = _resolve_kana_iteration_marks(ltext, covered)
                rescued_spans.extend(iter_spans)
                if rescued_spans:
                    rescue_ops.append({"mode": "set_line_spans", "line_id": lid, "spans": rescued_spans})
                    for sp in rescued_spans:
                        for k in range(sp["base_start"], sp["base_end"]):
                            covered[k] = sp["readings"][0]

            # Step 2: Check Neon-extracted ruby; ONLY override when reading differs from Sudachi/rescue (true gikun)
            norm_ltext = normalize_body_text(ltext.strip())
            q = helium_by_text.get(norm_ltext)
            h_rubies = q.pop(0) if q else []
            if h_rubies and ltext:
                pos = 0
                ov_spans: list[dict[str, Any]] = []
                # Build merged range lookup from sudachi + rescued
                eff_ranges = list(ranges)
                for sp in rescued_spans:
                    eff_ranges = [r for r in eff_ranges if r.get("base_end", 0) <= sp["base_start"] or r.get("base_start", 0) >= sp["base_end"]]
                    eff_ranges.append({"base_start": sp["base_start"], "base_end": sp["base_end"], "reading": sp["readings"][0]})
                for hr in h_rubies:
                    surface = str(hr.get("surface") or "").strip()
                    raw_reading = str(hr.get("reading") or "").strip()
                    reading_hira = _to_hiragana(raw_reading)
                    if not surface or not reading_hira:
                        continue
                    if "occurrence" in hr:
                        idx = next((m.start() for i, m in enumerate(re.finditer(re.escape(surface), ltext), 1)
                                    if i == hr["occurrence"]), -1)
                        if idx < pos:
                            continue
                    else:
                        idx = ltext.find(surface, pos)
                    matched_surface = surface
                    if idx == -1 and re.search(r"[0-9０-９]", surface) and _KANJI_RE.search(surface):
                        pat = r"\s*".join(re.escape(ch) for ch in surface if not ch.isspace())
                        mm = re.search(pat, ltext[pos:])
                        if mm:
                            idx = pos + mm.start()
                            matched_surface = mm.group(0)
                    if idx == -1:
                        continue
                    end_idx = idx + len(matched_surface)
                    pos = end_idx

                    sub_ranges = [r for r in eff_ranges if r.get("base_start") is not None and r["base_start"] >= idx and r["base_end"] <= end_idx]
                    sub_ranges.sort(key=lambda r: r["base_start"])
                    sud_parts: list[str] = []
                    cur = idx
                    for sr in sub_ranges:
                        if sr["base_start"] > cur:
                            sud_parts.append(ltext[cur : sr["base_start"]])
                        sud_parts.append(str(sr.get("reading") or ""))
                        cur = sr["base_end"]
                    if cur < end_idx:
                        sud_parts.append(ltext[cur:end_idx])
                    sud_combined = _to_hiragana("".join(sud_parts))

                    if not hr.get("parts") and sud_combined == reading_hira and not _KATA_CHAR_RE.search(raw_reading):
                        for k in range(idx, end_idx):
                            covered.setdefault(k, raw_reading)
                        continue
                    if hr.get("parts"):
                        split_spans = []
                        cursor = idx
                        for part in hr["parts"]:
                            stop = cursor + len(part["surface"])
                            split_spans.append({"base_start": cursor, "base_end": stop,
                                                "base": part["surface"], "readings": [part["reading"]]})
                            cursor = stop
                    else:
                        split_spans = _split_ruby_okurigana(idx, matched_surface, raw_reading)
                    # Clear covered for any Sudachi span partially overlapped by this override ONCE before adding split_spans
                    for sp in split_spans:
                        sp_a, sp_b = sp["base_start"], sp["base_end"]
                        for sr in eff_ranges:
                            sa, sb = sr.get("base_start"), sr.get("base_end")
                            if sa is not None and sb is not None and sa < sp_b and sb > sp_a:
                                for k in range(int(sa), int(sb)):
                                    covered.pop(k, None)
                    for sp in split_spans:
                        ov_spans.append(sp)
                for sp in ov_spans:
                    for k in range(sp["base_start"], sp["base_end"]):
                        covered[k] = sp["readings"][0]
                if ov_spans:
                    gikun_ops.append({"mode": "set_line_spans", "line_id": lid, "spans": ov_spans})

            # Step 3 (P0): Zero unannotated Japanese kanji — guess any still-missing kanji so aligner never drops it
            if is_jp and ltext:
                line_guess_spans: list[dict[str, Any]] = []
                for idx, ch in enumerate(ltext):
                    if not _KANJI_RE.match(ch) or idx in covered:
                        continue
                    prev_rd = covered.get(idx - 1) if idx > 0 else None
                    guess_rd, reason = _guess_single_kanji(ltext, idx, prev_reading=prev_rd)
                    if guess_rd:
                        line_guess_spans.append({
                            "base_start": idx,
                            "base_end": idx + 1,
                            "base": ch,
                            "readings": [guess_rd],
                        })
                        covered[idx] = guess_rd
                        guessed_readings.append({
                            "line_id": lid,
                            "line_number": lnum,
                            "base_start": idx,
                            "base_end": idx + 1,
                            "surface": ch,
                            "reading": guess_rd,
                            "reason": reason,
                            "line_text": ltext,
                        })
                    else:
                        unannotated_kanji.append({
                            "line_id": lid,
                            "line_number": lnum,
                            "base_start": idx,
                            "surface": ch,
                            "line_text": ltext,
                        })
                if line_guess_spans:
                    guess_ops.append({"mode": "set_line_spans", "line_id": lid, "spans": line_guess_spans})

        if sudachi_ops:
            apply_res = client.call_tool(
                "apply_readings",
                {"project_id": project_id, "operations": sudachi_ops, "overwrite_existing": False},
            )
            applied_total += int(apply_res.get("applied_operations", len(sudachi_ops)))

        if rescue_ops:
            client.call_tool(
                "apply_readings",
                {"project_id": project_id, "operations": rescue_ops, "overwrite_existing": True},
            )

        if gikun_ops:
            ov_res = client.call_tool(
                "apply_readings",
                {"project_id": project_id, "operations": gikun_ops, "overwrite_existing": True},
            )
            gikun_total += int(ov_res.get("applied_operations", len(gikun_ops)))

        if guess_ops:
            client.call_tool(
                "apply_readings",
                {"project_id": project_id, "operations": guess_ops, "overwrite_existing": True},
            )

        total_lines = int(res.get("total_lines") or 0)
        start_line += len(lines)
        if start_line > total_lines:
            break

    return applied_total, gikun_total, guessed_readings, unannotated_kanji


def prep_job(
    lyrics_archive: Path,
    work_root: Path,
    job_name: str,
    studio_url: str = "http://127.0.0.1:18000",
    mcp_url: str = "http://127.0.0.1:18174/mcp",
    song_ids: list[str] | None = None,
    force: bool = False,
    preview_pending: bool = False,
    password: str | None = None,
    dictionary_root: Path | None = None,
    english_dictionary: Path | None = None,
) -> dict[str, Any]:
    job_dir = work_root / job_name
    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
    cleaned_dir = job_dir / "cleaned_songs"
    prep_dir = job_dir / "prep"
    prep_dir.mkdir(parents=True, exist_ok=True)

    idx_data = load_index(lyrics_archive / "index.json")
    tracks = idx_data.get("tracks", {})

    selected = manifest
    if song_ids:
        want = set(song_ids)
        selected = [m for m in manifest if m["song_id"] in want]

    from .multilingual import LanguagePrep, is_multilingual
    from .handoff import save
    multi = LanguagePrep(job_dir, dictionary_root, english_dictionary)
    client = None
    t0 = time.monotonic()
    prepared_cnt = 0
    skipped_cnt = 0
    errors: list[dict[str, str]] = []

    try:
        for m in selected:
            sid = m["song_id"]
            rel = m["rel_path"]
            out_path = prep_dir / f"{sid}_snapshot.json"
            if out_path.is_file() and not force:
                skipped_cnt += 1
                continue

            clean_file = cleaned_dir / f"{sid}.json"
            if not clean_file.is_file():
                continue
            song = json.loads(clean_file.read_text(encoding="utf-8"))
            if song.get("non_japanese") and song.get("language") in (None, "ja"):
                skipped_cnt += 1
                continue
            if song.get("status") != "ok" and not (
                preview_pending and song.get("status") == "needs_review" and song.get("can_preview")
            ):
                continue

            pid = None
            try:
                if is_multilingual(song):
                    payload = multi.prepare(song, sid, rel, digest(clean_file), tracks.get(rel, {}).get("album") or "")
                    save(out_path, payload)
                    prepared_cnt += 1
                    continue
                if client is None:
                    client = StudioClient(studio_url=studio_url, mcp_url=mcp_url, password=password)
                proj = client.http.post(
                    f"{client.studio_url}/api/v1/projects",
                    json={"name": f"prep-{sid}"},
                )
                proj.raise_for_status()
                pid = proj.json()["id"]

                album = (tracks.get(rel) or {}).get("album", "")
                ttml_in = build_initial_ttml(song, album=album, language="ja")
                client.call_tool(
                    "import_lyrics",
                    {"project_id": pid, "content": ttml_in, "format": "ttml", "mode": "replace_all"},
                )
                client.call_tool(
                    "segment_lyrics",
                    {
                        "project_id": pid,
                        "target": "words",
                        "scope": {"all": True, "include_background": True},
                        "dry_run": False,
                        "options": {
                            "split_cjk": True,
                            "japanese_mora": True,
                            "western": "syllable",
                            "whitespace": "separate",
                            "punctuation": "separate",
                        },
                    },
                )
                readings_applied, gikun_overrides, guessed_readings, unannotated_kanji = _apply_readings_with_gikun(
                    client, pid, song
                )
                client.call_tool(
                    "segment_lyrics",
                    {
                        "project_id": pid,
                        "target": "ruby",
                        "scope": {"all": True, "include_background": True},
                        "dry_run": False,
                        "options": {"japanese_mora": True},
                    },
                )
                doc = client.get_document(pid)
                payload = {
                    "song_id": sid,
                    "rel_path": rel,
                    "title": song.get("title"),
                    "pre_tier": song.get("pre_tier"),
                    "source_digest": digest(clean_file),
                    "review_pending": song.get("status") == "needs_review",
                    "is_japanese": song.get("language") == "ja" or is_japanese_lines(song.get("lines") or []),
                    "has_bg": any(l.get("bg") or l.get("bg_spans") for l in (song.get("lines") or [])),
                    "readings_applied": readings_applied,
                    "gikun_overrides": gikun_overrides,
                    "guessed_readings": guessed_readings,
                    "unannotated_kanji": unannotated_kanji,
                    "snapshot": doc["document"],
                }
                if "opening" in song:
                    payload["source_lines"] = map_draft_lines(song, doc["document"]["lyrics"]["draftTtml"])
                out_path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
                prepared_cnt += 1
            except Exception as exc:
                errors.append({"song_id": sid, "rel_path": rel, "error": f"{type(exc).__name__}: {exc}"})
            finally:
                if pid:
                    try:
                        client.delete_project(pid)
                    except Exception:
                        pass
    finally:
        if client:
            client.close()

    return {
        "prepared": prepared_cnt,
        "skipped": skipped_cnt,
        "errors": errors,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def run_prep_with_temp_studio(
    *,
    studio_root: Path,
    lyrics_archive: Path,
    work_root: Path,
    job_name: str,
    song_ids: list[str] | None = None,
    force: bool = False,
    preview_pending: bool = False,
    dictionary_root: Path | None = None,
    english_dictionary: Path | None = None,
    studio_port: int = 18000,
    mcp_port: int = 18174,
) -> dict[str, Any]:
    """Start an isolated temporary Studio + MCP instance, run prep_job, and cleanly shut both down."""
    import os
    import socket
    import subprocess
    import sys
    from contextlib import ExitStack

    job_dir = (work_root / job_name).resolve()
    data_dir = job_dir / "studio-tmp"
    data_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, STUDIO_PASSWORD="batch", STUDIO_DATA_DIR=str(data_dir))
    studio_url = f"http://127.0.0.1:{studio_port}"
    mcp_url = f"http://127.0.0.1:{mcp_port}/mcp"

    with ExitStack() as stack:
        for name, port, cmd in [
            (
                "studio",
                studio_port,
                [sys.executable, "-m", "uvicorn", "server.app:create_app", "--factory", "--log-level", "warning"],
            ),
            (
                "mcp",
                mcp_port,
                ["node", "mcp/dist/server.mjs", "--transport", "http", "--studio-url", studio_url],
            ),
        ]:
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", port))
            log_fh = stack.enter_context((job_dir / f"{name}.log").open("a", encoding="utf-8"))
            child = stack.enter_context(
                subprocess.Popen(
                    cmd + ["--host", "127.0.0.1", "--port", str(port)],
                    cwd=str(studio_root),
                    env=env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                )
            )
            stack.callback(child.terminate)
            for _ in range(80):
                if child.poll() is not None:
                    raise RuntimeError(f"{name} exited early with code {child.returncode}")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.3):
                        break
                except OSError:
                    time.sleep(0.4)
            else:
                raise TimeoutError(f"Timed out waiting for temporary {name} on port {port}")

        res = prep_job(
            lyrics_archive=lyrics_archive,
            work_root=work_root,
            job_name=job_name,
            studio_url=studio_url,
            mcp_url=mcp_url,
            song_ids=song_ids,
            force=force, preview_pending=preview_pending, password="batch",
            dictionary_root=dictionary_root, english_dictionary=english_dictionary,
        )
        (job_dir / "prep-result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return res


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Run Stage 0 prep_cpu with isolated temporary Studio + MCP")
    ap.add_argument("--studio-root", required=True)
    ap.add_argument("--lyrics-archive", required=True)
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--job-name", required=True)
    ap.add_argument("--song-ids", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--studio-port", type=int, default=18000)
    ap.add_argument("--mcp-port", type=int, default=18174)
    a = ap.parse_args()
    out = run_prep_with_temp_studio(
        studio_root=Path(a.studio_root).resolve(),
        lyrics_archive=Path(a.lyrics_archive).resolve(),
        work_root=Path(a.work_root).resolve(),
        job_name=a.job_name,
        song_ids=a.song_ids,
        force=a.force,
        studio_port=a.studio_port,
        mcp_port=a.mcp_port,
    )
    print(json.dumps(out, ensure_ascii=False), flush=True)
