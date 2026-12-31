"""Narrow-scope Qwen (USTC qwen3.8-flash-next) refiner:
Pass 1: Reading / gikun audit gated by acoustic CTC candidate scoring.
Pass 2: Bounded high-risk timing candidate selection (romajiasr / nest / nextfire / keep).

Run with LazuliteStudio's Python venv (has CUDA torch + lazulite + server.*):
  PYTHONPATH=/path/to/LazuliteStudio:/path/to/lyric-agent/src \
  /path/to/LazuliteStudio/server/.venv/bin/python -m lyric_batch.refine_qwen ...
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import soundfile as sf
import torch

from lyric_batch.gpu_batch import (
    DEFAULT_MODELS,
    _apply_timings_and_rules_to_ttml,
    stage2_align_models,
    stage3_fuse_and_export,
)
from lyric_batch.prep_cpu import map_draft_lines

_TTML_NS = "http://www.w3.org/ns/ttml"
_TTM_NS = "http://www.w3.org/ns/ttml#metadata"
_TTS_NS = "http://www.w3.org/ns/ttml#styling"
_STUDIO_NS = "urn:lazulite:studio:draft"


def _load_ustc_env(agent_root: Path) -> tuple[str, str, str]:
    for fn in (".env",):
        p = agent_root / fn
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s and not s.startswith("#") and "=" in s:
                    k, v = s.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())
    base = os.environ["USTC_BASE_URL"].rstrip("/")
    key = os.getenv("USTC_API_KEY", "")
    model = os.getenv("USTC_QWEN_MODEL", "qwen3.8-flash-next")
    if not key:
        raise RuntimeError("USTC_API_KEY is not set")
    return base, key, model


def _call_qwen_json(
    base_url: str,
    api_key: str,
    model: str,
    system: str,
    user: str,
    max_tokens: int = 32768,
    timeout: float = 480.0,
) -> Any:
    resp = httpx.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.1,
            "max_tokens": max_tokens,
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    msg = resp.json()["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    if not content:
        raise RuntimeError(f"Qwen returned empty content (finish_reason={resp.json()['choices'][0].get('finish_reason')})")
    s = content
    if "```" in s:
        m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
        if m:
            s = m.group(1).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # Extract outermost [...] array if model added brief prose
        m = re.search(r"\[.*\]", s, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def _extract_lines_with_readings(draft_ttml: str) -> list[dict[str, Any]]:
    """Extract per-line surface text and current ruby readings from Studio draftTtml."""
    root = ET.fromstring(draft_ttml)
    out: list[dict[str, Any]] = []
    for idx, p in enumerate(root.iter(f"{{{_TTML_NS}}}p"), 1):
        lid = p.get("{http://www.w3.org/XML/1998/namespace}id") or f"line-{idx}"
        parts: list[str] = []
        rubies: list[dict[str, str]] = []
        for child in list(p):
            if child.tag != f"{{{_TTML_NS}}}span":
                continue
            role = child.get(f"{{{_TTM_NS}}}role") or ""
            if role in {"x-bg", "x-translation", "x-roman"}:
                continue
            if child.get(f"{{{_TTS_NS}}}ruby") == "container":
                base = ""
                r_txt = ""
                for sub in child.iter(f"{{{_TTML_NS}}}span"):
                    rb = sub.get(f"{{{_TTS_NS}}}ruby")
                    if rb == "base":
                        base += sub.text or ""
                    elif rb == "text":
                        r_txt += sub.text or ""
                parts.append(base)
                if base and r_txt:
                    rubies.append({"surface": base, "reading": r_txt})
            else:
                parts.append(child.text or "")
        out.append({"line_number": idx, "line_id": lid, "text": "".join(parts), "rubies": rubies})
    return out


def _build_song_emissions_cache(backend: Any, flac_path: Path, sid: str) -> Any:
    """Compute RomajiASR emissions once per song for fast millisecond window scoring."""
    from lazulite.alignment.japanese.phonetics import EmissionsCache
    from lazulite.alignment.japanese.run import compute_acoustics
    from lazulite.audio.preparation import prepare_existing_vocals
    from lazulite.models.audio import AudioBuffer, VocalAnalysis, VocalSegment

    samples, sr = sf.read(str(flac_path), dtype="float32", always_2d=True)
    buf = AudioBuffer(samples.T, sr, sid)
    dur = buf.duration
    seg = (VocalSegment("full", None, 0.0, dur, 0.0, dur, None, None),)
    prepared = prepare_existing_vocals(
        buf, original_id=sid, analysis=VocalAnalysis(sid, seg),
        analysis_description={"configuration": {}, "reference": "full_scale"},
        segments=seg, separation="bs-karaoke",
    )
    acoustic = compute_acoustics(prepared, backend=backend, include_activity=False)
    return EmissionsCache(
        acoustic.log_probabilities,
        acoustic.vocabulary,
        acoustic.blank_id,
        acoustic.frames,
        acoustic.mapping,
        acoustic.original_duration,
        tuple(acoustic.special_tokens),
        acoustic.input_unit,
        getattr(acoustic, "input_resources", None),
    )


def _score_line_candidates_acoustically(
    cache: Any,
    start_s: float,
    end_s: float,
    candidates: list[tuple[str, str]],
) -> dict[str, float]:
    """Score candidate readings on [start_s, end_s] via Lazulite's official score_candidates_in_window."""
    from lazulite.alignment.japanese.phonetics import score_candidates_in_window

    start_ms = max(0, int(round(start_s * 1000)))
    end_ms = min(int(round(cache.original_duration * 1000)), int(round(end_s * 1000)))
    if end_ms - start_ms < 300:
        return {}
    rows = score_candidates_in_window(
        cache,
        start_ms,
        end_ms,
        [{"label": lbl, "reading": rd} for lbl, rd in candidates],
        latin_normalize=True,
        strip_tone_digits=False,
    )
    out: dict[str, float] = {}
    for row in rows:
        lbl = row["label"]
        if "error" in row:
            out[lbl] = -1e9
        else:
            # Prefer higher mean_pmax / avg_logp_per_frame with penalty for low_chars
            out[lbl] = float(row.get("avg_logp_per_frame", -1e9)) - 0.05 * len(row.get("low_chars") or [])
    return out


def _apply_reading_override_to_draft_ttml(
    draft_ttml: str, line_id: str, surface: str, new_reading: str, *, word_number: int | None = None
) -> tuple[str, bool]:
    """Replace a contiguous surface, optionally anchored to its 1-based draft word."""
    from lazulite.alignment.japanese.kana import split_morae

    ET.register_namespace("", _TTML_NS)
    ET.register_namespace("ttm", _TTM_NS)
    ET.register_namespace("tts", _TTS_NS)
    ET.register_namespace("amll", "http://www.example.com/ns/amll")
    ET.register_namespace("itunes", "http://music.apple.com/lyric-ttml-internal")
    ET.register_namespace("studio", _STUDIO_NS)

    root = ET.fromstring(draft_ttml)
    morae = [m.text for m in split_morae(new_reading)] or [new_reading]

    for p in root.iter(f"{{{_TTML_NS}}}p"):
        pid = p.get("{http://www.w3.org/XML/1998/namespace}id")
        if pid != line_id:
            continue
        children = list(p)
        # Match consecutive children whose base text concatenates to `surface`
        child_texts: list[str] = []
        for ch in children:
            if ch.tag != f"{{{_TTML_NS}}}span" or (ch.get(f"{{{_TTM_NS}}}role") or "") in {"x-bg", "x-translation", "x-roman"}:
                child_texts.append("\x00")
            elif ch.get(f"{{{_TTS_NS}}}ruby") == "container":
                b = "".join(s.text or "" for s in ch.iter(f"{{{_TTML_NS}}}span") if s.get(f"{{{_TTS_NS}}}ruby") == "base")
                child_texts.append(b)
            else:
                child_texts.append(ch.text or "")

        for i in range(len(children)):
            if word_number is not None and i + 1 != word_number:
                continue
            acc = ""
            for j in range(i, len(children)):
                if child_texts[j] == "\x00":
                    break
                acc += child_texts[j]
                if acc == surface:
                    # Replace children[i..j] with one ruby container with mora spans
                    first = children[i]
                    base_id = first.get(f"{{{_STUDIO_NS}}}id") or f"{line_id}:qwen:{i}"
                    container = ET.Element(f"{{{_TTML_NS}}}span", {
                        f"{{{_TTS_NS}}}ruby": "container",
                        f"{{{_STUDIO_NS}}}id": base_id,
                    })
                    base_el = ET.SubElement(container, f"{{{_TTML_NS}}}span", {f"{{{_TTS_NS}}}ruby": "base"})
                    base_el.text = surface
                    tc = ET.SubElement(container, f"{{{_TTML_NS}}}span", {f"{{{_TTS_NS}}}ruby": "textContainer"})
                    for mi, mtxt in enumerate(morae):
                        rt = ET.SubElement(tc, f"{{{_TTML_NS}}}span", {
                            f"{{{_TTS_NS}}}ruby": "text",
                            f"{{{_STUDIO_NS}}}id": f"{base_id}:r{mi}",
                        })
                        rt.text = mtxt
                    insert_pos = list(p).index(children[i])
                    for k in range(i, j + 1):
                        p.remove(children[k])
                    p.insert(insert_pos, container)
                    return ET.tostring(root, encoding="unicode", xml_declaration=False), True
                if len(acc) >= len(surface):
                    break
    return draft_ttml, False


def _lrc_time_to_ms(ts: str | None) -> int | None:
    if not ts:
        return None
    m = re.match(r"^(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?$", ts.strip())
    if not m:
        return None
    return (int(m.group(1)) * 60 + int(m.group(2))) * 1000 + int((m.group(3) or "0").ljust(3, "0")[:3])


def _is_true_risk_item(item: dict[str, Any]) -> bool:
    """True if 3 models all disagree >300ms, or only 2 models voted and disagree >300ms, or unresolved."""
    reasons = [str(r) for r in (item.get("reasons") or [])]
    if any("unresolved" in r or "forced_1ms" in r for r in reasons):
        return True
    cands = item.get("candidates_ms") or {}
    valid = {k: v for k, v in cands.items() if isinstance(v, (list, tuple)) and len(v) == 2}
    if len(valid) < 2:
        return False
    starts = {k: int(v[0]) for k, v in valid.items()}
    ends = {k: int(v[1]) for k, v in valid.items()}
    sp_s = max(starts.values()) - min(starts.values())
    sp_e = max(ends.values()) - min(ends.values())
    if max(sp_s, sp_e) <= 300:
        return False
    if len(valid) == 3:
        ep = starts if sp_s >= sp_e else ends
        ks = list(ep.keys())
        close_pairs = [
            (ks[i], ks[j])
            for i in range(3)
            for j in range(i + 1, 3)
            if abs(ep[ks[i]] - ep[ks[j]]) <= 150
        ]
        return len(close_pairs) == 0
    return True


def refine_songs(
    music_source: Path,
    lyrics_archive: Path,
    job_dir: Path,
    models_root: Path,
    agent_root: Path,
    song_ids: list[str],
    device: str = "cuda",
    skip_done: bool = False,
) -> list[dict[str, Any]]:
    from lazulite.alignment.japanese.backend import open_backend
    from lazulite.alignment.japanese.phonetics import decode_window_phonetics
    from server.alignment_models import model_snapshot

    base_url, api_key, qwen_model = _load_ustc_env(agent_root)
    refine_dir = job_dir / "qwen_refine"
    refine_dir.mkdir(parents=True, exist_ok=True)

    todo_sids = [
        sid for sid in song_ids
        if not (skip_done and (refine_dir / f"{sid}_refine.json").is_file())
    ]
    if not todo_sids:
        print("[Refine] All requested songs already refined.", flush=True)
        return []

    rom_meta = model_snapshot(models_root / DEFAULT_MODELS[0][1])
    # Prefer pure-Japanese RomajiASR-v1.0.0 for Pass 1 free-decoding & acoustic scoring when available
    # (avoids ARPAbet English phonemes cluttering Japanese heard transcripts)
    v1_dir = models_root / "RomajiASR-v1.0.0"
    p1_rom_meta = model_snapshot(v1_dir) if v1_dir.is_dir() else rom_meta
    backend = open_backend(p1_rom_meta["path"], device=device)

    reports: list[dict[str, Any]] = []
    realign_sids: list[str] = []

    # ---- PASS 1: Build emissions + free-decode hints on GPU, then call Qwen concurrently (4 workers) ----
    from concurrent.futures import ThreadPoolExecutor

    prepared_items: list[dict[str, Any]] = []
    try:
        for idx_s, sid in enumerate(todo_sids, 1):
            prep_path = job_dir / "prep" / f"{sid}_snapshot.json"
            diag_path = job_dir / "align_diag" / f"{sid}_diag.json"
            clean_path = job_dir / "cleaned_songs" / f"{sid}.json"
            if not (prep_path.is_file() and diag_path.is_file() and clean_path.is_file()):
                continue

            prep = json.loads(prep_path.read_text(encoding="utf-8"))
            diag = json.loads(diag_path.read_text(encoding="utf-8"))
            cleaned = json.loads(clean_path.read_text(encoding="utf-8"))
            draft_ttml = prep["snapshot"]["lyrics"]["draftTtml"]
            clean_lines = cleaned.get("lines") or []

            em_cache = _build_song_emissions_cache(backend, job_dir / "vocals_cache" / f"{sid}.flac", sid)

            risk_lines: set[str] = set()
            for item in diag.get("review") or []:
                if _is_true_risk_item(item):
                    risk_lines.add(item["line_id"])

            lines_info = _extract_lines_with_readings(draft_ttml)
            compact_lines = []
            for li in lines_info:
                lnum = li["line_number"]
                r_str = ", ".join(f"{r['surface']}({r['reading']})" for r in li["rubies"])
                is_risk = li["line_id"] in risk_lines
                flag = " [HIGH_RISK]" if is_risk else ""
                heard_str = ""
                if is_risk or li["rubies"]:
                    ts_ms = _lrc_time_to_ms(clean_lines[lnum - 1].get("time")) if lnum <= len(clean_lines) else None
                    next_ms = _lrc_time_to_ms(clean_lines[lnum].get("time")) if lnum < len(clean_lines) else None
                    if ts_ms is not None:
                        w_s = max(0, ts_ms - 500)
                        w_e = min(int(em_cache.original_duration * 1000), (next_ms + 500) if (next_ms and next_ms > ts_ms) else (ts_ms + 5000))
                        if 300 <= w_e - w_s <= 14000:
                            try:
                                dec = decode_window_phonetics(em_cache, w_s, w_e).get("decoded_romaji") or ""
                                if dec:
                                    heard_str = f"  | heard: {dec[:110]}"
                            except Exception:
                                pass
                compact_lines.append(f"L{lnum}{flag}: {li['text']}  | ruby: {r_str}{heard_str}")

            user_prompt = (
                f"歌曲：{prep.get('title')} | 歌手：{(cleaned.get('metadata') or {}).get('artists')}\n\n"
                + "\n".join(compact_lines)
            )
            prepared_items.append({
                "sid": sid,
                "prep_path": prep_path,
                "prep": prep,
                "diag": diag,
                "clean_lines": clean_lines,
                "draft_ttml": draft_ttml,
                "lines_info": lines_info,
                "em_cache": em_cache,
                "user_prompt": user_prompt,
            })
            if idx_s % 10 == 0 or idx_s == len(todo_sids):
                print(f"[Pass 1 Emissions] {idx_s}/{len(todo_sids)} ready", flush=True)
    finally:
        backend.close()
        del backend
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    sys_prompt = (
        "你是日语动漫歌曲读音审计专家。给定一首日语歌曲的逐行歌词、当前自动注音，以及声学自由解码（heard: 实际听到的纯日语罗马音）。\n"
        "请逐行对照 heard（声学实际听到的发音）和当前 ruby，找出存在**错误读音、歌曲义训（当て字）/训读、罕见读音**的词：\n"
        "- 既包括纯汉字词的训读/义训（例如：明日常读あした、魂可能义训ソウル/いのち、未来可能义训ゆめ、地球可能读ちたま、運命常读さだめ、時間常读とき、側常读そば）；\n"
        "- 也包括**汉字+送假名整体义训为外来语片假名或另一日语词**的情况（例如文本写「痛み」但 heard 明显唱成片假名外来语，此时 surface 填完整的「痛み」而不是单字「痛」）。\n"
        "注意：片假名与英语不要注音；如果 heard 与当前 ruby 一致就不要改；无把握的不要瞎改；只返回确实有声学证据或明显错误的条目。\n"
        "严格输出 JSON 数组，每项格式：{\"line_number\": 6, \"surface\": \"地球\", \"current\": \"ちきゅう\", \"candidates\": [\"ちたま\"], \"reason\": \"heard中出现ch i t a m a\"}\n"
        "如果没有需要修改的，返回 []。"
    )

    def _run_p1_qwen(entry: dict[str, Any]) -> tuple[dict[str, Any], list[Any], float]:
        t0 = time.monotonic()
        try:
            props = _call_qwen_json(base_url, api_key, qwen_model, sys_prompt, entry["user_prompt"])
            if not isinstance(props, list):
                props = []
        except Exception as exc:
            print(f"[Pass 1 WARN] {entry['sid']} Qwen call failed: {exc}", flush=True)
            props = []
        return entry, props, round(time.monotonic() - t0, 1)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for idx_s, (entry, proposals, elapsed_s) in enumerate(pool.map(_run_p1_qwen, prepared_items), 1):
            sid = entry["sid"]
            prep = entry["prep"]
            diag = entry["diag"]
            clean_lines = entry["clean_lines"]
            draft_ttml = entry["draft_ttml"]
            lines_info = entry["lines_info"]
            em_cache = entry["em_cache"]

            accepted_readings: list[dict[str, Any]] = []
            rejected_readings: list[dict[str, Any]] = []

            for prop in proposals:
                lnum = int(prop.get("line_number") or 0)
                surface = str(prop.get("surface") or "").strip()
                cands_rd = [str(x).strip() for x in (prop.get("candidates") or []) if str(x).strip()]
                if not (1 <= lnum <= len(lines_info)) or not surface or not cands_rd:
                    continue
                li = lines_info[lnum - 1]
                if surface not in li["text"]:
                    continue

                ts_ms = _lrc_time_to_ms(clean_lines[lnum - 1].get("time")) if lnum <= len(clean_lines) else None
                next_ms = _lrc_time_to_ms(clean_lines[lnum].get("time")) if lnum < len(clean_lines) else None
                if ts_ms is None:
                    continue
                win_start = max(0.0, ts_ms / 1000.0 - 1.5)
                win_end = min(em_cache.original_duration, (next_ms / 1000.0 + 1.5) if (next_ms and next_ms > ts_ms) else (ts_ms / 1000.0 + 6.0))
                if win_end - win_start > 14.0:
                    win_end = win_start + 14.0

                base_line_rd = li["text"]
                for r in li["rubies"]:
                    base_line_rd = base_line_rd.replace(r["surface"], r["reading"], 1)

                score_inputs = [("current", base_line_rd)]
                for crd in cands_rd[:3]:
                    cand_line_rd = li["text"].replace(surface, crd, 1)
                    for r in li["rubies"]:
                        if r["surface"] != surface and r["surface"] not in surface:
                            cand_line_rd = cand_line_rd.replace(r["surface"], r["reading"], 1)
                    score_inputs.append((crd, cand_line_rd))

                sc = _score_line_candidates_acoustically(em_cache, win_start, win_end, score_inputs)
                cur_sc = sc.get("current", -1e9)
                best_cand, best_sc = max(((k, v) for k, v in sc.items() if k != "current"), key=lambda x: x[1], default=(None, -1e9))

                rec = {
                    "line_number": lnum,
                    "line_id": li["line_id"],
                    "surface": surface,
                    "current": prop.get("current"),
                    "proposed": cands_rd,
                    "scores": {k: round(v, 4) for k, v in sc.items()},
                    "best": best_cand,
                    "reason": prop.get("reason", ""),
                }
                if best_cand and best_sc > cur_sc + 0.01:
                    draft_ttml, ok = _apply_reading_override_to_draft_ttml(draft_ttml, li["line_id"], surface, best_cand)
                    if ok:
                        accepted_readings.append(rec)
                    else:
                        rec["reject_reason"] = "surface_not_matched_in_xml"
                        rejected_readings.append(rec)
                else:
                    rec["reject_reason"] = "acoustic_score_not_improved"
                    rejected_readings.append(rec)

            # Release em_cache immediately to keep RAM low
            entry["em_cache"] = None

            if accepted_readings:
                prep["snapshot"]["lyrics"]["draftTtml"] = draft_ttml
                entry["prep_path"].write_text(json.dumps(prep, ensure_ascii=False) + "\n", encoding="utf-8")
                realign_sids.append(sid)

            rep = {
                "song_id": sid,
                "title": prep.get("title"),
                "pass1_elapsed_s": elapsed_s,
                "before_metrics": diag["metrics"],
                "before_tier": diag["tier_final"],
                "proposals_count": len(proposals),
                "accepted_readings": accepted_readings,
                "rejected_readings": rejected_readings,
            }
            (refine_dir / f"{sid}_refine.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            reports.append(rep)
            print(
                f"[Pass 1 {idx_s}/{len(prepared_items)}] {sid} ({prep.get('title')}): proposals={len(proposals)}, "
                f"accepted={len(accepted_readings)}, rejected={len(rejected_readings)} in {elapsed_s}s",
                flush=True,
            )

    if realign_sids:
        print(f"[Pass 1 Re-align] Re-running Stage 2 & 3 on {len(realign_sids)} songs", flush=True)
        cache_dir = job_dir / "acoustics"
        stage2_align_models(job_dir, models_root, song_ids=realign_sids, device=device, force=True,
                            acoustic_cache_dir=cache_dir if cache_dir.is_dir() else None)
        stage3_fuse_and_export(lyrics_archive, job_dir, models_root, song_ids=realign_sids)

    rest_sids = [s for s in todo_sids if s not in set(realign_sids)]
    if rest_sids:
        stage3_fuse_and_export(lyrics_archive, job_dir, models_root, song_ids=rest_sids)

    # ---- PASS 2: True-Risk Whole-Line Drift Selection (LRC-anchored, full-line spans!) ----
    from lazulite.models.audio import VocalSegment
    from server.alignment_fusion import combine
    from server.alignment_models import reading_options
    from server.alignment_projection import build_alignment_projection
    p_reading = reading_options({"normalize_input": True, "convert_particles": True, "strip_tone_digits": False}, rom_meta)

    for rep in reports:
        sid = rep["song_id"]
        diag = json.loads((job_dir / "align_diag" / f"{sid}_diag.json").read_text(encoding="utf-8"))
        cleaned = json.loads((job_dir / "cleaned_songs" / f"{sid}.json").read_text(encoding="utf-8"))
        prep = json.loads((job_dir / "prep" / f"{sid}_snapshot.json").read_text(encoding="utf-8"))
        clean_lines = cleaned.get("lines") or []
        rep["after_pass1_metrics"] = diag["metrics"]
        rep["after_pass1_tier"] = diag["tier_final"]

        line_risks: dict[str, int] = {}
        for item in diag.get("review") or []:
            if _is_true_risk_item(item):
                line_risks[item["line_id"]] = line_risks.get(item["line_id"], 0) + 1

        eligible_lines = [(lid, cnt) for lid, cnt in line_risks.items() if cnt >= 2]
        if not eligible_lines:
            rep["pass2_picks"] = []
            (refine_dir / f"{sid}_refine.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            continue

        preds = {
            mk: json.loads((job_dir / "preds" / mk / f"{sid}.json").read_text(encoding="utf-8"))["timings"]
            for mk, _ in DEFAULT_MODELS
            if (job_dir / "preds" / mk / f"{sid}.json").is_file()
        }
        primary_proj = build_alignment_projection(prep["snapshot"], False, model=rom_meta, line_role="main", **p_reading)
        line_to_oids: dict[str, list[str]] = {}
        for row in primary_proj["scope"]:
            line_to_oids.setdefault(row["line_id"], []).append(row["object_id"])

        top_lines = sorted(eligible_lines, key=lambda x: -x[1])[:8]
        source_lines = prep.get("source_lines") or map_draft_lines(
            cleaned, prep["snapshot"]["lyrics"]["draftTtml"]
        )
        prompt_items = []
        for lid, cnt in top_lines:
            ref = source_lines.get(lid)
            if not ref or ref["bg"]:
                continue
            lnum = ref["line_number"]
            lrc_ms = _lrc_time_to_ms(clean_lines[lnum - 1].get("time"))
            next_lrc_ms = next((
                _lrc_time_to_ms(line["time"]) for line in clean_lines[lnum:]
                if not line.get("bg") and line.get("time")
            ), None)
            txt = clean_lines[lnum - 1].get("text")
            oids = line_to_oids.get(lid) or []
            model_full_spans: dict[str, list[int]] = {}
            for mk, pdict in preds.items():
                bs, es = [], []
                for oid in oids:
                    t = pdict.get(oid)
                    if t and t.get("start") and t.get("end"):
                        bs.append(round(float(t["start"]["time"]) * 1000))
                        es.append(round(float(t["end"]["time"]) * 1000))
                if bs and es:
                    model_full_spans[mk] = [min(bs), max(es)]
            prompt_items.append({
                "line_id": lid,
                "text": txt,
                "lrc_window_ms": [lrc_ms, next_lrc_ms],
                "true_risk_units": cnt,
                "total_line_units": len(oids),
                "model_full_line_spans_ms": model_full_spans,
            })

        sys_p2 = (
            "你是歌词声学对齐裁判。给定若干在三模型融合中出现严重真分歧的高风险行，包含参考 LRC 粗区间（lrc_window_ms）与每个模型对**整行**预测的起止范围（model_full_line_spans_ms）。\n"
            "仅当某一路明显整行漂移（偏离 LRC 区间 >1.5 秒）而另一路完整贴合 LRC 区间时，选择最贴合的模型名（\"romajiasr\" / \"nest\" / \"nextfire\"）；若各路都在合理范围内或难以判断，返回 \"keep\"。\n"
            "严格输出 JSON 数组：[{\"line_id\": \"line-19\", \"pick\": \"romajiasr\", \"reason\": \"...\"}]"
        )
        try:
            picks = _call_qwen_json(base_url, api_key, qwen_model, sys_p2, json.dumps(prompt_items, ensure_ascii=False, indent=2)) if prompt_items else []
        except Exception as exc:
            print(f"[Pass 2 WARN] {sid} Qwen call failed: {exc}", flush=True)
            picks = []
        if not isinstance(picks, list):
            picks = []

        allowed = {row["line_id"] for row in prompt_items}
        applied_picks = [p for p in picks if isinstance(p, dict) and p.get("line_id") in allowed
                         and p.get("pick") in {"romajiasr", "nest", "nextfire"}]
        rep["pass2_picks"] = picks
        if applied_picks:
            seg_meta = json.loads((job_dir / "vocals_cache" / f"{sid}_segments.json").read_text(encoding="utf-8"))
            dur_s = seg_meta["duration_ms"] / 1000.0
            segments = tuple(
                VocalSegment(s["id"], None, max(0.0, s["beginMs"] / 1000.0), min(s["endMs"] / 1000.0, dur_s),
                             max(0.0, s["beginMs"] / 1000.0), min(s["endMs"] / 1000.0, dur_s), None, None)
                for s in seg_meta["segments"] if s["beginMs"] < s["endMs"]
            )
            fused_timings, _ = combine(prep["snapshot"], primary_proj, preds, segments, notes=None)
            pick_map = {p["line_id"]: p["pick"] for p in applied_picks}
            for row in primary_proj["scope"]:
                lid = row["line_id"]
                oid = row["object_id"]
                if lid in pick_map:
                    chosen_model = pick_map[lid]
                    cand_t = (preds.get(chosen_model) or {}).get(oid)
                    if cand_t and cand_t.get("start") and cand_t.get("end"):
                        fused_timings[oid] = cand_t

            ttml_out, _ = _apply_timings_and_rules_to_ttml(prep["snapshot"]["lyrics"]["draftTtml"], fused_timings)
            out_path = lyrics_archive / diag["archive_path"]
            out_path.write_text(ttml_out, encoding="utf-8")
            print(f"[Pass 2] {sid}: applied {len(applied_picks)} line picks -> {out_path.name}", flush=True)

        (refine_dir / f"{sid}_refine.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return reports


def main() -> None:
    p = argparse.ArgumentParser(description="Narrow-scope Qwen reading & timing refiner")
    p.add_argument("--music-source", required=True)
    p.add_argument("--lyrics-archive", required=True)
    p.add_argument("--job-dir", required=True)
    p.add_argument("--models-root", required=True)
    p.add_argument("--agent-root", required=True)
    p.add_argument("--song-ids", nargs="*", default=None)
    p.add_argument("--tiers", nargs="*", default=None, help="Filter songs by current tier_final (e.g. T1 T2 T3)")
    p.add_argument("--skip-done", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    jd = Path(args.job_dir).resolve()
    sids = args.song_ids
    if not sids:
        diag_dir = jd / "align_diag"
        want_tiers = set(args.tiers) if args.tiers else {"T1", "T2", "T3"}
        sids = []
        for f in sorted(diag_dir.glob("S*_diag.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            if d.get("tier_final") in want_tiers:
                sids.append(d["song_id"])

    res = refine_songs(
        music_source=Path(args.music_source).resolve(),
        lyrics_archive=Path(args.lyrics_archive).resolve(),
        job_dir=jd,
        models_root=Path(args.models_root).resolve(),
        agent_root=Path(args.agent_root).resolve(),
        song_ids=sids,
        device=args.device,
        skip_done=args.skip_done,
    )
    print(json.dumps([
        {
            "song_id": r["song_id"],
            "title": r["title"],
            "accepted_readings": [(x["line_number"], x["surface"], x["best"]) for x in r["accepted_readings"]],
            "before_tier": r["before_tier"],
            "after_pass1_tier": r.get("after_pass1_tier"),
            "pass2_picks": len([p for p in (r.get("pass2_picks") or []) if p.get("pick") != "keep"]),
        }
        for r in res
    ], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
