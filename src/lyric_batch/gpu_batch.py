"""Resident-GPU staged batch runner reusing Lazulite & Studio server modules directly.

Run with LazuliteStudio's Python venv (which has CUDA PyTorch, lazulite, and server.*):
  PYTHONPATH=/path/to/LazuliteStudio:/path/to/lyric-agent/src \
  /path/to/LazuliteStudio/server/.venv/bin/python -m lyric_batch.gpu_batch ...
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

_TTML_NS = "http://www.w3.org/ns/ttml"
_TTM_NS = "http://www.w3.org/ns/ttml#metadata"
_TTS_NS = "http://www.w3.org/ns/ttml#styling"
_AMLL_NS = "http://www.example.com/ns/amll"
_STUDIO_NS = "urn:lazulite:studio:draft"
_ITUNES_NS = "http://music.apple.com/lyric-ttml-internal"

DEFAULT_MODELS = [
    ("romajiasr", "Karatimer-RomajiASR-v2.2.1"),
    ("nest", "Karatimer-NEST-v2.2.1"),
    ("nextfire", "NextFire-karaoke-ja-Latn"),
]


def _ms_to_clock(ms: int) -> str:
    ms = max(0, int(round(ms)))
    total_s, rem_ms = divmod(ms, 1000)
    mm, ss = divmod(total_s, 60)
    hh, mm = divmod(mm, 60)
    if hh > 0:
        return f"{hh:02d}:{mm:02d}:{ss:02d}.{rem_ms:03d}"
    return f"{mm:02d}:{ss:02d}.{rem_ms:03d}"


def _is_space_only(text: str) -> bool:
    return bool(text) and all(unicodedata.category(ch) == "Zs" or ch in "\t\r\n\u2028\u2029\ufeff" for ch in text)


def _is_punct_only(text: str) -> bool:
    s = text.strip()
    if not s:
        return False
    return all(unicodedata.category(ch)[0] in ("P", "S") for ch in s)


def _fast_bs_separate(
    separator: Any,
    audio: Any,
    *,
    num_overlap: int = 2,
    batch_size: int = 4,
    use_bf16: bool = True,
) -> Any:
    """High-throughput BS RoFormer separation on 48GB GPU: BF16 autocast + batched chunks + overlap=2."""
    import torch.nn.functional as F
    from lazulite.audio.io import resample_audio
    from lazulite.models.audio import AudioBuffer

    prepared = resample_audio(audio, sample_rate=44100, channels=2)
    model = separator._load()
    device = separator.config.device
    multi_stem = len(getattr(model, "mask_estimators", ())) > 1

    samples = (
        prepared.samples
        if (prepared.samples.flags.c_contiguous and prepared.samples.flags.writeable)
        else prepared.samples.copy()
    )
    mix = torch.from_numpy(samples)
    size = int(separator._settings["audio"]["chunk_size"])
    overlap = max(1, min(int(num_overlap), int(separator._settings["inference"]["num_overlap"])))
    step = size // overlap
    border = size - step
    padded = border > 0 and mix.shape[-1] > 2 * border
    if padded:
        mix = F.pad(mix, (border, border), mode="reflect")

    fade = size // 10
    window = torch.ones(size)
    window[:fade] = torch.linspace(0, 1, fade)
    window[-fade:] = torch.linspace(1, 0, fade)

    offsets = list(range(0, mix.shape[-1], step))
    result, counter = torch.zeros_like(mix), torch.zeros_like(mix)

    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.float16)
        if (use_bf16 and str(device).startswith("cuda"))
        else torch.amp.autocast("cpu", enabled=False)
    )

    with torch.inference_mode(), autocast_ctx:
        for b_start in range(0, len(offsets), batch_size):
            b_offsets = offsets[b_start : b_start + batch_size]
            parts: list[torch.Tensor] = []
            lengths: list[int] = []
            for offset in b_offsets:
                part = mix[:, offset : offset + size]
                length = part.shape[-1]
                lengths.append(length)
                if length < size:
                    part = F.pad(
                        part,
                        (0, size - length),
                        mode="reflect" if length > size // 2 + 1 else "constant",
                    )
                parts.append(part)
            batch = torch.stack(parts, dim=0).to(device, non_blocking=True)
            out_batch = model(batch, active_stem_ids=[0]) if multi_stem else model(batch)
            if out_batch.ndim == 4:
                out_batch = out_batch[:, 0]
            out_batch = out_batch.detach().float().cpu()

            for idx_in_b, offset in enumerate(b_offsets):
                length = lengths[idx_in_b]
                out_item = out_batch[idx_in_b]
                is_first = offset == 0
                is_last = offset + size >= mix.shape[-1]
                if is_first or is_last:
                    w = window.clone()
                    if is_first:
                        w[:fade] = 1
                    if is_last:
                        w[-fade:] = 1
                else:
                    w = window
                result[:, offset : offset + length] += out_item[:, :length] * w[:length]
                counter[:, offset : offset + length] += w[:length]

    output = (result / counter).numpy()
    if padded:
        output = output[:, border:-border]
    return AudioBuffer(output, 44100, audio.source_id)


def stage1_separate_vocals(
    music_source: Path,
    job_dir: Path,
    bs_dir: Path,
    song_ids: list[str] | None = None,
    device: str = "cuda",
    num_overlap: int = 2,
    batch_size: int = 4,
    use_bf16: bool = True,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from lazulite.audio.activity import VocalConfig, analyze_vocals
    from lazulite.audio.bs_karaoke import BSKaraokeConfig, BSKaraokeSeparator
    from lazulite.audio.io import decode_audio

    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
    if song_ids:
        want = set(song_ids)
        manifest = [m for m in manifest if m["song_id"] in want]

    cache_dir = job_dir / "vocals_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    todo = [
        m for m in manifest
        if not (cache_dir / f"{m['song_id']}.flac").is_file()
        or not (cache_dir / f"{m['song_id']}_segments.json").is_file()
    ]
    print(
        f"[Stage 1: BS Karaoke FAST bf16={use_bf16} overlap={num_overlap} batch={batch_size}] "
        f"total={len(manifest)}, todo={len(todo)}, cached={len(manifest) - len(todo)}",
        flush=True,
    )
    if not todo:
        return

    cfg = BSKaraokeConfig(model_repo=str(bs_dir), device=device)
    t_load = time.monotonic()
    separator = BSKaraokeSeparator(cfg)
    separator._load()
    print(f"[Stage 1] BS Karaoke loaded in {time.monotonic() - t_load:.1f}s", flush=True)

    def _save_and_analyze(sid: str, vocals: Any, duration_s: float) -> int:
        peak = float(np.max(np.abs(vocals.samples), initial=0.0))
        gain = min(1.0, (1.0 - 2**-15) / peak) if peak > 0 else 1.0
        scaled = vocals.samples * gain
        tmp_flac = cache_dir / f"{sid}.flac.tmp"
        sf.write(str(tmp_flac), scaled.T, vocals.sample_rate, subtype="PCM_16", format="FLAC")
        os.replace(tmp_flac, cache_dir / f"{sid}.flac")

        analysis = analyze_vocals(vocals, config=VocalConfig())
        segs = [
            {
                "id": s.id,
                "beginMs": round(s.core_start * 1000),
                "endMs": round(s.core_end * 1000),
            }
            for s in analysis.segments
        ]
        meta = {
            "song_id": sid,
            "duration_ms": round(duration_s * 1000),
            "sample_rate": vocals.sample_rate,
            "segments": segs,
            "bs_fast": {"bf16": use_bf16, "num_overlap": num_overlap, "batch_size": batch_size},
        }
        (cache_dir / f"{sid}_segments.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return len(segs)

    t0 = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=2) as decode_pool, ThreadPoolExecutor(max_workers=2) as save_pool:
            # Prefetch first decoded audio
            next_fut = decode_pool.submit(decode_audio, music_source / todo[0]["rel_path"], sample_rate=44100, channels=2)
            save_futs: list[tuple[str, Any]] = []

            for idx, m in enumerate(todo, 1):
                sid = m["song_id"]
                t_song = time.monotonic()
                audio = next_fut.result()
                if idx < len(todo):
                    next_fut = decode_pool.submit(decode_audio, music_source / todo[idx]["rel_path"], sample_rate=44100, channels=2)

                vocals = _fast_bs_separate(
                    separator, audio, num_overlap=num_overlap, batch_size=batch_size, use_bf16=use_bf16
                )
                gpu_s = time.monotonic() - t_song
                save_futs.append((sid, save_pool.submit(_save_and_analyze, sid, vocals, audio.duration)))
                # Keep at most 3 pending save futures so RAM stays bounded
                if len(save_futs) >= 3:
                    done_sid, f = save_futs.pop(0)
                    f.result()
                print(f"  [{idx}/{len(todo)}] {sid} ({m['title'][:28]}) -> GPU {gpu_s:.1f}s", flush=True)

            for done_sid, f in save_futs:
                f.result()
    finally:
        separator.close()
        del separator
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    total_s = time.monotonic() - t0
    print(f"[Stage 1] Done {len(todo)} tracks in {total_s:.1f}s (avg {total_s / len(todo):.2f}s/track)", flush=True)


def _merge_touching_segments(segments: tuple[Any, ...], max_gap_s: float = 0.005) -> tuple[Any, ...]:
    """Merge zero-gap touching vocal segments so fusion never truncates continuous singing at seams."""
    from lazulite.models.audio import VocalSegment
    if not segments:
        return segments
    merged: list[Any] = [segments[0]]
    for seg in segments[1:]:
        prev = merged[-1]
        if seg.core_start - prev.core_end <= max_gap_s:
            merged[-1] = VocalSegment(
                prev.id, None,
                prev.core_start, max(prev.core_end, seg.core_end),
                prev.core_start, max(prev.core_end, seg.core_end),
                None, None,
            )
        else:
            merged.append(seg)
    return tuple(merged)


def _windowed_acoustic(acoustic: Any, win_start_s: float, win_end_s: float) -> Any | None:
    """Mask cached AcousticResult frame log-probabilities outside [win_start_s, win_end_s] (source time)."""
    from dataclasses import replace

    lp = acoustic.log_probabilities
    frames = acoustic.frames
    mapping = acoustic.mapping
    n_frames = len(lp)
    if n_frames == 0:
        return None
    # Map each concat piece to source time and find allowed frame indices
    allowed = np.zeros(n_frames, dtype=bool)
    sr = mapping.sample_rate
    for piece in mapping.pieces:
        src_a = piece.source_start / sr
        src_b = piece.source_end / sr
        ov_a = max(src_a, win_start_s)
        ov_b = min(src_b, win_end_s)
        if ov_b <= ov_a:
            continue
        concat_a = piece.concat_start / sr + (ov_a - src_a)
        concat_b = piece.concat_start / sr + (ov_b - src_a)
        f_a = max(0, int(np.floor(frames.index(concat_a))))
        f_b = min(n_frames, int(np.ceil(frames.index(concat_b))) + 1)
        if f_b > f_a:
            allowed[f_a:f_b] = True
    if not np.any(allowed):
        return None
    masked = lp.copy()
    outside = ~allowed
    masked[outside, :] = -1e4
    masked[outside, acoustic.blank_id] = 0.0
    return replace(acoustic, log_probabilities=masked)


def _parse_lrc_ms(ts: Any) -> int | None:
    if not ts:
        return None
    tm = re.match(r"^\s*(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\s*$", str(ts))
    if not tm:
        return None
    return (int(tm.group(1)) * 60 + int(tm.group(2))) * 1000 + int((tm.group(3) or "0").ljust(3, "0")[:3])


def _rescue_collapsed_blocks(
    *,
    sid: str,
    snapshot: dict[str, Any],
    prep_obj: dict[str, Any],
    cleaned_lines: list[dict[str, Any]],
    fused_timings: dict[str, dict[str, Any]],
    post_m: dict[str, Any],
    segments: tuple[Any, ...],
    notes: list[dict[str, Any]] | None,
    job_dir: Path,
    models_root: Path,
    device: str = "cuda",
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """LRC-windowed local re-alignment using cached 3-model acoustics to rescue collapsed/drifted blocks."""
    acoustic_dir = job_dir / "acoustics"
    if not acoustic_dir.is_dir():
        return fused_timings, []

    from . import acoustic_cache
    from lazulite.alignment.japanese.run import JapaneseConfig, decode_japanese, finalize_japanese
    from lazulite.audio.preparation import prepare_existing_vocals
    from lazulite.models.audio import AudioBuffer, VocalAnalysis
    from lazulite.models.japanese import JapaneseAlignmentRequest
    from server.alignment_fusion import combine
    from server.alignment_models import model_snapshot, reading_options
    from server.alignment_postprocessing import non_silent_ends, object_timings
    from server.alignment_projection import build_alignment_projection

    # Build aligned main-line list pairing TTML <p> main lines with cleaned LRC timestamps
    line_infos = post_m.get("main_line_infos") or []
    source_lines = prep_obj.get("source_lines") or {}
    c_by_line_num = {i: cl for i, cl in enumerate(cleaned_lines, 1)}
    non_bg_c = [cl for cl in cleaned_lines if not cl.get("bg")]

    main_rows: list[dict[str, Any]] = []
    non_bg_cursor = 0
    for info in line_infos:
        if info["is_bg"]:
            continue
        lid = info["line_id"]
        cl = None
        if lid and lid in source_lines:
            cl = c_by_line_num.get(source_lines[lid]["line_number"])
        if cl is None and non_bg_cursor < len(non_bg_c):
            cl = non_bg_c[non_bg_cursor]
        non_bg_cursor += 1
        lrc_ms = _parse_lrc_ms(cl.get("time")) if cl else None
        main_rows.append({
            "line_id": lid,
            "p_num": info["p_num"],
            "begin_ms": info["begin_ms"],
            "end_ms": info["end_ms"],
            "lrc_ms": lrc_ms,
            "collapsed": info["collapsed"],
            "short45": info["short45"],
        })

    diffs = [r["begin_ms"] - r["lrc_ms"] for r in main_rows if r["begin_ms"] is not None and r["lrc_ms"] is not None and not r["collapsed"]]
    if len(diffs) < 3:
        return fused_timings, []
    med_off = sorted(diffs)[len(diffs) // 2]

    bad_idxs = [
        i for i, r in enumerate(main_rows)
        if r["lrc_ms"] is not None and (
            r["collapsed"]
            or (r["begin_ms"] is not None and abs((r["begin_ms"] - r["lrc_ms"]) - med_off) >= 2500)
        )
    ]
    if not bad_idxs:
        return fused_timings, []

    # Group nearby bad indices (merge if gap <= 1 line)
    blocks: list[tuple[int, int]] = []
    for idx in bad_idxs:
        if blocks and idx <= blocks[-1][1] + 2:
            blocks[-1] = (blocks[-1][0], idx)
        else:
            blocks.append((idx, idx))

    # Load audio & cached 3-model acoustics once
    cache_dir = job_dir / "vocals_cache"
    audio_path = cache_dir / f"{sid}.flac"
    seg_meta = json.loads((cache_dir / f"{sid}_segments.json").read_text(encoding="utf-8"))
    if not audio_path.is_file():
        return fused_timings, []
    samples, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    audio = AudioBuffer(samples.T, sr, sid)
    silence_ends = non_silent_ends(audio)
    from lazulite.models.audio import VocalSegment as _VS
    clamped_segs = tuple(
        _VS(s.id, None, max(0.0, s.core_start), min(s.core_end, audio.duration), max(0.0, s.core_start), min(s.core_end, audio.duration), None, None)
        for s in segments
        if max(0.0, s.core_start) < min(s.core_end, audio.duration)
    )
    prepared = prepare_existing_vocals(
        audio, original_id=sid,
        analysis=VocalAnalysis(sid, clamped_segs),
        analysis_description={"configuration": {}, "reference": "full_scale"},
        segments=clamped_segs,
        separation="bs-karaoke",
    )

    base_params = {
        "normalize_input": True,
        "convert_particles": True,
        "strip_tone_digits": False,
        "line_blank": False,
        "rest_blank": False,
        "rest_token": False,
    }
    model_bundles: list[tuple[str, dict[str, Any], dict[str, Any], Any, dict[str, Any]]] = []
    for model_key, model_dirname in DEFAULT_MODELS:
        model_meta = model_snapshot(models_root / model_dirname)
        m_reading = reading_options(base_params, model_meta)
        key = acoustic_cache.cache_key(audio_path, seg_meta, model_meta, device)
        ac = acoustic_cache.load(acoustic_dir / model_key / f"{sid}.npz", key)
        if ac is None:
            continue
        proj = build_alignment_projection(snapshot, False, model=model_meta, line_role="main", **m_reading)
        model_bundles.append((model_key, model_meta, m_reading, ac, proj))
    if len(model_bundles) < 2:
        return fused_timings, []

    updated = dict(fused_timings)
    rescued_log: list[dict[str, Any]] = []

    for bi, ei in blocks:
        block_lids = {main_rows[k]["line_id"] for k in range(bi, ei + 1) if main_rows[k]["line_id"]}
        if not block_lids:
            continue
        lrc_first = main_rows[bi]["lrc_ms"]
        lrc_last = main_rows[ei]["lrc_ms"]
        next_lrc = next((main_rows[k]["lrc_ms"] for k in range(ei + 1, len(main_rows)) if main_rows[k]["lrc_ms"] is not None), None)
        if lrc_first is None or lrc_last is None:
            continue

        prev_good_end = next((main_rows[k]["end_ms"] for k in range(bi - 1, -1, -1) if main_rows[k]["end_ms"] is not None and k not in bad_idxs), 0)
        next_good_begin = next((main_rows[k]["begin_ms"] for k in range(ei + 1, len(main_rows)) if main_rows[k]["begin_ms"] is not None and k not in bad_idxs), round(audio.duration * 1000))

        win_lo_ms = max(prev_good_end - 500, lrc_first + med_off - 4000, 0)
        est_end_ms = (next_lrc + med_off + 1500) if next_lrc is not None else (lrc_last + med_off + 7000)
        win_hi_ms = min(next_good_begin + 500, est_end_ms, round(audio.duration * 1000))
        if win_hi_ms - win_lo_ms < 800:
            continue

        block_preds: dict[str, dict[str, Any]] = {}
        primary_sub_proj = None
        for model_key, model_meta, m_reading, ac, proj in model_bundles:
            sub_req_lines = [ln for ln in proj["request"]["lines"] if ln["line_id"] in block_lids]
            sub_mapping = [mp for mp in proj["mapping"] if mp["line_id"] in block_lids]
            sub_scope = [sc for sc in proj["scope"] if sc["line_id"] in block_lids]
            if not sub_req_lines or not sub_mapping:
                continue
            sub_proj = {"request": {**proj["request"], "lines": sub_req_lines}, "mapping": sub_mapping, "scope": sub_scope}
            if primary_sub_proj is None:
                primary_sub_proj = sub_proj
            w_ac = _windowed_acoustic(ac, win_lo_ms / 1000.0, win_hi_ms / 1000.0)
            if w_ac is None:
                continue
            cfg = JapaneseConfig(
                hint_mode="off",
                latin_normalize=m_reading["normalize_input"],
                strip_tone_digits=m_reading["strip_tone_digits"],
                line_blank=False,
                rest_blank=False,
                rest_token=False,
            )
            decoded = decode_japanese(w_ac, JapaneseAlignmentRequest.from_dict(sub_proj["request"]), config=cfg, prepared=prepared)
            result = finalize_japanese(decoded, completion=cfg.completion)
            applied_extend = bool(model_meta.get("recommended_smart_extend"))
            block_preds[model_key] = object_timings(
                result, sub_proj["mapping"], audio, applied_extend,
                segments=segments, notes=notes, silence_ends=silence_ends if applied_extend else None,
            )

        if len(block_preds) < 2 or primary_sub_proj is None:
            continue
        sub_fused, _ = combine(snapshot, primary_sub_proj, block_preds, segments, notes=notes)
        # Validate rescued block timings: all objects timed, within neighbor bounds, and strictly fewer collapses/shorts
        by_lid: dict[str, list[tuple[int, int]]] = {}
        for sc in primary_sub_proj["scope"]:
            oid = sc["object_id"]
            val = sub_fused.get(oid)
            if val and val.get("start") and val.get("end"):
                a = round(float(val["start"]["time"]) * 1000)
                b = round(float(val["end"]["time"]) * 1000)
                if b > a:
                    by_lid.setdefault(sc["line_id"], []).append((a, b))
        if len(by_lid) != len(block_lids):
            continue
        all_a = [a for ivs in by_lid.values() for a, _ in ivs]
        all_b = [b for ivs in by_lid.values() for _, b in ivs]
        if min(all_a) < prev_good_end - 250 or max(all_b) > next_good_begin + 250:
            continue

        # Compare old vs new collapse/short/drift counts on this block
        old_col = sum(1 for k in range(bi, ei + 1) if main_rows[k]["collapsed"])
        old_short = sum(main_rows[k]["short45"] for k in range(bi, ei + 1))
        old_drift = sum(
            1 for k in range(bi, ei + 1)
            if main_rows[k]["begin_ms"] is not None and main_rows[k]["lrc_ms"] is not None
            and abs((main_rows[k]["begin_ms"] - main_rows[k]["lrc_ms"]) - med_off) >= 2500
        )
        new_col = 0
        new_short = 0
        new_drift = 0
        for k in range(bi, ei + 1):
            lid = main_rows[k]["line_id"]
            ivs = by_lid.get(lid, [])
            durs = [b - a for a, b in ivs]
            new_short += sum(1 for d in durs if d <= 45)
            if len(durs) >= 4:
                mx = cur = 0
                for d in durs:
                    cur = cur + 1 if d <= 45 else 0
                    mx = max(mx, cur)
                if mx >= 4 or (sum(durs) / len(durs)) < 65 or (sum(1 for d in durs if d <= 45) / len(durs)) >= 0.5:
                    new_col += 1
            if ivs and main_rows[k]["lrc_ms"] is not None:
                if abs((ivs[0][0] - main_rows[k]["lrc_ms"]) - med_off) >= 2500:
                    new_drift += 1

        if (new_col, new_drift, new_short) < (old_col, old_drift, old_short):
            for oid, val in sub_fused.items():
                if val and val.get("start") and val.get("end"):
                    updated[oid] = val
            rescued_log.append({
                "lines": [main_rows[bi]["p_num"], main_rows[ei]["p_num"]],
                "win_ms": [win_lo_ms, win_hi_ms],
                "old": {"col": old_col, "drift": old_drift, "short45": old_short},
                "new": {"col": new_col, "drift": new_drift, "short45": new_short},
            })

    return updated, rescued_log


def stage2_align_models(
    job_dir: Path,
    models_root: Path,
    song_ids: list[str] | None = None,
    device: str = "cuda",
    vocals_cache_dir: Path | None = None,
    force: bool = False,
    acoustic_cache_dir: Path | None = None,
    acoustics_only: bool = False,
) -> None:
    from . import acoustic_cache
    if acoustics_only and acoustic_cache_dir is None:
        raise ValueError("acoustics_only requires acoustic_cache_dir")
    from lazulite.alignment.japanese.backend import open_backend
    from lazulite.alignment.japanese.run import JapaneseConfig, compute_acoustics, decode_japanese, finalize_japanese
    from lazulite.audio.preparation import prepare_existing_vocals
    from lazulite.models.audio import AudioBuffer, VocalAnalysis, VocalSegment
    from lazulite.models.japanese import JapaneseAlignmentRequest
    from server.alignment_models import model_snapshot, reading_options
    from server.alignment_postprocessing import non_silent_ends, object_timings
    from server.alignment_projection import build_alignment_projection

    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
    if song_ids:
        want = set(song_ids)
        manifest = [m for m in manifest if m["song_id"] in want]

    prep_dir = job_dir / "prep"
    cache_dir = vocals_cache_dir or (job_dir / "vocals_cache")
    preds_root = job_dir / "preds"
    phon_dir = preds_root / "phonetics"
    phon_dir.mkdir(parents=True, exist_ok=True)

    base_params = {
        "normalize_input": True,
        "convert_particles": True,
        "strip_tone_digits": False,
        "line_blank": False,
        "rest_blank": False,
        "rest_token": False,
    }

    for model_key, model_dirname in DEFAULT_MODELS:
        model_dir = models_root / model_dirname
        model_meta = model_snapshot(model_dir)
        out_dir = preds_root / model_key
        out_dir.mkdir(parents=True, exist_ok=True)

        todo = [
            m for m in manifest
            if (acoustics_only or (prep_dir / f"{m['song_id']}_snapshot.json").is_file())
            and (cache_dir / f"{m['song_id']}.flac").is_file()
            and (acoustics_only or force or not (out_dir / f"{m['song_id']}.json").is_file())
        ]
        print(f"[Stage 2: {model_dirname}] total={len(manifest)}, todo={len(todo)}", flush=True)
        if not todo:
            continue

        backend = None
        hits = 0
        m_reading = reading_options(base_params, model_meta)
        config = JapaneseConfig(
            hint_mode="off",
            latin_normalize=m_reading["normalize_input"],
            strip_tone_digits=m_reading["strip_tone_digits"],
            line_blank=False,
            rest_blank=False,
            rest_token=False,
        )

        t0 = time.monotonic()
        try:
            for idx, m in enumerate(todo, 1):
                sid = m["song_id"]
                t_song = time.monotonic()
                seg_meta = json.loads((cache_dir / f"{sid}_segments.json").read_text(encoding="utf-8"))
                audio_path = cache_dir / f"{sid}.flac"
                acoustic = None
                if acoustic_cache_dir is not None:
                    if seg_meta["song_id"] != sid:
                        raise ValueError(f"Wrong vocal segments for {sid}")
                    cache_path = acoustic_cache_dir / model_key / f"{sid}.npz"
                    key = acoustic_cache.cache_key(audio_path, seg_meta, model_meta, device)
                    acoustic = acoustic_cache.load(cache_path, key)
                    if acoustic is not None:
                        hits += 1
                        if acoustics_only:
                            continue

                samples, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
                audio = AudioBuffer(samples.T, sr, sid)
                selected = tuple(
                    VocalSegment(
                        s["id"], None,
                        max(0.0, s["beginMs"] / 1000.0), min(s["endMs"] / 1000.0, audio.duration),
                        max(0.0, s["beginMs"] / 1000.0), min(s["endMs"] / 1000.0, audio.duration),
                        None, None,
                    )
                    for s in seg_meta["segments"]
                    if max(0.0, s["beginMs"] / 1000.0) < min(s["endMs"] / 1000.0, audio.duration)
                )
                if not selected:
                    selected = (VocalSegment("full", None, 0.0, audio.duration, 0.0, audio.duration, None, None),)
                prepared = prepare_existing_vocals(
                    audio, original_id=sid,
                    analysis=VocalAnalysis(sid, selected),
                    analysis_description={"configuration": {}, "reference": "full_scale"},
                    segments=selected,
                    separation="bs-karaoke",
                )

                if acoustic is None:
                    if backend is None:
                        backend = open_backend(model_meta["path"], device=device)
                    acoustic = compute_acoustics(prepared, backend=backend, include_activity=False)
                    if acoustic_cache_dir is not None:
                        acoustic_cache.save(cache_path, key, acoustic)
                if acoustics_only:
                    if idx % 10 == 0 or idx == len(todo):
                        print(f"  [{model_key}] cached {idx}/{len(todo)} ({sid})", flush=True)
                    continue
                prep_obj = json.loads((prep_dir / f"{sid}_snapshot.json").read_text(encoding="utf-8"))
                snapshot = prep_obj["snapshot"]
                projection = build_alignment_projection(
                    snapshot, False, model=model_meta, line_role="main", **m_reading
                )
                decoded = decode_japanese(
                    acoustic,
                    JapaneseAlignmentRequest.from_dict(projection["request"]),
                    config=config,
                    prepared=prepared,
                )
                result = finalize_japanese(decoded, completion=config.completion)

                applied_extend = bool(model_meta.get("recommended_smart_extend"))
                silence_ends = non_silent_ends(audio) if applied_extend else None
                from .game_notes import load_game_notes
                g_notes = load_game_notes(job_dir / "game_notes", sid)
                merged_segs = _merge_touching_segments(prepared.segments)
                timings = object_timings(
                    result, projection["mapping"], audio, applied_extend,
                    segments=merged_segs, notes=g_notes, silence_ends=silence_ends,
                )
                (out_dir / f"{sid}.json").write_text(
                    json.dumps({"song_id": sid, "model": model_key, "timings": timings}, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )

                # Save lightweight phonetic anomaly summary for primary model
                if model_key == "romajiasr":
                    low_lines: set[str] = set()
                    for u in result.units:
                        if getattr(u, "confidence", 1.0) is not None and float(getattr(u, "confidence", 1.0)) < 0.05:
                            low_lines.add(u.line_id)
                    (phon_dir / f"{sid}.json").write_text(
                        json.dumps({"song_id": sid, "low_conf_lines": sorted(low_lines), "unit_count": len(result.units)}, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )

                if idx % 10 == 0 or idx == len(todo):
                    print(f"  [{model_key}] {idx}/{len(todo)} ({sid} in {time.monotonic() - t_song:.2f}s)", flush=True)
        finally:
            if backend is not None:
                backend.close()
            del backend
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print(f"[Stage 2: {model_key}] Done {len(todo)} tracks ({hits} reused) in {time.monotonic() - t0:.1f}s", flush=True)


_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
_WEST_CHAR_RE = re.compile(r"[A-Za-z0-9]")


def _elem_base_text(el: ET.Element) -> str:
    """Return visible base text of a main-line span (excluding ruby <rt> reading text)."""
    if el.get(f"{{{_TTS_NS}}}ruby") == "container":
        parts = []
        for sub in el.iter(f"{{{_TTML_NS}}}span"):
            if sub.get(f"{{{_TTS_NS}}}ruby") == "base":
                parts.append(sub.text or "")
        return "".join(parts)
    return el.text or ""


def _needs_cjk_west_space(prev_txt: str, next_txt: str) -> bool:
    if not prev_txt or not next_txt:
        return False
    a, b = prev_txt[-1], next_txt[0]
    return bool(
        (_CJK_CHAR_RE.match(a) and _WEST_CHAR_RE.match(b))
        or (_WEST_CHAR_RE.match(a) and _CJK_CHAR_RE.match(b))
    )


def _enforce_min_unit_duration(
    leaves: list[tuple[str, ET.Element, str | None]],
    timed_entries: list[tuple[int, ET.Element, list[int]]],
    *,
    min_ms: int = 45,
    prev_line_end_ms: int | None = None,
    next_line_begin_ms: int | None = None,
    game_notes: list[dict[str, Any]] | None = None,
) -> None:
    """Guarantee zero ultra-short (<min_ms) non-punctuation units whenever line span permits.

    Order of operations:
      1) Extend short unit forward into intra-line gap (or safe line-end gap / GAME note tail);
      2) Expand backward into preceding intra-line gap;
      3) Borrow proportionally from longer units in the same line (never creating overlaps);
      4) Last resort for physically crushed spans: distribute available line span evenly across all units.
    """
    n = len(timed_entries)
    if n == 0:
        return

    # Determine safe outer bounds for this line (never overlap adjacent lines)
    line_lo = prev_line_end_ms if prev_line_end_ms is not None else 0
    line_hi = (next_line_begin_ms - 15) if next_line_begin_ms is not None else (timed_entries[-1][2][1] + 250)

    # Optional GAME note end support for the last unit of a line
    last_span = timed_entries[-1][2]
    game_tail = last_span[1]
    if game_notes:
        for nt in game_notes:
            if nt["onset_ms"] <= last_span[1] + 60 and nt["offset_ms"] > last_span[1]:
                game_tail = max(game_tail, min(int(nt["offset_ms"]), last_span[1] + 300))

    # Step 1 & 2: Absorb intra-line gaps (forward first, then backward)
    for i in range(n):
        idx_cur, _, span = timed_entries[i]
        dur = span[1] - span[0]
        if dur >= min_ms:
            continue
        need = min_ms - dur
        # Forward gap
        if i + 1 < n:
            idx_nxt, _, nxt = timed_entries[i + 1]
            has_p = any(leaves[k][0] == "punct" for k in range(idx_cur + 1, idx_nxt))
            reserve = 14 if has_p else 0
            avail = nxt[0] - reserve - span[1]
            if avail > 0:
                grow = min(need, avail)
                span[1] += grow
                need -= grow
        else:
            # Last unit of line: extend toward next line start / GAME note tail
            cap = min(line_hi, max(span[1] + 150, game_tail)) if next_line_begin_ms is not None else max(span[1] + 150, game_tail)
            avail = cap - span[1]
            if avail > 0:
                grow = min(need, avail)
                span[1] += grow
                need -= grow
        # Backward gap
        if need > 0:
            if i > 0:
                idx_prv, _, prv = timed_entries[i - 1]
                has_p = any(leaves[k][0] == "punct" for k in range(idx_prv + 1, idx_cur))
                reserve = 14 if has_p else 0
                avail = span[0] - (prv[1] + reserve)
                if avail > 0:
                    grow = min(need, avail)
                    span[0] -= grow
                    need -= grow
            else:
                avail = span[0] - line_lo
                if avail > 0:
                    grow = min(need, avail)
                    span[0] -= grow
                    need -= grow

    if all((sp[1] - sp[0]) >= min_ms for _, _, sp in timed_entries):
        return

    # Step 3: Pack-and-redistribute within contiguous runs / whole line if needed
    # Compute total span from first unit start to safe right cap
    first_start = timed_entries[0][2][0]
    cur_end = timed_entries[-1][2][1]
    max_end = max(cur_end, min(line_hi, max(cur_end + 150, game_tail))) if next_line_begin_ms is not None else max(cur_end + 150, game_tail)

    # First try local borrowing from adjacent/nearby longer units without disturbing distant timings
    for _ in range(3):
        changed = False
        for i in range(n):
            span = timed_entries[i][2]
            if span[1] - span[0] >= min_ms:
                continue
            need = min_ms - (span[1] - span[0])
            # Try borrowing from right neighbor first, then left neighbor
            if i + 1 < n:
                nxt = timed_entries[i + 1][2]
                spare = (nxt[1] - nxt[0]) - min_ms
                if spare > 0:
                    take = min(need, spare)
                    nxt[0] += take
                    span[1] = min(span[1] + take, nxt[0])
                    need = min_ms - (span[1] - span[0])
                    changed = True
            if need > 0 and i > 0:
                prv = timed_entries[i - 1][2]
                spare = (prv[1] - prv[0]) - min_ms
                if spare > 0:
                    take = min(need, spare)
                    prv[1] -= take
                    span[0] = max(span[0] - take, prv[1])
                    changed = True
        if not changed or all((sp[1] - sp[0]) >= min_ms for _, _, sp in timed_entries):
            break

    if all((sp[1] - sp[0]) >= min_ms for _, _, sp in timed_entries):
        return

    # Step 4: Whole-line elastic redistribution (handles multi-unit collapsed runs cleanly)
    # Count punctuation slots inside line so punct still gets 12ms
    punct_slots = sum(
        1 for i in range(n - 1)
        if any(leaves[k][0] == "punct" for k in range(timed_entries[i][0] + 1, timed_entries[i + 1][0]))
    )
    eff_start = first_start
    # For collapsed lines, allow expanding into available free gap up to line_hi (and pulling start back to line_lo)
    needed_span = n * min_ms + punct_slots * 12
    collapsed_cap = max(max_end, min(line_hi, first_start + needed_span)) if next_line_begin_ms is not None else max(max_end, first_start + needed_span)
    eff_end = max(cur_end, min(collapsed_cap, first_start + needed_span))
    if eff_end - eff_start < needed_span and eff_start > line_lo:
        pull = min(needed_span - (eff_end - eff_start), eff_start - line_lo)
        eff_start -= pull
    total_avail = eff_end - eff_start - punct_slots * 12
    if total_avail <= n:
        return
    if total_avail >= n * min_ms:
        # Preserve relative proportions of units above min_ms while lifting all short units to min_ms
        durs = [max(min_ms, sp[1] - sp[0]) for _, _, sp in timed_entries]
        excess_total = sum(durs) - total_avail
        if excess_total > 0:
            shrinkable = [max(0, d - min_ms) for d in durs]
            tot_shrink = sum(shrinkable)
            if tot_shrink > 0:
                for i in range(n):
                    cut = int(round(excess_total * shrinkable[i] / tot_shrink))
                    durs[i] = max(min_ms, durs[i] - cut)
            # Final integer trim if rounding left overshoot
            while sum(durs) > total_avail:
                idx_max = max(range(n), key=lambda k: durs[k])
                if durs[idx_max] <= min_ms:
                    break
                durs[idx_max] -= 1
    else:
        # Physically tiny collapsed line: distribute evenly so no 1ms unit exists
        base_d, rem = divmod(total_avail, n)
        durs = [base_d + (1 if i < rem else 0) for i in range(n)]

    cursor = eff_start
    for i in range(n):
        d = max(1, durs[i])
        timed_entries[i][2][0] = cursor
        timed_entries[i][2][1] = cursor + d
        cursor += d
        if i + 1 < n and any(leaves[k][0] == "punct" for k in range(timed_entries[i][0] + 1, timed_entries[i + 1][0])):
            cursor += 12


def _apply_timings_and_rules_to_ttml(
    draft_ttml: str,
    fused_timings: dict[str, dict[str, Any]],
    *,
    game_notes: list[dict[str, Any]] | None = None,
    min_unit_ms: int = 45,
) -> tuple[str, dict[str, Any]]:
    """Apply fused leaf timings + RULES.md (<100ms gap merge, untimed spaces, independent punctuation,
    ultra-short non-punctuation floor & collapse detection, CJK-Western untimed space)."""
    ET.register_namespace("", _TTML_NS)
    ET.register_namespace("ttm", _TTM_NS)
    ET.register_namespace("tts", _TTS_NS)
    ET.register_namespace("amll", _AMLL_NS)
    ET.register_namespace("itunes", _ITUNES_NS)
    root = ET.fromstring(draft_ttml)

    # Convert fused timings to integer ms map
    ms_map: dict[str, list[int]] = {}
    for oid, val in fused_timings.items():
        if val.get("start") and val.get("end"):
            s_ms = round(float(val["start"]["time"]) * 1000)
            e_ms = round(float(val["end"]["time"]) * 1000)
            if e_ms > s_ms:
                ms_map[oid] = [s_ms, e_ms]

    # Pre-scan rough line bounds from ms_map so line-start/end punctuation never causes inter-line overlap
    all_ps = list(root.iter(f"{{{_TTML_NS}}}p"))
    line_bounds: list[tuple[int | None, int | None]] = []
    for p in all_ps:
        lb: list[int] = []
        le: list[int] = []
        for child in list(p):
            if child.tag != f"{{{_TTML_NS}}}span":
                continue
            role = child.get(f"{{{_TTM_NS}}}role") or ""
            if role in {"x-bg", "x-translation", "x-roman"}:
                continue
            if child.get(f"{{{_TTS_NS}}}ruby") == "container":
                for sub in child.iter(f"{{{_TTML_NS}}}span"):
                    if sub.get(f"{{{_TTS_NS}}}ruby") == "text":
                        r_oid = sub.get(f"{{{_STUDIO_NS}}}id") or sub.get("{http://www.w3.org/XML/1998/namespace}id")
                        if r_oid in ms_map:
                            lb.append(ms_map[r_oid][0])
                            le.append(ms_map[r_oid][1])
            else:
                oid = child.get(f"{{{_STUDIO_NS}}}id") or child.get("{http://www.w3.org/XML/1998/namespace}id")
                if oid in ms_map:
                    lb.append(ms_map[oid][0])
                    le.append(ms_map[oid][1])
        line_bounds.append((min(lb) if lb else None, max(le) if le else None))

    # Track raw collapsed / ultra-short anomaly metrics BEFORE smoothing/flooring
    total_non_punct = 0
    ultra_short_35 = 0
    collapsed_lines: list[int] = []
    line_begins_ms: list[int | None] = []
    main_line_infos: list[dict[str, Any]] = []
    exported_lt25 = 0
    exported_lt45 = 0

    # Process each <p> line
    for p_idx, p in enumerate(all_ps):
        prev_line_end_ms = next((line_bounds[k][1] for k in range(p_idx - 1, -1, -1) if line_bounds[k][1] is not None), None)
        next_line_begin_ms = next((line_bounds[k][0] for k in range(p_idx + 1, len(all_ps)) if line_bounds[k][0] is not None), None)

        # Merge consecutive standalone punctuation <span> elements into a single punctuation <span>
        children = list(p)
        ci = 0
        while ci < len(children):
            ch = children[ci]
            if (
                ch.tag == f"{{{_TTML_NS}}}span"
                and (ch.get(f"{{{_TTM_NS}}}role") or "") not in {"x-bg", "x-translation", "x-roman"}
                and ch.get(f"{{{_TTS_NS}}}ruby") != "container"
                and not list(ch)
                and _is_punct_only(ch.text or "")
            ):
                cj = ci + 1
                merged_txt = ch.text or ""
                while cj < len(children):
                    nxt = children[cj]
                    if (
                        nxt.tag == f"{{{_TTML_NS}}}span"
                        and (nxt.get(f"{{{_TTM_NS}}}role") or "") not in {"x-bg", "x-translation", "x-roman"}
                        and nxt.get(f"{{{_TTS_NS}}}ruby") != "container"
                        and not list(nxt)
                        and _is_punct_only(nxt.text or "")
                    ):
                        merged_txt += (nxt.text or "")
                        p.remove(nxt)
                        cj += 1
                    else:
                        break
                ch.text = merged_txt
                ci = cj
            else:
                ci += 1

        # Collect ordered leaf tokens inside main body (skipping x-bg / x-translation)
        leaves: list[tuple[str, ET.Element, str | None]] = []  # (kind: timed/punct/space, elem, oid)
        word_containers: list[tuple[ET.Element, list[ET.Element]]] = []

        for child in list(p):
            if child.tag != f"{{{_TTML_NS}}}span":
                continue
            role = child.get(f"{{{_TTM_NS}}}role") or ""
            if role in {"x-bg", "x-translation", "x-roman"}:
                continue
            oid = child.get(f"{{{_STUDIO_NS}}}id") or child.get("{http://www.w3.org/XML/1998/namespace}id")
            if child.get(f"{{{_TTS_NS}}}ruby") == "container":
                ruby_leaves: list[ET.Element] = []
                for sub in child.iter(f"{{{_TTML_NS}}}span"):
                    if sub.get(f"{{{_TTS_NS}}}ruby") == "text":
                        r_oid = sub.get(f"{{{_STUDIO_NS}}}id") or sub.get("{http://www.w3.org/XML/1998/namespace}id")
                        ruby_leaves.append(sub)
                        leaves.append(("timed", sub, r_oid))
                word_containers.append((child, ruby_leaves))
            else:
                txt = child.text or ""
                if _is_space_only(txt):
                    # Rule: word-separating spaces stay untimed
                    child.attrib.pop("begin", None)
                    child.attrib.pop("end", None)
                    leaves.append(("space", child, None))
                elif _is_punct_only(txt):
                    leaves.append(("punct", child, oid))
                else:
                    leaves.append(("timed", child, oid))

        # Assign fused ms to timed leaves
        timed_entries: list[tuple[int, ET.Element, list[int]]] = []
        for idx, (kind, elem, oid) in enumerate(leaves):
            if kind == "timed" and oid and oid in ms_map:
                timed_entries.append((idx, elem, ms_map[oid]))

        # Rule 1 (RULES.md): Close positive gaps strictly < 100 ms between consecutive timed leaves
        # (unless separated by a punctuation token that needs the gap)
        for i in range(len(timed_entries) - 1):
            idx_a, _, span_a = timed_entries[i]
            idx_b, _, span_b = timed_entries[i + 1]
            has_punct_between = any(leaves[k][0] == "punct" for k in range(idx_a + 1, idx_b))
            gap = span_b[0] - span_a[1]
            if 0 < gap < 100 and not has_punct_between:
                span_a[1] = span_b[0]
            elif gap < 0 and span_b[0] > span_a[0]:
                span_a[1] = span_b[0]

        # Measure raw ultra-short / collapsed-line anomaly signal BEFORE smoothing/flooring
        raw_durs = [span[1] - span[0] for _, _, span in timed_entries]
        total_non_punct += len(raw_durs)
        ultra_short_35 += sum(1 for d in raw_durs if d <= 35)
        raw_short45 = sum(1 for d in raw_durs if d <= 45)
        is_collapsed_line = False
        if len(raw_durs) >= 4:
            max_run = cur = 0
            for d in raw_durs:
                if d <= 45:
                    cur += 1
                    if cur > max_run:
                        max_run = cur
                else:
                    cur = 0
            avg_d = sum(raw_durs) / len(raw_durs)
            short_frac = raw_short45 / len(raw_durs)
            if max_run >= 4 or avg_d < 65 or short_frac >= 0.5:
                is_collapsed_line = True
                collapsed_lines.append(p_idx + 1)

        # Rule 1b (Phase 4 P2): Hard floor to eliminate ultra-short non-punctuation units across ALL lines
        if min_unit_ms > 0 and timed_entries:
            _enforce_min_unit_duration(
                leaves,
                timed_entries,
                min_ms=min_unit_ms,
                prev_line_end_ms=prev_line_end_ms,
                next_line_begin_ms=next_line_begin_ms,
                game_notes=game_notes,
            )

        # Write timed leaves
        timed_by_idx = {idx: span for idx, _, span in timed_entries}
        for idx, elem, span in timed_entries:
            elem.set("begin", _ms_to_clock(span[0]))
            elem.set("end", _ms_to_clock(span[1]))

        # Rule 2 (RULES.md): Independent merged punctuation with non-zero positive duration
        # Never extend line-start/line-end punctuation into adjacent lines!
        for idx, (kind, elem, _) in enumerate(leaves):
            if kind != "punct":
                continue
            prev_idx = next((k for k in range(idx - 1, -1, -1) if k in timed_by_idx), None)
            next_idx = next((k for k in range(idx + 1, len(leaves)) if k in timed_by_idx), None)

            if prev_idx is not None and next_idx is not None:
                ps = timed_by_idx[prev_idx]
                ns = timed_by_idx[next_idx]
                gap = ns[0] - ps[1]
                if gap >= 12:
                    p_begin, p_end = ps[1], min(ns[0], ps[1] + 200)
                else:
                    mid = ps[1]
                    safe_floor = max(min_unit_ms, 35)
                    left_room = max(0, (ps[1] - ps[0]) - safe_floor)
                    right_room = max(0, (ns[1] - ns[0]) - safe_floor)
                    take_l = min(7, left_room)
                    take_r = min(14 - take_l, right_room)
                    if take_l + take_r < 10:
                        take_l = min(6, max(0, (ps[1] - ps[0]) - 25))
                        take_r = min(12 - take_l, max(0, (ns[1] - ns[0]) - 25))
                    p_begin = mid - take_l
                    p_end = max(p_begin + 1, mid + take_r)
                    ps[1] = p_begin
                    ns[0] = p_end
                    leaves[prev_idx][1].set("end", _ms_to_clock(ps[1]))
                    leaves[next_idx][1].set("begin", _ms_to_clock(ns[0]))
            elif prev_idx is not None:
                # Line-end punctuation: check gap to next_line_begin_ms; never overlap next line!
                ps = timed_by_idx[prev_idx]
                avail_after = (next_line_begin_ms - ps[1]) if next_line_begin_ms is not None else 15
                if avail_after >= 10:
                    p_begin = ps[1]
                    p_end = ps[1] + min(15, avail_after)
                else:
                    # Treat as no gap: carve ~14ms from end of last syllable while keeping >= min_unit_ms
                    safe_floor = max(min_unit_ms, 25)
                    carve = min(14, max(1, (ps[1] - ps[0]) - safe_floor))
                    p_begin = ps[1] - carve
                    p_end = ps[1]
                    ps[1] = p_begin
                    leaves[prev_idx][1].set("end", _ms_to_clock(ps[1]))
            elif next_idx is not None:
                # Line-start punctuation: check gap from prev_line_end_ms; never overlap prev line!
                ns = timed_by_idx[next_idx]
                avail_before = (ns[0] - prev_line_end_ms) if prev_line_end_ms is not None else 15
                if avail_before >= 10:
                    p_end = ns[0]
                    p_begin = max(0, ns[0] - min(15, avail_before))
                else:
                    safe_floor = max(min_unit_ms, 25)
                    carve = min(14, max(1, (ns[1] - ns[0]) - safe_floor))
                    p_begin = ns[0]
                    p_end = ns[0] + carve
                    ns[0] = p_end
                    leaves[next_idx][1].set("begin", _ms_to_clock(ns[0]))
            else:
                p_begin, p_end = 0, 15

            if p_end <= p_begin:
                p_end = p_begin + 1
            elem.set("begin", _ms_to_clock(p_begin))
            elem.set("end", _ms_to_clock(p_end))

        # Rule 3 (RULES.md): Enforce strict intra-line monotonicity (prev.end <= curr.begin < curr.end)
        def _c2ms(c: str) -> int:
            parts = c.split(":")
            if len(parts) == 3:
                return round((int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])) * 1000)
            return round((int(parts[0]) * 60 + float(parts[1])) * 1000)

        prev_end_ms = 0
        for kind, elem, _ in leaves:
            if kind == "space":
                continue
            b_s, e_s = elem.get("begin"), elem.get("end")
            if not b_s or not e_s:
                continue
            b_ms, e_ms = _c2ms(b_s), _c2ms(e_s)
            if b_ms < prev_end_ms:
                b_ms = prev_end_ms
            if e_ms <= b_ms:
                e_ms = b_ms + 1
            elem.set("begin", _ms_to_clock(b_ms))
            elem.set("end", _ms_to_clock(e_ms))
            if kind == "timed":
                d_final = e_ms - b_ms
                if d_final < 25:
                    exported_lt25 += 1
                if d_final < 45:
                    exported_lt45 += 1
            prev_end_ms = e_ms

        # Roll up ruby container envelopes from updated leaf timings
        for container, ruby_leaves in word_containers:
            begins = [_c2ms(rl.get("begin")) for rl in ruby_leaves if rl.get("begin")]
            ends = [_c2ms(rl.get("end")) for rl in ruby_leaves if rl.get("end")]
            if begins and ends:
                container.set("begin", _ms_to_clock(min(begins)))
                container.set("end", _ms_to_clock(max(ends)))

        # Roll up <p> line envelope from all timed main children
        all_b: list[int] = []
        all_e: list[int] = []
        for kind, elem, _ in leaves:
            if kind == "space":
                continue
            b_s, e_s = elem.get("begin"), elem.get("end")
            if b_s and e_s:
                all_b.append(_c2ms(b_s))
                all_e.append(_c2ms(e_s))
        p_lid = p.get("{http://www.w3.org/XML/1998/namespace}id")
        is_bg_only_p = not timed_entries and any(
            (ch.get(f"{{{_TTM_NS}}}role") or "") == "x-bg" for ch in list(p) if ch.tag == f"{{{_TTML_NS}}}span"
        )
        if all_b and all_e:
            p_b, p_e = min(all_b), max(all_e)
            p.set("begin", _ms_to_clock(p_b))
            p.set("end", _ms_to_clock(p_e))
            line_begins_ms.append(p_b)
        else:
            p_b, p_e = None, None
            line_begins_ms.append(None)
        main_line_infos.append({
            "p_num": p_idx + 1,
            "line_id": p_lid,
            "is_bg": is_bg_only_p,
            "begin_ms": p_b,
            "end_ms": p_e,
            "collapsed": is_collapsed_line,
            "short45": raw_short45,
        })

        # Rule 4 (RULES.md): Insert untimed separating space between adjacent CJK and Western spans
        cur_children = list(p)
        inserts: list[int] = []
        for ci in range(len(cur_children) - 1):
            a_el, b_el = cur_children[ci], cur_children[ci + 1]
            if a_el.tag != f"{{{_TTML_NS}}}span" or b_el.tag != f"{{{_TTML_NS}}}span":
                continue
            if (a_el.get(f"{{{_TTM_NS}}}role") or "") in {"x-bg", "x-translation", "x-roman"}:
                continue
            if (b_el.get(f"{{{_TTM_NS}}}role") or "") in {"x-bg", "x-translation", "x-roman"}:
                continue
            if _needs_cjk_west_space(_elem_base_text(a_el), _elem_base_text(b_el)):
                inserts.append(ci + 1)
        for offset, pos in enumerate(inserts):
            sp_el = ET.Element(f"{{{_TTML_NS}}}span")
            sp_el.text = " "
            p.insert(pos + offset, sp_el)

    # Strip Studio internal draft attributes
    for elem in root.iter():
        for k in list(elem.attrib):
            if k.startswith(f"{{{_STUDIO_NS}}}"):
                del elem.attrib[k]

    post_metrics = {
        "ultra_short_35": ultra_short_35,
        "ultra_short_ratio": round(ultra_short_35 / max(1, total_non_punct), 4),
        "exported_lt25": exported_lt25,
        "exported_lt45": exported_lt45,
        "collapsed_lines": collapsed_lines,
        "line_begins_ms": line_begins_ms,
        "main_line_infos": main_line_infos,
    }
    return ET.tostring(root, encoding="unicode", xml_declaration=False) + "\n", post_metrics


def stage3_fuse_and_export(
    lyrics_archive: Path,
    job_dir: Path,
    models_root: Path,
    song_ids: list[str] | None = None,
) -> dict[str, Any]:
    from lazulite.models.audio import VocalSegment
    from server.alignment_fusion import combine
    from server.alignment_models import model_snapshot, reading_options
    from server.alignment_projection import build_alignment_projection
    from lyric_batch.scan import load_index, update_tracks

    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
    if song_ids:
        want = set(song_ids)
        manifest = [m for m in manifest if m["song_id"] in want]

    prep_dir = job_dir / "prep"
    cache_dir = job_dir / "vocals_cache"
    preds_root = job_dir / "preds"
    diag_dir = job_dir / "align_diag"
    diag_dir.mkdir(parents=True, exist_ok=True)

    primary_meta = model_snapshot(models_root / DEFAULT_MODELS[0][1])
    base_params = {"normalize_input": True, "convert_particles": True, "strip_tone_digits": False}
    primary_reading = reading_options(base_params, primary_meta)

    index_path = lyrics_archive / "index.json"
    idx_data = load_index(index_path)
    tracks = idx_data.setdefault("tracks", {})
    updates = {}

    summary = {"exported": 0, "tiers": {}, "errors": []}

    for m in manifest:
        sid = m["song_id"]
        rel = m["rel_path"]
        prep_file = prep_dir / f"{sid}_snapshot.json"
        if not prep_file.is_file():
            continue
        try:
            prep_obj = json.loads(prep_file.read_text(encoding="utf-8"))
            snapshot = prep_obj["snapshot"]
            seg_meta = json.loads((cache_dir / f"{sid}_segments.json").read_text(encoding="utf-8"))
            dur_s = seg_meta["duration_ms"] / 1000.0
            segments = tuple(
                VocalSegment(
                    s["id"], None,
                    max(0.0, s["beginMs"] / 1000.0), min(s["endMs"] / 1000.0, dur_s),
                    max(0.0, s["beginMs"] / 1000.0), min(s["endMs"] / 1000.0, dur_s),
                    None, None,
                )
                for s in seg_meta["segments"]
                if s["beginMs"] < s["endMs"]
            )

            segments = _merge_touching_segments(segments)
            from .game_notes import load_game_notes
            g_notes = load_game_notes(job_dir / "game_notes", sid)

            predictions: dict[str, dict[str, Any]] = {}
            for model_key, _ in DEFAULT_MODELS:
                pf = preds_root / model_key / f"{sid}.json"
                if pf.is_file():
                    predictions[model_key] = json.loads(pf.read_text(encoding="utf-8"))["timings"]

            primary_proj = build_alignment_projection(
                snapshot, False, model=primary_meta, line_role="main", **primary_reading
            )
            fused_timings, review = combine(snapshot, primary_proj, predictions, segments, notes=g_notes)

            # Inspect review items: distinguish single-model outlier (rejected by 2 inliers) vs true risk
            total_units = max(len(fused_timings), 1)
            gt150 = 0
            gt300 = 0
            true_risk_300 = 0  # all-3 disagree, 2-only disagree (>300ms), or unresolved
            single_outlier_300 = 0
            unresolved = 0
            for item in review:
                reasons = [str(r) for r in (item.get("reasons") or [])]
                is_unres = any("unresolved" in r or "forced_1ms" in r for r in reasons)
                if is_unres:
                    unresolved += 1
                cands = item.get("candidates_ms") or {}
                valid = {k: v for k, v in cands.items() if isinstance(v, (list, tuple)) and len(v) == 2}
                starts = {k: int(v[0]) for k, v in valid.items()}
                ends = {k: int(v[1]) for k, v in valid.items()}
                sp_s = (max(starts.values()) - min(starts.values())) if len(starts) >= 2 else 0
                sp_e = (max(ends.values()) - min(ends.values())) if len(ends) >= 2 else 0
                spread = max(sp_s, sp_e)
                if spread > 150:
                    gt150 += 1
                if spread > 300:
                    gt300 += 1
                    if len(valid) == 3:
                        ep = starts if sp_s >= sp_e else ends
                        ks = list(ep.keys())
                        close_pairs = [
                            (ks[i], ks[j])
                            for i in range(3)
                            for j in range(i + 1, 3)
                            if abs(ep[ks[i]] - ep[ks[j]]) <= 150
                        ]
                        if len(close_pairs) >= 1:
                            single_outlier_300 += 1
                        else:
                            true_risk_300 += 1
                    else:
                        true_risk_300 += 1

            phon_file = preds_root / "phonetics" / f"{sid}.json"
            phon_data = json.loads(phon_file.read_text(encoding="utf-8")) if phon_file.is_file() else {}
            phon_anom = len(phon_data.get("low_conf_lines") or [])

            draft_ttml = (snapshot.get("lyrics") or {}).get("draftTtml") or ""
            ttml_out, post_m = _apply_timings_and_rules_to_ttml(draft_ttml, fused_timings, game_notes=g_notes)

            # LRC relative drift & non-Japanese detection from cleaned_songs (fixed bg-line alignment!)
            cleaned_file = job_dir / "cleaned_songs" / f"{sid}.json"
            c_lines: list[dict[str, Any]] = []
            lrc_drift_lines = 0
            non_japanese = False
            rescued_blocks: list[dict[str, Any]] = []
            if cleaned_file.is_file():
                c_obj = json.loads(cleaned_file.read_text(encoding="utf-8"))
                c_lines = c_obj.get("lines") or []
                all_txt = "".join(str(l.get("text") or "") for l in c_lines)
                kana_cnt = len(re.findall(r"[\u3040-\u30ff]", all_txt))
                if kana_cnt < 10:
                    non_japanese = True

                # Try LRC-windowed local re-alignment on collapsed/drifted Japanese songs
                if not non_japanese and (post_m["collapsed_lines"] or True):
                    # Compute initial drift first using bg-filtered main lines
                    src_map = prep_obj.get("source_lines") or {}
                    c_by_num = {i: cl for i, cl in enumerate(c_lines, 1)}
                    non_bg_c = [l for l in c_lines if not l.get("bg")]
                    def _calc_drift(pm: dict[str, Any]) -> int:
                        s_diffs: list[int] = []
                        nb_idx = 0
                        for info in pm.get("main_line_infos") or []:
                            if info["is_bg"]:
                                continue
                            lid = info["line_id"]
                            cl = c_by_num.get(src_map[lid]["line_number"]) if (lid and lid in src_map) else (non_bg_c[nb_idx] if nb_idx < len(non_bg_c) else None)
                            nb_idx += 1
                            pb = info["begin_ms"]
                            rb = _parse_lrc_ms(cl.get("time")) if cl else None
                            if pb is not None and rb is not None:
                                s_diffs.append(pb - rb)
                        if not s_diffs:
                            return 0
                        med = sorted(s_diffs)[len(s_diffs) // 2]
                        return sum(1 for d in s_diffs if abs(d - med) >= 2500)

                    lrc_drift_lines = _calc_drift(post_m)
                    if post_m["collapsed_lines"] or lrc_drift_lines > 0:
                        fused_timings, rescued_blocks = _rescue_collapsed_blocks(
                            sid=sid,
                            snapshot=snapshot,
                            prep_obj=prep_obj,
                            cleaned_lines=c_lines,
                            fused_timings=fused_timings,
                            post_m=post_m,
                            segments=segments,
                            notes=g_notes,
                            job_dir=job_dir,
                            models_root=models_root,
                        )
                        if rescued_blocks:
                            ttml_out, post_m = _apply_timings_and_rules_to_ttml(draft_ttml, fused_timings, game_notes=g_notes)
                            lrc_drift_lines = _calc_drift(post_m)

            pre_tier = prep_obj.get("pre_tier")
            has_bg = bool(prep_obj.get("has_bg"))
            guessed_cnt = len(prep_obj.get("guessed_readings") or [])
            unannot_cnt = len(prep_obj.get("unannotated_kanji") or [])
            ratio_true_risk = (true_risk_300 + unresolved) / total_units
            ratio_150 = (gt150 + unresolved) / total_units
            collapsed_cnt = len(post_m["collapsed_lines"])
            ultra_short_ratio = float(post_m["ultra_short_ratio"])

            # Do not blindly hard-lock clean multi_overlap songs (e.g. unison chorus) into T3
            overlap_degraded = pre_tier == "multi_overlap" and (
                ratio_true_risk > 0.06 or collapsed_cnt >= 2 or lrc_drift_lines >= 3
            )
            if (
                overlap_degraded
                or non_japanese
                or ratio_true_risk > 0.15
                or collapsed_cnt >= 5
                or ultra_short_ratio >= 0.08
                or lrc_drift_lines >= 6
            ):
                tier_final, new_status = "T3", "degraded_t3"
            elif has_bg or collapsed_cnt >= 2 or ultra_short_ratio >= 0.05 or lrc_drift_lines >= 2:
                tier_final, new_status = "T2", "aligned_t2_pending_bg" if has_bg else "aligned_t2_anomaly"
            elif (
                unannot_cnt == 0
                and guessed_cnt == 0
                and ratio_true_risk <= 0.02
                and unresolved == 0
                and ratio_150 <= 0.12
                and phon_anom == 0
                and collapsed_cnt == 0
                and ultra_short_ratio < 0.03
                and lrc_drift_lines == 0
            ):
                tier_final, new_status = "T0", "aligned_t0"
            else:
                tier_final, new_status = "T1", "aligned_t1_pending_refine"

            mirrored_rel = os.path.splitext(rel)[0] + ".ttml"
            out_ttml_path = lyrics_archive / mirrored_rel
            out_ttml_path.parent.mkdir(parents=True, exist_ok=True)
            out_ttml_path.write_text(ttml_out, encoding="utf-8")

            drift_only_anomaly = bool(
                lrc_drift_lines >= 2
                and collapsed_cnt == 0
                and post_m["exported_lt25"] == 0
                and ultra_short_ratio < 0.05
                and ratio_true_risk <= 0.06
            )
            metrics = {
                "readings_applied": prep_obj.get("readings_applied", 0),
                "gikun_overrides": prep_obj.get("gikun_overrides", 0),
                "guessed_readings": guessed_cnt,
                "unannotated_kanji": unannot_cnt,
                "total_units": total_units,
                "review_items": len(review),
                "gt150_ms": gt150,
                "gt300_ms": gt300,
                "single_outlier_300": single_outlier_300,
                "true_risk_300": true_risk_300,
                "unresolved_gaps": unresolved,
                "phonetic_low_conf_lines": phon_anom,
                "ultra_short_35": post_m["ultra_short_35"],
                "ultra_short_ratio": ultra_short_ratio,
                "exported_lt25": post_m["exported_lt25"],
                "exported_lt45": post_m["exported_lt45"],
                "collapsed_lines": post_m["collapsed_lines"],
                "rescued_blocks": rescued_blocks,
                "lrc_drift_lines": lrc_drift_lines,
                "drift_only_anomaly": drift_only_anomaly,
                "non_japanese": non_japanese,
                "has_bg": has_bg,
                "used_game_notes": bool(g_notes),
            }
            (diag_dir / f"{sid}_diag.json").write_text(
                json.dumps(
                    {
                        "song_id": sid,
                        "rel_path": rel,
                        "title": prep_obj.get("title"),
                        "pre_tier": pre_tier,
                        "tier_final": tier_final,
                        "source_digest": prep_obj.get("source_digest"),
                        "status": new_status,
                        "archive_path": mirrored_rel,
                        "metrics": metrics,
                        "review": review,
                        "phonetics": phon_data,
                    },
                    ensure_ascii=False,
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )

            if rel in tracks:
                tracks[rel]["tier_final"] = tier_final
                tracks[rel]["status"] = new_status
                tracks[rel]["archive_path"] = mirrored_rel
                tracks[rel]["metrics"] = metrics
                updates[rel] = {k: tracks[rel][k] for k in ("tier_final", "status", "archive_path", "metrics")}

            summary["exported"] += 1
            summary["tiers"][tier_final] = summary["tiers"].get(tier_final, 0) + 1
        except Exception as exc:
            summary["errors"].append({"song_id": sid, "rel_path": rel, "error": f"{type(exc).__name__}: {exc}"})

    update_tracks(index_path, updates)
    print("[Stage 3] Summary:", json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Resident-GPU staged batch alignment")
    p.add_argument("--music-source", required=True)
    p.add_argument("--lyrics-archive", required=True)
    p.add_argument("--job-dir", required=True)
    p.add_argument("--models-root", required=True)
    p.add_argument("--bs-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--stages", nargs="+", default=["1", "2", "3"])
    p.add_argument("--song-ids", nargs="*", default=None)
    p.add_argument("--vocals-cache-dir", default=None)
    p.add_argument("--acoustic-cache", action="store_true", help="Use lossless segmented acoustic cache in job directory")
    p.add_argument("--acoustic-cache-dir", default=None, help="Explicit directory (e.g. /dev/shm/...) for segmented acoustic cache")
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)

    ms = Path(args.music_source).resolve()
    la = Path(args.lyrics_archive).resolve()
    jd = Path(args.job_dir).resolve()
    mr = Path(args.models_root).resolve()
    bd = Path(args.bs_dir).resolve()
    vc = Path(args.vocals_cache_dir).resolve() if args.vocals_cache_dir else None

    if "1" in args.stages:
        stage1_separate_vocals(ms, jd, bd, song_ids=args.song_ids, device=args.device)
    cache = (
        Path(args.acoustic_cache_dir).resolve()
        if args.acoustic_cache_dir
        else (jd / "acoustics" if args.acoustic_cache or "acoustics" in args.stages else None)
    )
    if "acoustics" in args.stages:
        stage2_align_models(jd, mr, song_ids=args.song_ids, device=args.device, vocals_cache_dir=vc,
                            acoustic_cache_dir=cache, acoustics_only=True)
    if "2" in args.stages:
        stage2_align_models(jd, mr, song_ids=args.song_ids, device=args.device, vocals_cache_dir=vc,
                            force=args.force, acoustic_cache_dir=cache)
    if "3" in args.stages:
        stage3_fuse_and_export(la, jd, mr, song_ids=args.song_ids)


if __name__ == "__main__":
    main()
