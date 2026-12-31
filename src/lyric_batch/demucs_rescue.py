"""Demucs (htdemucs) vocal rescue for BS-Karaoke silence-hole solo bridges and multi-singer chorus T3 songs."""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from lazulite.audio.activity import VocalConfig, analyze_vocals
from lazulite.audio.io import decode_audio
from lazulite.audio.separation import DemucsConfig, DemucsSeparator
from lazulite.models.audio import AudioBuffer

from .game_notes import run_game_batch
from .gpu_batch import stage2_align_models, stage3_fuse_and_export


def _rms_200ms(samples: np.ndarray, sr: int = 44100) -> np.ndarray:
    """Centered 200ms stereo RMS at full sample resolution via O(N) cumsum."""
    n = samples.shape[1]
    win = int(round(0.200 * sr))
    half = win // 2
    power = np.mean(samples.astype(np.float64) ** 2, axis=0)
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(power, out=cs[1:])
    idx = np.arange(n)
    lo = np.maximum(0, idx - half)
    hi = np.minimum(n, idx - half + win)
    return np.sqrt(np.maximum((cs[hi] - cs[lo]) / np.maximum(hi - lo, 1), 0.0)).astype(np.float32)


def build_hybrid_stem(
    bs: np.ndarray,
    demucs: np.ndarray,
    sr: int = 44100,
    bs_thresh: float = 0.012,
    demucs_thresh: float = 0.012,
    fade_ms: float = 50.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Keep BS lead vocals on normal regions and crossfade to Demucs where BS drops to silence."""
    n = min(bs.shape[1], demucs.shape[1])
    bs_c = bs[:, :n]
    dm_c = demucs[:, :n]
    bs_rms = _rms_200ms(bs_c, sr)
    dm_rms = _rms_200ms(dm_c, sr)
    hole_mask = (bs_rms < bs_thresh) & (dm_rms > demucs_thresh)
    severe = (bs_rms < 0.005) & (dm_rms > demucs_thresh)

    fade_n = max(1, int(round((fade_ms / 1000.0) * sr)))
    alpha = np.convolve(hole_mask.astype(np.float32), np.ones(fade_n, dtype=np.float32) / fade_n, mode="same")
    alpha = np.clip(alpha, 0.0, 1.0)[None, :]
    hybrid = (1.0 - alpha) * bs_c + alpha * dm_c
    stats = {
        "hole_frac": round(float(np.mean(hole_mask)), 4),
        "severe_hole_s": round(float(np.sum(severe)) / sr, 2),
        "bs_rms_in_severe": round(float(np.mean(bs_rms[severe])), 5) if np.any(severe) else None,
        "demucs_rms_in_severe": round(float(np.mean(dm_rms[severe])), 5) if np.any(severe) else None,
    }
    return hybrid, stats


def _save_stem_and_segments(out_cache: Path, sid: str, samples: np.ndarray, sr: int, duration_s: float) -> int:
    peak = float(np.max(np.abs(samples), initial=0.0))
    gain = min(1.0, (1.0 - 2**-15) / peak) if peak > 0 else 1.0
    scaled = (samples * gain).astype(np.float32)
    tmp_flac = out_cache / f"{sid}.flac.tmp"
    sf.write(str(tmp_flac), scaled.T, sr, subtype="PCM_16", format="FLAC")
    os.replace(tmp_flac, out_cache / f"{sid}.flac")

    analysis = analyze_vocals(AudioBuffer(scaled, sr, sid), config=VocalConfig())
    segs = [
        {"id": s.id, "beginMs": round(s.core_start * 1000), "endMs": round(s.core_end * 1000)}
        for s in analysis.segments
    ]
    meta = {
        "song_id": sid,
        "duration_ms": round(duration_s * 1000),
        "sample_rate": sr,
        "segments": segs,
    }
    (out_cache / f"{sid}_segments.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return len(segs)


def _setup_exp_dir(job_dir: Path, exp_dir: Path) -> None:
    exp_dir.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.json", "cleaned_songs", "prep"):
        link = exp_dir / name
        if not link.exists():
            os.symlink(job_dir / name, link)
    for sub in ("vocals_cache", "game_notes", "acoustics", "preds", "align_diag", "archive_stage"):
        (exp_dir / sub).mkdir(parents=True, exist_ok=True)
    idx_src = job_dir / "archive_stage" / "index.json"
    idx_dst = exp_dir / "archive_stage" / "index.json"
    if idx_src.is_file() and not idx_dst.exists():
        shutil.copy2(idx_src, idx_dst)


_TIER_RANK = {"T0": 0, "T1": 1, "T2": 2, "T3": 3}


def should_adopt_rescue(bs_diag: dict[str, Any], dm_diag: dict[str, Any]) -> bool:
    """Adopt Demucs rescue only when tier does not worsen, key defect metrics do not rise, and overall vector improves."""
    r_before = _TIER_RANK.get(str(bs_diag.get("tier_final") or "T3"), 3)
    r_after = _TIER_RANK.get(str(dm_diag.get("tier_final") or "T3"), 3)
    if r_after > r_before:
        return False
    mb = bs_diag.get("metrics") or {}
    md = dm_diag.get("metrics") or {}
    vb = (
        len(mb.get("collapsed_lines") or []),
        int(mb.get("lrc_drift_lines") or 0),
        int(mb.get("exported_lt25") or 0),
        int(mb.get("true_risk_300") or 0) + int(mb.get("unresolved_gaps") or 0),
    )
    vd = (
        len(md.get("collapsed_lines") or []),
        int(md.get("lrc_drift_lines") or 0),
        int(md.get("exported_lt25") or 0),
        int(md.get("true_risk_300") or 0) + int(md.get("unresolved_gaps") or 0),
    )
    if vd[0] > vb[0] or vd[1] > vb[1] or vd[2] > vb[2]:
        return False
    return r_after < r_before or vd < vb


def load_vocal_routes(job_dir: Path) -> dict[str, dict[str, Any]]:
    path = job_dir / "vocal_routes.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_vocal_routes(job_dir: Path, routes: dict[str, dict[str, Any]]) -> None:
    path = job_dir / "vocal_routes.json"
    path.write_text(json.dumps(routes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_demucs_rescue(
    *,
    job_dir: Path,
    music_source: Path,
    models_root: Path,
    game_dir: Path,
    demucs_dir: Path,
    song_ids: list[str],
    mode: str = "auto",
    vocals_cache_dir: Path | None = None,
    device: str = "cuda",
    apply_adopted: bool = False,
) -> dict[str, Any]:
    """Run isolated Demucs (pure or BS+Demucs hybrid) rescue and return before/after metrics.

    mode='auto' chooses 'demucs' for multi-singer chorus tracks (pre_tier starting with 'multi_')
    and 'hybrid' for solo tracks with BS-Karaoke silence dropouts.
    """
    rescue_dir = job_dir / "demucs_rescue"
    bs_cache = vocals_cache_dir or (job_dir / "vocals_cache")
    manifest = {m["song_id"]: m for m in json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))}

    # Assign each song to exp_hybrid or exp_demucs
    groups: dict[str, list[str]] = {"hybrid": [], "demucs": []}
    for sid in song_ids:
        if mode in ("hybrid", "demucs"):
            groups[mode].append(sid)
        else:
            cp = job_dir / "cleaned_songs" / f"{sid}.json"
            pre_tier = json.loads(cp.read_text(encoding="utf-8")).get("pre_tier", "") if cp.is_file() else ""
            groups["demucs" if pre_tier.startswith("multi_") else "hybrid"].append(sid)

    exp_dirs = {k: rescue_dir / f"exp_{k}" for k, v in groups.items() if v}
    for exp_dir in exp_dirs.values():
        _setup_exp_dir(job_dir, exp_dir)

    stem_stats: dict[str, dict[str, Any]] = {}
    need_sep = [
        (lbl, sid)
        for lbl, sids in groups.items()
        for sid in sids
        if not (exp_dirs[lbl] / "vocals_cache" / f"{sid}.flac").is_file()
    ]
    if need_sep:
        sep = DemucsSeparator(DemucsConfig(model_name="htdemucs", device=device, model_repo=str(demucs_dir)))
        try:
            for lbl, sid in need_sep:
                t0 = time.monotonic()
                m = manifest[sid]
                orig = decode_audio(music_source / m["rel_path"], sample_rate=44100, channels=2)
                dm_buf = sep.separate(orig)
                bs_samples, bs_sr = sf.read(str(bs_cache / f"{sid}.flac"), dtype="float32", always_2d=True)
                assert bs_sr == 44100
                hybrid, stats = build_hybrid_stem(bs_samples.T, dm_buf.samples, sr=44100)
                target_stem = dm_buf.samples if lbl == "demucs" else hybrid
                segs = _save_stem_and_segments(exp_dirs[lbl] / "vocals_cache", sid, target_stem, 44100, orig.duration)
                stats.update({"mode": lbl, "elapsed_s": round(time.monotonic() - t0, 1), "segments": segs})
                stem_stats[sid] = stats
                print(f"[Demucs:{lbl}] {sid} ({m['title']}): {stats}", flush=True)
        finally:
            sep.close()
            del sep
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    comparisons: dict[str, Any] = {}
    for lbl, sids in groups.items():
        if not sids:
            continue
        exp_dir = exp_dirs[lbl]
        run_game_batch(exp_dir, game_dir, song_ids=sids, device=device, force=True)
        stage2_align_models(exp_dir, models_root, song_ids=sids, device=device, force=True, acoustic_cache_dir=exp_dir / "acoustics")
        stage3_fuse_and_export(exp_dir / "archive_stage", exp_dir, models_root, song_ids=sids)
        for sid in sids:
            bs_full = json.loads((job_dir / "align_diag" / f"{sid}_diag.json").read_text(encoding="utf-8"))
            dm_full = json.loads((exp_dir / "align_diag" / f"{sid}_diag.json").read_text(encoding="utf-8"))
            d_bs = bs_full.get("metrics", {})
            d_dm = dm_full.get("metrics", {})
            adopt = should_adopt_rescue(bs_full, dm_full)
            comparisons[sid] = {
                "title": manifest[sid]["title"],
                "mode": lbl,
                "adopt": adopt,
                "tier_before": bs_full.get("tier_final"),
                "tier_after": dm_full.get("tier_final"),
                "stem": stem_stats.get(sid),
                "bs": {
                    "collapsed": len(d_bs.get("collapsed_lines", [])),
                    "drift": d_bs.get("lrc_drift_lines"),
                    "u35": d_bs.get("ultra_short_35"),
                    "lt25": d_bs.get("exported_lt25"),
                    "risk300": d_bs.get("true_risk_300"),
                },
                "demucs": {
                    "collapsed": len(d_dm.get("collapsed_lines", [])),
                    "drift": d_dm.get("lrc_drift_lines"),
                    "u35": d_dm.get("ultra_short_35"),
                    "lt25": d_dm.get("exported_lt25"),
                    "risk300": d_dm.get("true_risk_300"),
                },
            }
            if apply_adopted and adopt:
                before_dir = rescue_dir / "before"
                before_dir.mkdir(parents=True, exist_ok=True)
                arch_rel = dm_full.get("archive_path")
                if arch_rel:
                    src_ttml = exp_dir / "archive_stage" / arch_rel
                    dst_ttml = job_dir / "archive_stage" / arch_rel
                    if dst_ttml.is_file() and not (before_dir / f"{sid}.ttml").exists():
                        shutil.copy2(dst_ttml, before_dir / f"{sid}.ttml")
                    dst_ttml.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_ttml, dst_ttml)
                src_diag = exp_dir / "align_diag" / f"{sid}_diag.json"
                dst_diag = job_dir / "align_diag" / f"{sid}_diag.json"
                if dst_diag.is_file() and not (before_dir / f"{sid}_diag.json").exists():
                    shutil.copy2(dst_diag, before_dir / f"{sid}_diag.json")
                shutil.copy2(src_diag, dst_diag)
                routes = load_vocal_routes(job_dir)
                routes[sid] = {"route": lbl, "exp_dir": str(exp_dir)}
                save_vocal_routes(job_dir, routes)
    return comparisons


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Isolated Demucs (pure/hybrid/auto) rescue for BS-dropout T3 songs")
    ap.add_argument("--job-dir", required=True)
    ap.add_argument("--music-source", required=True)
    ap.add_argument("--models-root", required=True)
    ap.add_argument("--game-dir", required=True)
    ap.add_argument("--demucs-dir", required=True)
    ap.add_argument("--song-ids", nargs="+", required=True)
    ap.add_argument("--mode", default="auto", choices=["auto", "hybrid", "demucs"])
    ap.add_argument("--vocals-cache-dir", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--apply", action="store_true", help="Backup and apply strictly improved rescues, updating vocal_routes.json")
    a = ap.parse_args(argv)
    res = run_demucs_rescue(
        job_dir=Path(a.job_dir).resolve(),
        music_source=Path(a.music_source).resolve(),
        models_root=Path(a.models_root).resolve(),
        game_dir=Path(a.game_dir).resolve(),
        demucs_dir=Path(a.demucs_dir).resolve(),
        song_ids=a.song_ids,
        mode=a.mode,
        vocals_cache_dir=Path(a.vocals_cache_dir).resolve() if a.vocals_cache_dir else None,
        device=a.device,
        apply_adopted=a.apply,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
