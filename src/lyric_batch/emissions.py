#!/usr/bin/env python3
"""Extract RomajiASR-v1.0.0 full-song emissions following vocal_routes.json."""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import soundfile as sf
import torch

from lazulite.alignment.japanese.backend import open_backend
from lazulite.alignment.japanese.phonetics import save_emissions_cache
from lazulite.alignment.japanese.run import compute_acoustics
from lazulite.audio.preparation import prepare_existing_vocals
from lazulite.models.audio import AudioBuffer, VocalAnalysis, VocalSegment

def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Cache full-track RomajiASR emissions for the selected vocals")
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    job = args.job_dir.resolve()
    out = job / "romajiasr_full"
    bs = job / "vocals_cache"
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((job / "manifest.json").read_text(encoding="utf-8"))
    routes = json.loads((job / "vocal_routes.json").read_text(encoding="utf-8")) if (job / "vocal_routes.json").is_file() else {}

    todo = []
    for m in manifest:
        sid = m["song_id"]
        prep_p = job / "prep" / f"{sid}_snapshot.json"
        if not prep_p.is_file():
            continue
        prep = json.loads(prep_p.read_text(encoding="utf-8"))
        if prep.get("is_japanese") is False:
            continue
        route_info = routes.get(sid)
        if route_info and route_info.get("route") != "bs":
            vdir = Path(route_info["exp_dir"]) / "vocals_cache"
            rlabel = route_info["route"]
        else:
            vdir = bs
            rlabel = "bs"
        todo.append((sid, vdir, rlabel))

    print(f"Extracting RomajiASR v1.0.0 emissions for {len(todo)} Japanese tracks", flush=True)
    if not todo:
        return
    backend = open_backend(str(args.model_dir), device=args.device)
    t0 = time.monotonic()
    try:
        for idx, (sid, vdir, rlabel) in enumerate(todo, 1):
            npz_p = out / f"{sid}.npz"
            route_p = out / f"{sid}.route"
            audio_p = vdir / f"{sid}.flac"
            seg_p = vdir / f"{sid}_segments.json"
            if npz_p.is_file() and route_p.is_file() and route_p.read_text().strip() == str(audio_p):
                continue

            samples, sr = sf.read(str(audio_p), dtype="float32", always_2d=True)
            audio = AudioBuffer(samples.T, sr, sid)
            seg_meta = json.loads(seg_p.read_text(encoding="utf-8"))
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
                separation=rlabel,
            )
            acoustic = compute_acoustics(prepared, backend=backend, include_activity=False)
            save_emissions_cache(npz_p, acoustic)
            route_p.write_text(f"{audio_p}\n", encoding="utf-8")
            if idx == 1 or idx % 15 == 0 or idx == len(todo):
                print(f"  [{idx}/{len(todo)}] {sid} ({rlabel})", flush=True)
    finally:
        backend.close()
        del backend
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"Done {len(todo)} tracks in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
