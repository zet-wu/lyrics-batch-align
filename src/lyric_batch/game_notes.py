"""Resident-GPU GAME note transcription cache for batch alignment."""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import soundfile as sf
import torch


def load_game_notes(game_dir: Path, song_id: str) -> list[dict[str, Any]] | None:
    path = game_dir / f"{song_id}.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    notes = data.get("notes")
    return notes if isinstance(notes, list) else None


def run_game_batch(
    job_dir: Path,
    game_model_dir: Path,
    *,
    vocals_cache_dir: Path | None = None,
    song_ids: list[str] | None = None,
    device: str = "cuda",
    default_language: str | None = "ja",
    force: bool = False,
) -> dict[str, Any]:
    from lazulite.models.audio import AudioBuffer
    from lazulite.pitch.game.transcribe import load_model, transcribe

    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
    if song_ids:
        want = set(song_ids)
        manifest = [m for m in manifest if m["song_id"] in want]

    cache_dir = vocals_cache_dir or (job_dir / "vocals_cache")
    out_dir = job_dir / "game_notes"
    out_dir.mkdir(parents=True, exist_ok=True)

    todo = [
        m for m in manifest
        if (cache_dir / f"{m['song_id']}.flac").is_file()
        and (force or not (out_dir / f"{m['song_id']}.json").is_file())
    ]
    print(
        f"[GAME: {game_model_dir.name} device={device}] total={len(manifest)}, todo={len(todo)}, cached={len(manifest) - len(todo)}",
        flush=True,
    )
    if not todo:
        return {"model": game_model_dir.name, "done": 0, "cached": len(manifest), "elapsed_s": 0.0}

    t_load = time.monotonic()
    model, languages = load_model(str(game_model_dir), device)
    print(f"[GAME] Loaded {game_model_dir.name} on {device} in {time.monotonic() - t_load:.2f}s", flush=True)

    t0 = time.monotonic()
    done = 0
    try:
        for idx, m in enumerate(todo, 1):
            sid = m["song_id"]
            t_song = time.monotonic()
            samples, sr = sf.read(str(cache_dir / f"{sid}.flac"), dtype="float32", always_2d=True)
            torch.manual_seed(0)
            lang = default_language
            title = str(m.get("title") or "")
            if m.get("language") in languages:
                lang = m["language"]
            notes = transcribe(AudioBuffer(samples.T, sr), model, languages, language=lang)
            payload = {
                "song_id": sid,
                "model_id": game_model_dir.name,
                "language": lang,
                "note_count": len(notes),
                "notes": [asdict(n) for n in notes],
            }
            tmp = out_dir / f"{sid}.json.tmp"
            tmp.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, out_dir / f"{sid}.json")
            done += 1
            if idx % 10 == 0 or idx == len(todo) or idx == 1:
                print(
                    f"  [GAME {idx}/{len(todo)}] {sid} ({title[:26]}) -> {len(notes)} notes in {time.monotonic() - t_song:.2f}s",
                    flush=True,
                )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    elapsed = round(time.monotonic() - t0, 1)
    print(f"[GAME] Done {done} tracks in {elapsed}s (avg {elapsed / max(1, done):.2f}s/track)", flush=True)
    return {"model": game_model_dir.name, "done": done, "cached": len(manifest) - done, "elapsed_s": elapsed}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Resident-GPU GAME note transcription cache")
    p.add_argument("--job-dir", required=True)
    p.add_argument("--game-model-dir", required=True)
    p.add_argument("--vocals-cache-dir", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--song-ids", nargs="*", default=None)
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    run_game_batch(
        Path(args.job_dir).resolve(),
        Path(args.game_model_dir).resolve(),
        vocals_cache_dir=Path(args.vocals_cache_dir).resolve() if args.vocals_cache_dir else None,
        song_ids=args.song_ids,
        device=args.device,
        force=args.force,
    )


if __name__ == "__main__":
    main()
