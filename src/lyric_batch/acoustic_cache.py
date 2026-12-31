"""Lossless cache of Lazulite's segmented Japanese acoustic inference."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from lazulite.alignment.japanese.stages import AcousticResult, FrameMap
from lazulite.audio.concat import ConcatMap, Piece


def cache_key(audio: Path, segments: dict, model: dict, device: str) -> str:
    # model_snapshot includes the backend version, vocabulary, frame parameters
    # and resolved path, size and mtime_ns of all model files.
    with audio.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256")
    config = dict(
        version=1,
        segments=segments,
        model=model,
        device=device,
        include_activity=False,
        separation="bs-karaoke",
    )
    digest.update(json.dumps(config, sort_keys=True).encode())
    return digest.hexdigest()


def save(path: Path, key: str, value: AcousticResult) -> None:
    arrays = {"log_probabilities": value.log_probabilities}
    if value.rest is not None:
        arrays["rest"] = value.rest
    if value.timing_evidence is not None:
        arrays.update(
            {"timing_" + name: arr for name, arr in value.timing_evidence.items()}
        )
    meta = dict(
        key=key,
        frames=asdict(value.frames),
        mapping=asdict(value.mapping),
        vocabulary=value.vocabulary,
        blank_id=value.blank_id,
        original_duration=value.original_duration,
        description=value.description,
        special_tokens=value.special_tokens,
        timing_evidence=None
        if value.timing_evidence is None
        else list(value.timing_evidence),
        input_resources=value.input_resources,
        timing_segments=value.timing_segments,
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            np.savez(stream, metadata=json.dumps(meta), **arrays)
            stream.flush()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def load(path: Path, key: str) -> AcousticResult | None:
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(data["metadata"].item())
            if meta.pop("key") != key:
                return None
            meta["frames"] = FrameMap(**meta["frames"])
            mapping = meta["mapping"]
            mapping["pieces"] = tuple(Piece(**p) for p in mapping["pieces"])
            meta["mapping"] = ConcatMap(**mapping)
            meta["special_tokens"] = tuple(meta["special_tokens"])
            meta["timing_segments"] = tuple(map(tuple, meta["timing_segments"]))
            if meta["timing_evidence"] is not None:
                meta["timing_evidence"] = {
                    name: data["timing_" + name] for name in meta["timing_evidence"]
                }
            return AcousticResult(
                log_probabilities=data["log_probabilities"],
                rest=data.get("rest"),
                **meta,
            )
    except (OSError, BadZipFile, EOFError, KeyError, ValueError, TypeError):
        return None
