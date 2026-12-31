"""Batch timed Japanese romanization generation reusing Studio's official MCP tool."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from .studio_client import StudioClient

_TTML_NS = "http://www.w3.org/ns/ttml"
_TTM_NS = "http://www.w3.org/ns/ttml#metadata"


def merge_romanization(original: str, exported: str) -> str:
    """Keep original lyrics, timing, translations and backgrounds intact."""
    from .line_split import _serialize_unprefixed_ttml, _ITUNES_NS, _XML_ID

    root = ET.fromstring(original)
    it = "{" + _ITUNES_NS + "}"
    meta = root.find(f".//{it}iTunesMetadata")
    if meta is None:
        meta = ET.SubElement(root.find(f".//{{{_TTML_NS}}}metadata"), it + "iTunesMetadata")
    tracks = ET.fromstring(exported).findall(f".//{it}transliterations")
    if len(tracks) != 1:
        raise ValueError("Expected one transliterations container from Studio")
    ids = {ref for el in root.iter() for ref in (el.get(_XML_ID), el.get(it + "key")) if ref}
    for element in tracks[0].iter():
        if element.get("for") and element.get("for") not in ids:
            raise ValueError(f"Unknown transliteration reference: {element.get('for')}")
    for old in meta.findall(it + "transliterations"):
        meta.remove(old)
    meta.append(tracks[0])
    return _serialize_unprefixed_ttml(root) + "\n"


def _has_untimed_background(ttml_text: str) -> bool:
    """Return True if any x-bg span contains non-whitespace units without timing."""
    root = ET.fromstring(ttml_text)
    for bg in root.iter(f"{{{_TTML_NS}}}span"):
        if bg.get(f"{{{_TTM_NS}}}role") != "x-bg":
            continue
        for child in list(bg):
            if not "".join(child.itertext()).strip():
                continue
            has_timing = child.get("begin") is not None or any(
                sub.get("begin") is not None for sub in child.iter(f"{{{_TTML_NS}}}span")
            )
            if not has_timing:
                return True
    return False


def generate_romanization_batch(
    *,
    studio_root: Path,
    job_dir: Path,
    lyrics_archive: Path,
    song_ids: list[str] | None = None,
    kind: str = "timed",
    language: str = "ja-Latn",
    convert_particles: bool = True,
    include_background: bool = True,
    studio_port: int = 18004,
    mcp_port: int = 18178,
) -> dict[str, Any]:
    """Generate canonical Studio timed romanization tracks for all Japanese TTMLs in lyrics_archive.

    English words are left out per Studio's default romanization-generation behavior (missingKana).
    """
    from server.publish import serialize_output_ttml, validate_output_ttml

    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
    if song_ids:
        want = set(song_ids)
        manifest = [m for m in manifest if m["song_id"] in want]

    data_dir = job_dir / "studio-roman-tmp"
    data_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, STUDIO_PASSWORD="batch", STUDIO_DATA_DIR=str(data_dir))
    studio_url = f"http://127.0.0.1:{studio_port}"
    mcp_url = f"http://127.0.0.1:{mcp_port}/mcp"

    t0 = time.monotonic()
    processed = 0
    skipped_non_jp = 0
    errors: list[dict[str, str]] = []

    with ExitStack() as stack:
        for name, port, cmd in [
            (
                "studio-roman",
                studio_port,
                [sys.executable, "-m", "uvicorn", "server.app:create_app", "--factory", "--log-level", "warning"],
            ),
            (
                "mcp-roman",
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

        client = StudioClient(studio_url=studio_url, mcp_url=mcp_url, password="batch")
        try:
            for m in manifest:
                sid = m["song_id"]
                diag_file = job_dir / "align_diag" / f"{sid}_diag.json"
                if not diag_file.is_file():
                    continue
                diag = json.loads(diag_file.read_text(encoding="utf-8"))
                if diag.get("metrics", {}).get("non_japanese"):
                    skipped_non_jp += 1
                    continue
                ttml_path = lyrics_archive / diag["archive_path"]
                if not ttml_path.is_file():
                    continue

                pid = None
                try:
                    proj = client.http.post(f"{studio_url}/api/v1/projects", json={"name": f"roman-{sid}"})
                    proj.raise_for_status()
                    pid = proj.json()["id"]
                    ttml_text = ttml_path.read_text(encoding="utf-8")
                    use_bg = include_background and (kind != "timed" or not _has_untimed_background(ttml_text))
                    client.call_tool(
                        "import_lyrics",
                        {
                            "project_id": pid,
                            "content": ttml_text,
                            "format": "ttml",
                            "mode": "replace_all",
                        },
                    )
                    client.call_tool(
                        "generate_romanization",
                        {
                            "project_id": pid,
                            "kind": kind,
                            "language": language,
                            "convert_particles": convert_particles,
                            "include_background": use_bg,
                            "default_conflict_policy": "replace",
                            "dry_run": False,
                        },
                    )
                    doc = client.get_document(pid)["document"]
                    exported = serialize_output_ttml(doc).decode("utf-8")
                    merged = merge_romanization(ttml_text, exported)
                    validate_output_ttml(merged, xml=True)
                    ttml_path.write_text(merged, encoding="utf-8")
                    processed += 1
                except Exception as exc:
                    errors.append({"song_id": sid, "error": f"{type(exc).__name__}: {exc}"})
                finally:
                    if pid:
                        try:
                            client.delete_project(pid)
                        except Exception:
                            pass
        finally:
            client.close()

    return {
        "processed": processed,
        "skipped_non_jp": skipped_non_jp,
        "errors": errors,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="Batch generate Studio timed romanization tracks")
    ap.add_argument("--studio-root", required=True)
    ap.add_argument("--job-dir", required=True)
    ap.add_argument("--lyrics-archive", required=True)
    ap.add_argument("--song-ids", nargs="*", default=None)
    ap.add_argument("--kind", default="timed", choices=["timed", "plain"])
    a = ap.parse_args(argv)
    res = generate_romanization_batch(
        studio_root=Path(a.studio_root).resolve(),
        job_dir=Path(a.job_dir).resolve(),
        lyrics_archive=Path(a.lyrics_archive).resolve(),
        song_ids=a.song_ids,
        kind=a.kind,
    )
    print(json.dumps(res, ensure_ascii=False), flush=True)

    if res["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
