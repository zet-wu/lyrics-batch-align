"""Batch deterministic alignment via headless Lazulite Studio + acoustic 2nd-stage tiering."""
from __future__ import annotations

import json
import os
import time
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from .scan import load_index, update_tracks
from .studio_client import StudioClient
from .ttml_builder import build_initial_ttml

_TTML_NS = "http://www.w3.org/ns/ttml"
_TTM_NS = "http://www.w3.org/ns/ttml#metadata"
_TTS_NS = "http://www.w3.org/ns/ttml#styling"
_AMLL_NS = "http://www.example.com/ns/amll"
_STUDIO_NS = "urn:lazulite:studio:draft"
_ITUNES_NS = "http://music.apple.com/lyric-ttml-internal"


def _clean_studio_ttml(draft_ttml: str, empty_beats: set[str] | None = None) -> str:
    """Strip Studio internal draft attributes and unwrap untimed whitespace spans."""
    ET.register_namespace("", _TTML_NS)
    ET.register_namespace("ttm", _TTM_NS)
    ET.register_namespace("tts", _TTS_NS)
    ET.register_namespace("amll", _AMLL_NS)
    ET.register_namespace("itunes", _ITUNES_NS)
    root = ET.fromstring(draft_ttml)
    empty_beats = empty_beats or set()

    def _untimed_space(node: ET.Element) -> bool:
        text = node.text or ""
        return (
            bool(text)
            and not list(node)
            and node.get("begin") is None
            and node.get("end") is None
            and all(unicodedata.category(ch) == "Zs" or ch in "\t\r\n\u2028\u2029\ufeff" for ch in text)
        )

    for parent in root.iter():
        is_body = parent.tag == f"{{{_TTML_NS}}}p" or (
            parent.tag == f"{{{_TTML_NS}}}span" and parent.get(f"{{{_TTM_NS}}}role") == "x-bg"
        )
        prev = None
        for child in list(parent):
            if (
                is_body
                and child.tag == f"{{{_TTML_NS}}}span"
                and _untimed_space(child)
                and child.get(f"{{{_TTM_NS}}}agent") is None
                and child.get(f"{{{_TTS_NS}}}ruby") is None
                and child.get(f"{{{_STUDIO_NS}}}id") not in empty_beats
            ):
                txt = (child.text or "") + (child.tail or "")
                if prev is None:
                    parent.text = (parent.text or "") + txt
                else:
                    prev.tail = (prev.tail or "") + txt
                parent.remove(child)
            else:
                prev = child

    for elem in root.iter():
        for k in list(elem.attrib):
            if k.startswith(f"{{{_STUDIO_NS}}}"):
                del elem.attrib[k]

    return ET.tostring(root, encoding="unicode", xml_declaration=False) + "\n"


def _poll_job(client: StudioClient, job_id: str, timeout_s: float = 600.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        st = client.call_tool("get_job_status", {"job_id": job_id})
        state = st.get("status") or st.get("state")
        if state in {"succeeded", "completed"}:
            return st
        if state in {"failed", "cancelled", "error"}:
            raise RuntimeError(f"Job {job_id} ended with {state}: {st}")
        time.sleep(1.0)
    raise TimeoutError(f"Job {job_id} timed out after {timeout_s}s")


def _apply_safe_readings(client: StudioClient, project_id: str) -> int:
    """Analyze Japanese readings with Sudachi+JmdictFurigana and apply non-conflicting suggestions."""
    applied_total = 0
    start_line = 1
    while True:
        res = client.call_tool(
            "analyze_japanese_reading",
            {"project_id": project_id, "start_line": start_line, "limit": 100},
        )
        lines = res.get("lines") or []
        if not lines:
            break

        changes: list[dict[str, Any]] = []
        for line in lines:
            lid = line.get("line_id")
            for rng in line.get("ranges") or []:
                reading = rng.get("reading")
                if not reading:
                    continue
                if rng.get("crosses_word_boundary"):
                    # Apply as merge for jukujikun / cross-word kanji spans
                    word_ids = rng.get("word_ids") or []
                    if word_ids:
                        changes.append({
                            "line_id": lid,
                            "word_ids": word_ids,
                            "reading": reading,
                            "merge": True,
                        })
                else:
                    wid = rng.get("word_id")
                    if wid:
                        changes.append({
                            "line_id": lid,
                            "word_id": wid,
                            "reading": reading,
                        })
        if changes:
            apply_res = client.call_tool(
                "apply_readings",
                {
                    "project_id": project_id,
                    "readings": changes,
                    "overwrite_existing": False,
                },
            )
            applied_total += int(apply_res.get("applied_count", len(changes)))

        if not res.get("has_more"):
            break
        start_line += len(lines)
    return applied_total


def _classify_acoustic_tier(
    pre_tier: str | None,
    has_bg: bool,
    total_units: int,
    gt150_cnt: int,
    gt300_cnt: int,
    unresolved_cnt: int,
    phonetic_anomalies: int,
) -> tuple[str, str]:
    """Return (tier_final, status) from acoustic diagnostics."""
    denom = max(total_units, 1)
    ratio_300 = (gt300_cnt + unresolved_cnt) / denom
    ratio_150 = (gt150_cnt + unresolved_cnt) / denom

    if pre_tier == "multi_overlap" or ratio_300 > 0.20:
        return "T3", "degraded_t3"
    if has_bg:
        return "T2", "aligned_t2_pending_bg"
    if gt300_cnt == 0 and unresolved_cnt == 0 and ratio_150 < 0.05 and phonetic_anomalies == 0:
        return "T0", "aligned_t0"
    return "T1", "aligned_t1_pending_refine"


def align_job(
    music_source: Path,
    lyrics_archive: Path,
    work_root: Path,
    job_name: str,
    studio_url: str = "http://127.0.0.1:18000",
    mcp_url: str = "http://127.0.0.1:18174/mcp",
    song_ids: list[str] | None = None,
    limit: int | None = None,
    keep_project: bool = False,
) -> list[dict[str, Any]]:
    job_dir = work_root / job_name
    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
    cleaned_dir = job_dir / "cleaned_songs"
    diag_dir = job_dir / "align_diag"
    diag_dir.mkdir(parents=True, exist_ok=True)

    index_path = lyrics_archive / "index.json"
    idx_data = load_index(index_path)
    tracks = idx_data.setdefault("tracks", {})

    client = StudioClient(studio_url=studio_url, mcp_url=mcp_url)
    results: list[dict[str, Any]] = []
    try:
        models_info = client.call_tool("list_alignment_models", {})
        fusion_ids = models_info.get("default_fusion_model_ids") or []
        if len(fusion_ids) < 2:
            raise RuntimeError(f"Fusion models not ready: {models_info}")

        selected = manifest
        if song_ids:
            want = set(song_ids)
            selected = [m for m in manifest if m["song_id"] in want]
        if limit is not None:
            selected = selected[:limit]

        for m in selected:
            sid = m["song_id"]
            rel = m["rel_path"]
            t_rec = tracks.get(rel, {})
            if t_rec.get("status") in {"human_done", "gpt_no_review", "aligned_t0", "aligned_t1", "aligned_t2_partial"}:
                continue

            clean_file = cleaned_dir / f"{sid}.json"
            if not clean_file.is_file():
                continue
            song = json.loads(clean_file.read_text(encoding="utf-8"))
            if song.get("status") != "ok" or song.get("non_japanese") or song.get("language") not in (None, "ja"):
                continue

            t0 = time.monotonic()
            pid = None
            try:
                audio_path = music_source / rel
                up = client.upload_audio(audio_path)
                proj = client.create_project(
                    name=f"batch-{sid}-{song.get('title', '')[:32]}",
                    upload_id=up["id"],
                    source_filename=audio_path.name,
                )
                pid = proj["id"]

                ttml_in = build_initial_ttml(song, album=t_rec.get("album", ""), language="ja")
                client.call_tool(
                    "import_lyrics",
                    {"project_id": pid, "content": ttml_in, "format": "ttml", "mode": "replace_all"},
                )

                # 1. Segment body words (Japanese mora / Chinese char / Western syllable)
                client.call_tool(
                    "segment_lyrics",
                    {
                        "project_id": pid,
                        "target": "words",
                        "scope": {"all": True, "include_background": True},
                        "dry_run": False,
                        "options": {"split_cjk": True, "japanese_mora": True, "western": "syllable"},
                    },
                )

                # 2. Apply Japanese readings without overwriting Helium's extracted ruby
                readings_applied = _apply_safe_readings(client, pid)

                # 3. Segment ruby into mora spans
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

                # 4. Run 3-model Japanese fusion on main vocals (auto-chains BS separation)
                align_sub = client.call_tool(
                    "start_alignment",
                    {
                        "project_id": pid,
                        "model_id": "fusion",
                        "fusion_model_ids": fusion_ids,
                        "audio_source": "vocals",
                        "crop_vocals": True,
                        "smart_extend": "auto",
                        "line_role": "main",
                    },
                )
                job_id = align_sub["job_id"]
                _poll_job(client, job_id)

                # 5. Apply alignment result
                client.call_tool("apply_alignment_result", {"project_id": pid, "job_id": job_id})

                # 6. Collect fusion diagnostics & phonetic anomalies
                fusion_diag = client.call_tool(
                    "inspect_alignment_fusion",
                    {"project_id": pid, "job_id": job_id, "limit": 200},
                )
                phonetics = client.call_tool(
                    "inspect_alignment_phonetics",
                    {"project_id": pid, "job_id": job_id, "detail": "anomalies"},
                )

                pending_items = fusion_diag.get("items") or []
                total_units = int(fusion_diag.get("total_objects") or fusion_diag.get("total_units") or len(pending_items) or 1)
                gt150 = sum(1 for x in pending_items if (x.get("spread_ms") or 0) > 150)
                gt300 = sum(1 for x in pending_items if (x.get("spread_ms") or 0) > 300)
                unresolved = sum(1 for x in pending_items if x.get("kind") in {"unresolved_gap", "missing"})
                phon_anom = len(phonetics.get("lines") or [])

                has_bg = any(l.get("bg") or l.get("bg_spans") for l in (song.get("lines") or []))
                tier_final, new_status = _classify_acoustic_tier(
                    pre_tier=song.get("pre_tier"),
                    has_bg=has_bg,
                    total_units=total_units,
                    gt150_cnt=gt150,
                    gt300_cnt=gt300,
                    unresolved_cnt=unresolved,
                    phonetic_anomalies=phon_anom,
                )

                # 7. Export final TTML directly from Studio document snapshot
                doc = client.get_document(pid)
                snap = doc.get("document") or {}
                draft_ttml = (snap.get("lyrics") or {}).get("draftTtml")
                if not draft_ttml:
                    raise RuntimeError(f"No lyrics.draftTtml in document snapshot keys={list(snap.keys())}")
                empty_beats = set((snap.get("editing") or {}).get("emptyBeats") or [])
                ttml_out = _clean_studio_ttml(draft_ttml, empty_beats=empty_beats)

                mirrored_rel = os.path.splitext(rel)[0] + ".ttml"
                out_ttml_path = lyrics_archive / mirrored_rel
                out_ttml_path.parent.mkdir(parents=True, exist_ok=True)
                with out_ttml_path.open("x", encoding="utf-8") as stream:
                    stream.write(ttml_out)

                elapsed_s = round(time.monotonic() - t0, 1)
                metrics = {
                    "elapsed_s": elapsed_s,
                    "readings_applied": readings_applied,
                    "fusion_pending": len(pending_items),
                    "gt150_ms": gt150,
                    "gt300_ms": gt300,
                    "unresolved_gaps": unresolved,
                    "phonetic_anomaly_lines": phon_anom,
                    "has_bg": has_bg,
                }

                diag_payload = {
                    "song_id": sid,
                    "rel_path": rel,
                    "title": song.get("title"),
                    "pre_tier": song.get("pre_tier"),
                    "tier_final": tier_final,
                    "status": new_status,
                    "archive_path": mirrored_rel,
                    "metrics": metrics,
                    "fusion_diag": fusion_diag,
                    "phonetics_anomalies": phonetics,
                }
                (diag_dir / f"{sid}_diag.json").write_text(
                    json.dumps(diag_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )

                if rel in tracks:
                    tracks[rel]["tier_final"] = tier_final
                    tracks[rel]["status"] = new_status
                    tracks[rel]["archive_path"] = mirrored_rel
                    tracks[rel]["metrics"] = metrics
                    update_tracks(index_path, {rel: {k: tracks[rel][k] for k in ("tier_final", "status", "archive_path", "metrics")}})

                results.append(
                    {
                        "song_id": sid,
                        "title": song.get("title"),
                        "pre_tier": song.get("pre_tier"),
                        "tier_final": tier_final,
                        "status": new_status,
                        "metrics": metrics,
                        "archive_path": mirrored_rel,
                    }
                )
            finally:
                if pid and not keep_project:
                    try:
                        client.delete_project(pid)
                    except Exception:
                        pass
    finally:
        client.close()

    return results
