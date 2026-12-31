"""Pass 3: Offline Studio spectrogram visual refiner for isolated <25ms ultra-short units.

Bundles LazuliteStudio's MCP `renderTimelineVisual` on demand via esbuild so each
target line renders a compact PNG (vocal RMS energy + 80-8000 Hz log spectrogram +
numbered unit blocks) directly from cached vocals FLAC and exported TTML, then
asks Qwen vision to repair squeezed <25ms units and adjacent boundaries.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import time
import unicodedata
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import soundfile as sf

from .gpu_batch import _ms_to_clock
from .refine_qwen import _load_ustc_env

_TTML_NS = "http://www.w3.org/ns/ttml"
_TTM_NS = "http://www.w3.org/ns/ttml#metadata"
_TTS_NS = "http://www.w3.org/ns/ttml#styling"
_AMLL_NS = "http://www.example.com/ns/amll"
_ITUNES_NS = "http://music.apple.com/lyric-ttml-internal"
_STUDIO_NS = "urn:lazulite:studio:draft"

_SYS_VISUAL_PROMPT = (
    "你是日语歌词时间轴声学精修专家。你会收到一张包含顶部人声 RMS 能量曲线、80-8000Hz 对数声谱图以及编号词/注音块的 PNG 图片，以及编号到精确毫秒区间的 JSON 映射。\n"
    "只检查用户指定的目标编号。短音可能真实存在，也可能来自误读或叠唱。缺乏明确声学依据时输出 []。"
    "仅可联动目标与同一行紧邻单元的共享边界。修改后须单调、无重叠、位于图内。"
    "严格输出 JSON 数组，每项包含 index、text、old_begin_ms、old_end_ms、new_begin_ms、new_end_ms、reason。"
    "编号、文字和旧时间须与给定数据一致。"
)


def _parse_clock_ms(val: str | None) -> int | None:
    if not val:
        return None
    s = val.strip()
    if s.endswith("s") and ":" not in s:
        return int(round(float(s[:-1]) * 1000))
    parts = s.split(":")
    if len(parts) == 3:
        return int(round((int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])) * 1000))
    if len(parts) == 2:
        return int(round((int(parts[0]) * 60 + float(parts[1])) * 1000))
    return None


def _is_punct_or_space(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return True
    return all(unicodedata.category(ch)[0] in ("P", "S", "Z") for ch in s)


def ensure_visual_cli(studio_root: Path, cache_dir: Path) -> Path:
    """Bundle Studio MCP's renderTimelineVisual into a standalone Node ESM script."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_mjs = cache_dir / "render_visual_cli.mjs"
    if out_mjs.is_file() and out_mjs.stat().st_size > 10_000:
        return out_mjs

    mcp_dir = studio_root / "mcp"
    esbuild_bin = mcp_dir / "node_modules" / ".bin" / "esbuild"
    if not esbuild_bin.is_file():
        raise FileNotFoundError(f"esbuild not found under {mcp_dir / 'node_modules'}")

    entry_ts = cache_dir / "render_visual_entry.ts"
    entry_ts.write_text(
        f"""import {{ readFileSync, writeFileSync }} from 'node:fs';
import {{ installXmlDomShim }} from '{(mcp_dir / "src" / "xml-shim").as_posix()}';
import {{ renderTimelineVisual }} from '{(mcp_dir / "src" / "timeline-visual").as_posix()}';
import {{ parseProject }} from '{(studio_root / "frontend" / "src" / "adapters" / "project-codec").as_posix()}';

installXmlDomShim();

const args = JSON.parse(readFileSync(process.argv[2], 'utf-8'));
const doc = parseProject(args.snapshot);
const wavBytes = readFileSync(args.wav_path);
const range: [number, number] = [args.start_ms, args.end_ms];
const energy = args.energy ?? null;

const {{ png, energy: energyMeta, ...metadata }} = renderTimelineVisual(wavBytes, doc, range, energy, {{}});
writeFileSync(args.out_png, png);
writeFileSync(args.out_json, JSON.stringify({{ actual_range_ms: range, energy: energyMeta, ...metadata }}, null, 2));
""",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["NODE_PATH"] = str(mcp_dir / "node_modules")
    subprocess.run(
        [
            str(esbuild_bin),
            str(entry_ts),
            "--bundle",
            "--platform=node",
            "--format=esm",
            "--target=node22",
            f"--outfile={out_mjs}",
        ],
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return out_mjs


def _main_spans(node):
    for child in node.findall(f"{{{_TTML_NS}}}span"):
        if child.get(f"{{{_TTM_NS}}}role") in {"x-bg", "x-translation", "x-roman"}:
            continue
        yield child
        yield from _main_spans(child)


def _visual_units(meta, line_number, threshold_ms, short_leaves=None):
    """The renderer counts background lines too. Bind to exact visible target leaves."""
    def identity(unit):
        return unit["text"], unit["begin_ms"], unit["end_ms"]

    wanted = {identity(u) for u in short_leaves or []}
    if wanted:
        ids = {u["line_id"] for u in meta["units"] if identity(u) in wanted}
    else:
        ids = {row["line_id"] for row in meta["lines"] if row["line_number"] == line_number}
    if len(ids) != 1:
        return [], []
    start, end = meta["actual_range_ms"]
    units = [u for u in meta["units"] if u["line_id"] in ids]
    targets = [u["index"] for u in units if start <= u["begin_ms"] <= u["end_ms"] <= end
               and (not wanted or identity(u) in wanted)
               and u["end_ms"] - u["begin_ms"] < threshold_ms and not _is_punct_or_space(u["text"])]
    return units, targets


def _checked_edits(units, targets, edits):
    """Only accept neighboring edits that follow a shared, moved target boundary."""
    by_index = {u["index"]: u for u in units}
    valid = {}
    if not isinstance(edits, list):
        return []
    for edit in edits:
        if not isinstance(edit, dict) or type(edit.get("index")) is not int:
            continue
        idx = edit["index"]
        u = by_index.get(idx)
        if not u or u["text"] != edit.get("text"):
            continue
        if any(edit.get("old_"+k) != u[k] or type(edit.get("new_"+k)) is not int for k in ("begin_ms", "end_ms")):
            continue
        if idx in valid:
            return []
        valid[idx] = edit
    accepted = []
    for i, u in enumerate(units):
        idx = u["index"]
        ed = valid.get(idx)
        if not ed:
            continue
        if idx in targets:
            accepted.append(ed)
            continue
        linked = True
        for key, other, j in (("begin_ms","end_ms",i-1), ("end_ms","begin_ms",i+1)):
            if ed["new_"+key] == u[key]:
                continue
            neighbor = units[j] if 0 <= j < len(units) else None
            if not neighbor or neighbor["index"] not in targets or neighbor[other] != u[key]:
                linked = False
                break
            target = valid.get(neighbor["index"])
            if not target or target["new_"+other] != ed["new_"+key]:
                linked = False
                break
        if linked:
            accepted.append(ed)
    return accepted


def _find_short_lines_in_ttml(
    ttml_text: str,
    collapsed_lines: set[int],
    threshold_ms: int = 25,
) -> list[dict[str, Any]]:
    """Return non-collapsed lines containing >=1 non-punct/space timed leaf unit < threshold_ms."""
    root = ET.fromstring(ttml_text)
    out: list[dict[str, Any]] = []
    for lnum, p in enumerate(root.iter(f"{{{_TTML_NS}}}p"), 1):
        if lnum in collapsed_lines:
            continue
        lb, le = _parse_clock_ms(p.get("begin")), _parse_clock_ms(p.get("end"))
        if lb is None or le is None:
            continue
        short_leaves: list[dict[str, Any]] = []
        for sp in _main_spans(p):
            if sp.get(f"{{{_TTS_NS}}}ruby") in {"container", "base"}:
                continue
            if any(c.get("begin") is not None for c in list(sp)):
                continue
            b, e = _parse_clock_ms(sp.get("begin")), _parse_clock_ms(sp.get("end"))
            if b is None or e is None:
                continue
            txt = "".join(sp.itertext())
            if _is_punct_or_space(txt):
                continue
            if (e - b) < threshold_ms:
                short_leaves.append({"text": txt, "begin_ms": b, "end_ms": e, "dur_ms": e - b})
        if short_leaves:
            out.append({
                "line_number": lnum,
                "line_id": p.get("{http://www.w3.org/XML/1998/namespace}id") or f"line-{lnum}",
                "begin_ms": lb,
                "end_ms": le,
                "short_leaves": short_leaves,
            })
    return out


def _render_line_visual(
    cli_mjs: Path,
    flac_path: Path,
    snapshot: dict[str, Any],
    line_begin_ms: int,
    line_end_ms: int,
    out_dir: Path,
    stem: str,
    padding_ms: int = 500,
) -> tuple[Path, dict[str, Any]]:
    w_s = max(0, line_begin_ms - padding_ms)
    w_e = line_end_ms + padding_ms
    if w_e - w_s < 1800:
        w_e = w_s + 1800

    wav_path = out_dir / f"{stem}.wav"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{w_s / 1000.0:.3f}", "-to", f"{w_e / 1000.0:.3f}",
            "-i", str(flac_path),
            "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
            str(wav_path),
        ],
        check=True,
    )

    pcm, sr = sf.read(str(wav_path), dtype="float32")
    hop = max(1, int(sr * 0.01))
    rms_vals = [
        float(np.sqrt(np.mean(pcm[i : i + hop] ** 2) + 1e-12))
        for i in range(0, len(pcm), hop)
        if len(pcm[i : i + hop]) > 0
    ]
    peak = max(rms_vals) if rms_vals else 1.0
    energy = {
        "start_ms": w_s,
        "step_ms": 10,
        "values": [round(v / max(peak, 1e-6), 4) for v in rms_vals],
    }

    req_json = out_dir / f"{stem}_req.json"
    out_png = out_dir / f"{stem}.png"
    out_json = out_dir / f"{stem}_meta.json"
    req_json.write_text(
        json.dumps(
            {
                "snapshot": snapshot,
                "wav_path": str(wav_path),
                "start_ms": w_s,
                "end_ms": w_e,
                "energy": energy,
                "out_png": str(out_png),
                "out_json": str(out_json),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    subprocess.run(["node", str(cli_mjs), str(req_json)], check=True)
    # Remove temporary WAV & request JSON to save disk
    wav_path.unlink(missing_ok=True)
    req_json.unlink(missing_ok=True)
    return out_png, json.loads(out_json.read_text(encoding="utf-8"))


def _call_qwen_visual(
    base_url: str,
    api_key: str,
    model: str,
    png_path: Path,
    user_text: str,
    timeout: float = 300.0,
) -> list[dict[str, Any]]:
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    resp = httpx.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": _SYS_VISUAL_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                },
            ],
            "temperature": 0.1,
            "max_tokens": 8192,
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    content = (resp.json()["choices"][0]["message"].get("content") or "").strip()
    if not content:
        raise ValueError("Visual review returned an empty message")
    s = content
    if "```" in s:
        m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
        if m:
            s = m.group(1).strip()
    try:
        parsed = json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\[.*\]", s, re.S)
        if not m:
            raise ValueError("Visual review returned no JSON array")
        parsed = json.loads(m.group(0))
    if not isinstance(parsed, list):
        raise ValueError("Visual review expected an array of edits")
    return parsed


def _apply_visual_edits_to_ttml(
    ttml_text: str,
    line_edits: list[dict[str, Any]],
) -> tuple[str, int, list[dict[str, Any]]]:
    """Validate and apply Qwen visual boundary edits to exported TTML."""
    ET.register_namespace("", _TTML_NS)
    ET.register_namespace("ttm", _TTM_NS)
    ET.register_namespace("tts", _TTS_NS)
    ET.register_namespace("amll", _AMLL_NS)
    ET.register_namespace("itunes", _ITUNES_NS)
    ET.register_namespace("studio", _STUDIO_NS)

    root = ET.fromstring(ttml_text)
    ps = list(root.iter(f"{{{_TTML_NS}}}p"))
    applied_total = 0
    applied_log: list[dict[str, Any]] = []

    for le in line_edits:
        lnum = le["line_number"]
        if not (1 <= lnum <= len(ps)):
            continue
        p = ps[lnum - 1]
        edits = le.get("edits") or []
        if not edits:
            continue

        # Collect main leaf timed spans of this line in order
        leaves: list[ET.Element] = []
        for sp in _main_spans(p):
            if sp.get(f"{{{_TTS_NS}}}ruby") in {"container", "base"}:
                continue
            if any(c.get("begin") is not None for c in list(sp)):
                continue
            if sp.get("begin") is not None and sp.get("end") is not None:
                leaves.append(sp)

        if not leaves:
            continue

        # Build proposed new intervals for leaves
        intervals = [(_parse_clock_ms(sp.get("begin")), _parse_clock_ms(sp.get("end"))) for sp in leaves]
        proposed = list(intervals)
        win_s, win_e = le["actual_range_ms"]
        matched_any = False

        for ed in edits:
            ob = ed.get("old_begin_ms")
            oe = ed.get("old_end_ms")
            nb = ed.get("new_begin_ms")
            ne = ed.get("new_end_ms")
            txt = str(ed.get("text") or "")
            if not all(isinstance(v, (int, float)) for v in (ob, oe, nb, ne)):
                continue
            ob, oe, nb, ne = int(round(ob)), int(round(oe)), int(round(nb)), int(round(ne))
            if ne <= nb or nb < win_s or ne > win_e:
                continue
            # Guard: don't allow absurd single-unit jumps (>800ms)
            if abs(nb - ob) > 800 or abs(ne - oe) > 800:
                continue
            # Match leaf by text + old endpoints (within 5ms tolerance)
            for idx, sp in enumerate(leaves):
                sb, se = intervals[idx]
                if sb is None or se is None:
                    continue
                if abs(sb - ob) <= 5 and abs(se - oe) <= 5 and ("".join(sp.itertext()) == txt or not txt):
                    # Guard: if target was <25ms, must actually lengthen it
                    if (se - sb) < 25 and (ne - nb) <= (se - sb):
                        break
                    proposed[idx] = (nb, ne)
                    matched_any = True
                    break

        if not matched_any:
            continue

        # Verify strict monotonicity across all leaves in the line
        monotonic_ok = True
        for i in range(len(proposed)):
            b, e = proposed[i]
            if b is None or e is None or e <= b:
                monotonic_ok = False
                break
            if i > 0 and b < proposed[i - 1][1]:
                monotonic_ok = False
                break
        if not monotonic_ok:
            continue

        # A target at a line edge can pass the within-line check while moving
        # into the neighboring lyric. Allow existing overlaps but never grow them.
        prev_end = _parse_clock_ms(ps[lnum - 2].get("end")) if lnum > 1 else None
        next_begin = _parse_clock_ms(ps[lnum].get("begin")) if lnum < len(ps) else None
        if prev_end is not None and proposed[0][0] < min(prev_end, intervals[0][0]):
            continue
        if next_begin is not None and proposed[-1][1] > max(next_begin, intervals[-1][1]):
            continue
        if any(b - a >= 25 > d - c for (a, b), (c, d) in zip(intervals, proposed)):
            continue

        # Commit to leaves
        for idx, sp in enumerate(leaves):
            if proposed[idx] != intervals[idx]:
                nb, ne = proposed[idx]
                sp.set("begin", _ms_to_clock(nb))
                sp.set("end", _ms_to_clock(ne))
                applied_total += 1
                applied_log.append({
                    "line_number": lnum,
                    "text": "".join(sp.itertext()),
                    "old": list(intervals[idx]),
                    "new": [nb, ne],
                })

        # Re-sync ruby container & line envelopes
        for child in list(p):
            if child.tag == f"{{{_TTML_NS}}}span" and child.get(f"{{{_TTS_NS}}}ruby") == "container":
                r_bs, r_es = [], []
                for rt in child.iter(f"{{{_TTML_NS}}}span"):
                    if rt.get(f"{{{_TTS_NS}}}ruby") == "text":
                        rb, re_ = _parse_clock_ms(rt.get("begin")), _parse_clock_ms(rt.get("end"))
                        if rb is not None and re_ is not None:
                            r_bs.append(rb)
                            r_es.append(re_)
                if r_bs and r_es:
                    child.set("begin", _ms_to_clock(min(r_bs)))
                    child.set("end", _ms_to_clock(max(r_es)))

        line_bs = [b for b, _ in proposed if b is not None]
        line_es = [e for _, e in proposed if e is not None]
        if line_bs and line_es:
            p.set("begin", _ms_to_clock(min(line_bs)))
            p.set("end", _ms_to_clock(max(line_es)))

    return ET.tostring(root, encoding="unicode", xml_declaration=False), applied_total, applied_log


def visual_refine_songs(
    lyrics_archive: Path,
    job_dir: Path,
    studio_root: Path,
    agent_root: Path,
    song_ids: list[str],
    threshold_ms: int = 25,
    max_workers: int = 4,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Run Pass 3 visual refinement on non-collapsed lines with <threshold_ms units."""
    base_url, api_key, qwen_model = _load_ustc_env(agent_root)
    cli_mjs = ensure_visual_cli(studio_root, job_dir / ".cache")
    vis_dir = job_dir / "visual_refine"
    vis_dir.mkdir(parents=True, exist_ok=True)

    manifest = {x["song_id"]: x for x in json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))}
    reports: list[dict[str, Any]] = []

    def query(sid, title, t, png_path, meta):
        units, targets = _visual_units(meta, t["line_number"], threshold_ms, t["short_leaves"])
        result = dict(line_number=t["line_number"], actual_range_ms=meta["actual_range_ms"],
                      short_indices=targets, elapsed_s=0, png=str(png_path), edits=[])
        if not targets:
            result["skipped"] = "no_visible_targets"
            return result
        user_text = (
            f"歌曲 {sid} ({title}) 第 {t['line_number']} 行，窗口 {meta['actual_range_ms']} ms。"
            f"目标编号 {targets}，本行数据 {json.dumps(units, ensure_ascii=False)}"
        )
        start = time.monotonic()
        try:
            edits = _call_qwen_visual(base_url, api_key, qwen_model, png_path, user_text)
            result["edits"] = _checked_edits(units, targets, edits)
        except Exception as exc:
            result["error"] = str(exc)
            print(f"[Pass 3 WARN] {sid} L{t['line_number']} Qwen call failed: {exc}", flush=True)
        result["elapsed_s"] = round(time.monotonic() - start, 1)
        return result

    pending = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for sid in song_ids:
            item = manifest.get(sid)
            if not item:
                continue
            diag_path = job_dir / "align_diag" / f"{sid}_diag.json"
            prep_path = job_dir / "prep" / f"{sid}_snapshot.json"
            flac_path = job_dir / "vocals_cache" / f"{sid}.flac"
            ttml_path = lyrics_archive / Path(item["rel_path"]).with_suffix(".ttml")
            if not (diag_path.is_file() and prep_path.is_file() and flac_path.is_file() and ttml_path.is_file()):
                continue

            diag = json.loads(diag_path.read_text(encoding="utf-8"))
            prep = json.loads(prep_path.read_text(encoding="utf-8"))
            ttml_text = ttml_path.read_text(encoding="utf-8")
            collapsed = set(diag.get("metrics", {}).get("collapsed_lines") or [])

            targets = _find_short_lines_in_ttml(ttml_text, collapsed, threshold_ms=threshold_ms)
            if not targets:
                rep = {"song_id": sid, "title": item.get("title"), "target_lines": 0, "applied_units": 0, "edits": []}
                (vis_dir / f"{sid}_visual.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                reports.append(rep)
                continue

            snap = prep["snapshot"]
            snap["lyrics"]["draftTtml"] = ttml_text
            song_img_dir = vis_dir / sid
            song_img_dir.mkdir(parents=True, exist_ok=True)

            futures = []
            for t in targets:
                png_path, meta = _render_line_visual(
                    cli_mjs, flac_path, snap, t["begin_ms"], t["end_ms"], song_img_dir, f"{sid}_L{t['line_number']:02d}"
                )
                futures.append(pool.submit(query, sid, item.get("title"), t, png_path, meta))
            pending.append((sid, item, ttml_path, ttml_text, futures))

    for sid, item, ttml_path, ttml_text, futures in pending:
        line_results = [future.result() for future in futures]
        new_ttml, applied_cnt, applied_log = _apply_visual_edits_to_ttml(ttml_text, line_results)
        if applied_cnt > 0 and not dry_run:
            if ttml_path.read_text(encoding="utf-8") != ttml_text:
                raise RuntimeError(f"TTML changed during visual review: {sid}")
            ttml_path.write_text(new_ttml, encoding="utf-8")

        rep = {
            "song_id": sid,
            "title": item.get("title"),
            "target_lines": len(futures),
            "applied_units": applied_cnt,
            "dry_run": dry_run,
            "applied_log": applied_log,
            "line_results": line_results,
        }
        (vis_dir / f"{sid}_visual.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[Pass 3] {sid} ({item.get('title')}): targets={len(futures)} lines, applied={applied_cnt} units", flush=True)
        reports.append(rep)

    order = {sid: i for i, sid in enumerate(song_ids)}
    reports.sort(key=lambda r: order[r["song_id"]])
    return reports


def main() -> None:
    p = argparse.ArgumentParser(description="Pass 3 offline visual refiner for <25ms units")
    p.add_argument("--lyrics-archive", required=True)
    p.add_argument("--job-dir", required=True)
    p.add_argument("--studio-root", required=True)
    p.add_argument("--agent-root", required=True)
    p.add_argument("--song-ids", nargs="+", required=True)
    p.add_argument("--threshold-ms", type=int, default=25)
    p.add_argument("--max-workers", type=int, default=4)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    res = visual_refine_songs(
        lyrics_archive=Path(args.lyrics_archive).resolve(),
        job_dir=Path(args.job_dir).resolve(),
        studio_root=Path(args.studio_root).resolve(),
        agent_root=Path(args.agent_root).resolve(),
        song_ids=args.song_ids,
        threshold_ms=args.threshold_ms,
        max_workers=args.max_workers,
        dry_run=args.dry_run,
    )
    print(json.dumps(
        [{"song_id": r["song_id"], "title": r["title"], "target_lines": r["target_lines"], "applied_units": r["applied_units"]} for r in res],
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
