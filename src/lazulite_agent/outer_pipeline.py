from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .brief_builder import (
    ChunkSpec,
    build_advisory_map,
    build_chunks,
    build_risk_clusters,
    extract_reading_leaves,
)
from .config import AgentConfig
from .deepseek_search import DeepSeekSearchClient
from .inner_loop import InnerAgentLoop, InnerLoopResult
from .llm_client import OpenAICompatLLMClient
from .mcp_client import MCPToolResult, StudioMCPClient
from .tool_router import ToolRouter, resolve_allowed_tools


@dataclass
class Stage0Artifact:
    project_id: str
    revision: str
    primary_model_id: str
    primary_job_id: str
    candidate_job_ids: list[str]
    vocal_result_id: str | None
    backing_result_id: str | None
    phonetics_summary: dict[str, Any] | None
    anomalies_summary: dict[str, Any] | None
    lyrics_lines: list[dict[str, Any]]
    compare_snapshots: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PipelineSummary:
    project_id: str
    run_dir: Path
    initial_revision: str
    final_revision: str
    chunks_run: int
    profile_name: str = "strict"
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_images_viewed: int = 0
    validation: dict[str, Any] = field(default_factory=dict)


_PAREN_SEGMENT_RE = re.compile(r"[（(][^()（）]+[）)]")
_KANA_ONLY_RE = re.compile(r"^[\u3040-\u309f\u30a0-\u30ffー]+$")
_SMALL_YOON_KANA = frozenset("ゃゅょぁぃぅぇぉゎャュョァィゥェォヮ")


def _count_kana_mora(text: str) -> int:
    """Count Japanese mora in a pure-kana reading string (combining small yoon kana, keeping sokuon separate)."""
    s = text.strip()
    if not s or not _KANA_ONLY_RE.match(s):
        return 0
    mora = 0
    for ch in s:
        if ch in _SMALL_YOON_KANA and mora > 0:
            continue
        mora += 1
    return mora


def _find_parenthesized_lines(lines: list[dict[str, Any]]) -> list[tuple[int, str, str]]:
    """Return (line_number, line_id, text) for non-background lines containing parenthesized segments."""
    found: list[tuple[int, str, str]] = []
    for idx, line in enumerate(lines, start=1):
        if line.get("background_of") or line.get("is_background"):
            continue
        text = str(line.get("text") or "").strip()
        if text and _PAREN_SEGMENT_RE.search(text):
            lid = str(line.get("id") or line.get("line_id") or f"idx_{idx - 1}")
            found.append((idx, lid, text))
    return found


def _render_phonetics_summary_table(phonetics_summary: dict[str, Any] | None) -> str:
    """Render full-song phonetics summary compactly so late lines are never truncated out."""
    if not isinstance(phonetics_summary, dict):
        return ""
    lines = phonetics_summary.get("lines")
    if not isinstance(lines, list) or not lines:
        return "```json\n" + json.dumps(phonetics_summary, ensure_ascii=False)[:16000] + "\n```"
    rows = [
        "| 行 | 原文 | expected_romaji | decoded_romaji | low_chars |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for idx, item in enumerate(lines, start=1):
        if not isinstance(item, dict):
            continue
        lno = item.get("line_number", idx)
        surf = str(item.get("surface_text") or item.get("text") or "").replace("|", "\\|")
        exp = str(item.get("expected_romaji") or "").replace("|", "\\|")
        dec = str(item.get("decoded_romaji") or "").replace("|", "\\|")
        lows = item.get("low_chars") or []
        low_str = ",".join(
            str(lc.get("char") or lc.get("token") or "")
            for lc in lows
            if isinstance(lc, dict)
        )
        rows.append(f"| L{lno} | {surf} | {exp} | {dec} | {low_str or '-'} |")
    return "\n".join(rows)


def _match_model_id(models: list[dict[str, Any]], query: str) -> dict[str, Any] | None:
    q = query.lower()
    for item in models:
        if item.get("status") != "ready":
            continue
        if q in str(item.get("name", "")).lower() or q == str(item.get("id", "")).lower():
            return item
    return None


def _extract_ttml_xml(res: MCPToolResult) -> str | None:
    """Extract clean TTML XML payload from MCP tool results that may prepend a JSON metadata text block."""
    for part in res.text_parts:
        stripped = part.strip()
        if stripped.startswith("<tt") or stripped.startswith("<?xml"):
            return stripped
    combined = res.combined_text.strip()
    if not combined:
        return None
    for marker in ("<?xml", "<tt "):
        idx = combined.find(marker)
        if idx != -1:
            return combined[idx:].strip()
    idx = combined.find("<tt>")
    if idx != -1:
        return combined[idx:].strip()
    return combined


def _is_valid_xml(xml_text: str | None) -> bool:
    if not xml_text:
        return False
    try:
        ET.fromstring(xml_text)
        return True
    except ET.ParseError:
        return False


def validate_lyrics_structure(lines: list[dict[str, Any]]) -> dict[str, Any]:
    non_positive = 0
    overlaps = 0
    short_gaps = 0
    missing = 0
    total_leaves = 0
    bg_count = 0
    bg_skip_count = 0
    compound_ruby_units = 0
    compound_ruby_lines: list[int] = []
    inline_envelope_errors = 0

    for line_idx, line in enumerate(lines, start=1):
        is_bg = bool(line.get("background_of") or line.get("is_background"))
        if is_bg:
            bg_count += 1
            if line.get("skip_alignment"):
                bg_skip_count += 1

        line_b, line_e = line.get("begin_ms"), line.get("end_ms")
        line_has_compound_ruby = False
        for word in line.get("words") or []:
            wb, we = word.get("begin_ms"), word.get("end_ms")
            if (
                line_b is not None
                and line_e is not None
                and wb is not None
                and we is not None
                and (wb < line_b or we > line_e)
            ):
                inline_envelope_errors += 1
            for ruby in word.get("ruby_units") or word.get("ruby") or []:
                rb, re_ = ruby.get("begin_ms"), ruby.get("end_ms")
                if (
                    wb is not None
                    and we is not None
                    and rb is not None
                    and re_ is not None
                    and (rb < wb or re_ > we)
                ):
                    inline_envelope_errors += 1
                reading = str(ruby.get("reading") or ruby.get("text") or "").strip()
                if _count_kana_mora(reading) >= 2:
                    compound_ruby_units += 1
                    line_has_compound_ruby = True
        if line_has_compound_ruby:
            compound_ruby_lines.append(line_idx)

        leaves = extract_reading_leaves(line)
        prev_end: int | None = None
        for leaf in leaves:
            total_leaves += 1
            b, e = leaf["begin_ms"], leaf["end_ms"]
            if b is None or e is None:
                missing += 1
                continue
            if e <= b:
                non_positive += 1
            if prev_end is not None:
                gap = b - prev_end
                if gap < 0:
                    overlaps += 1
                elif 0 < gap < 100:
                    short_gaps += 1
            prev_end = e
    return {
        "line_count": len(lines),
        "leaf_count": total_leaves,
        "missing_timing": missing,
        "non_positive_duration": non_positive,
        "inline_overlaps": overlaps,
        "short_gaps_lt_100ms": short_gaps,
        "inline_envelope_errors": inline_envelope_errors,
        "compound_ruby_unit_count": compound_ruby_units,
        "compound_ruby_lines": compound_ruby_lines,
        "background_line_count": bg_count,
        "background_skip_alignment_count": bg_skip_count,
        "clean": (
            missing == 0
            and non_positive == 0
            and overlaps == 0
            and short_gaps == 0
            and inline_envelope_errors == 0
            and compound_ruby_units == 0
        ),
    }


def build_timeline_diff(
    initial_lines: list[dict[str, Any]],
    final_lines: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically diff initial vs final reading-leaf timestamps without relying on LLM self-reporting."""
    init_by_line = {
        str(line.get("id") or line.get("line_id") or f"idx_{i}"): line for i, line in enumerate(initial_lines)
    }
    changed_lines: list[dict[str, Any]] = []
    total_changed_units = 0

    for idx, fline in enumerate(final_lines, start=1):
        lid = str(fline.get("id") or fline.get("line_id") or f"idx_{idx - 1}")
        iline = init_by_line.get(lid)
        if iline is None:
            changed_lines.append(
                {
                    "line_number": idx,
                    "line_id": lid,
                    "status": "added",
                    "text": str(fline.get("text") or ""),
                    "changed_units": len(extract_reading_leaves(fline)),
                    "unit_diffs": [],
                }
            )
            continue
        i_leaves = {str(lf["id"]): lf for lf in extract_reading_leaves(iline) if lf.get("id")}
        f_leaves = extract_reading_leaves(fline)
        unit_diffs: list[dict[str, Any]] = []
        for lf in f_leaves:
            uid = str(lf.get("id") or "")
            old = i_leaves.get(uid)
            if old is None:
                unit_diffs.append(
                    {
                        "unit_id": uid,
                        "text": lf["text"],
                        "old": None,
                        "new": [lf["begin_ms"], lf["end_ms"]],
                    }
                )
            elif old["begin_ms"] != lf["begin_ms"] or old["end_ms"] != lf["end_ms"]:
                db = (
                    (lf["begin_ms"] - old["begin_ms"])
                    if (lf["begin_ms"] is not None and old["begin_ms"] is not None)
                    else None
                )
                de = (
                    (lf["end_ms"] - old["end_ms"])
                    if (lf["end_ms"] is not None and old["end_ms"] is not None)
                    else None
                )
                unit_diffs.append(
                    {
                        "unit_id": uid,
                        "text": lf["text"],
                        "old": [old["begin_ms"], old["end_ms"]],
                        "new": [lf["begin_ms"], lf["end_ms"]],
                        "delta_ms": [db, de],
                    }
                )
        if unit_diffs or str(iline.get("text") or "") != str(fline.get("text") or ""):
            total_changed_units += len(unit_diffs)
            changed_lines.append(
                {
                    "line_number": idx,
                    "line_id": lid,
                    "status": "modified",
                    "text": str(fline.get("text") or ""),
                    "changed_units": len(unit_diffs),
                    "unit_diffs": unit_diffs,
                }
            )

    return {
        "initial_line_count": len(initial_lines),
        "final_line_count": len(final_lines),
        "changed_line_count": len(changed_lines),
        "changed_unit_count": total_changed_units,
        "changed_lines": changed_lines,
    }


def render_review_report(
    *,
    project_id: str,
    song_title: str,
    model_name: str,
    initial_revision: str,
    final_revision: str,
    validation: dict[str, Any],
    diff: dict[str, Any],
    stage1_result: InnerLoopResult | None,
    chunk_results: list[tuple[ChunkSpec, InnerLoopResult]],
    profile_name: str = "strict",
    unified_result: InnerLoopResult | None = None,
) -> str:
    """Render an objective song-level Markdown review report from deterministic diffs and archived traces."""
    lines = [
        f"# Lazulite-Agent 自动化复盘报告 — {song_title or project_id}",
        "",
        "本报告由外层编排器基于真实时间轴 diff 与完整模型思考归档自动生成，不依赖模型自述。",
        "",
        "## 一、执行概览与结构校验",
        "",
        f"- 项目 ID：`{project_id}`",
        f"- 模型：`{model_name}` | 策略档位：`{profile_name}`",
        f"- 修订变化：`{initial_revision}` → `{final_revision}`",
        f"- 行数变化：`{diff['initial_line_count']}` → `{diff['final_line_count']}`",
        f"- 实际改动：`{diff['changed_line_count']}` 行 / `{diff['changed_unit_count']}` 个读音单元",
        f"- 导出结构校验：`{'PASS' if validation.get('clean') else 'FAIL'}`"
        f"（缺失 `{validation.get('missing_timing')}`，非正时长 `{validation.get('non_positive_duration')}`，"
        f"行内重叠 `{validation.get('inline_overlaps')}`，`<100ms` 间隙 `{validation.get('short_gaps_lt_100ms')}`，"
        f"行内包络越界 `{validation.get('inline_envelope_errors', 0)}`，多拍整块注音 `{validation.get('compound_ruby_unit_count', 0)}`）",
        "",
        "## 二、各阶段推理归档索引",
        "",
        "| 阶段 / 分段 | 步数 | 工具调用 | 看图 | Prompt / Comp Tokens | 耗时 (s) | 状态 | 完整推理归档 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    if unified_result is not None:
        s = unified_result.stats
        md_name = unified_result.trace_markdown_path.name if unified_result.trace_markdown_path else "-"
        jl_name = unified_result.trace_jsonl_path.name if unified_result.trace_jsonl_path else "-"
        lines.append(
            f"| 自主连贯会话 (Unified) | {s.steps} | {s.tool_calls} | {s.images_viewed} | "
            f"{s.prompt_tokens} / {s.completion_tokens} | {s.elapsed_s:.1f} | {s.stopped_reason} | "
            f"[{md_name}]({md_name}) · [{jl_name}]({jl_name}) |"
        )
    if stage1_result is not None:
        s = stage1_result.stats
        md_name = stage1_result.trace_markdown_path.name if stage1_result.trace_markdown_path else "-"
        jl_name = stage1_result.trace_jsonl_path.name if stage1_result.trace_jsonl_path else "-"
        lines.append(
            f"| Stage 1 读音审计 | {s.steps} | {s.tool_calls} | {s.images_viewed} | "
            f"{s.prompt_tokens} / {s.completion_tokens} | {s.elapsed_s:.1f} | {s.stopped_reason} | "
            f"[{md_name}]({md_name}) · [{jl_name}]({jl_name}) |"
        )
    for chunk, res in chunk_results:
        s = res.stats
        md_name = res.trace_markdown_path.name if res.trace_markdown_path else "-"
        jl_name = res.trace_jsonl_path.name if res.trace_jsonl_path else "-"
        lines.append(
            f"| Chunk {chunk.chunk_index + 1:02d} (L{chunk.start_line_num}–L{chunk.end_line_num}, {len(chunk.core_line_ids)}行) | "
            f"{s.steps} | {s.tool_calls} | {s.images_viewed} | "
            f"{s.prompt_tokens} / {s.completion_tokens} | {s.elapsed_s:.1f} | {s.stopped_reason} | "
            f"[{md_name}]({md_name}) · [{jl_name}]({jl_name}) |"
        )

    lines.extend(["", "## 三、逐行实际改动清单（初轴 → 最终轴）", ""])
    if not diff["changed_lines"]:
        lines.append("本次未产生任何读音单元起终点变更。")
    else:
        for item in diff["changed_lines"]:
            lines.append(
                f"### L{item['line_number']} (`{item['line_id']}`) — {item['status']}，改动 {item['changed_units']} 单元：{item['text']}"
            )
            lines.append("")
            if item["unit_diffs"]:
                lines.append("| 单元 | 旧区间 (ms) | 新区间 (ms) | 差值 Δbegin / Δend (ms) |")
                lines.append("| :--- | :--- | :--- | :--- |")
                for ud in item["unit_diffs"]:
                    old_s = f"{ud['old'][0]}–{ud['old'][1]}" if ud["old"] else "NEW"
                    new_s = f"{ud['new'][0]}–{ud['new'][1]}"
                    d = ud.get("delta_ms")
                    d_s = f"{d[0]:+d} / {d[1]:+d}" if d and d[0] is not None and d[1] is not None else "-"
                    lines.append(f"| `{ud['text']}` (`{ud['unit_id']}`) | {old_s} | {new_s} | {d_s} |")
                lines.append("")

    return "\n".join(lines) + "\n"


class OuterPipeline:
    """Unified orchestrator driven by ExecutionPolicy: supports strict risk-clustered, balanced, and autonomous modes."""

    def __init__(
        self,
        config: AgentConfig,
        studio: StudioMCPClient,
        llm: OpenAICompatLLMClient | None = None,
        search: DeepSeekSearchClient | None = None,
    ) -> None:
        self.config = config
        self.studio = studio
        self.llm = llm
        self.search = search

    def _fetch_all_lyrics(self, project_id: str) -> tuple[str, list[dict[str, Any]]]:
        lines: list[dict[str, Any]] = []
        revision = ""
        start_line = 1
        while True:
            res = self.studio.call_tool(
                "get_lyrics",
                {"project_id": project_id, "start_line": start_line, "limit": 100, "detail": "full"},
            )
            data = res.parsed_json or {}
            revision = str(data.get("revision") or revision)
            batch = data.get("lines") or []
            lines.extend(batch)
            if len(batch) < 100 or not data.get("has_more"):
                break
            start_line += len(batch)
        return revision, lines

    def _has_background_lines(self, lines: list[dict[str, Any]]) -> bool:
        return any(bool(ln.get("background_of") or ln.get("is_background")) for ln in lines)

    def _ensure_vocal_and_pitch(
        self,
        project_id: str,
        *,
        extract_backing: bool = False,
    ) -> tuple[str | None, str | None]:
        summary = self.studio.call_tool("get_project_summary", {"project_id": project_id}).parsed_json or {}
        revision = str(summary.get("revision") or summary.get("current_revision") or "")
        sep_args: dict[str, Any] = {
            "project_id": project_id,
            "model_id": self.config.primary_vocal_model,
            "auto_analyze_pitch": True,
        }
        if extract_backing:
            sep_args["extract_backing"] = True
        job_res = self.studio.call_tool("start_vocal_separation", sep_args).parsed_json or {}
        job_id = job_res.get("job_id")
        if job_id:
            status = self.studio.poll_job(str(job_id))
            if status.get("status") != "succeeded":
                raise RuntimeError(f"Vocal separation failed: {status}")

        vocals = self.studio.call_tool("list_vocal_results", {"project_id": project_id, "detail": "full"}).parsed_json or {}
        items = vocals.get("items") or []
        lead_item = next(
            (i for i in items if i.get("track_role", "lead") in {"lead", "vocal"} and i.get("status") == "ready"),
            None,
        )
        backing_item = next(
            (i for i in items if i.get("track_role") == "backing" and i.get("status") == "ready"),
            None,
        )
        lead_id: str | None = None
        backing_id: str | None = None
        if lead_item:
            lead_id = str(lead_item["id"])
            segs = [
                {"begin_ms": s.get("begin_ms", s.get("beginMs")), "end_ms": s.get("end_ms", s.get("endMs")), **({"id": s["id"]} if s.get("id") else {})}
                for s in (lead_item.get("segments") or [])
            ]
            edit_res = self.studio.call_tool(
                "edit_acoustics",
                {
                    "project_id": project_id,
                    "expected_revision": revision,
                    "track": "vocal",
                    "analysis_id": lead_id,
                    "operations": [{"op": "replace_segments", "segments": segs}],
                },
            ).parsed_json or {}
            revision = str(edit_res.get("new_revision") or edit_res.get("revision") or revision)
            if job_id:
                self.studio.call_tool("acknowledge_job", {"job_id": str(job_id), "state": "applied"})

        # Wait for any auto-chained GAME pitch analysis job before starting backing recompute,
        # otherwise Studio returns job_slot_busy while the pitch job holds the single job slot.
        jobs = self.studio.call_tool("list_jobs", {"project_id": project_id, "kind": "pitch", "limit": 5}).parsed_json or {}
        for j in jobs.get("items") or []:
            if j.get("status") in {"queued", "running"}:
                self.studio.poll_job(str(j.get("job_id") or j["id"]))

        if extract_backing and backing_item:
            diags = set(backing_item.get("diagnostics") or [])
            bg_cfg = backing_item.get("backing_config") or {}
            if "no_vocal_evidence" in diags and bg_cfg.get("stft_mid", True) is not False:
                # Zero re-inference recompute of cached backing track without STFT mid-mask.
                retry_args = {
                    "project_id": project_id,
                    "model_id": self.config.primary_vocal_model,
                    "extract_backing": True,
                    "backing_stft_mid": False,
                    "auto_analyze_pitch": False,
                }
                retry_res = self.studio.call_tool("start_vocal_separation", retry_args)
                retry_sep = retry_res.parsed_json or {}
                if retry_res.is_error or not retry_sep.get("job_id"):
                    # If the job slot was still busy, wait for any active job and retry once.
                    active_jobs = self.studio.call_tool("list_jobs", {"project_id": project_id, "limit": 5}).parsed_json or {}
                    for aj in active_jobs.get("items") or []:
                        if aj.get("status") in {"queued", "running"}:
                            self.studio.poll_job(str(aj.get("job_id") or aj["id"]))
                    retry_res = self.studio.call_tool("start_vocal_separation", retry_args)
                    retry_sep = retry_res.parsed_json or {}
                retry_job_id = retry_sep.get("job_id")
                if retry_job_id:
                    retry_status = self.studio.poll_job(str(retry_job_id))
                    if retry_status.get("status") == "succeeded":
                        vocals_retry = (
                            self.studio.call_tool(
                                "list_vocal_results",
                                {"project_id": project_id, "detail": "full"},
                            ).parsed_json
                            or {}
                        )
                        retry_items = vocals_retry.get("items") or []
                        updated_backing = next(
                            (
                                i
                                for i in retry_items
                                if i.get("track_role") == "backing"
                                and i.get("status") == "ready"
                                and (i.get("backing_config") or {}).get("stft_mid") is False
                            ),
                            None,
                        ) or next(
                            (i for i in retry_items if i.get("track_role") == "backing" and i.get("status") == "ready"),
                            None,
                        )
                        if updated_backing is not None:
                            backing_item = updated_backing
            backing_id = str(backing_item["id"])
            bsegs = [
                {"begin_ms": s.get("begin_ms", s.get("beginMs")), "end_ms": s.get("end_ms", s.get("endMs")), **({"id": s["id"]} if s.get("id") else {})}
                for s in (backing_item.get("segments") or [])
            ]
            self.studio.call_tool(
                "edit_acoustics",
                {
                    "project_id": project_id,
                    "expected_revision": revision,
                    "track": "backing",
                    "analysis_id": backing_id,
                    "operations": [{"op": "replace_segments", "segments": bsegs}],
                },
            )
        return lead_id, backing_id

    def _resolve_alignment_models(self) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        models_resp = self.studio.call_tool("list_alignment_models", {}).parsed_json or {}
        models = models_resp.get("items") or []
        primary = _match_model_id(models, self.config.primary_alignment_model) or _match_model_id(models, "NextFire")
        if primary is None:
            raise RuntimeError("No ready Japanese alignment model found in Studio.")
        complementary: list[dict[str, Any]] = []
        for name in self.config.complementary_alignment_models:
            cand = _match_model_id(models, name)
            if cand is not None and cand["id"] != primary["id"]:
                complementary.append(cand)
        return primary, complementary

    def _run_whole_song_alignment(
        self,
        project_id: str,
        revision: str,
        model: dict[str, Any],
        *,
        apply_result: bool,
        line_role: str | None = None,
    ) -> tuple[str, str]:
        smart_extend = "auto" if model.get("recommended_smart_extend") else "off"
        preview_args: dict[str, Any] = {
            "project_id": project_id,
            "model_id": model["id"],
            "revision": revision,
            "convert_particles": True,
            "normalize_input": True,
            "smart_extend": smart_extend,
        }
        if line_role is not None:
            preview_args["line_role"] = line_role
        preview = self.studio.call_tool("preview_alignment", preview_args).parsed_json or {}

        start_args: dict[str, Any] = {
            "project_id": project_id,
            "revision": revision,
            "model_id": model["id"],
            "model_preview": preview.get("model_preview"),
            "convert_particles": True,
            "normalize_input": True,
            "audio_source": "vocals",
            "crop_vocals": True,
            "use_hints": False,
            "line_blank": False,
            "rest_blank": False,
            "rest_token": False,
            "smart_extend": smart_extend,
            "merge_short_gaps": True,
            "gap_threshold_ms": 100,
        }
        if line_role is not None:
            start_args["line_role"] = line_role
        start = self.studio.call_tool("start_alignment", start_args).parsed_json or {}
        job_id = str(start["job_id"])
        status = self.studio.poll_job(job_id)
        if status.get("status") != "succeeded":
            raise RuntimeError(f"Alignment {model['name']} failed: {status}")
        new_rev = revision
        if apply_result:
            applied = self.studio.call_tool(
                "apply_alignment_result",
                {
                    "job_id": job_id,
                    "project_id": project_id,
                    "expected_revision": revision,
                    "merge_short_gaps": True,
                    "gap_threshold_ms": 100,
                },
            ).parsed_json or {}
            new_rev = str(applied.get("new_revision") or applied.get("revision") or revision)
        return job_id, new_rev

    def _generate_candidates_and_snapshots(
        self,
        project_id: str,
        revision: str,
        lines: list[dict[str, Any]],
        run_dir: Path,
        *,
        complementary_models: list[dict[str, Any]],
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """Generate unapplied complementary candidates on the locked post-reading revision and sweep 3-track diffs."""
        line_role = "main" if self._has_background_lines(lines) else None
        candidate_job_ids: list[str] = []
        for cand in complementary_models:
            cid, _ = self._run_whole_song_alignment(
                project_id,
                revision,
                cand,
                apply_result=False,
                line_role=line_role,
            )
            candidate_job_ids.append(cid)

        snapshots: list[dict[str, Any]] = []
        if candidate_job_ids:
            for line in lines:
                lid = str(line.get("id") or line.get("line_id") or "")
                b, e = line.get("begin_ms"), line.get("end_ms")
                if not lid or b is None or e is None or e <= b:
                    continue
                res = self.studio.call_tool(
                    "compare_alignment_results",
                    {
                        "project_id": project_id,
                        "job_ids": candidate_job_ids[:2],
                        "line_id": lid,
                        "include_game_notes": True,
                    },
                )
                if res.is_error or not isinstance(res.parsed_json, dict):
                    continue
                snap = dict(res.parsed_json)
                if res.images and res.images[0].saved_path is not None:
                    snap["_image_path"] = str(res.images[0].saved_path)
                snapshots.append(snap)

        (run_dir / "three_model_diff.json").write_text(
            json.dumps(snapshots, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return candidate_job_ids, snapshots

    def run_stage0_prepare(
        self,
        project_id: str,
        run_dir: Path,
        *,
        lyrics_path: Path | None = None,
        extract_backing: bool = False,
        build_candidates: bool = False,
    ) -> Stage0Artifact:
        run_dir.mkdir(parents=True, exist_ok=True)
        summary = self.studio.call_tool("get_project_summary", {"project_id": project_id}).parsed_json or {}
        revision = str(summary.get("revision") or summary.get("current_revision") or "")

        line_count = (summary.get("counts") or {}).get("total_lines", summary.get("line_count", 0))
        if lyrics_path is not None and int(line_count or 0) == 0:
            raw_txt = lyrics_path.read_text(encoding="utf-8")
            imp = self.studio.call_tool(
                "import_lyrics",
                {
                    "project_id": project_id,
                    "content": raw_txt,
                    "format": "txt",
                    "mode": "replace_if_empty",
                    "expected_revision": revision,
                },
            ).parsed_json or {}
            revision = str(imp.get("new_revision") or imp.get("revision") or revision)

        # Resume deterministic preparation if import succeeded but segmentation did not.
        timed_count = (summary.get("counts") or {}).get("timed_lines")
        if lyrics_path is not None and (int(line_count or 0) == 0 or timed_count == 0):
            seg_w = self.studio.call_tool(
                "segment_lyrics",
                {
                    "project_id": project_id,
                    "expected_revision": revision,
                    "dry_run": False,
                    "target": "words",
                    "scope": {"all": True},
                    "options": {"split_cjk": True, "japanese_mora": True, "western": "word"},
                },
            ).parsed_json or {}
            revision = str(seg_w.get("new_revision") or seg_w.get("revision") or revision)

            ja = self.studio.call_tool("analyze_japanese_reading", {"project_id": project_id, "limit": 100}).parsed_json or {}
            ops = ja.get("suggested_operations") or ja.get("operations") or []
            if not ops:
                for line in ja.get("lines") or []:
                    spans = [
                        {"base_start": r["base_start"], "base_end": r["base_end"],
                         "base": r["base"], "readings": [r["reading"]]}
                        for r in line.get("ranges") or [] if r.get("reading")
                    ]
                    if spans:
                        ops.append({"mode": "set_line_spans", "line_id": line["line_id"], "spans": spans})
            if ops:
                ap = self.studio.call_tool(
                    "apply_readings",
                    {"project_id": project_id, "expected_revision": revision, "operations": ops},
                ).parsed_json or {}
                revision = str(ap.get("new_revision") or ap.get("revision") or revision)

            seg_r = self.studio.call_tool(
                "segment_lyrics",
                {
                    "project_id": project_id,
                    "expected_revision": revision,
                    "dry_run": False,
                    "target": "ruby",
                    "scope": {"all": True},
                    "options": {"split_cjk": True, "japanese_mora": True},
                },
            ).parsed_json or {}
            revision = str(seg_r.get("new_revision") or seg_r.get("revision") or revision)

        lead_id, backing_id = self._ensure_vocal_and_pitch(project_id, extract_backing=extract_backing)
        revision, current_lines = self._fetch_all_lyrics(project_id)
        line_role = "main" if self._has_background_lines(current_lines) else None

        primary, complementary = self._resolve_alignment_models()
        primary_job_id, revision = self._run_whole_song_alignment(
            project_id,
            revision,
            primary,
            apply_result=True,
            line_role=line_role,
        )
        revision, initial_lines = self._fetch_all_lyrics(project_id)
        (run_dir / "initial_timeline.json").write_text(
            json.dumps({"project_id": project_id, "revision": revision, "lines": initial_lines}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        phonetics = self.studio.call_tool(
            "inspect_alignment_phonetics",
            {"project_id": project_id, "job_id": primary_job_id, "detail": "summary"},
        ).parsed_json
        anomalies = self.studio.call_tool(
            "inspect_alignment_anomalies",
            {"project_id": project_id, "mode": "balanced"},
        ).parsed_json

        candidate_job_ids: list[str] = []
        compare_snapshots: list[dict[str, Any]] = []
        if build_candidates:
            candidate_job_ids, compare_snapshots = self._generate_candidates_and_snapshots(
                project_id,
                revision,
                initial_lines,
                run_dir,
                complementary_models=complementary,
            )

        artifact = Stage0Artifact(
            project_id=project_id,
            revision=revision,
            primary_model_id=str(primary["id"]),
            primary_job_id=primary_job_id,
            candidate_job_ids=candidate_job_ids,
            vocal_result_id=lead_id,
            backing_result_id=backing_id,
            phonetics_summary=phonetics if isinstance(phonetics, dict) else None,
            anomalies_summary=anomalies if isinstance(anomalies, dict) else None,
            lyrics_lines=initial_lines,
            compare_snapshots=compare_snapshots,
        )
        (run_dir / "stage0_state.json").write_text(
            json.dumps(
                {
                    "project_id": artifact.project_id,
                    "revision": artifact.revision,
                    "primary_model_id": artifact.primary_model_id,
                    "primary_job_id": artifact.primary_job_id,
                    "candidate_job_ids": artifact.candidate_job_ids,
                    "vocal_result_id": artifact.vocal_result_id,
                    "backing_result_id": artifact.backing_result_id,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return artifact

    def run_stage1_reading_audit(
        self,
        stage0: Stage0Artifact,
        run_dir: Path,
        *,
        song_title: str = "",
    ) -> InnerLoopResult:
        if self.llm is None:
            raise RuntimeError("LLM client is required for Stage 1 reading audit.")
        policy = self.config.policy
        router = ToolRouter(
            self.studio,
            self.search,
            allow_audio_excerpt=self.config.allow_audio_excerpt,
        )
        loop = InnerAgentLoop(
            self.llm,
            router,
            image_injection_mode=self.config.image_injection_mode,
            max_images_in_context=policy.max_images_in_context,
            duplicate_repeat_limit=policy.duplicate_repeat_limit,
            compact_threshold_tokens=policy.compact_threshold_tokens,
            context_refresh_fn=lambda: self._build_live_context_snapshot(stage0.project_id),
            trace_path=run_dir / "trace_stage1_reading.jsonl",
        )
        system_prompt = (
            "你负责初轴重排前的歌词结构准备（括号语义核查与拆分）与读音/义训审计。请按以下两步顺序执行：\n\n"
            "### 第一步：括号内容语义核查与结构处理\n"
            "- 纯文本歌词中的括号内容（`(...)` / `（...）`）**不要预设为背景句**，需结合上下文、声学读音摘要"
            "或联网非计时歌词资料（`web_search` / `web_fetch`）辨别其实际含义：\n"
            "  1. **背景叠唱 / 和声 / 伴唱喊词**：使用 `edit_lyrics` 从主唱行剥离括号内容并拆分为独立背景行，"
            "设置 `background_of` 关联到对应主唱行，完整保留背景唱词文本；不要用清空时间或压缩窗口代替结构拆分；\n"
            "  2. **义训 / 振假名读音标注**（如 `漢字(よみ)`）：将其转化为对应词的读音（`apply_readings`）"
            "并清理正文中的括号标注，切勿拆成背景行；\n"
            "  3. **正文固有写法或装饰标记**：按实际演唱文本保留或清理。\n"
            "- 拆分或修改任意行文本后，务必对受影响的主唱行与新建背景行补齐分词（`segment_lyrics(target='words')`）、"
            "日语注音（`analyze_japanese_reading` + `apply_readings`）和注音分词（`segment_lyrics(target='ruby')`），"
            "保证主唱与背景行都具备完整读音结构。\n\n"
            "### 第二步：全曲读音与义训完整核对\n"
            "结合下方的全曲声学读音摘要（`inspect_alignment_phonetics(detail='summary')`）与联网非计时歌词资料，"
            "逐行完整核对整曲每一行的日语读音、义训与多音字（**不要只看 `low_chars` 告警**）：\n"
            "1. 逐行比对 `expected_romaji` 与自由解码 `decoded_romaji`：凡出现音拍数增减（如「私」默认注为 `わたくし` "
            "而自由解码为 `わたし`）、多音汉字、义训或明显读音分歧的行，均调用 `detail='full'` + `candidates` 核实；\n"
            "2. 构造 `candidates` 时助词必须显式写发音（わ/え/お），英文义训用片假名音拍写入合并正文；\n"
            "3. 确认替代读音符合声学与词义/演唱依据后，用 `apply_readings` / `edit_lyrics` 在全曲主唱与背景行中统一修改，"
            "并在改音后补齐 `segment_lyrics(target='ruby')`；单字辅音/元音软化且无合法替代读音的属唱腔噪声，直接忽略；\n"
            "4. 确认无误后简明汇报结构处理与读音改动并立即结束，严禁修改时间轴"
            "（若拆分了背景行或改了读音，外层脚本会自动重跑主唱初轴对齐，背景行留待 Stage 2 在背景轨局部对齐）。"
        )
        paren_lines = _find_parenthesized_lines(stage0.lyrics_lines)
        paren_section = ""
        if paren_lines:
            rows = "\n".join(f"- L{idx} (`{lid}`): {text}" for idx, lid, text in paren_lines)
            paren_section = (
                f"\n\n### 检测到含括号候选行（共 {len(paren_lines)} 行，请结合上下文或联网资料判断是背景叠唱、义训读音还是正文）\n"
                f"{rows}\n"
            )
        phonetics_md = _render_phonetics_summary_table(stage0.phonetics_summary)
        user_prompt = (
            f"项目 ID: `{stage0.project_id}`，曲目: `{song_title or stage0.project_id}`，"
            f"初轴任务 ID: `{stage0.primary_job_id}`，当前修订: `{stage0.revision}`。"
            f"{paren_section}\n"
            "以下是全曲声学读音对照摘要（请逐行完整核对 `expected_romaji` 与 `decoded_romaji`）：\n\n"
            f"{phonetics_md}"
        )
        return loop.run(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            allowed_tools=resolve_allowed_tools(policy.tool_policy, stage="reading"),
            max_steps=policy.max_steps_reading,
            reasoning_effort=policy.reasoning_effort_reading,
            run_label=f"Stage 1 结构与读音审计 ({song_title or stage0.project_id})",
        )

    def _build_stage2_chunks(
        self,
        lines: list[dict[str, Any]],
        *,
        project_id: str,
        revision: str,
        candidate_job_ids: list[str] | None,
        anomalies_payload: dict[str, Any] | None,
        phonetics_payload: dict[str, Any] | None,
        compare_snapshots: list[dict[str, Any]] | None,
    ) -> list[ChunkSpec]:
        policy = self.config.policy
        if policy.session_mode == "risk_clustered":
            return build_risk_clusters(
                lines,
                project_id=project_id,
                revision=revision,
                candidate_job_ids=candidate_job_ids,
                anomalies_payload=anomalies_payload,
                phonetics_payload=phonetics_payload,
                compare_snapshots=compare_snapshots,
                risk_cluster_size=policy.risk_cluster_size,
                filter_mode=policy.filter_mode,
            )
        if policy.session_mode == "continuous" or policy.chunk_size <= 0:
            profiles, adv_md = build_advisory_map(
                lines,
                anomalies_payload=anomalies_payload,
                phonetics_payload=phonetics_payload,
                compare_snapshots=compare_snapshots,
            )
            brief = (
                f"## 全曲连贯精调简报\n\n"
                f"- `project_id`: `{project_id}`\n"
                f"- `revision`: `{revision}`\n"
                f"- `candidate_job_ids`: `{json.dumps(candidate_job_ids or [])}`\n\n"
                f"{adv_md}\n"
            )
            return [
                ChunkSpec(
                    chunk_index=0,
                    start_line_num=1,
                    end_line_num=len(lines),
                    core_line_ids=[p.line_id for p in profiles],
                    context_line_ids=[p.line_id for p in profiles],
                    profiles=profiles,
                    brief_markdown=brief,
                )
            ]
        return build_chunks(
            lines,
            project_id=project_id,
            revision=revision,
            candidate_job_ids=candidate_job_ids,
            anomalies_payload=anomalies_payload,
            phonetics_payload=phonetics_payload,
            compare_snapshots=compare_snapshots,
            chunk_size=policy.chunk_size,
            chunk_overlap=policy.chunk_overlap,
            filter_mode=policy.filter_mode,
            skip_clean_chunks=(policy.filter_mode == "hard_skip"),
        )

    def run_stage2_chunked_refine(
        self,
        project_id: str,
        run_dir: Path,
        *,
        candidate_job_ids: list[str] | None = None,
        anomalies_payload: dict[str, Any] | None = None,
        phonetics_payload: dict[str, Any] | None = None,
        compare_snapshots: list[dict[str, Any]] | None = None,
    ) -> list[tuple[ChunkSpec, InnerLoopResult]]:
        if self.llm is None:
            raise RuntimeError("LLM client is required for Stage 2 refinement.")
        policy = self.config.policy
        revision, lines = self._fetch_all_lyrics(project_id)
        chunks = self._build_stage2_chunks(
            lines,
            project_id=project_id,
            revision=revision,
            candidate_job_ids=candidate_job_ids,
            anomalies_payload=anomalies_payload,
            phonetics_payload=phonetics_payload,
            compare_snapshots=compare_snapshots,
        )
        if not chunks:
            return []

        worker_prompt = self.config.worker_prompt_path.read_text(encoding="utf-8")
        allowed_tools = resolve_allowed_tools(policy.tool_policy, stage="refine")
        router = ToolRouter(
            self.studio,
            self.search,
            allow_audio_excerpt=self.config.allow_audio_excerpt,
        )
        results: list[tuple[ChunkSpec, InnerLoopResult]] = []
        for chunk in chunks:
            loop = InnerAgentLoop(
                self.llm,
                router,
                image_injection_mode=self.config.image_injection_mode,
                max_images_in_context=policy.max_images_in_context,
                duplicate_repeat_limit=policy.duplicate_repeat_limit,
                compact_threshold_tokens=policy.compact_threshold_tokens,
                context_refresh_fn=lambda: self._build_live_context_snapshot(project_id),
                trace_path=run_dir / f"trace_stage2_chunk_{chunk.chunk_index + 1:02d}.jsonl",
            )
            # Refresh current revision into brief when previous chunks edited the project.
            cur_rev, _ = self._fetch_all_lyrics(project_id)
            brief_text = chunk.brief_markdown.replace(f"`{revision}`", f"`{cur_rev}`", 1) if cur_rev != revision else chunk.brief_markdown
            line_scope = frozenset(chunk.core_line_ids) if policy.enforce_line_scope else None
            initial_imgs = chunk.cached_images if policy.tool_policy == "minimal" else None
            res = loop.run(
                system_prompt=worker_prompt,
                user_prompt=brief_text,
                allowed_tools=allowed_tools,
                allowed_line_ids=line_scope,
                initial_images=initial_imgs,
                max_steps=policy.max_steps_refine,
                reasoning_effort=policy.reasoning_effort_refine,
                run_label=f"Stage 2 Chunk {chunk.chunk_index + 1:02d} (L{chunk.start_line_num}-L{chunk.end_line_num})",
            )
            results.append((chunk, res))
        return results

    def _build_live_context_snapshot(self, project_id: str) -> str:
        """Fetch compact live project state (current revision + line table) for post-compaction continuity."""
        try:
            revision, lines = self._fetch_all_lyrics(project_id)
        except Exception as exc:
            return f"（自动刷新项目状态失败：{exc}；请调用 `get_project_summary` / `get_lyrics` 获取最新修订）"
        rows = [
            "### 当前项目实时状态快照（压缩后自动刷新）",
            f"- 最新 `revision`: `{revision}` | 总行数: `{len(lines)}`",
            "| 行号 | line_id | 角色 | 范围 (ms) | skip_align | 正文 |",
            "| ---: | :--- | :--- | :--- | :--- | :--- |",
        ]
        for idx, ln in enumerate(lines, start=1):
            lid = str(ln.get("id") or ln.get("line_id") or "")
            is_bg = bool(ln.get("background_of") or ln.get("is_background"))
            role = f"背景({ln.get('background_of')})" if is_bg else "主唱"
            b, e = ln.get("begin_ms"), ln.get("end_ms")
            rng = f"{b}-{e}" if b is not None and e is not None else "MISSING"
            skip = "true" if ln.get("skip_alignment") else "false"
            text = str(ln.get("text") or "").replace("|", "\\|")
            rows.append(f"| L{idx} | `{lid}` | {role} | {rng} | {skip} | {text} |")
        return "\n".join(rows)

    def run_unified_session(
        self,
        project_id: str,
        run_dir: Path,
        *,
        song_title: str = "",
        lyrics_path: Path | None = None,
        extract_backing: bool = False,
        stage0: Stage0Artifact | None = None,
    ) -> InnerLoopResult:
        """Single continuous session for autonomous / unified policy profiles."""
        if self.llm is None:
            raise RuntimeError("LLM client is required for unified autonomous session.")
        policy = self.config.policy
        worker_prompt = self.config.worker_prompt_path.read_text(encoding="utf-8")
        allowed_tools = resolve_allowed_tools(policy.tool_policy, stage="unified")
        router = ToolRouter(
            self.studio,
            self.search,
            allow_audio_excerpt=self.config.allow_audio_excerpt,
        )
        loop = InnerAgentLoop(
            self.llm,
            router,
            image_injection_mode=self.config.image_injection_mode,
            max_images_in_context=policy.max_images_in_context,
            duplicate_repeat_limit=policy.duplicate_repeat_limit,
            compact_threshold_tokens=policy.compact_threshold_tokens,
            context_refresh_fn=lambda: self._build_live_context_snapshot(project_id),
            trace_path=run_dir / "trace_unified.jsonl",
        )

        prompt_parts = [
            f"## 自主连贯工作任务 — {song_title or project_id}",
            "",
            f"- `project_id`: `{project_id}`",
            f"- `extract_backing`: `{extract_backing}`",
            f"- `allow_audio_excerpt`: `{self.config.allow_audio_excerpt}`",
        ]
        if lyrics_path is not None and lyrics_path.is_file():
            raw_lyrics = lyrics_path.read_text(encoding="utf-8")
            prompt_parts.extend(
                [
                    f"- 本地纯文本歌词文件：`{lyrics_path}`（如项目当前为空请直接导入）",
                    "",
                    "<details><summary>纯文本歌词内容</summary>",
                    "",
                    "```text",
                    raw_lyrics[:16000],
                    "```",
                    "",
                    "</details>",
                ]
            )
        if stage0 is not None:
            prompt_parts.extend(
                [
                    "",
                    "### 已由 Stage 0 预完成的基线状态",
                    f"- `revision`: `{stage0.revision}`",
                    f"- `vocal_result_id`: `{stage0.vocal_result_id}`",
                    f"- `backing_result_id`: `{stage0.backing_result_id}`",
                    f"- `primary_job_id`: `{stage0.primary_job_id}`",
                    f"- `candidate_job_ids`: `{json.dumps(stage0.candidate_job_ids)}`",
                ]
            )
            paren_lines = _find_parenthesized_lines(stage0.lyrics_lines)
            if paren_lines:
                prompt_parts.append("")
                prompt_parts.append(f"#### 原始文本含括号候选行（共 {len(paren_lines)} 行）")
                for idx, lid, text in paren_lines:
                    prompt_parts.append(f"- L{idx} (`{lid}`): {text}")
            if stage0.phonetics_summary:
                prompt_parts.extend(
                    [
                        "",
                        "#### 全曲声学读音对照摘要（请逐行完整核对 `expected_romaji` 与 `decoded_romaji`）",
                        _render_phonetics_summary_table(stage0.phonetics_summary),
                    ]
                )
            if stage0.compare_snapshots:
                _, adv_md = build_advisory_map(
                    stage0.lyrics_lines,
                    anomalies_payload=stage0.anomalies_summary,
                    phonetics_payload=stage0.phonetics_summary,
                    compare_snapshots=stage0.compare_snapshots,
                )
                prompt_parts.extend(["", adv_md])
        else:
            prompt_parts.extend(
                [
                    "",
                    "当前未预跑 Stage 0，请自行调用 `get_project_summary` 查明项目现状，"
                    "连贯完成歌词导入/检索、分词注音、人声（与背景）分离、GAME 音符就绪确认、"
                    "主轴对齐与读音/背景结构核查、三轨对比与全曲可视化精调。",
                ]
            )

        return loop.run(
            system_prompt=worker_prompt,
            user_prompt="\n".join(prompt_parts),
            allowed_tools=allowed_tools,
            max_steps=policy.max_steps_refine,
            reasoning_effort=policy.reasoning_effort_refine,
            run_label=f"Unified Autonomous ({song_title or project_id})",
        )

    def run_stage3_finalize(
        self,
        project_id: str,
        run_dir: Path,
        *,
        apply_smooth: bool = True,
    ) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
        revision, _ = self._fetch_all_lyrics(project_id)
        preview = self.studio.call_tool(
            "batch_edit_lyrics",
            {
                "project_id": project_id,
                "expected_revision": revision,
                "dry_run": True,
                "scope": {"all": True},
                "action": {"type": "smooth", "threshold_ms": 99, "include_non_cjk": True},
            },
        ).parsed_json or {}
        if apply_smooth and int(preview.get("changed_count") or preview.get("hit_count") or 0) > 0:
            applied = self.studio.call_tool(
                "batch_edit_lyrics",
                {
                    "project_id": project_id,
                    "expected_revision": revision,
                    "dry_run": False,
                    "scope": {"all": True},
                    "action": {"type": "smooth", "threshold_ms": 99, "include_non_cjk": True},
                },
            ).parsed_json or {}
            revision = str(applied.get("new_revision") or applied.get("revision") or revision)

        revision, final_lines = self._fetch_all_lyrics(project_id)
        validation = validate_lyrics_structure(final_lines)
        (run_dir / "final_lyrics.json").write_text(
            json.dumps({"project_id": project_id, "revision": revision, "lines": final_lines}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Export clean editable_ttml and optional exchange_ttml (stripping any prepended MCP JSON metadata block).
        editable_res = self.studio.call_tool("get_lyrics", {"project_id": project_id, "format": "editable_ttml"})
        if editable_res.is_error or not editable_res.combined_text:
            editable_res = self.studio.call_tool("get_lyrics", {"project_id": project_id, "format": "ttml"})
        editable_xml = _extract_ttml_xml(editable_res) if not editable_res.is_error else None
        if editable_xml:
            (run_dir / "final_editable.ttml").write_text(editable_xml, encoding="utf-8")
            validation["editable_ttml_xml_valid"] = _is_valid_xml(editable_xml)
            if not validation["editable_ttml_xml_valid"]:
                validation["clean"] = False
        else:
            validation["editable_ttml_xml_valid"] = False

        exchange_res = self.studio.call_tool("get_lyrics", {"project_id": project_id, "format": "exchange_ttml"})
        exchange_xml = _extract_ttml_xml(exchange_res) if not exchange_res.is_error else None
        if exchange_xml:
            (run_dir / "final_exchange.ttml").write_text(exchange_xml, encoding="utf-8")
            validation["exchange_ttml_xml_valid"] = _is_valid_xml(exchange_xml)
            if not validation["exchange_ttml_xml_valid"]:
                validation["clean"] = False
        else:
            validation["exchange_ttml_xml_valid"] = False

        (run_dir / "validation.json").write_text(
            json.dumps(validation, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return revision, validation, final_lines

    def run_song(
        self,
        project_id: str,
        *,
        song_title: str = "",
        lyrics_path: Path | None = None,
        extract_backing: bool = False,
        skip_reading_audit: bool = False,
    ) -> PipelineSummary:
        policy = self.config.policy
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_dir = self.config.runs_dir / f"{project_id[:8]}_{ts}"
        run_dir.mkdir(parents=True, exist_ok=True)
        self.studio.evidence_dir = run_dir / "evidence"

        total_prompt = 0
        total_comp = 0
        total_imgs = 0
        stage1_result: InnerLoopResult | None = None
        unified_result: InnerLoopResult | None = None
        chunk_results: list[tuple[ChunkSpec, InnerLoopResult]] = []

        if policy.stage_coupling == "unified" and policy.session_mode == "continuous":
            stage0: Stage0Artifact | None = None
            if policy.bootstrap_stage0:
                stage0 = self.run_stage0_prepare(
                    project_id,
                    run_dir,
                    lyrics_path=lyrics_path,
                    extract_backing=extract_backing,
                    build_candidates=True,
                )
                initial_rev = stage0.revision
                initial_lines = stage0.lyrics_lines
            else:
                initial_rev, initial_lines = self._fetch_all_lyrics(project_id)
                (run_dir / "initial_timeline.json").write_text(
                    json.dumps(
                        {"project_id": project_id, "revision": initial_rev, "lines": initial_lines},
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )

            unified_result = self.run_unified_session(
                project_id,
                run_dir,
                song_title=song_title,
                lyrics_path=lyrics_path,
                extract_backing=extract_backing,
                stage0=stage0,
            )
            total_prompt += unified_result.stats.prompt_tokens
            total_comp += unified_result.stats.completion_tokens
            total_imgs += unified_result.stats.images_viewed
        else:
            # Staged flow: Stage 0a (primary only) -> Stage 1 (reading audit) -> optional re-align ->
            # Stage 0b (candidates + pre-edit 3-track/GAME snapshot) -> Stage 2 (risk-clustered / chunked).
            stage0 = self.run_stage0_prepare(
                project_id,
                run_dir,
                lyrics_path=lyrics_path,
                extract_backing=extract_backing,
                build_candidates=False,
            )
            initial_rev = stage0.revision
            initial_lines = stage0.lyrics_lines

            if not skip_reading_audit and self.llm is not None:
                stage1_result = self.run_stage1_reading_audit(stage0, run_dir, song_title=song_title)
                total_prompt += stage1_result.stats.prompt_tokens
                total_comp += stage1_result.stats.completion_tokens
                total_imgs += stage1_result.stats.images_viewed

                post_s1_rev, post_s1_lines = self._fetch_all_lyrics(project_id)
                if post_s1_rev and post_s1_rev != stage0.revision:
                    primary, _ = self._resolve_alignment_models()
                    line_role = "main" if self._has_background_lines(post_s1_lines) else None
                    new_job_id, new_rev = self._run_whole_song_alignment(
                        project_id,
                        post_s1_rev,
                        primary,
                        apply_result=True,
                        line_role=line_role,
                    )
                    new_rev, new_lines = self._fetch_all_lyrics(project_id)
                    stage0.primary_job_id = new_job_id
                    stage0.revision = new_rev
                    stage0.lyrics_lines = new_lines
                    initial_rev = new_rev
                    initial_lines = new_lines
                    (run_dir / "initial_timeline.json").write_text(
                        json.dumps(
                            {"project_id": project_id, "revision": new_rev, "lines": new_lines},
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    stage0.phonetics_summary = self.studio.call_tool(
                        "inspect_alignment_phonetics",
                        {"project_id": project_id, "job_id": new_job_id, "detail": "summary"},
                    ).parsed_json
                    stage0.anomalies_summary = self.studio.call_tool(
                        "inspect_alignment_anomalies",
                        {"project_id": project_id, "mode": "balanced"},
                    ).parsed_json

            _, complementary = self._resolve_alignment_models()
            cand_ids, cmp_snaps = self._generate_candidates_and_snapshots(
                project_id,
                stage0.revision,
                stage0.lyrics_lines,
                run_dir,
                complementary_models=complementary,
            )
            stage0.candidate_job_ids = cand_ids
            stage0.compare_snapshots = cmp_snaps

            chunk_results = self.run_stage2_chunked_refine(
                project_id,
                run_dir,
                candidate_job_ids=stage0.candidate_job_ids,
                anomalies_payload=stage0.anomalies_summary,
                phonetics_payload=stage0.phonetics_summary,
                compare_snapshots=stage0.compare_snapshots,
            )
            for _, res in chunk_results:
                total_prompt += res.stats.prompt_tokens
                total_comp += res.stats.completion_tokens
                total_imgs += res.stats.images_viewed

        final_rev, validation, final_lines = self.run_stage3_finalize(project_id, run_dir)
        diff = build_timeline_diff(initial_lines, final_lines)
        (run_dir / "timeline_diff.json").write_text(
            json.dumps(diff, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        review_md = render_review_report(
            project_id=project_id,
            song_title=song_title,
            model_name=self.llm.model if self.llm is not None else self.config.llm_model,
            initial_revision=initial_rev,
            final_revision=final_rev,
            validation=validation,
            diff=diff,
            stage1_result=stage1_result,
            chunk_results=chunk_results,
            profile_name=policy.profile_name,
            unified_result=unified_result,
        )
        (run_dir / "review_report.md").write_text(review_md, encoding="utf-8")

        summary = PipelineSummary(
            project_id=project_id,
            run_dir=run_dir,
            initial_revision=initial_rev,
            final_revision=final_rev,
            chunks_run=len(chunk_results) + (1 if unified_result is not None else 0),
            profile_name=policy.profile_name,
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_comp,
            total_images_viewed=total_imgs,
            validation=validation,
        )
        (run_dir / "pipeline_summary.json").write_text(
            json.dumps(
                {
                    "project_id": summary.project_id,
                    "profile": summary.profile_name,
                    "initial_revision": summary.initial_revision,
                    "final_revision": summary.final_revision,
                    "chunks_run": summary.chunks_run,
                    "total_prompt_tokens": summary.total_prompt_tokens,
                    "total_completion_tokens": summary.total_completion_tokens,
                    "total_images_viewed": summary.total_images_viewed,
                    "changed_lines": diff["changed_line_count"],
                    "changed_units": diff["changed_unit_count"],
                    "review_report": str(run_dir / "review_report.md"),
                    "validation": summary.validation,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return summary
