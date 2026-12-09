from __future__ import annotations

import base64
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .llm_client import OpenAICompatLLMClient
from .tool_router import ToolRouter


@dataclass
class InnerLoopStats:
    steps: int = 0
    tool_calls: int = 0
    images_viewed: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    compactions: int = 0
    elapsed_s: float = 0.0
    stopped_reason: str = "completed"


@dataclass
class InnerLoopResult:
    final_text: str
    stats: InnerLoopStats
    messages: list[dict[str, Any]] = field(default_factory=list)
    trace_jsonl_path: Path | None = None
    trace_markdown_path: Path | None = None


class InnerAgentLoop:
    """Single-stage / single-cluster / continuous tool-calling loop with reasoning archive and tunable guardrails."""

    def __init__(
        self,
        llm: OpenAICompatLLMClient,
        router: ToolRouter,
        *,
        image_injection_mode: str = "tool_content",
        max_images_in_context: int = 10,  # 0 disables old-image folding
        duplicate_repeat_limit: int = 2,
        compact_threshold_tokens: int = 0,  # 0 disables checkpoint compaction
        context_refresh_fn: Callable[[], str] | None = None,
        trace_path: Path | None = None,
        markdown_trace_path: Path | None = None,
        tool_result_archive_chars: int = 8000,
    ) -> None:
        self.llm = llm
        self.router = router
        self.image_injection_mode = image_injection_mode
        self.max_images_in_context = max(0, max_images_in_context)
        self.duplicate_repeat_limit = max(1, duplicate_repeat_limit)
        self.compact_threshold_tokens = max(0, compact_threshold_tokens)
        self.context_refresh_fn = context_refresh_fn
        self.trace_path = trace_path
        self.markdown_trace_path = markdown_trace_path or (
            trace_path.with_suffix(".md") if trace_path is not None else None
        )
        self.tool_result_archive_chars = max(500, tool_result_archive_chars)

    def _log_event(self, event: dict[str, Any]) -> None:
        if self.trace_path is None:
            return
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts": datetime.now(timezone.utc).isoformat(), **event}
        with self.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _append_md(self, text: str) -> None:
        if self.markdown_trace_path is None:
            return
        self.markdown_trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.markdown_trace_path.open("a", encoding="utf-8") as fh:
            fh.write(text)

    def _rel_evidence_path(self, img_path: Path) -> str:
        if self.markdown_trace_path is None:
            return str(img_path)
        try:
            return str(img_path.relative_to(self.markdown_trace_path.parent))
        except ValueError:
            return str(img_path)

    def _prune_old_images(self, messages: list[dict[str, Any]]) -> int:
        """Keep at most `max_images_in_context` image blocks (0 disables folding); replace older ones with placeholders."""
        if self.max_images_in_context <= 0:
            return 0
        image_positions: list[tuple[int, int]] = []
        for m_idx, msg in enumerate(messages):
            content = msg.get("content")
            if isinstance(content, list):
                for b_idx, block in enumerate(content):
                    if isinstance(block, dict) and block.get("type") == "image_url":
                        image_positions.append((m_idx, b_idx))
        overflow = len(image_positions) - self.max_images_in_context
        if overflow <= 0:
            return 0
        for m_idx, b_idx in image_positions[:overflow]:
            messages[m_idx]["content"][b_idx] = {
                "type": "text",
                "text": "[Earlier visual image folded to preserve context budget; refer to saved JSON and notes.]",
            }
        return overflow

    def _compact_conversation(
        self,
        *,
        messages: list[dict[str, Any]],
        system_prompt: str,
        original_user_prompt: str,
        step: int,
        before_prompt_tokens: int,
        stats: InnerLoopStats,
    ) -> list[dict[str, Any]]:
        """Ask the model for a structured handoff memo and reset message history to clear reasoning/tool bloat."""
        compact_prompt = (
            "当前对话上下文已达到压缩阈值。请停止调用工具，用简洁、结构化的方式输出一份**工作交接单**（控制在 800 字以内），"
            "以便清理历史思考链与旧工具快照后无缝继续：\n"
            "1. **全曲已确立的统一决策**：已查证的官方歌词/读音修正、背景行判定规则与背景轨核查结果；\n"
            "2. **已完成精调的行范围与关键改动**；\n"
            "3. **当前正在处理与剩余待处理的重点行**（注明具体问题与下一步动作）。"
        )
        compact_messages = list(messages)
        compact_messages.append({"role": "user", "content": compact_prompt})
        resp = self.llm.chat(
            compact_messages,
            tools=None,
            reasoning_effort="low",
            max_tokens=4096,
        )
        stats.prompt_tokens += resp.usage.prompt_tokens
        stats.completion_tokens += resp.usage.completion_tokens
        stats.reasoning_tokens += resp.usage.reasoning_tokens
        stats.cached_tokens += resp.usage.cached_tokens
        stats.compactions += 1

        handoff_memo = resp.content.strip() or "(模型未返回交接摘要)"
        live_snapshot = ""
        if self.context_refresh_fn is not None:
            try:
                live_snapshot = self.context_refresh_fn().strip()
            except Exception as exc:
                live_snapshot = f"（刷新实时状态失败：{exc}）"

        self._log_event(
            {
                "type": "compaction",
                "step": step,
                "compaction_index": stats.compactions,
                "before_prompt_tokens": before_prompt_tokens,
                "usage": resp.usage.__dict__,
                "handoff_memo": handoff_memo,
            }
        )
        self._append_md(
            f"## Context Compaction #{stats.compactions} (after Step {step}, prompt_tokens={before_prompt_tokens})\n\n"
            f"{handoff_memo}\n\n"
        )

        preserved_brief = original_user_prompt
        if len(preserved_brief) > 12000:
            preserved_brief = preserved_brief[:12000] + "\n... [原始简报过长已截断，请以实时状态和交接单为准]"

        rebuilt_parts = [
            preserved_brief,
            "",
            f"## 上下文压缩交接单（Checkpoint #{stats.compactions}）",
            "",
            handoff_memo,
        ]
        if live_snapshot:
            rebuilt_parts.extend(["", live_snapshot])
        rebuilt_parts.extend(
            [
                "",
                "历史思考链与过期工具快照已清理。请直接基于以上交接单与最新项目状态继续推进剩余精调，不要重复已完成行的核查；"
                "但交接单中尚未经窄窗声谱/解码复核的背景行时间应视为待验证，不得盲目沿用。",
            ]
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n".join(rebuilt_parts)},
        ]

    def _build_initial_user_content(
        self,
        user_prompt: str,
        initial_images: list[tuple[str, Path]] | None,
        stats: InnerLoopStats,
    ) -> str | list[dict[str, Any]]:
        if not initial_images:
            return user_prompt
        valid_imgs = [(label, path) for label, path in initial_images if path.is_file()]
        if not valid_imgs:
            return user_prompt
        blocks: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for label, img_path in valid_imgs:
            raw = img_path.read_bytes()
            mime = "image/jpeg" if img_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
            b64 = base64.b64encode(raw).decode("ascii")
            blocks.append(
                {
                    "type": "text",
                    "text": f"[Pre-rendered 3-track + GAME comparison image for {label}: {img_path.name}]",
                }
            )
            blocks.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
            stats.images_viewed += 1
        return blocks

    def run(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        allowed_tools: frozenset[str] | None = None,
        allowed_line_ids: frozenset[str] | None = None,
        initial_images: list[tuple[str, Path]] | None = None,
        max_steps: int = 28,
        reasoning_effort: str | None = None,
        run_label: str = "",
    ) -> InnerLoopResult:
        t0 = time.monotonic()
        stats = InnerLoopStats()
        tools = self.router.openai_tools(allowed_names=allowed_tools)
        user_content = self._build_initial_user_content(user_prompt, initial_images, stats)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        last_signature: str | None = None
        repeat_count = 0

        self._log_event(
            {
                "type": "session_start",
                "label": run_label,
                "model": self.llm.model,
                "reasoning_effort": reasoning_effort,
                "max_images_in_context": self.max_images_in_context,
                "duplicate_repeat_limit": self.duplicate_repeat_limit,
                "allowed_tools": sorted(allowed_tools) if allowed_tools is not None else None,
                "allowed_line_ids": sorted(allowed_line_ids) if allowed_line_ids is not None else None,
                "initial_images": [str(p) for _, p in (initial_images or []) if p.is_file()],
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )
        if self.markdown_trace_path is not None:
            header = [
                f"# 推理与执行复盘记录{f' — {run_label}' if run_label else ''}",
                "",
                f"- 模型：`{self.llm.model}`",
                f"- `reasoning_effort`：`{reasoning_effort or 'default'}`",
                f"- 最大步数：`{max_steps}` | 图像折叠上限：`{self.max_images_in_context or 'unlimited'}`",
                "",
                "<details><summary>任务输入（User Prompt）</summary>",
                "",
                user_prompt,
                "",
                "</details>",
                "",
            ]
            if initial_images:
                valid = [(lbl, p) for lbl, p in initial_images if p.is_file()]
                if valid:
                    header.append("### 预挂载三轨对比图")
                    header.append("")
                    for lbl, p in valid:
                        header.append(f"- {lbl}: ![{p.name}]({self._rel_evidence_path(p)})")
                    header.append("")
            self.markdown_trace_path.parent.mkdir(parents=True, exist_ok=True)
            self.markdown_trace_path.write_text("\n".join(header), encoding="utf-8")

        for step in range(1, max_steps + 1):
            stats.steps = step
            folded_count = self._prune_old_images(messages)
            resp = self.llm.chat(messages, tools=tools, reasoning_effort=reasoning_effort)
            stats.prompt_tokens += resp.usage.prompt_tokens
            stats.completion_tokens += resp.usage.completion_tokens
            stats.reasoning_tokens += resp.usage.reasoning_tokens
            stats.cached_tokens += resp.usage.cached_tokens

            tc_records = [
                {
                    "id": tc.id,
                    "name": tc.name,
                    "arguments": tc.arguments,
                    "raw_arguments": tc.raw_arguments,
                }
                for tc in resp.tool_calls
            ]
            output_rate = resp.effective_output_tokens_per_s
            self._log_event(
                {
                    "type": "llm_turn",
                    "step": step,
                    "latency_s": round(resp.latency_s, 3),
                    "effective_output_tokens_per_s": round(output_rate, 3) if output_rate is not None else None,
                    "finish_reason": resp.finish_reason,
                    "folded_images": folded_count,
                    "usage": resp.usage.__dict__,
                    "reasoning_content": resp.reasoning_content,
                    "content": resp.content,
                    "tool_calls": tc_records,
                }
            )

            md_parts = [
                f"## Step {step}",
                "",
                (
                    f"- 耗时：`{resp.latency_s:.2f}s` | "
                    f"Tokens：`prompt={resp.usage.prompt_tokens}` / `comp={resp.usage.completion_tokens}` / "
                    f"`cached={resp.usage.cached_tokens}` | `finish={resp.finish_reason}`"
                    + (f" | 有效输出速度：`{output_rate:.2f} tok/s`" if output_rate is not None else "")
                    + (f" | 本轮折叠旧图：`{folded_count}`" if folded_count else "")
                ),
                "",
            ]
            if resp.reasoning_content:
                md_parts.extend(
                    [
                        "### 内部思考过程（Reasoning）",
                        "",
                        "```text",
                        resp.reasoning_content,
                        "```",
                        "",
                    ]
                )
            if resp.content.strip():
                md_parts.extend(["### 模型输出", "", resp.content, ""])
            if tc_records:
                md_parts.append("### 工具调用")
                md_parts.append("")
                for rec in tc_records:
                    md_parts.append(f"- **`{rec['name']}`** (`{rec['id']}`)")
                    md_parts.append("```json")
                    md_parts.append(json.dumps(rec["arguments"], ensure_ascii=False, indent=2))
                    md_parts.append("```")
                md_parts.append("")
            self._append_md("\n".join(md_parts) + "\n")

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content}
            if resp.reasoning_content is not None:
                assistant_msg["reasoning_content"] = resp.reasoning_content
            if resp.tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.raw_arguments},
                    }
                    for tc in resp.tool_calls
                ]
            messages.append(assistant_msg)

            if not resp.tool_calls:
                stats.elapsed_s = time.monotonic() - t0
                stats.stopped_reason = "completed"
                self._log_event({"type": "session_end", "stats": stats.__dict__})
                self._append_md(
                    f"---\n\n**会话结束**：`{stats.stopped_reason}` | 总步数 `{stats.steps}` | "
                    f"工具调用 `{stats.tool_calls}` | 看图 `{stats.images_viewed}` | "
                    f"总耗时 `{stats.elapsed_s:.2f}s`\n"
                )
                return InnerLoopResult(
                    final_text=resp.content,
                    stats=stats,
                    messages=messages,
                    trace_jsonl_path=self.trace_path,
                    trace_markdown_path=self.markdown_trace_path,
                )

            signature = json.dumps(
                [(tc.name, tc.arguments) for tc in resp.tool_calls],
                sort_keys=True,
                ensure_ascii=False,
            )
            if signature == last_signature:
                repeat_count += 1
            else:
                last_signature = signature
                repeat_count = 0

            pending_user_images: list[dict[str, Any]] = []
            for tc in resp.tool_calls:
                stats.tool_calls += 1
                if repeat_count >= self.duplicate_repeat_limit:
                    tool_text = json.dumps(
                        {
                            "warning": (
                                "Duplicate identical tool call blocked by guardrail. "
                                "Inspect previous result or move to the next line/finalize."
                            )
                        },
                        ensure_ascii=False,
                    )
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": tool_text})
                    self._log_event(
                        {
                            "type": "tool_result",
                            "step": step,
                            "tool": tc.name,
                            "tool_call_id": tc.id,
                            "blocked_duplicate": True,
                            "text": tool_text,
                        }
                    )
                    self._append_md(f"- 护栏拦截重复调用 `{tc.name}`\n\n")
                    continue

                out = self.router.execute(
                    tc.name,
                    tc.arguments,
                    allowed_names=allowed_tools,
                    allowed_line_ids=allowed_line_ids,
                )
                archived_text = out.text[: self.tool_result_archive_chars]
                archived_truncated = len(out.text) > self.tool_result_archive_chars
                img_paths = [str(img.saved_path) if img.saved_path else "inline" for img in out.images]
                self._log_event(
                    {
                        "type": "tool_result",
                        "step": step,
                        "tool": tc.name,
                        "tool_call_id": tc.id,
                        "is_error": out.is_error,
                        "text_len": len(out.text),
                        "text_truncated": archived_truncated,
                        "text": archived_text,
                        "images": img_paths,
                    }
                )

                res_md = [
                    f"#### 返回：`{tc.name}` ({'ERROR' if out.is_error else 'OK'}, {len(out.text)} chars)",
                    "",
                ]
                for img in out.images:
                    if img.saved_path is not None:
                        rel = self._rel_evidence_path(img.saved_path)
                        res_md.append(f"![{img.saved_path.name}]({rel})")
                        res_md.append("")
                preview_len = min(len(archived_text), 1600)
                res_md.extend(
                    [
                        "<details><summary>返回正文</summary>",
                        "",
                        "```json",
                        archived_text[:preview_len]
                        + ("\n... [truncated in md; see jsonl]" if len(out.text) > preview_len else ""),
                        "```",
                        "",
                        "</details>",
                        "",
                    ]
                )
                self._append_md("\n".join(res_md) + "\n")

                if out.images:
                    stats.images_viewed += len(out.images)
                    if self.image_injection_mode == "tool_content":
                        blocks: list[dict[str, Any]] = [{"type": "text", "text": out.text}]
                        for img in out.images:
                            blocks.append(
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:{img.mime_type};base64,{img.data_base64}"},
                                }
                            )
                        messages.append({"role": "tool", "tool_call_id": tc.id, "content": blocks})
                    else:
                        messages.append({"role": "tool", "tool_call_id": tc.id, "content": out.text})
                        pending_user_images.append(
                            {
                                "type": "text",
                                "text": f"[Visual output attached from {tc.name}({json.dumps(tc.arguments, ensure_ascii=False)})]",
                            }
                        )
                        for img in out.images:
                            pending_user_images.append(
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:{img.mime_type};base64,{img.data_base64}"},
                                }
                            )
                else:
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": out.text})

            if pending_user_images:
                messages.append({"role": "user", "content": pending_user_images})

            if (
                self.compact_threshold_tokens > 0
                and resp.usage.prompt_tokens >= self.compact_threshold_tokens
                and step < max_steps
            ):
                messages = self._compact_conversation(
                    messages=messages,
                    system_prompt=system_prompt,
                    original_user_prompt=user_prompt,
                    step=step,
                    before_prompt_tokens=resp.usage.prompt_tokens,
                    stats=stats,
                )
                last_signature = None
                repeat_count = 0

        stats.elapsed_s = time.monotonic() - t0
        stats.stopped_reason = "max_steps_reached"
        self._log_event({"type": "session_end", "stats": stats.__dict__})
        self._append_md(
            f"---\n\n**会话结束**：`{stats.stopped_reason}` | 总步数 `{stats.steps}` | "
            f"工具调用 `{stats.tool_calls}` | 看图 `{stats.images_viewed}` | "
            f"总耗时 `{stats.elapsed_s:.2f}s`\n"
        )
        return InnerLoopResult(
            final_text=str(messages[-1].get("content") or ""),
            stats=stats,
            messages=messages,
            trace_jsonl_path=self.trace_path,
            trace_markdown_path=self.markdown_trace_path,
        )
