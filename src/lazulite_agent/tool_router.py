from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .deepseek_search import DeepSeekSearchClient
from .mcp_client import MCPImage, StudioMCPClient

STAGE1_READING_TOOLS: frozenset[str] = frozenset(
    {
        "get_project_summary",
        "get_lyrics",
        "analyze_japanese_reading",
        "apply_readings",
        "segment_lyrics",
        "edit_lyrics",
        "inspect_alignment_phonetics",
        "web_search",
        "web_fetch",
    }
)

# Minimal Stage 2 toolset for strict mode: omits compare_alignment_results because
# pre-edit comparison snapshots + PNGs are cached before any edit_timing mutates revision.
STAGE2_STRICT_TOOLS: frozenset[str] = frozenset(
    {
        "get_lyrics",
        "get_acoustics",
        "get_timeline_visual",
        "list_alignment_models",
        "preview_alignment",
        "start_alignment",
        "get_job_status",
        "apply_alignment_result",
        "acknowledge_job",
        "edit_timing",
        "edit_lyrics",
    }
)

STAGE2_REFINE_TOOLS: frozenset[str] = STAGE2_STRICT_TOOLS | frozenset(
    {
        "inspect_alignment_phonetics",
        "compare_alignment_results",
    }
)

STANDARD_TOOLS: frozenset[str] = STAGE1_READING_TOOLS | STAGE2_REFINE_TOOLS | frozenset(
    {
        "inspect_alignment_anomalies",
        "list_vocal_results",
        "start_vocal_separation",
        "list_pitch_models",
        "start_pitch_analysis",
        "list_jobs",
    }
)

AUDIO_ONLY_TOOLS: frozenset[str] = frozenset({"get_audio_excerpt"})
LINE_SCOPED_WRITE_TOOLS: frozenset[str] = frozenset({"edit_timing", "edit_lyrics"})
ALIGNMENT_RUN_TOOLS: frozenset[str] = frozenset({"preview_alignment", "start_alignment"})
ASYNC_JOB_START_TOOLS: frozenset[str] = frozenset(
    {"start_alignment", "start_vocal_separation", "start_pitch_analysis"}
)
_TERMINAL_JOB_STATUSES: frozenset[str] = frozenset({"succeeded", "failed", "cancelled", "interrupted"})


def resolve_allowed_tools(tool_policy: str, *, stage: str = "refine") -> frozenset[str] | None:
    """Map tool_policy ('minimal'|'standard'|'full') and stage ('reading'|'refine'|'unified') to a whitelist."""
    policy = tool_policy.strip().lower()
    if policy == "full":
        return None
    if policy == "standard":
        return STANDARD_TOOLS
    if policy == "minimal":
        return STAGE1_READING_TOOLS if stage == "reading" else STAGE2_STRICT_TOOLS
    raise ValueError(f"Unknown tool_policy: {tool_policy!r} (expected minimal|standard|full)")


def _extract_target_line_ids(arguments: dict[str, Any]) -> set[str]:
    """Collect explicit line IDs referenced by write tool arguments for strict scope enforcement."""
    found: set[str] = set()
    for key in ("line_id", "background_of"):
        val = arguments.get(key)
        if isinstance(val, str) and val:
            found.add(val)
    for key in ("line_ids", "scope_line_ids"):
        vals = arguments.get(key)
        if isinstance(vals, list):
            for v in vals:
                if isinstance(v, str) and v:
                    found.add(v)
    for list_key in ("operations", "edits"):
        items = arguments.get(list_key)
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue
                for k in ("line_id",):
                    v = item.get(k)
                    if isinstance(v, str) and v:
                        found.add(v)
                target = item.get("target")
                if isinstance(target, dict):
                    v = target.get("line_id")
                    if isinstance(v, str) and v:
                        found.add(v)
    return found


@dataclass
class RoutedToolOutput:
    tool_name: str
    is_error: bool
    text: str
    images: list[MCPImage] = field(default_factory=list)


class ToolRouter:
    """Combines Studio MCP tools and DeepSeek Search/Fetch with tunable policy whitelists and guardrails."""

    def __init__(
        self,
        studio: StudioMCPClient,
        search: DeepSeekSearchClient | None = None,
        *,
        allow_audio_excerpt: bool = False,
        auto_wait_jobs: bool = True,
        job_poll_interval_s: float = 1.0,
        job_poll_timeout_s: float = 600.0,
    ) -> None:
        self.studio = studio
        self.search = search
        self.allow_audio_excerpt = allow_audio_excerpt
        self.auto_wait_jobs = auto_wait_jobs
        self.job_poll_interval_s = job_poll_interval_s
        self.job_poll_timeout_s = job_poll_timeout_s
        self._unscoped_background_job_ids: set[str] = set()

    @staticmethod
    def _is_unscoped_background_alignment(arguments: dict[str, Any]) -> bool:
        has_scope = any(
            bool(arguments.get(k))
            for k in ("scope_line_ids", "scope_word_ids", "scope_ids")
        )
        if has_scope:
            return False
        role = str(arguments.get("line_role") or "").strip().lower()
        vocal_id = str(arguments.get("vocal_result_id") or "").strip().lower()
        return role == "background" or vocal_id.endswith("-backing")

    def openai_tools(self, *, allowed_names: frozenset[str] | None = None) -> list[dict[str, Any]]:
        defs: list[dict[str, Any]] = []
        for tool in self.studio.list_tools():
            name = tool["name"]
            if not self.allow_audio_excerpt and name in AUDIO_ONLY_TOOLS:
                continue
            if allowed_names is not None and name not in allowed_names:
                continue
            desc = str(tool.get("description", ""))
            if self.auto_wait_jobs and name in ASYNC_JOB_START_TOOLS:
                desc = (
                    f"{desc} [Router: automatically waits for job completion and returns final status; "
                    "no need to poll get_job_status.]"
                ).strip()
            defs.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": desc,
                        "parameters": tool.get("inputSchema", {"type": "object", "properties": {}}),
                    },
                }
            )
        if self.search is not None:
            for sdef in self.search.tool_definitions():
                name = sdef["function"]["name"]
                if allowed_names is not None and name not in allowed_names:
                    continue
                defs.append(sdef)
        return defs

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        allowed_names: frozenset[str] | None = None,
        allowed_line_ids: frozenset[str] | None = None,
    ) -> RoutedToolOutput:
        if not self.allow_audio_excerpt and name in AUDIO_ONLY_TOOLS:
            return RoutedToolOutput(
                tool_name=name,
                is_error=True,
                text=json.dumps({"error": f"Tool '{name}' is disabled in visual-only mode."}, ensure_ascii=False),
            )
        if allowed_names is not None and name not in allowed_names:
            return RoutedToolOutput(
                tool_name=name,
                is_error=True,
                text=json.dumps(
                    {"error": f"Tool '{name}' is not allowed in the current stage/policy."}, ensure_ascii=False
                ),
            )
        if "__parse_error__" in arguments:
            return RoutedToolOutput(
                tool_name=name,
                is_error=True,
                text=json.dumps(
                    {
                        "error": "Invalid JSON tool arguments. Please retry with valid JSON object.",
                        "raw": arguments["__parse_error__"][:300],
                    },
                    ensure_ascii=False,
                ),
            )
        if name == "apply_alignment_result":
            job_id = str(arguments.get("job_id") or "").strip()
            if job_id and job_id in self._unscoped_background_job_ids:
                return RoutedToolOutput(
                    tool_name=name,
                    is_error=True,
                    text=json.dumps(
                        {
                            "error": (
                                "Applying an unscoped whole-song background alignment job is blocked. "
                                "Use this job only with inspect_alignment_phonetics(start_ms, end_ms) for "
                                "wide-window free-decoding localization, then set a coarse line envelope and "
                                "run scoped local alignment (scope_line_ids) before applying."
                            ),
                            "job_id": job_id,
                        },
                        ensure_ascii=False,
                    ),
                )
        if allowed_line_ids is not None and name in LINE_SCOPED_WRITE_TOOLS:
            targets = _extract_target_line_ids(arguments)
            disallowed = sorted(t for t in targets if t not in allowed_line_ids)
            if disallowed:
                return RoutedToolOutput(
                    tool_name=name,
                    is_error=True,
                    text=json.dumps(
                        {
                            "error": "Write blocked by strict line-scope guardrail.",
                            "disallowed_line_ids": disallowed,
                            "allowed_line_ids": sorted(allowed_line_ids),
                        },
                        ensure_ascii=False,
                    ),
                )
        if name in {"web_search", "web_fetch"}:
            if self.search is None:
                return RoutedToolOutput(
                    tool_name=name,
                    is_error=True,
                    text=json.dumps({"error": "DeepSeek Search client is not configured."}, ensure_ascii=False),
                )
            try:
                if name == "web_search":
                    data = self.search.search(
                        str(arguments.get("query", "")),
                        count=arguments.get("count"),
                    )
                else:
                    data = self.search.fetch(
                        str(arguments.get("url", "")),
                        max_chars=arguments.get("max_chars"),
                    )
                return RoutedToolOutput(
                    tool_name=name,
                    is_error=False,
                    text=json.dumps(data, ensure_ascii=False),
                )
            except Exception as exc:
                return RoutedToolOutput(
                    tool_name=name,
                    is_error=True,
                    text=json.dumps({"error": str(exc)}, ensure_ascii=False),
                )
        forward_args = dict(arguments)
        wait_override = forward_args.pop("wait", None) if name in ASYNC_JOB_START_TOOLS else None
        is_unscoped_bg = name == "start_alignment" and self._is_unscoped_background_alignment(forward_args)
        try:
            res = self.studio.call_tool(name, forward_args)
            if res.is_error:
                return RoutedToolOutput(
                    tool_name=name,
                    is_error=True,
                    text=res.combined_text,
                    images=res.images,
                )
            payload = res.parsed_json if isinstance(res.parsed_json, dict) else None
            job_id = str(payload.get("job_id") or payload.get("id") or "").strip() if payload else ""
            if is_unscoped_bg and job_id:
                self._unscoped_background_job_ids.add(job_id)

            should_wait = (
                self.auto_wait_jobs
                and wait_override is not False
                and name in ASYNC_JOB_START_TOOLS
                and bool(job_id)
                and hasattr(self.studio, "poll_job")
                and str((payload or {}).get("status") or "").lower() not in _TERMINAL_JOB_STATUSES
            )
            if should_wait and payload is not None:
                enriched = dict(payload)
                try:
                    final_job = self.studio.poll_job(
                        job_id,
                        interval_s=self.job_poll_interval_s,
                        timeout_s=self.job_poll_timeout_s,
                    )
                    enriched["status"] = final_job.get("status", enriched.get("status"))
                    enriched["polled_by_router"] = True
                    enriched["job_result"] = final_job
                except Exception as poll_exc:
                    enriched["polled_by_router"] = False
                    enriched["wait_error"] = str(poll_exc)
                if is_unscoped_bg:
                    enriched["read_only_background_scan"] = True
                    enriched["note"] = (
                        "Unscoped background alignment job is read-only (apply_alignment_result blocked). "
                        "Use inspect_alignment_phonetics(job_id, start_ms, end_ms, detail='full') to scan "
                        "candidate windows for free-decoded phonemes/peaks."
                    )
                return RoutedToolOutput(
                    tool_name=name,
                    is_error=False,
                    text=json.dumps(enriched, ensure_ascii=False),
                    images=res.images,
                )

            if is_unscoped_bg and payload is not None:
                enriched = dict(payload)
                enriched["read_only_background_scan"] = True
                enriched["note"] = (
                    "Unscoped background alignment job is read-only (apply_alignment_result blocked). "
                    "Use inspect_alignment_phonetics(job_id, start_ms, end_ms, detail='full') to scan "
                    "candidate windows for free-decoded phonemes/peaks."
                )
                return RoutedToolOutput(
                    tool_name=name,
                    is_error=False,
                    text=json.dumps(enriched, ensure_ascii=False),
                    images=res.images,
                )

            return RoutedToolOutput(
                tool_name=name,
                is_error=False,
                text=res.combined_text,
                images=res.images,
            )
        except Exception as exc:
            return RoutedToolOutput(
                tool_name=name,
                is_error=True,
                text=json.dumps({"error": str(exc)}, ensure_ascii=False),
            )
