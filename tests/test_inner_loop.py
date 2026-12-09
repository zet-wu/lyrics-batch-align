from __future__ import annotations

import base64
import json
from pathlib import Path

from lazulite_agent.inner_loop import InnerAgentLoop
from lazulite_agent.llm_client import LLMResponse, LLMUsage, ToolCall
from lazulite_agent.mcp_client import MCPImage, MCPToolResult
from lazulite_agent.tool_router import STAGE2_REFINE_TOOLS, STAGE2_STRICT_TOOLS, ToolRouter, resolve_allowed_tools


class _FakeStudio:
    def list_tools(self):
        return [
            {"name": "get_timeline_visual", "description": "visual", "inputSchema": {"type": "object", "properties": {}}},
            {"name": "compare_alignment_results", "description": "cmp", "inputSchema": {"type": "object", "properties": {}}},
            {"name": "edit_timing", "description": "edit", "inputSchema": {"type": "object", "properties": {}}},
            {"name": "search_online_lyrics", "description": "search", "inputSchema": {"type": "object", "properties": {}}},
            {"name": "get_audio_excerpt", "description": "audio", "inputSchema": {"type": "object", "properties": {}}},
        ]

    def call_tool(self, name, arguments):
        fake_png = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()
        imgs = [MCPImage(mime_type="image/png", data_base64=fake_png)] if name == "get_timeline_visual" else []
        return MCPToolResult(
            tool_name=name,
            is_error=False,
            text_parts=[json.dumps({"ok": True, "tool": name, "args": arguments})],
            parsed_json={"ok": True},
            images=imgs,
        )


class _FakeLLM:
    def __init__(self, turns: list[LLMResponse]):
        self.model = "fake-qwen4"
        self._turns = list(turns)
        self.seen_messages: list[list[dict]] = []

    def chat(self, messages, *, tools=None, reasoning_effort=None, max_tokens=None, temperature=None):
        self.seen_messages.append(json.loads(json.dumps(messages)))
        return self._turns.pop(0)


def test_inner_loop_image_injection_pruning_and_reasoning_archive(tmp_path: Path):
    router = ToolRouter(_FakeStudio(), search=None, allow_audio_excerpt=False)
    strict_tools = router.openai_tools(allowed_names=STAGE2_STRICT_TOOLS)
    assert sorted(t["function"]["name"] for t in strict_tools) == ["edit_timing", "get_timeline_visual"]

    full_tools = router.openai_tools(allowed_names=resolve_allowed_tools("full"))
    assert "search_online_lyrics" in [t["function"]["name"] for t in full_tools]
    assert "get_audio_excerpt" not in [t["function"]["name"] for t in full_tools]

    llm = _FakeLLM(
        [
            LLMResponse(
                content="",
                reasoning_content="检查 L1 的谐波与 RMS 曲线，先调用看图工具。",
                tool_calls=[ToolCall(id="c1", name="get_timeline_visual", arguments={"line_id": "L1"}, raw_arguments='{"line_id":"L1"}')],
                usage=LLMUsage(prompt_tokens=100, completion_tokens=20),
                latency_s=2.0,
            ),
            LLMResponse(
                content="",
                reasoning_content="L1 边界准确，接着查看 L2 是否有促音闭塞。",
                tool_calls=[ToolCall(id="c2", name="get_timeline_visual", arguments={"line_id": "L2"}, raw_arguments='{"line_id":"L2"}')],
                usage=LLMUsage(prompt_tokens=150, completion_tokens=20),
            ),
            LLMResponse(
                content="All done.",
                reasoning_content="两行核对完毕，无需修改。",
                tool_calls=[],
                usage=LLMUsage(prompt_tokens=180, completion_tokens=10),
            ),
        ]
    )
    loop = InnerAgentLoop(
        llm,
        router,
        image_injection_mode="user_followup",
        max_images_in_context=1,
        trace_path=tmp_path / "trace.jsonl",
    )
    res = loop.run(
        system_prompt="sys",
        user_prompt="user",
        allowed_tools=STAGE2_REFINE_TOOLS,
        max_steps=5,
        reasoning_effort="low",
        run_label="Chunk 01",
    )
    assert res.final_text == "All done."
    assert res.stats.images_viewed == 2
    assert res.stats.tool_calls == 2
    last_turn_msgs = llm.seen_messages[-1]
    remaining_imgs = sum(
        1
        for m in last_turn_msgs
        if isinstance(m.get("content"), list)
        for b in m["content"]
        if isinstance(b, dict) and b.get("type") == "image_url"
    )
    assert remaining_imgs == 1

    jsonl_lines = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    llm_turns = [ev for ev in jsonl_lines if ev["type"] == "llm_turn"]
    assert len(llm_turns) == 3
    assert llm_turns[0]["reasoning_content"] == "检查 L1 的谐波与 RMS 曲线，先调用看图工具。"
    assert llm_turns[0]["effective_output_tokens_per_s"] == 10.0

    md_path = tmp_path / "trace.md"
    assert md_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "检查 L1 的谐波与 RMS 曲线，先调用看图工具。" in md_text
    assert "Chunk 01" in md_text
    assert "10.00 tok/s" in md_text


def test_output_rate_includes_reasoning_and_handles_missing_latency():
    response = LLMResponse(
        content="done", reasoning_content="analysis",
        usage=LLMUsage(prompt_tokens=10000, completion_tokens=1000, reasoning_tokens=900),
        latency_s=4.0,
    )
    assert response.effective_output_tokens_per_s == 250.0
    response.latency_s = 0.0
    assert response.effective_output_tokens_per_s is None


def test_inner_loop_zero_max_images_disables_folding_and_enforces_line_scope(tmp_path: Path):
    pre_img = tmp_path / "cmp_L1.png"
    pre_img.write_bytes(b"\x89PNG\r\n\x1a\n")

    router = ToolRouter(_FakeStudio(), search=None, allow_audio_excerpt=False)
    blocked = router.execute(
        "edit_timing",
        {"line_id": "L99", "begin_ms": 100, "end_ms": 200},
        allowed_names=STAGE2_STRICT_TOOLS,
        allowed_line_ids=frozenset({"L1"}),
    )
    assert blocked.is_error is True
    assert "line-scope guardrail" in blocked.text

    allowed = router.execute(
        "edit_timing",
        {"line_id": "L1", "begin_ms": 100, "end_ms": 200},
        allowed_names=STAGE2_STRICT_TOOLS,
        allowed_line_ids=frozenset({"L1"}),
    )
    assert allowed.is_error is False

    llm = _FakeLLM(
        [
            LLMResponse(
                content="",
                reasoning_content="",
                tool_calls=[ToolCall(id="c1", name="get_timeline_visual", arguments={"line_id": "L1"}, raw_arguments='{"line_id":"L1"}')],
                usage=LLMUsage(prompt_tokens=100, completion_tokens=10),
            ),
            LLMResponse(
                content="Done without folding.",
                reasoning_content="",
                tool_calls=[],
                usage=LLMUsage(prompt_tokens=120, completion_tokens=10),
            ),
        ]
    )
    loop = InnerAgentLoop(
        llm,
        router,
        max_images_in_context=0,  # 0 disables folding
        trace_path=tmp_path / "trace_nofold.jsonl",
    )
    res = loop.run(
        system_prompt="sys",
        user_prompt="brief",
        allowed_tools=STAGE2_STRICT_TOOLS,
        allowed_line_ids=frozenset({"L1"}),
        initial_images=[("L1 (L1)", pre_img)],
        max_steps=4,
    )
    assert res.stats.images_viewed == 2
    remaining_imgs = sum(
        1
        for m in llm.seen_messages[-1]
        if isinstance(m.get("content"), list)
        for b in m["content"]
        if isinstance(b, dict) and b.get("type") == "image_url"
    )
    assert remaining_imgs == 2


def test_llm_client_extracts_inline_think_block():
    import httpx
    from lazulite_agent.llm_client import OpenAICompatLLMClient

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "<think>先读顶部标尺 147.65s</think>\n{\"ok\": true}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 15, "total_tokens": 25},
            },
        )

    client = OpenAICompatLLMClient(http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    resp = client.chat([{"role": "user", "content": "hi"}])
    assert resp.reasoning_content == "先读顶部标尺 147.65s"
    assert resp.content == '{"ok": true}'


def test_inner_loop_roundtrips_reasoning_content_and_defaults_to_tool_content(tmp_path: Path):
    router = ToolRouter(_FakeStudio(), search=None, allow_audio_excerpt=False)
    llm = _FakeLLM(
        [
            LLMResponse(
                content="",
                reasoning_content="第 1 步思考：先看 L1 视觉图。",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="get_timeline_visual",
                        arguments={"line_id": "L1"},
                        raw_arguments='{"line_id":"L1"}',
                    )
                ],
                usage=LLMUsage(prompt_tokens=100, completion_tokens=20, reasoning_tokens=15),
            ),
            LLMResponse(
                content="",
                reasoning_content="第 2 步思考：基于上一步结果，调整 L1 边界。",
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="edit_timing",
                        arguments={"line_id": "L1"},
                        raw_arguments='{"line_id":"L1"}',
                    )
                ],
                usage=LLMUsage(prompt_tokens=160, completion_tokens=25, reasoning_tokens=20),
            ),
            LLMResponse(
                content="完成。",
                reasoning_content="第 3 步思考：全部完成。",
                tool_calls=[],
                usage=LLMUsage(prompt_tokens=200, completion_tokens=10, reasoning_tokens=8),
            ),
        ]
    )
    loop = InnerAgentLoop(
        llm,
        router,
        max_images_in_context=0,
        trace_path=tmp_path / "trace_rt.jsonl",
    )
    assert loop.image_injection_mode == "tool_content"

    res = loop.run(
        system_prompt="sys",
        user_prompt="user",
        allowed_tools=STAGE2_STRICT_TOOLS,
        max_steps=5,
        reasoning_effort="low",
    )
    assert res.final_text == "完成。"

    # Turn 3 must see both prior assistant messages with their exact reasoning_content intact,
    # and the visual image attached directly inside role="tool" (no synthetic user_followup).
    turn3_msgs = llm.seen_messages[2]
    assistant_msgs = [m for m in turn3_msgs if m["role"] == "assistant"]
    assert len(assistant_msgs) == 2
    assert assistant_msgs[0]["reasoning_content"] == "第 1 步思考：先看 L1 视觉图。"
    assert assistant_msgs[1]["reasoning_content"] == "第 2 步思考：基于上一步结果，调整 L1 边界。"

    user_msgs = [m for m in turn3_msgs if m["role"] == "user"]
    assert len(user_msgs) == 1  # only the initial user prompt

    tool_msgs = [m for m in turn3_msgs if m["role"] == "tool"]
    assert isinstance(tool_msgs[0]["content"], list)
    assert any(b.get("type") == "image_url" for b in tool_msgs[0]["content"])


def test_inner_loop_checkpoint_compaction_resets_history_and_clears_reasoning(tmp_path: Path):
    router = ToolRouter(_FakeStudio(), search=None, allow_audio_excerpt=False)
    llm = _FakeLLM(
        [
            # Step 1 triggers prompt_tokens >= threshold (1000)
            LLMResponse(
                content="",
                reasoning_content="超长旧思考链内容，压缩后不应再出现。",
                tool_calls=[ToolCall(id="c1", name="get_timeline_visual", arguments={"line_id": "L1"}, raw_arguments='{"line_id":"L1"}')],
                usage=LLMUsage(prompt_tokens=1200, completion_tokens=50, reasoning_tokens=40),
            ),
            # Compaction memo turn (called without tools)
            LLMResponse(
                content="交接单：已完成 L1 核对，下一步处理 L2。",
                reasoning_content="",
                tool_calls=[],
                usage=LLMUsage(prompt_tokens=1300, completion_tokens=30),
            ),
            # Step 2 continues on compacted history
            LLMResponse(
                content="全部精调完成。",
                reasoning_content="基于交接单收尾。",
                tool_calls=[],
                usage=LLMUsage(prompt_tokens=300, completion_tokens=15),
            ),
        ]
    )
    loop = InnerAgentLoop(
        llm,
        router,
        max_images_in_context=10,
        compact_threshold_tokens=1000,
        context_refresh_fn=lambda: "### 实时快照\n- revision: `rev_live`",
        trace_path=tmp_path / "trace_compact.jsonl",
    )
    res = loop.run(
        system_prompt="sys",
        user_prompt="initial brief",
        allowed_tools=STAGE2_STRICT_TOOLS,
        max_steps=5,
        reasoning_effort="high",
    )
    assert res.final_text == "全部精调完成。"
    assert res.stats.compactions == 1
    # Step 2 (index 2 in seen_messages) must start cleanly with only [system, user]
    post_compact_msgs = llm.seen_messages[2]
    assert [m["role"] for m in post_compact_msgs] == ["system", "user"]
    assert "交接单：已完成 L1 核对，下一步处理 L2。" in post_compact_msgs[1]["content"]
    assert "rev_live" in post_compact_msgs[1]["content"]
    assert "超长旧思考链内容" not in json.dumps(post_compact_msgs, ensure_ascii=False)


def test_llm_client_retries_transient_503():
    import httpx
    from lazulite_agent.llm_client import OpenAICompatLLMClient

    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] < 3:
            return httpx.Response(503, text="Service Unavailable")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "recovered"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    client = OpenAICompatLLMClient(
        max_retries=3,
        retry_backoff_s=0.0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    resp = client.chat([{"role": "user", "content": "ping"}])
    assert attempts["n"] == 3
    assert resp.content == "recovered"


def test_tool_router_auto_waits_jobs_and_blocks_apply_on_unscoped_background():
    class _JobStudio(_FakeStudio):
        def __init__(self) -> None:
            self.seq = 0
            self.polled: list[str] = []
            self.seen_calls: list[tuple[str, dict]] = []

        def list_tools(self):
            return super().list_tools() + [
                {"name": "start_alignment", "description": "align", "inputSchema": {"type": "object", "properties": {}}},
                {"name": "apply_alignment_result", "description": "apply", "inputSchema": {"type": "object", "properties": {}}},
            ]

        def call_tool(self, name, arguments):
            self.seen_calls.append((name, dict(arguments)))
            if name == "start_alignment":
                self.seq += 1
                jid = f"job-{self.seq}"
                payload = {"job_id": jid, "status": "queued"}
                return MCPToolResult(
                    tool_name=name,
                    is_error=False,
                    text_parts=[json.dumps(payload)],
                    parsed_json=payload,
                )
            return super().call_tool(name, arguments)

        def poll_job(self, job_id: str, *, interval_s: float = 1.0, timeout_s: float = 600.0):
            self.polled.append(job_id)
            return {"job_id": job_id, "status": "succeeded", "summary": {"lines": 1}}

    studio = _JobStudio()
    router = ToolRouter(studio, search=None, allow_audio_excerpt=False, auto_wait_jobs=True, job_poll_interval_s=0.0)

    # Tool description advertises automatic wait.
    tool_defs = {t["function"]["name"]: t["function"]["description"] for t in router.openai_tools()}
    assert "no need to poll get_job_status" in tool_defs["start_alignment"]

    # 1. Unscoped background alignment is allowed as a read-only scan and auto-waited.
    scan = router.execute(
        "start_alignment",
        {"project_id": "p1", "line_role": "background", "vocal_result_id": "v1-backing"},
        allowed_names=None,
    )
    assert scan.is_error is False
    scan_data = json.loads(scan.text)
    assert scan_data["job_id"] == "job-1"
    assert scan_data["status"] == "succeeded"
    assert scan_data["polled_by_router"] is True
    assert scan_data["read_only_background_scan"] is True
    assert studio.polled == ["job-1"]

    # Applying that unscoped background job must be blocked.
    blocked_apply = router.execute(
        "apply_alignment_result",
        {"project_id": "p1", "job_id": "job-1"},
        allowed_names=None,
    )
    assert blocked_apply.is_error is True
    assert "Applying an unscoped whole-song background alignment job is blocked" in blocked_apply.text

    # 2. Scoped local background alignment auto-waits and is allowed to apply.
    local = router.execute(
        "start_alignment",
        {"project_id": "p1", "vocal_result_id": "v1-backing", "scope_line_ids": ["bg1"]},
        allowed_names=None,
    )
    assert local.is_error is False
    local_data = json.loads(local.text)
    assert local_data["job_id"] == "job-2"
    assert local_data["polled_by_router"] is True
    assert "read_only_background_scan" not in local_data

    ok_apply = router.execute(
        "apply_alignment_result",
        {"project_id": "p1", "job_id": "job-2"},
        allowed_names=None,
    )
    assert ok_apply.is_error is False

    # 3. Explicit wait=False bypasses router polling and strips `wait` before forwarding to Studio.
    no_wait = router.execute(
        "start_alignment",
        {"project_id": "p1", "line_role": "main", "wait": False},
        allowed_names=None,
    )
    assert no_wait.is_error is False
    assert studio.polled == ["job-1", "job-2"]
    assert "wait" not in studio.seen_calls[-1][1]



