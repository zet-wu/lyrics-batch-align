from __future__ import annotations

import json
from pathlib import Path

from lazulite_agent.brief_builder import ChunkSpec
from lazulite_agent.config import AgentConfig, ExecutionPolicy
from lazulite_agent.inner_loop import InnerLoopResult, InnerLoopStats
from lazulite_agent.llm_client import LLMResponse, LLMUsage, ToolCall
from lazulite_agent.mcp_client import MCPToolResult
from lazulite_agent.outer_pipeline import (
    OuterPipeline,
    build_timeline_diff,
    render_review_report,
    validate_lyrics_structure,
)


def test_execution_policy_presets_and_prompt_mapping():
    strict = ExecutionPolicy.strict()
    assert strict.bootstrap_stage0 is True
    assert strict.session_mode == "risk_clustered"
    assert strict.filter_mode == "hard_skip"
    assert strict.tool_policy == "minimal"
    assert strict.enforce_line_scope is True

    balanced = ExecutionPolicy.balanced()
    assert balanced.filter_mode == "advisory"
    assert balanced.tool_policy == "standard"

    auto = ExecutionPolicy.autonomous()
    assert auto.bootstrap_stage0 is False
    assert auto.stage_coupling == "unified"
    assert auto.session_mode == "continuous"
    assert auto.tool_policy == "full"
    assert auto.max_images_in_context == 10
    assert auto.compact_threshold_tokens == 272000

    cfg = AgentConfig(policy=auto)
    assert cfg.worker_prompt_path.name == "worker-autonomous.md"
    cfg_bal = AgentConfig(policy=balanced)
    assert cfg_bal.worker_prompt_path.name == "worker-balanced.md"
    cfg_strict = AgentConfig(policy=strict)
    assert cfg_strict.worker_prompt_path.name == "local-worker-default.md"


def test_validate_lyrics_structure_detects_gaps_overlaps_and_clean():
    clean = [
        {
            "line_id": "L1",
            "words": [
                {"word_id": "w0", "text": "『", "begin_ms": None, "end_ms": None},
                {"word_id": "w1", "text": "あ", "begin_ms": 1000, "end_ms": 1200},
                {"word_id": "w2", "text": " ", "begin_ms": None, "end_ms": None},
                {"word_id": "w3", "text": "い", "begin_ms": 1300, "end_ms": 1600},
                {"word_id": "w4", "text": "』", "begin_ms": None, "end_ms": None},
            ],
        }
    ]
    rep = validate_lyrics_structure(clean)
    assert rep["clean"] is True
    assert rep["short_gaps_lt_100ms"] == 0
    assert rep["missing_timing"] == 0

    dirty = [
        {
            "id": "L1",
            "words": [
                {"id": "w1", "text": "あ", "begin_ms": 1000, "end_ms": 1200},
                {"id": "w2", "text": "い", "begin_ms": 1250, "end_ms": 1250},
                {"id": "w3", "text": "う", "begin_ms": 1220, "end_ms": 1400},
            ],
        }
    ]
    rep2 = validate_lyrics_structure(dirty)
    assert rep2["clean"] is False
    assert rep2["short_gaps_lt_100ms"] == 1
    assert rep2["non_positive_duration"] == 1
    assert rep2["inline_overlaps"] == 1

    # Compound ruby mora (e.g. げん / ひかり) fails clean, while single-mora yoon (きゃ) and independent bg lines pass.
    ruby_and_bg = [
        {
            "line_id": "M1",
            "begin_ms": 2000,
            "end_ms": 2500,
            "words": [
                {
                    "word_id": "mw1",
                    "text": "客",
                    "begin_ms": 2000,
                    "end_ms": 2500,
                    "ruby_units": [
                        {"ruby_id": "r1", "reading": "きゃ", "begin_ms": 2000, "end_ms": 2250},
                        {"ruby_id": "r2", "reading": "く", "begin_ms": 2250, "end_ms": 2500},
                    ],
                }
            ],
        },
        {
            "line_id": "BG1",
            "background_of": "M1",
            "begin_ms": 1000,
            "end_ms": 1800,
            "words": [
                {
                    "word_id": "bw1",
                    "text": "光",
                    "begin_ms": 1000,
                    "end_ms": 1800,
                    "ruby_units": [
                        {"ruby_id": "br1", "reading": "ひかり", "begin_ms": 1000, "end_ms": 1800},
                    ],
                }
            ],
        },
    ]
    rep3 = validate_lyrics_structure(ruby_and_bg)
    assert rep3["inline_envelope_errors"] == 0  # BG outside parent M1 is valid; lines keep own word envelopes
    assert rep3["compound_ruby_unit_count"] == 1
    assert rep3["compound_ruby_lines"] == [2]
    assert rep3["clean"] is False


def test_build_timeline_diff_and_render_review_report():
    initial = [
        {"id": "L1", "text": "あいう", "words": [{"id": "w1", "text": "あ", "begin_ms": 1000, "end_ms": 1200}, {"id": "w2", "text": "い", "begin_ms": 1200, "end_ms": 1500}]},
        {"id": "L2", "text": "かき", "words": [{"id": "w3", "text": "か", "begin_ms": 2000, "end_ms": 2300}]},
    ]
    final = [
        {"id": "L1", "text": "あいう", "words": [{"id": "w1", "text": "あ", "begin_ms": 1000, "end_ms": 1150}, {"id": "w2", "text": "い", "begin_ms": 1150, "end_ms": 1500}]},
        {"id": "L2", "text": "かき", "words": [{"id": "w3", "text": "か", "begin_ms": 2000, "end_ms": 2300}]},
    ]
    diff = build_timeline_diff(initial, final)
    assert diff["changed_line_count"] == 1
    assert diff["changed_unit_count"] == 2
    assert diff["changed_lines"][0]["unit_diffs"][0]["delta_ms"] == [0, -50]
    assert diff["changed_lines"][0]["unit_diffs"][1]["delta_ms"] == [-50, 0]

    chunk = ChunkSpec(0, 1, 2, ["L1", "L2"], ["L1", "L2"], [], "brief")
    res = InnerLoopResult(
        final_text="done",
        stats=InnerLoopStats(steps=3, tool_calls=2, images_viewed=1, prompt_tokens=500, completion_tokens=120, elapsed_s=4.2),
        trace_jsonl_path=Path("trace_stage2_chunk_01.jsonl"),
        trace_markdown_path=Path("trace_stage2_chunk_01.md"),
    )
    md = render_review_report(
        project_id="p1",
        song_title="Spica",
        model_name="Qwen4-35B-A3B-UD-Q6_K_XL",
        initial_revision="rev1",
        final_revision="rev2",
        validation={"clean": True, "missing_timing": 0, "non_positive_duration": 0, "inline_overlaps": 0, "short_gaps_lt_100ms": 0},
        diff=diff,
        stage1_result=None,
        chunk_results=[(chunk, res)],
        profile_name="strict",
    )
    assert "trace_stage2_chunk_01.md" in md
    assert "`+0 / -50`" in md or "+0 / -50" in md
    assert "改动 2 单元" in md
    assert "strict" in md


class _FakePipelineStudio:
    def __init__(self, *, mutate_on_reading: bool = True):
        self.evidence_dir: Path | None = None
        self.revision = "rev0"
        self.calls: list[tuple[str, dict]] = []
        self.mutate_on_reading = mutate_on_reading
        self.job_seq = 0
        self.lines = [
            {
                "line_id": "L1",
                "text": "のぼった",
                "begin_ms": 1000,
                "end_ms": 1900,
                "words": [
                    {"word_id": "w1", "text": "の", "begin_ms": 1000, "end_ms": 1200},
                    {"word_id": "w2", "text": "ぼ", "begin_ms": 1200, "end_ms": 1500},
                    {"word_id": "w3", "text": "っ", "begin_ms": 1500, "end_ms": 1600},
                    {"word_id": "w4", "text": "た", "begin_ms": 1600, "end_ms": 1900},
                ],
            },
            {
                "line_id": "L2",
                "text": "いく",
                "begin_ms": 2000,
                "end_ms": 2400,
                "words": [
                    {"word_id": "w5", "text": "い", "begin_ms": 2000, "end_ms": 2200},
                    {"word_id": "w6", "text": "く", "begin_ms": 2200, "end_ms": 2400},
                ],
            },
        ]

    def list_tools(self):
        return [
            {"name": "get_project_summary", "description": "", "inputSchema": {"type": "object", "properties": {}}},
            {"name": "apply_readings", "description": "", "inputSchema": {"type": "object", "properties": {}}},
            {"name": "edit_timing", "description": "", "inputSchema": {"type": "object", "properties": {}}},
            {"name": "search_online_lyrics", "description": "", "inputSchema": {"type": "object", "properties": {}}},
            {"name": "get_audio_excerpt", "description": "", "inputSchema": {"type": "object", "properties": {}}},
        ]

    def poll_job(self, job_id: str, **kwargs):
        return {"job_id": job_id, "status": "succeeded"}

    def call_tool(self, name: str, arguments: dict | None = None) -> MCPToolResult:
        args = arguments or {}
        self.calls.append((name, args))
        payload: dict = {}
        text = ""
        if name == "get_project_summary":
            payload = {"project_id": "p1", "current_revision": self.revision, "line_count": len(self.lines)}
        elif name == "get_lyrics":
            fmt = args.get("format")
            if fmt in {"editable_ttml", "exchange_ttml", "ttml"}:
                text = f"<tt format='{fmt}'/>"
                return MCPToolResult(tool_name=name, is_error=False, text_parts=[text], parsed_json=None)
            payload = {"revision": self.revision, "lines": self.lines, "has_more": False}
        elif name == "start_vocal_separation":
            self.job_seq += 1
            payload = {"job_id": f"sep_{self.job_seq}"}
        elif name == "list_vocal_results":
            payload = {"items": [{"id": "voc1", "track_role": "lead", "status": "ready", "segments": [{"begin_ms": 0, "end_ms": 3000}]}]}
        elif name == "edit_acoustics":
            self.revision = "rev_ac"
            payload = {"revision": self.revision}
        elif name == "list_jobs":
            payload = {"items": []}
        elif name == "list_alignment_models":
            payload = {
                "items": [
                    {"id": "romaji", "name": "RomajiASR-v1.0.0", "status": "ready", "recommended_smart_extend": True},
                    {"id": "nf", "name": "NextFire-karaoke-ja-Latn", "status": "ready", "recommended_smart_extend": False},
                    {"id": "mms", "name": "MMS_FA", "status": "ready", "recommended_smart_extend": True},
                ]
            }
        elif name == "preview_alignment":
            payload = {"model_preview": {"ok": True}}
        elif name == "start_alignment":
            self.job_seq += 1
            payload = {"job_id": f"aln_{args.get('model_id')}_{self.job_seq}"}
        elif name == "apply_alignment_result":
            self.revision = f"rev_aligned_{self.job_seq}"
            payload = {"revision": self.revision}
        elif name == "apply_readings":
            if self.mutate_on_reading:
                self.revision = "rev_reading_fixed"
            payload = {"revision": self.revision}
        elif name == "inspect_alignment_phonetics":
            payload = {"lines": []}
        elif name == "inspect_alignment_anomalies":
            payload = {"anomalies": []}
        elif name == "compare_alignment_results":
            lid = args.get("line_id")
            if lid == "L1":
                payload = {
                    "tracks": [
                        {"id": "current_saved", "label": "CUR", "name": "current_saved_timeline"},
                        {"id": "A", "label": "A", "model_name": "NextFire-karaoke-ja-Latn"},
                        {"id": "B", "label": "B", "model_name": "MMS_FA"},
                    ],
                    "lines": [{"line_id": "L1"}],
                    "units": [
                        {
                            "unit_id": "w3",
                            "line_id": "L1",
                            "text": "っ",
                            "current_saved": {"begin_ms": 1500, "end_ms": 1600},
                            "candidates": {
                                "A": {"in_scope": True, "begin_ms": 1350, "end_ms": 1600, "delta_begin_ms": -150, "delta_end_ms": 0},
                                "B": {"in_scope": True, "begin_ms": 1380, "end_ms": 1600, "delta_begin_ms": -120, "delta_end_ms": 0},
                            },
                        }
                    ],
                    "game_notes": [{"onset_ms": 1360, "offset_ms": 1610, "pitch": 64.0}],
                }
            else:
                payload = {"tracks": [], "lines": [{"line_id": lid}], "units": [], "game_notes": []}
        elif name == "edit_timing":
            self.lines[0]["words"][1]["end_ms"] = 1360
            self.lines[0]["words"][2]["begin_ms"] = 1360
            self.revision = "rev_edited"
            payload = {"revision": self.revision}
        elif name == "batch_edit_lyrics":
            payload = {"hit_count": 0, "revision": self.revision}
        else:
            payload = {"ok": True}
        return MCPToolResult(
            tool_name=name,
            is_error=False,
            text_parts=[json.dumps(payload, ensure_ascii=False)],
            parsed_json=payload,
        )


class _ScriptedLLM:
    def __init__(self, turns: list[LLMResponse]):
        self.model = "scripted-model"
        self._turns = list(turns)
        self.seen_tool_names: list[list[str]] = []

    def chat(self, messages, *, tools=None, reasoning_effort=None, max_tokens=None, temperature=None):
        self.seen_tool_names.append(sorted(t["function"]["name"] for t in (tools or [])))
        return self._turns.pop(0)


def test_strict_staged_order_realigns_after_reading_and_snapshots_before_stage2(tmp_path: Path):
    studio = _FakePipelineStudio(mutate_on_reading=True)
    llm = _ScriptedLLM(
        [
            # Stage 1 modifies reading
            LLMResponse(
                content="",
                reasoning_content="",
                tool_calls=[ToolCall(id="r1", name="apply_readings", arguments={"project_id": "p1"}, raw_arguments='{"project_id":"p1"}')],
                usage=LLMUsage(prompt_tokens=10, completion_tokens=5),
            ),
            LLMResponse(content="Reading fixed.", reasoning_content="", tool_calls=[], usage=LLMUsage(prompt_tokens=10, completion_tokens=5)),
            # Stage 2 receives only 1 risk cluster (L1) and edits timing
            LLMResponse(
                content="",
                reasoning_content="",
                tool_calls=[ToolCall(id="e1", name="edit_timing", arguments={"line_id": "L1"}, raw_arguments='{"line_id":"L1"}')],
                usage=LLMUsage(prompt_tokens=20, completion_tokens=5),
            ),
            LLMResponse(content="Cluster done.", reasoning_content="", tool_calls=[], usage=LLMUsage(prompt_tokens=20, completion_tokens=5)),
        ]
    )
    cfg = AgentConfig(policy=ExecutionPolicy.strict(), runs_dir=tmp_path)
    pipe = OuterPipeline(cfg, studio, llm=llm)
    summary = pipe.run_song("p1", song_title="TestSong")

    call_names = [c[0] for c in studio.calls]
    # Verify Stage 0a ran only RomajiASR before Stage 1, then re-ran RomajiASR, THEN ran NF & MMS, THEN compare, THEN edit_timing.
    align_models = [args.get("model_id") for name, args in studio.calls if name == "start_alignment"]
    assert align_models == ["romaji", "romaji", "nf", "mms"]
    assert call_names.index("apply_readings") < call_names.index("compare_alignment_results")
    assert call_names.index("compare_alignment_results") < call_names.index("edit_timing")
    assert summary.chunks_run == 1  # L2 safe-skipped, only L1 clustered
    assert (summary.run_dir / "final_editable.ttml").is_file()
    assert (summary.run_dir / "final_exchange.ttml").is_file()
    assert (summary.run_dir / "three_model_diff.json").is_file()


def test_autonomous_unified_bypasses_stage0_and_exposes_full_tools(tmp_path: Path):
    studio = _FakePipelineStudio()
    llm = _ScriptedLLM(
        [
            LLMResponse(
                content="",
                reasoning_content="",
                tool_calls=[ToolCall(id="u1", name="get_project_summary", arguments={"project_id": "p1"}, raw_arguments='{"project_id":"p1"}')],
                usage=LLMUsage(prompt_tokens=30, completion_tokens=10),
            ),
            LLMResponse(content="Autonomous run complete.", reasoning_content="", tool_calls=[], usage=LLMUsage(prompt_tokens=30, completion_tokens=10)),
        ]
    )
    cfg = AgentConfig(policy=ExecutionPolicy.autonomous(), runs_dir=tmp_path)
    pipe = OuterPipeline(cfg, studio, llm=llm)
    summary = pipe.run_song("p1", song_title="Cider")

    call_names = [c[0] for c in studio.calls]
    # bootstrap_stage0=False -> outer pipeline must NOT run start_vocal_separation or start_alignment automatically
    assert "start_vocal_separation" not in call_names
    assert "start_alignment" not in call_names
    # Full tools exposed (except audio_excerpt), and Stage 3 finalization still ran
    assert "search_online_lyrics" in llm.seen_tool_names[0]
    assert "get_audio_excerpt" not in llm.seen_tool_names[0]
    assert "batch_edit_lyrics" in call_names
    assert summary.profile_name == "autonomous"
    assert (summary.run_dir / "trace_unified.md").is_file()
    assert (summary.run_dir / "review_report.md").is_file()


def test_stage0_uses_current_studio_summary_and_safe_import_mode(tmp_path: Path):
    class CurrentStudio(_FakePipelineStudio):
        def __init__(self):
            super().__init__()
            self.imported = False

        def call_tool(self, name, arguments=None):
            args = arguments or {}
            if name == 'get_project_summary':
                self.calls.append((name, args))
                return MCPToolResult(name, False, parsed_json={
                    'revision': self.revision,
                    'counts': {'total_lines': len(self.lines) if self.imported else 0},
                })
            if name == 'import_lyrics':
                assert args['mode'] == 'replace_if_empty'
                assert args['expected_revision'] == self.revision
                self.imported = True
                self.calls.append((name, args))
                self.revision = 'rev_imported'
                return MCPToolResult(name, False, parsed_json={'new_revision': self.revision})
            if name == 'segment_lyrics':
                assert args['expected_revision'] == self.revision
                self.calls.append((name, args))
                self.revision += '_segmented'
                return MCPToolResult(name, False, parsed_json={'new_revision': self.revision})
            if name == 'analyze_japanese_reading':
                assert args['limit'] == 100
                return MCPToolResult(name, False, parsed_json={'lines': [
                    {'line_id': 'L1', 'ranges': [{'base_start': 0, 'base_end': 1, 'base': '登', 'reading': 'のぼ'}]},
                ]})
            if name == 'apply_readings':
                assert args['expected_revision'] == self.revision
                assert args['operations'][0]['spans'][0]['readings'] == ['のぼ']
                self.calls.append((name, args))
                self.revision += '_readings'
                return MCPToolResult(name, False, parsed_json={'new_revision': self.revision})
            if name == 'list_vocal_results':
                return MCPToolResult(name, False, parsed_json={'items': [
                    {'id': 'voc1', 'track_role': 'vocal', 'status': 'ready',
                     'segments': [{'beginMs': 0, 'endMs': 3000}]},
                ]})
            if name == 'edit_acoustics':
                assert args['expected_revision'] == self.revision
                assert args['operations'][0]['segments'] == [{'begin_ms': 0, 'end_ms': 3000}]
            return super().call_tool(name, arguments)

    studio = CurrentStudio()
    lyrics = tmp_path / 'lyrics.txt'
    lyrics.write_text('のぼった\nいく', encoding='utf-8')
    pipe = OuterPipeline(AgentConfig(runs_dir=tmp_path), studio)
    pipe.run_stage0_prepare('p1', tmp_path / 'first', lyrics_path=lyrics)
    pipe.run_stage0_prepare('p1', tmp_path / 'second', lyrics_path=lyrics)
    assert sum(name == 'import_lyrics' for name, _ in studio.calls) == 1
    acoustic_calls = [args for name, args in studio.calls if name == 'edit_acoustics']
    assert acoustic_calls[0]['expected_revision'] == 'rev_imported_segmented_readings_segmented'


def test_stage1_highlights_parenthesized_backing_candidates_and_config_defaults_tool_content(tmp_path: Path):
    from lazulite_agent.outer_pipeline import Stage0Artifact, _find_parenthesized_lines

    cfg = AgentConfig(runs_dir=tmp_path)
    assert cfg.image_injection_mode == "tool_content"

    lines = [
        {"id": "L1", "text": "翼を広げて (Fly away)"},
        {"id": "L2", "text": "空の彼方へ"},
        {"id": "L3", "text": "光の中（ずっと）"},
        {"id": "L4", "text": "(already bg)", "background_of": "L1"},
    ]
    found = _find_parenthesized_lines(lines)
    assert found == [
        (1, "L1", "翼を広げて (Fly away)"),
        (3, "L3", "光の中（ずっと）"),
    ]

    class _CaptureLLM:
        model = "fake"

        def __init__(self):
            self.seen = []

        def chat(self, messages, *, tools=None, reasoning_effort=None, max_tokens=None, temperature=None):
            self.seen.append(messages)
            return LLMResponse(content="ok", reasoning_content="checked", tool_calls=[])

    studio = _FakePipelineStudio()
    llm = _CaptureLLM()
    pipe = OuterPipeline(cfg, studio, llm=llm)
    stage0 = Stage0Artifact(
        project_id="p1",
        revision="rev1",
        primary_model_id="romaji",
        primary_job_id="job1",
        candidate_job_ids=[],
        vocal_result_id="voc1",
        backing_result_id="bg1",
        phonetics_summary={"lines": []},
        anomalies_summary={},
        lyrics_lines=lines,
    )
    pipe.run_stage1_reading_audit(stage0, tmp_path / "s1", song_title="j07")
    user_msg = llm.seen[0][1]["content"]
    assert "L1 (`L1`): 翼を広げて (Fly away)" in user_msg
    assert "L3 (`L3`): 光の中（ずっと）" in user_msg
    assert "L4" not in user_msg


def test_stage3_extracts_clean_ttml_xml_from_multipart_mcp_result(tmp_path: Path):
    class MultiPartTTMLStudio(_FakePipelineStudio):
        def call_tool(self, name, arguments=None):
            args = arguments or {}
            if name == "get_lyrics" and args.get("format") in {"editable_ttml", "exchange_ttml"}:
                fmt = args["format"]
                return MCPToolResult(
                    tool_name=name,
                    is_error=False,
                    text_parts=[
                        json.dumps({"format": fmt, "revision": self.revision}),
                        f'<tt xmlns="http://www.w3.org/ns/ttml"><body format="{fmt}"/></tt>',
                    ],
                    parsed_json=None,
                )
            return super().call_tool(name, arguments)

    studio = MultiPartTTMLStudio()
    pipe = OuterPipeline(AgentConfig(runs_dir=tmp_path), studio)
    _, validation, _ = pipe.run_stage3_finalize("p1", tmp_path, apply_smooth=False)
    editable = (tmp_path / "final_editable.ttml").read_text(encoding="utf-8")
    exchange = (tmp_path / "final_exchange.ttml").read_text(encoding="utf-8")
    assert editable.startswith("<tt ")
    assert exchange.startswith("<tt ")
    assert validation["editable_ttml_xml_valid"] is True
    assert validation["exchange_ttml_xml_valid"] is True
    assert validation["clean"] is True


def test_stage0_retries_backing_with_stft_mid_false_on_no_vocal_evidence(tmp_path: Path):
    class BackingFallbackStudio(_FakePipelineStudio):
        def __init__(self):
            super().__init__()
            self.stft_mid_disabled = False
            self.pitch_done = False

        def poll_job(self, job_id: str, **kwargs):
            if job_id == "pitch_1":
                self.pitch_done = True
            return {"job_id": job_id, "status": "succeeded"}

        def call_tool(self, name, arguments=None):
            args = arguments or {}
            if name == "list_jobs":
                self.calls.append((name, args))
                items = [] if self.pitch_done else [{"job_id": "pitch_1", "status": "running"}]
                return MCPToolResult(name, False, parsed_json={"items": items})
            if name == "start_vocal_separation" and args.get("backing_stft_mid") is False:
                assert self.pitch_done is True, "Must wait for auto-chained pitch job before backing recompute"
                self.stft_mid_disabled = True
            if name == "list_vocal_results":
                self.calls.append((name, args))
                old_backing = {
                    "id": "voc1-backing-old",
                    "track_role": "backing",
                    "status": "ready",
                    "backing_config": {"stft_mid": True},
                    "diagnostics": ["no_vocal_evidence"],
                    "segments": [{"begin_ms": 1000, "end_ms": 2000}],
                }
                items = [old_backing]
                if self.stft_mid_disabled:
                    items.append(
                        {
                            "id": "voc1-backing-new",
                            "track_role": "backing",
                            "status": "ready",
                            "backing_config": {"stft_mid": False},
                            "diagnostics": [],
                            "segments": [{"begin_ms": 1000, "end_ms": 2500}],
                        }
                    )
                items.append({"id": "voc1", "track_role": "vocal", "status": "ready", "segments": [{"begin_ms": 0, "end_ms": 3000}]})
                return MCPToolResult(name, False, parsed_json={"items": items})
            return super().call_tool(name, arguments)

    studio = BackingFallbackStudio()
    pipe = OuterPipeline(AgentConfig(runs_dir=tmp_path), studio)
    lead_id, backing_id = pipe._ensure_vocal_and_pitch("p1", extract_backing=True)
    assert lead_id == "voc1"
    assert backing_id == "voc1-backing-new"
    assert studio.stft_mid_disabled is True
    sep_calls = [args for name, args in studio.calls if name == "start_vocal_separation"]
    assert len(sep_calls) == 2
    assert sep_calls[1]["backing_stft_mid"] is False
    assert sep_calls[1]["auto_analyze_pitch"] is False


def test_render_phonetics_summary_table_preserves_late_song_lines_without_truncation():
    from lazulite_agent.outer_pipeline import _render_phonetics_summary_table

    summary = {
        "lines": [
            {
                "line_number": i,
                "surface_text": f"行{i} 普通の歌詞テキスト",
                "expected_romaji": "fu tsu u no ka shi te ki su to",
                "decoded_romaji": "fu tsu u no ka shi te ki su to",
                "low_chars": [],
            }
            for i in range(1, 67)
        ]
        + [
            {
                "line_number": 67,
                "surface_text": "奇跡は私の元へ",
                "expected_romaji": "ki se ki wa wa ta ku shi no mo to e",
                "decoded_romaji": "ki se ki wa wa ta shi no mo to e",
                "low_chars": [],
            }
        ]
    }
    table = _render_phonetics_summary_table(summary)
    assert "| L67 | 奇跡は私の元へ | ki se ki wa wa ta ku shi no mo to e | ki se ki wa wa ta shi no mo to e | - |" in table



