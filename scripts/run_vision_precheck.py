#!/usr/bin/env python3
"""Visual reading & multimodal tool-calling pre-experiment for Qwen4-35B-A3B via llama-server."""

from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path
from typing import Any

from lazulite_agent.config import AgentConfig
from lazulite_agent.llm_client import OpenAICompatLLMClient

CASES: list[dict[str, Any]] = [
    {
        "id": "01_game_notes_pitch_gap",
        "image": "01_game_notes_s10_plot.png",
        "title": "GAME 音符轨 + 气口空白 + 单元错位定位",
        "prompt": (
            "这是一张 Lazulite Studio 的局部时间轴图（自上而下依次为时间标尺、RMS 人声能量、NOTE 音符轨、"
            "对数声谱图、SEG 片段、LINE 行范围、UNIT 编号单元）。\n"
            "请仔细读图并用 JSON 输出以下判断（时间统一用秒，保留 2 位小数）：\n"
            "1. NOTE 轨中明显的无音符空白区（GAP）起止时间大约是多少？\n"
            "2. 编号 4 单元横跨了哪几个音符？它的右边界相比 D4 音符终点偏晚还是偏早？\n"
            "3. 编号 5（红色极短块）落在什么声学区域？应该移到哪个音符区间？\n"
            "4. 编号 6 单元的真实起音点（对应 GAP 后的 E4 音符起点）大约在几秒？\n"
            "只输出合法 JSON：{\"gap_range_s\":[start,end],\"unit4_notes\":[...],\"unit4_end_issue\":\"...\",\"unit5_diagnosis\":\"...\",\"unit6_true_onset_s\":number,\"reasoning\":\"...\"}"
        ),
        "ground_truth": {
            "gap_range_s": [9.82, 10.16],
            "unit4_notes": ["E4", "D4"],
            "unit5_should_move_to_d4_s": [9.48, 9.82],
            "unit6_true_onset_s": 10.16,
        },
    },
    {
        "id": "02_compare_tracks_divergence",
        "image": "02_compare_L38.png",
        "title": "多模型对比图（CUR vs A + DIF 橙色分歧条）判优",
        "prompt": (
            "这是一张 Lazulite Studio 的多模型对比图（上方 RMS 与声谱图，下方依次为当前轴 CUR、候选轴 A、分歧条 DIF）。\n"
            "请仔细观察并输出合法 JSON：\n"
            "1. 157.8s–158.1s 之间存在一次短暂静音低谷，随后进入单元 6。根据 RMS 与声谱起音，CUR 和 A 哪一个对单元 6 起点的对齐更准确？真实起音大约在几秒？\n"
            "2. 最后一个单元 14 的持续元音尾端，声谱谐波与 RMS 衰减归零大约在几秒？CUR 与 A 哪个终点更贴合实际尾音？\n"
            "只输出合法 JSON：{\"unit6_better_track\":\"CUR|A\",\"unit6_true_onset_s\":number,\"unit14_true_end_s\":number,\"unit14_better_track\":\"CUR|A|tie\",\"reasoning\":\"...\"}"
        ),
        "ground_truth": {
            "unit6_better_track": "A",
            "unit6_true_onset_s": 158.04,
            "unit14_true_end_s": 161.58,
        },
    },
    {
        "id": "03_sokuon_occlusion_zoom",
        "image": "03_zoom_L36_soku.png",
        "title": "促音闭塞带精确边界定位（放大窗）",
        "prompt": (
            "这是一张 147.0s–148.05s 的局部放大声谱与 RMS 图，单元 4 对应一个短停顿型促音「っ」，单元 5 为其后的音节。\n"
            "请仔细读图并输出合法 JSON：\n"
            "1. 图中 RMS 贴底、声谱谐波完全中断的清晰静音闭塞带起止大约在几秒到几秒？\n"
            "2. 闭塞之后下一音节的清晰再起音（谐波与 RMS 同时重新抬升）大约在几秒？\n"
            "3. 当前单元 4 的终点（约 147.78s）存在什么问题？若按短停顿型促音规则修正 4/5 共同边界，建议改到几秒？\n"
            "只输出合法 JSON：{\"occlusion_range_s\":[start,end],\"next_onset_s\":number,\"suggested_4_5_boundary_s\":number,\"issue\":\"...\",\"reasoning\":\"...\"}"
        ),
        "ground_truth": {
            "occlusion_range_s": [147.56, 147.65],
            "next_onset_s": 147.65,
            "suggested_4_5_boundary_s_range": [147.65, 147.69],
        },
    },
    {
        "id": "04_continuous_vowel_pitch_step",
        "image": "04_second_long_L40.png",
        "title": "连续元音内界：音高阶跃 + RMS 低谷 vs 错位边界",
        "prompt": (
            "这是一张 192.65s–193.15s 的超近放大声谱与 RMS 图，单元 2 与单元 3 是连续发声的相邻元音。\n"
            "请根据“连续合并发音优先看明显音高转折，其次看局部 RMS 低谷”的规则，输出合法 JSON：\n"
            "1. 图中 RMS 曲线最明显的局部低谷大约在几秒？\n"
            "2. 底部基频（0.2kHz 附近最亮黄带）发生明显向上阶跃（音高变化）大约在几秒？\n"
            "3. 当前 2/3 共同边界（约 192.87s）是否合理？建议调整到几秒？\n"
            "只输出合法 JSON：{\"rms_valley_s\":number,\"pitch_step_s\":number,\"current_boundary_ok\":boolean,\"suggested_2_3_boundary_s\":number,\"reasoning\":\"...\"}"
        ),
        "ground_truth": {
            "rms_valley_s": 192.785,
            "pitch_step_s": 192.795,
            "current_boundary_ok": False,
            "suggested_2_3_boundary_s_range": [192.78, 192.81],
        },
    },
    {
        "id": "05_backing_vocal_onset_tail",
        "image": "05_bg52_you.png",
        "title": "背景人声轨起音与持续元音衰减读数",
        "prompt": (
            "这是一张 252.35s–253.05s 的背景人声分离轨放大图（上方 RMS，下方声谱图）。\n"
            "请读出关键声学特征并输出合法 JSON：\n"
            "1. 左侧最明显的 RMS 低谷大约在几秒？\n"
            "2. 低谷之后新音节抬升达峰大约在几秒？\n"
            "3. 右侧持续人声能量从平台开始明显衰减滑落大约在几秒？\n"
            "只输出合法 JSON：{\"left_valley_s\":number,\"onset_peak_s\":number,\"tail_decay_start_s\":number,\"reasoning\":\"...\"}"
        ),
        "ground_truth": {
            "left_valley_s": 252.52,
            "onset_peak_s": 252.57,
            "tail_decay_start_s": 252.87,
        },
    },
]

TOOL_PROBE_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "edit_timing",
            "description": "Atomically update word or ruby timing endpoints in milliseconds.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_id": {"type": "string"},
                    "expected_revision": {"type": "string"},
                    "operations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "op": {"type": "string", "enum": ["set_ruby_time", "set_word_time"]},
                                "ruby_id": {"type": "string"},
                                "begin_ms": {"type": "integer"},
                                "end_ms": {"type": "integer"},
                            },
                            "required": ["op", "ruby_id"],
                        },
                    },
                },
                "required": ["project_id", "expected_revision", "operations"],
            },
        },
    }
]


def _encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Qwen4-35B-A3B visual pre-experiment")
    parser.add_argument("--effort", default="high", choices=["off", "low", "high"])
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument(
        "--out",
        default="/home/wangzeyu/wangzeyu-nvme1/lyric-agent/experiments/vision-precheck/results.json",
    )
    args = parser.parse_args()

    cfg = AgentConfig.from_env()
    img_dir = cfg.project_root / "experiments" / "vision-precheck" / "images"
    llm = OpenAICompatLLMClient(
        base_url=cfg.llm_base_url,
        api_key=cfg.llm_api_key,
        model=cfg.llm_model,
        timeout_s=300.0,
        temperature=0.3,
        max_tokens=args.max_tokens,
    )

    results: list[dict[str, Any]] = []
    try:
        for case in CASES:
            img_path = img_dir / case["image"]
            b64 = _encode_image(img_path)
            messages = [
                {
                    "role": "system",
                    "content": "你是精准的声学声谱图读图分析助手。请严格按顶部时间标尺读数，输出纯 JSON，不要输出多余 Markdown 围栏外的闲聊。",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": case["prompt"]},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                },
            ]
            t0 = time.monotonic()
            resp = llm.chat(messages, reasoning_effort=None if args.effort == "off" else args.effort)
            elapsed = time.monotonic() - t0
            entry = {
                "id": case["id"],
                "title": case["title"],
                "image": case["image"],
                "latency_s": round(elapsed, 2),
                "usage": resp.usage.__dict__,
                "reasoning_preview": (resp.reasoning_content or "")[:600],
                "content": resp.content,
                "ground_truth": case["ground_truth"],
            }
            results.append(entry)
            print(f"[{case['id']}] {elapsed:.2f}s | prompt={resp.usage.prompt_tokens} comp={resp.usage.completion_tokens}")
            print("  ->", resp.content[:300].replace("\n", " "))

        # Case 6: Multimodal + Structured Tool Calling Probe (using Case 3 sokuon image)
        soku_b64 = _encode_image(img_dir / "03_zoom_L36_soku.png")
        tc_messages = [
            {
                "role": "system",
                "content": "你是 Lazulite Studio 时间轴编辑助手。查看图像后，直接调用 edit_timing 工具成对修正单元 4（ruby_id='r4', 原 147550-147780）与单元 5（ruby_id='r5', 原 147780-148050）的共同边界。",
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "project_id='demo_proj', expected_revision='rev_01'。请根据放大图中的促音闭塞带与再起音位置，直接调用 edit_timing 同时修改 r4 的 end_ms 和 r5 的 begin_ms。",
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{soku_b64}"}},
                ],
            },
        ]
        t0 = time.monotonic()
        tc_resp = llm.chat(
            tc_messages,
            tools=TOOL_PROBE_SCHEMA,
            reasoning_effort=None if args.effort == "off" else args.effort,
        )
        tc_elapsed = time.monotonic() - t0
        tool_probe = {
            "id": "06_multimodal_tool_call_probe",
            "latency_s": round(tc_elapsed, 2),
            "usage": tc_resp.usage.__dict__,
            "tool_calls": [
                {"name": tc.name, "arguments": tc.arguments}
                for tc in tc_resp.tool_calls
            ],
            "content": tc_resp.content,
            "reasoning_preview": (tc_resp.reasoning_content or "")[:600],
        }
        print(f"[06_tool_probe] {tc_elapsed:.2f}s | tool_calls={len(tc_resp.tool_calls)} -> {tool_probe['tool_calls']}")

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "model": cfg.llm_model,
                    "reasoning_effort": args.effort,
                    "visual_cases": results,
                    "tool_probe": tool_probe,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved results to {out_path}")
    finally:
        llm.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
