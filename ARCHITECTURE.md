# Lazulite-Agent 架构说明

## 1. 设计原则与可调自主性（`ExecutionPolicy`）

`Lazulite-Agent` 采用**单一内核 + 可调约束与分片策略（`ExecutionPolicy`）**，通过 3 档内置预设（`strict` / `balanced` / `autonomous`）与正交旋钮，一套代码同时适配本地小模型（如 `Qwen4-35B-A3B`）与高智力大模型（如前沿云端模型或大参数 MoE）：

| 预设档位 | 适用模型 | 阶段与会话形态 | 筛查与工具约束 | 上下文预算 |
| :--- | :--- | :--- | :--- | :--- |
| **`strict`**（默认） | 本地小模型（`Qwen4-35B-A3B`） | `Stage 0a → Stage 1 核音 → 若改音重排 + Stage 0b 离线三轨快照 → Stage 2 风险聚类（4–6 风险行/簇）→ Stage 3` | 仅放行命中 T1–T4 的风险行（0 风险行直接 0-token 跳过）；最小工具白名单 + `core_line_ids` 写范围护栏；预挂载缓存对比图 | `max_images=10`、`max_steps=28`/簇、`duplicate_limit=2` |
| **`balanced`** | 中等模型（如大参数 MoE） | 同上分阶段流程，风险聚类放大至每簇 10 行（或按大块切片） | T1–T4 风险提示（`advisory`），不锁死抽查；标准工具集 | `max_images=16`、`max_steps=50`/簇、`duplicate_limit=3` |
| **`autonomous`** | 高智力大模型 | 默认 `bootstrap_stage0=False`（可按需开启），单会话全曲连贯执行（`chunk_size=0`），结束后统一进 Stage 3 确定性收尾 | 自主探索（`filter_mode=off`）；除音频边界外全量开放 MCP 工具 | `max_images=32`（`0` 禁用折叠）、`max_steps=160`、`duplicate_limit=4` |

```text
[staged 路径：strict / balanced]
Stage 0a (确定性 Python / 0 LLM Token)
  ├── import_lyrics -> segment_lyrics(words) -> analyze_japanese_reading -> apply_readings -> segment_lyrics(ruby)
  ├── start_vocal_separation (BS Karaoke + auto_analyze_pitch=true / 可选背景) -> 等待 GAME pitch 就绪
  └── 仅跑主初轴 RomajiASR (smart_extend="auto", line_role="main" 如有背景) -> 存 initial_timeline.json + 读音/异常摘要
        │
        ▼
Stage 1 (内层干净会话：义训与读音审计)
  ├── 仅对高危低置信行用 detail="full"+candidates + 联网核音（改音门槛 Δlogp >= +8）
  └── 若修改了读音，外层自动重跑一次主初轴 RomajiASR
        │
        ▼
Stage 0b (确定性离线三轨快照，规避 412 revision_conflict)
  ├── 在最终读音修订上生成未应用 NextFire (off) + MMS_FA (auto) 候选
  └── 首次编辑前一次性拉取 compare_alignment_results(include_game_notes=true) -> 存 three_model_diff.json 与 cmp_L*.png -> 离线计算 T1–T4
        │
        ▼
Stage 2 (方案 B 风险行聚类切片 + 内层 Worker)
  ├── 仅将命中 T1–T4（或背景行）按 4–6 行聚类（父子背景行绑定、附带 ±1 只读邻行）；0 风险行则跳过
  ├── strict 档直读预挂载 cmp 对比图 + 实时 get_timeline_visual，并启用 allowed_line_ids 写范围护栏
  └── 图像滚动窗口保护 + 重复调用护栏 + JSONL/Markdown 全量思考链落盘
        │
        ▼
Stage 3 (确定性 Python 收尾与校验 — 所有档位共用)
  ├── batch_edit_lyrics(smooth, threshold_ms=99) 闭合严格 <100 ms 正向间隙
  ├── 结构校验：0 缺失、0 非正时长、0 行内重叠、0 处 0<gap<100ms（自动忽略独立标点与空白）
  └── 导出 final_lyrics.json / final_editable.ttml / final_exchange.ttml / validation.json / timeline_diff.json / review_report.md

[unified 路径：autonomous]
  (可选 Stage 0 预备) -> 单会话全曲连贯 InnerAgentLoop（全量工具 + 惰性旧图折叠）-> Stage 3 确定性收尾与校验
```

---

## 2. 关键模块说明

### 2.1 Studio MCP 客户端（`src/lazulite_agent/mcp_client.py`）
- 通过 Streamable HTTP（`http://127.0.0.1:15174/mcp`）直接与 Lazulite Studio 通信，自动维护 `Mcp-Session-Id`，兼容 JSON 与 SSE（`text/event-stream`）响应。
- 自动将 MCP 工具返回的 `image` 内容块解码落盘到 `runs/<run_id>/evidence/`，同时保留 base64 供多模态 LLM 读取。
- 内置 `poll_job()` 轮询后台人声分离、GAME 音符分析与对齐任务。

### 2.2 DeepSeek Search & Fetch 集成（`src/lazulite_agent/deepseek_search.py`）
- 对接 `POST /v1/tools/search` 与 `POST /v1/tools/fetch`（单次均约 \$0.00075，纯原始搜索/网页正文，不混入外部强 LLM 推理）。
- **实验纯净度守卫**：`block_timed_lyrics=True` 时，自动屏蔽常见时间轴歌词站（如 `lrclib.net` 等）和 `.lrc/.ttml/.krc/.qrc` 文件，并剥离正文中的 `[mm:ss.xx]` 时间戳行。
- **上下文保护**：默认返回前 5 条结果、单页抓取截断到 `6000` 字符，避免垃圾导航 HTML 挤爆本地小模型上下文。

### 2.3 多模态与本地后端兼容层（`src/lazulite_agent/inner_loop.py`、`llm_client.py`）
- **图像注入模式（`image_injection_mode`）**：默认采用 `user_followup`——将工具文本 JSON 写入 `role="tool"` 后，紧跟一条附带 `image_url` 的 `role="user"` 消息，兼容绝大多数 OpenAI-compatible 本地引擎（`llama-server`、`vLLM`、`Strata`）；也支持切换为 `tool_content`。
- **滚动图像折叠**：单段会话中超过 `max_images_in_context`（默认 10 张）时，将最早的图像块替换为文字占位符，保留最近图像与全部已落盘 PNG，防止长段精调时显存与 Prefill 膨胀。
- **动态思考力度**：支持按阶段传 `reasoning_effort`（如核音用 `low`，复杂长音/促音精调用 `high`）。
- **严格无音频模式**：`ToolRouter` 默认 `allow_audio_excerpt=False`，在工具列表和执行层双重拦截 `get_audio_excerpt`。

### 2.4 全量内部推理留档与客观复盘报告（不依赖小模型自述）
- **逐轮思考链原样留档**：`OpenAICompatLLMClient` 自动捕获 `reasoning_content` / `reasoning` 字段，并对仅内联 `<think>...</think>` 的后端自动拆分提取；`InnerAgentLoop` 同步写入两份复盘档案：
  - `trace_*.jsonl`：机器可读的完整事件流（含每轮完整 `reasoning_content`、完整 `content`、完整工具入参 JSON、工具返回正文与 `evidence/` 截图路径、token/耗时/折叠计数）；
  - `trace_*.md`：人类可直接浏览的逐轮复盘记录（按 Step 顺序展示完整内部思考块、工具调用 JSON、嵌入式截图链接与可折叠返回体）。
- **整曲确定性复盘报告（`review_report.md` + `timeline_diff.json`）**：由 `OuterPipeline` 在 Stage 3 收尾时自动生成，直接对比 `initial_timeline.json` 与 `final_lyrics.json` 输出逐行/逐单元真实毫秒级 `Δbegin / Δend` 改动表、结构校验结果，并汇总链接 Stage 1 与各 Stage 2 Chunk 的推理归档，彻底避免小模型自己写总结时遗漏或编造修改细节。

---

## 3. 未来模型与后端平滑演进

- **当前主力**：`Qwen4-35B-A3B` (`UD-Q6_K_XL` + `mmproj-BF16` + Engram CPU offload) + `llama.cpp`。
- **后续升级（如 `Qwen4-Flash` 更大 MoE 发布）**：只需替换底层 OpenAI-compatible 服务（如切换为 `Strata` 利用 48G VRAM + 512G RAM 做热/冷专家分层卸载），修改 `.env` 中的 `LLM_BASE_URL` 和 `LLM_MODEL`，上层 `Lazulite-Agent` 与蒸馏 SOP 无需改动。
