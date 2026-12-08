# Lazulite-Agent

面向 **Lazulite Studio MCP** 的纯本地分段歌词时间轴精调 Agent 框架与实验仓库。

本仓库完全独立于 `LazuliteStudio` 源码，目标是在单机消费级/工作站硬件（**RTX 4090 48 GB 魔改卡 + 512 GB RAM**）上，结合 **Qwen4-35B-A3B** 本地多模态推理、**DeepSeek Search & Fetch API** 与 Studio Phase 7–11 的声学/音符/读音工具，探索纯本地模型在歌词时间轴精调任务上的精度上限。

---

## 目录结构

```text
lyric-agent/
├── README.md                                  # 项目总览与快速开始
├── ARCHITECTURE.md                            # 外层/内层编排与显存预算架构设计
├── HANDOFF.md                                 # 新会话续接指南与当前里程碑状态
├── pyproject.toml                             # Python 包定义与 CLI 入口 (lazulite-agent)
├── .env.example                               # 环境变量模板（Studio MCP / LLM / DeepSeek）
├── prompts/
│   ├── frontier-exploration-gemini4-neon.md   # 强模型（Gemini 4 Neon）5曲无音频探索任务指引
│   ├── distilled-local-sop.md                 # 五曲实战＋人工复核蒸馏后的极简统一 SOP
│   ├── local-worker-default.md                # strict 档风险簇精调 Worker 指令
│   ├── worker-balanced.md                     # balanced 档精调 Worker 指令
│   └── worker-autonomous.md                   # autonomous 档全曲连贯自主工作指令
├── scripts/
│   ├── start_llama_server.sh                  # 启动 Qwen4-35B-A3B (UD-Q6_K_XL + mmproj BF16 + Engram CPU)
│   └── run_vision_precheck.py                 # 5 图声谱/音符/对比读数 + 多模态 Tool Call 预实验脚本
├── src/lazulite_agent/                        # Lazulite-Agent 核心编排包
│   ├── config.py                              # 配置与 .env 加载
│   ├── mcp_client.py                          # Lazulite Studio Streamable HTTP MCP 客户端
│   ├── deepseek_search.py                     # DeepSeek Search & Fetch 客户端（含时间轴过滤与截断）
│   ├── llm_client.py                          # OpenAI-compatible 多模态/思考力度客户端
│   ├── tool_router.py                         # 统一工具路由与按阶段白名单裁剪
│   ├── brief_builder.py                       # 分段切片器与逐行风险画像简报生成
│   ├── inner_loop.py                          # 内层单段 Agent Loop（图像折叠、防循环、trace 落盘）
│   ├── outer_pipeline.py                      # 外层确定性编排（Stage 0/1/2/3）
│   └── cli.py                                 # CLI 入口
├── tests/                                     # 单元测试
├── experiments/vision-precheck/               # 视觉识图预实验输入图与评测结果
├── models/                                    # (gitignored) Qwen4-35B-A3B GGUF 与 mmproj-BF16
├── reports/                                   # (gitignored) 独立的实验报告和评估
└── runtime/                                   # (gitignored) llama.cpp 源码与 CUDA SM89 编译产物
```

---

## 硬件与显存方案（RTX 4090 48 GB + 512 GB RAM）

由于采用**分段精调（每段 8–12 行，单段工作上下文 <128K）**，无需为单会话 1M 上下文锁死显存，可以同时保证模型高精度与 Studio 声学模型并发运行：

| 组件 | 精度 / 位置 | 实测 / 估算显存 (VRAM) | 内存 (RAM) |
| :--- | :--- | :---: | :---: |
| Qwen4-35B-A3B 主干 | `UD-Q6_K_XL` (`-00001-of-00002.gguf`) / GPU | ~29.0 GiB | — |
| 20.5B Engram N-gram 表 | `Q8_0` (`-00002-of-00002.gguf`) / `-ot per_layer_token_embd=CPU` | 0 GiB | ~21.8 GB |
| Vision Tower | `mmproj-BF16.gguf`（无损 BF16，`--image-min-tokens 1024`） / GPU | ~0.9 GiB | — |
| 128K KV + 30 层 DeltaNet + 运行时 | `f16` 无损 KV / GPU | ~2.1 GiB | — |
| **LLM 总计实测（`nvidia-smi`）** | Prefill ~2,419 tok/s，Decode ~132 tok/s（未开 MTP） | **32.0 GiB** | ~22 GB |
| **Studio 声学模型实测余量** | BS Karaoke / Demucs / GAME / RomajiASR / NextFire / MMS_FA | **15.4 GiB 空闲** | — |

---

## 快速开始

### 1. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 填入 DEEPSEEK_API_KEY（其他本地地址默认值即可）
```

### 2. 启动本地 `llama-server`

```bash
./scripts/start_llama_server.sh
```

### 3. 检查环境与运行测试

```bash
.venv/bin/pytest -v
.venv/bin/lazulite-agent check-env
```

### 4. 运行视觉识图预实验

```bash
.venv/bin/python scripts/run_vision_precheck.py --effort high
```

### 5. 运行歌词精调流水线（支持三档可调策略）

```bash
# 仅跑确定性 Stage 0（导入/分词/分离/GAME/主初轴；加 --with-candidates 同步产出互补候选与离线对比）
.venv/bin/lazulite-agent prepare --project-id <PROJECT_ID> --lyrics-file <PATH_TO_TXT>

# strict 档（默认，本地 Qwen4-35B-A3B）：Stage 0a -> 读音审计 -> 离线 T1-T4 风险聚类 -> 最小工具集 -> Stage 3
.venv/bin/lazulite-agent run-song --profile strict --project-id <PROJECT_ID> --title "<SONG_TITLE>" --lyrics-file <PATH_TO_TXT>

# balanced 档（中等模型）：T1-T4 风险提示 + 较大簇 + 标准工具集
.venv/bin/lazulite-agent run-song --profile balanced --project-id <PROJECT_ID> --title "<SONG_TITLE>"

# autonomous 档（高智力模型）：默认全权连贯单会话 + 全量工具 + 可调旧图折叠（可加 --bootstrap-stage0 省去预备轮询）
.venv/bin/lazulite-agent run-song --profile autonomous --project-id <PROJECT_ID> --title "<SONG_TITLE>" --max-images 32
```
