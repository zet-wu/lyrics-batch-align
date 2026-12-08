# Lazulite-Agent 新会话续接指南（HANDOFF）

> 更新日期：2026-12-06  
> 工作目录：`/home/wangzeyu/wangzeyu-nvme1/lyric-agent`

---

## 一、已完成基线

1. **强模型探索 Prompt 已就绪**：
   - 文件：`prompts/frontier-exploration-gemini4-neon.md`
   - 目标模型：**Gemini 4 Neon**（严格禁止在首轮与人工复盘前调用 `get_audio_excerpt` 或任何音频输入）。
   - 覆盖 5 首探索曲目（**均已在本机 Studio `127.0.0.1:8000` / MCP `127.0.0.1:15174` 就绪，全部空歌词、已剥离 `STPP` 与 `©lyr` 内嵌歌词**）：
     - `j07` 両翼のBrilliance：`8dde2cf6ae4f47ad946047ad62e1fcce`（纯文本 `datasets/lyrics/j07 - 両翼のBrilliance.txt`；独立叠唱、高质量背景分离）
     - `j11` 白い季節：`a16e15450cce4a52a4f34fe59edc80ac`（纯文本 `datasets/lyrics/j11 - 白い季節.txt`；常规曲三模型协同与防过度手调）
     - `j14` Spica：`0296c23c0b794691a27c20f11752a43c`（纯文本 `datasets/lyrics/j14 - Spica.txt`；慢歌长音 >1 s 与 GAME 音符轨 / `game_chain`）
     - `j18` 真紅の刃：`dfe1d243085e43a9a91970607d252e17`（纯文本 `datasets/lyrics/j18 - 真紅の刃.txt`；多义训曲与 `inspect_alignment_phonetics` CTC 审计）
     - `サイダー`：`33d54bacc71e4522a66f9d031c2444ae`（无人工参考歌词，测试无音频条件下用背景分离 + 声学自由解码 + GAME 音符还原重复主词与 `ウ~ ウ~` 无意义和声，完成后提交不确定性清单等人工反馈复盘）
   - 元交付目标：产出 `prompts/distilled-local-sop.md`（给本地 Qwen4-35B-A3B 的硬决策树、止损红线、最小工具集与 Few-shot 判读规范）。

2. **`Lazulite-Agent` Python Harness 已搭建并通过单测与 MCP 连通性检查**：
   - 虚拟环境：`.venv/`（Python 3.13.2，`httpx[socks]`, `pillow`, `pyyaml`, `pytest`）
   - 单元测试：`.venv/bin/pytest -v`（7 项全通过，覆盖 DeepSeek 搜索过滤/截断、分段简报风险画像、内层图像注入与折叠/音频工具屏蔽、完整 `reasoning_content` 与 `<think>` 归档、确定性时间轴 diff 与客观复盘报告生成）
   - 推理与复盘归档：每次运行自动生成 `trace_*.jsonl`（完整原始思考链与工具入出参）、`trace_*.md`（逐轮人类可读推理＋嵌图记录）、`timeline_diff.json` 与 `review_report.md`（外层确定性汇总初轴→终轴逐单元改动与各段归档索引，不依赖小模型自写报告）。
   - 实时 Studio MCP 检查：`.venv/bin/lazulite-agent check-env` 已验证连通 `http://127.0.0.1:15174/mcp`（43 个工具，当前实例含 1 个项目 `サイダー`）
   - 注意：`.env` 需用户自行填入 `DEEPSEEK_API_KEY` 后即可启用 `web_search` / `web_fetch`。

3. **本地推理引擎与模型准备**：
   - `llama.cpp` 已克隆至 `runtime/llama.cpp` 并以 `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89` 编译通过（`llama-server`、`llama-mtmd-cli`、`llama-cli`）。
   - 模型路径：`models/Qwen4-35B-A3B-GGUF/`（`UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` + `-00002-of-00002.gguf` + `mmproj-BF16.gguf`）。
   - 启动脚本：`scripts/start_llama_server.sh`（默认 `-ot per_layer_token_embd=CPU`、`128K` `f16` KV，为 Studio 声学模型预留约 11–12 GB VRAM）。

4. **视觉识图预实验（已完成实测，结论积极）**：
   - 脚本：`scripts/run_vision_precheck.py`；详细报告：[experiments/vision-precheck/report.md](experiments/vision-precheck/report.md)
   - **实测显存与速度**：`UD-Q6_K_XL` + `mmproj-BF16` + 128K `f16` KV + Engram CPU 常驻 + `--image-min-tokens 1024` 仅占 **32.0 GiB VRAM（剩余 15.4 GiB 给 Studio 声学模型）**，冷加载 13 s，Prefill **2,419 tok/s**，Decode **132 tok/s**。
   - **关键实测发现**：
     1. 必须加 `--image-min-tokens 1024`（已固化到 `scripts/start_llama_server.sh`）：不增显存，使连续元音基频阶跃读数从误判变为 **5 ms 精度**，促音闭塞带精确至 **0–10 ms**，GAME 音符轨气口与起音误差 **0–40 ms**；
     2. 宽窗（5.5 s+）多轨对比纯肉眼易把 `CUR`/`A` 左右看反，SOP 应强制“宽窗看 JSON 数值 + 窄窗 0.5–2 s 看图定界”；
     3. `max_tokens` 须 ≥ 4096（`2048` 曾导致 `high` 思考截断 tool call）；放宽后 `edit_timing` 多模态成对修改 100% 合法触发（`high` 档 0 ms 精准命中 `147650 ms`，`low` 档仅 1.38 s）。

---

## 二、后续续接步骤（按推荐顺序）

1. **执行强模型探索（新会话使用 Gemini 4 Neon）**：
   - 将 `prompts/frontier-exploration-gemini4-neon.md` 作为系统/任务指引，先为 `j07`、`j11`、`j14`、`j18` 建好隔离空项目（`サイダー` 直接用本机现有项目 `33d54bacc71e4522a66f9d031c2444ae`）。
   - 跑完 5 首并完成 `サイダー` 人工听审复盘后，将蒸馏结果落盘到 `prompts/distilled-local-sop.md`。
2. **迭代 `Lazulite-Agent` 的硬规则与 Worker Prompt**：
   - 将 `distilled-local-sop.md` 的量化止损阈值编码进 `src/lazulite_agent/brief_builder.py`（直接跳过三模型高置信共识行）。
   - 用蒸馏后的精简指令与 Few-shot 判读模板替换 `prompts/local-worker-default.md`。
3. **跑通纯本地 Qwen4-35B-A3B 基准**：
   - 在 `.env` 中配置 `DEEPSEEK_API_KEY`；
   - 启动 `./scripts/start_llama_server.sh`；
   - 使用 `.venv/bin/lazulite-agent run-song` 先在 `j18` / `j11` / `j14` / `j07` 上跑通并调用 `lyric-auto-report` 评分脚本对比历史 GPT-6.1 sol 基线。
4. **后续升级预留**：
   - 若阿里发布更大体量的 `Qwen4-Flash`，保留本套分段 Harness 不变，仅把后端切换至 `Strata` 或多级 offload 配置即可直接横评。
