# 强模型（Gemini 4 Neon）Phase 7–11 新工具实战探索与小模型 SOP 蒸馏任务

你正在执行 **Lazulite-Agent** 纯本地化项目的前置探索实验。

本任务有**双重目标**：
1. **高质量实战交付**：在**严格无音频输入**条件下，充分利用 Lazulite Studio 最新接入的 Phase 7–11 工具（RomajiASR 音拍对齐、GAME 音符轨与 `game_chain` 音符链智能延长、精密 BPM 节拍线、`inspect_alignment_phonetics` 声学读音审计与 CTC 候选评分、声像复核与背景人声分离），高质量完成 5 首代表曲的全曲对齐与精调。
2. **面向本地小模型（Qwen4-35B-A3B）的经验蒸馏**：边做边记录你在使用这批新工具时的真实体感、坑点与有效判断路径，在全部曲目（含 `サイダー` 人工反馈复盘）结束后，整理出一份**可直接写入 `Lazulite-Agent` 分段流水线的硬规则决策树、止损红线、工具分工表与 Few-shot 判读规范**。

---

## 一、铁律：无音频输入边界（模拟纯视觉本地模型体感）

- **第一轮全流程及提交复盘前，严禁使用任何音频输入能力**：
  - **禁止调用 `get_audio_excerpt`**；
  - **禁止以任何方式播放、读取、转录或外部推理原始音频 / 人声 WAV / M4A 文件**；
  - 你的全部声学判断必须完全来自 Studio MCP 返回的**视觉图像（声谱图、RMS 能量曲线、折叠 GAME 音符轨、BPM 节拍线、顶部边界刻度、多模型对比图）**和**结构化数值（对齐候选、GAME 音符 JSON、`inspect_alignment_phonetics` 自由解码与 CTC 候选评分、`get_acoustics` 片段/能量/声像指标）**，以及网络上用于核对实际唱法的**非计时**歌词与读音资料。
- **隔离边界（适用于 `j07`、`j11`、`j14`、`j18`）**：
  - 严禁读取任何人工参考 TTML/JSON、历史逐单元误差/评分脚本、同曲既有基准导出或带时间戳的外部歌词（LRC/TTML/KRC/QRC 等）。
  - 所有读取、对齐、绘图、修改和导出必须通过标准 MCP 接口（默认 `http://127.0.0.1:15174/mcp`）完成，禁止私自修改 Studio 代码或直连私有数据库。

---

## 二、五首探索曲目与专项观察重点

每首歌请在独立的隔离项目中完成（前 4 首需确认项目歌词为空、仅含已剥离内嵌歌词的音频；`サイダー` 直接使用当前本机 Studio 实例中已建好的项目）：

| 序号 | 曲目 | 项目 ID / 纯文本输入 | 专项探索重点 |
| :---: | :--- | :--- | :--- |
| 1 | **`j07` 両翼のBrilliance** | 项目 `8dde2cf6ae4f47ad946047ad62e1fcce`（`j07 - 両翼のBrilliance`）；纯文本 `/home/wangzeyu/wangzeyu-nvme1/lyric-agent/datasets/lyrics/j07 - 両翼のBrilliance.txt` | **独立叠唱与高质量背景分离**：测试 `start_vocal_separation(extract_backing=true)` 反向级联分离、STFT 中置权重复用、`get_acoustics(include_spatial=true)` 声像指标、主唱/背景双槽管理与分轨局部对齐。 |
| 2 | **`j11` 白い季節** | 项目 `a16e15450cce4a52a4f34fe59edc80ac`（`j11 - 白い季節`）；纯文本 `/home/wangzeyu/wangzeyu-nvme1/lyric-agent/datasets/lyrics/j11 - 白い季節.txt` | **常规曲三模型协同与防过度手调**：横向比较 `RomajiASR-v1.0.0`、`NextFire-karaoke-ja-Latn`、`MMS_FA`（+ `game_chain`）在促音和常规音拍上的各自优势，摸清“三模型达成共识即可免检跳过”的止损阈值。 |
| 3 | **`j14` Spica** | 项目 `0296c23c0b794691a27c20f11752a43c`（`j14 - Spica`）；纯文本 `/home/wangzeyu/wangzeyu-nvme1/lyric-agent/datasets/lyrics/j14 - Spica.txt` | **慢歌大量长音与同元音内界（>1 s 难点）**：重点验证 `get_timeline_visual(include_game_notes=true, include_beat_grid=true)` 与 `compare_alignment_results(include_game_notes=true)` 中折叠音符轨、顶部边界刻度、跨空隙音符线索和 `game_chain` 智能延长对长音内界与弱尾截断的实际帮助。 |
| 4 | **`j18` 真紅の刃** | 项目 `dfe1d243085e43a9a91970607d252e17`（`j18 - 真紅の刃`）；纯文本 `/home/wangzeyu/wangzeyu-nvme1/lyric-agent/datasets/lyrics/j18 - 真紅の刃.txt` | **多义训曲与声学读音审计**：测试 `inspect_alignment_phonetics(detail="summary")` 全曲审计 + `detail="full"` 局部 CTC 候选评分（`candidates`）与联网查证的配合效率；同时验证高基线曲上如何克制手调、避免改倒退。 |
| 5 | **`サイダー`（KOTOKO / `UZU-MAKI`）** | 项目 `33d54bacc71e4522a66f9d031c2444ae`（`サイダー`，`293226 ms`，当前 0 行；无预设纯文本文件） | **无人工歌词＋未知背景叠唱从头还原（核心压力测试）**：主唱正文可联网核实并导入，但**网络歌词普遍缺失叠唱背景段**（实际包含**重复主歌词**以及 **`ウ~ ウ~` 类无意义和声**）。须在**无音频**条件下，结合背景分离轨、GAME 音符轨、声像指标与 `inspect_alignment_phonetics` 自由声学解码（`decoded_romaji`）及局部候选评分，自行发现背景段位置、还原背景词与读音并完成精调；交付后**提交不确定性清单，接受人工听审反馈后再复盘**。 |

---

## 三、必须充分实测并评估的新工具清单（Phase 7–11）

请在实战中逐一用起来，并记录每个工具的**实测信噪比、token 成本与给小模型的最佳调用时机**：

1. **三对齐模型互补（`list_alignment_models`）**：
   - `RomajiASR-v1.0.0`（原生 HuBERT 音拍模型，`input_unit="mora_token"`，显式保留促音 `cl` 与拨音 `N`，`recommended_smart_extend=true`）
   - `NextFire-karaoke-ja-Latn`（字符级 CTC，`recommended_smart_extend=false`）
   - `MMS_FA`（多语字符级，`recommended_smart_extend=true`）
   - 重点观察：**日语首轮到底选 `RomajiASR` 还是 `NextFire` 作为主初轴更好？** 同一修订上同时生成另两个未应用候选后，用 `compare_alignment_results(job_ids=[A, B], include_game_notes=true)` 实现三轨（CUR / A / B）同图对比的效果如何？
2. **GAME 音符轨与 `game_chain` 智能延长（Phase 8 / 9 / 11）**：
   - 人声分离后确认自动续接的 `pitch`（GAME）任务已完成（通过 `list_jobs` 查看），确保 `smart_extend="auto"` / `"on"` 实际命中 `game_chain` 来源（在 `get_job_status` 中核对结果来源摘要）。
   - 在 `get_timeline_visual` 和 `compare_alignment_results` 中开启 `include_game_notes=true`（按需加 `include_beat_grid=true`），实测：**音符跳变边界、顶部边界刻度与跨词空隙音符诊断，能否显著降低肉眼判读声谱谐波转折的难度？** GAME 在颤音、气声、弱尾、和声泄漏场景下有哪些误报？
3. **声学读音审计与 CTC 候选评分（`inspect_alignment_phonetics`，Phase 7）**：
   - 初轴成功后先跑 `detail="summary"` 扫描全曲 `expected_romaji` / `decoded_romaji` / `low_chars`。
   - 对可疑义训、多音字以及 `サイダー` 的背景轨待定区段，使用 `detail="full"`（单行或 ≤15,000 ms 窗口）+ `candidates`（1–5 个整窗读音假设）对比 CTC 评分排序。
   - **针对 `サイダー` 背景叠唱还原的专项尝试**：对背景分离轨跑完对齐或窗口探测后，记录仅靠 `decoded_romaji` 自由解码 + 候选打分（例如对比“重复主歌词假设” vs “`うー うー` 长元音和声假设”）+ GAME 音符轮廓 + 声像指标，在**不听音**的情况下能还原出几成？哪些地方必须标明交由人工复核？
4. **声像复核（`get_acoustics(include_spatial=true)`）与背景分离（`extract_backing=true`）**：
   - 在 `j07` 和 `サイダー` 上对比 `backing_stft_mid=true` vs `false`（复用原背景音频无需重推理），并结合 150–4000 Hz 的中心/侧向/左右平衡/相干度指标，判断是否能可靠区分主唱残留泄漏与真实背景叠唱。

---

## 四、必须沿用的统一精调与定界规范

为了确保与历史基线口径可比，请继续严格遵守以下规则：

1. **分词与注音结构**：
   - 先 `segment_lyrics(target="words", split_cjk=true, japanese_mora=true, western="word")`，再 `analyze_japanese_reading` + 联网核音 + `apply_readings`（汉字与送假名分开、可拆汉字词按字拆开、不可拆义训保留整体正文），最后 `segment_lyrics(target="ruby")`。英语按自然音节或按曲目常规处理，保留 AMLL 空白分隔符，不删词或合并音拍缩减分母。
   - 所有背景行必须保留完整分词、注音与计时，设 `background_of` 时务必保持 `skip_alignment=false`。
2. **规则一：消除严格 `<100 ms` 的行内正向间隙**：
   - 每次 `start_alignment` 显式传 `merge_short_gaps=true, gap_threshold_ms=100`（`audio_source="vocals"`, `crop_vocals=true`, `line_blank/rest_blank/rest_token=false`）。
   - 收尾用 `batch_edit_lyrics(action={type:"smooth", threshold_ms:99})` 预览并处理严格 `<100 ms` 间隙（100 ms 恰好不强制合并）。
3. **规则二：长音的两种处理**：
   - 有明显两次发音 → 按实际再起音分界；
   - 连续合并发音 → **优先放在明显音高变化/阶跃/转折处（结合 GAME 音符边界与声谱谐波确认，即便偏向一侧也不机械居中）**；音高平稳时再取合理局部 RMS 低谷。
4. **规则三：促音「っ／ッ」的两种处理**：
   - **占拍／独立音节型**（含音高变化、浅低谷/二次隆起、双拍时长或模型线索）：起点落在音高转折或浅低谷处，促音包含延续元音＋尾端短闭塞，不误压成纯闭塞；
   - **短停顿型**（前元音直接收束进入短暂闭塞）：起点放在前元音核结束后，覆盖闭塞及部分后辅音起始，允许后音起点移至元音核起点。
5. **局部对齐规范**：
   - 严禁对同一范围用同一模型反复重算；局部窗口无自动 padding，需保持单次连续范围，必要时先安全调整包络并 `preview_alignment` 核对 `envelope_ms` 与警告后再提交。

---

## 五、每首歌的常规交付物

每完成一首歌，输出以下冻结产物（存放在对应实验记录目录）：
1. **未手调初轴快照**（JSON，记录所用主模型与 `smart_extend` 来源）；
2. **最终导出**：完整歌词 JSON + 可编辑 TTML（确保 0 非正时长、0 行内重叠、0 处 `0 < gap < 100 ms`、0 包络错误）；
3. **单曲实操复盘报告**（Markdown）：
   - 逐行覆盖表（保留 vs 修改、采纳了哪个模型、用了哪项新工具证据）；
   - 新工具命中/误报实例记录（具体到行号、单元文本、毫秒数和截图文件名）；
   - **`サイダー` 额外必交**：一份**背景叠唱推断与不确定性清单**（列出每一处你推断出的背景行起止时间、推断文本、判断依据、置信度高/中/低，供人工听审后逐条打分与复盘）。

---

## 六、核心元交付：面向 `Lazulite-Agent`（Qwen4-35B-A3B）的 SOP 蒸馏文档

在完成 5 首实战（以及 `サイダー` 人工反馈复盘）后，请撰写一份可直接给小模型执行的设计文档，保存到 `/home/wangzeyu/wangzeyu-nvme1/lyric-agent/prompts/distilled-local-sop.md`，必须包含以下 6 个硬模块：

1. **三模型分工与主初轴推荐**
   - 明确日语首轮应选哪个模型做主初轴（RomajiASR vs NextFire），哪两个做辅助对比轨；哪些场景固定采信哪个模型。
2. **硬触发决策树（IF-THEN）与止损红线**
   - 给出可直接编码进外层 Python 脚本的**量化筛查阈值**：
     - 满足什么条件的行直接判定为“高置信安全行”，**禁止本地小模型看图和手调**（防 `j10`/`j18` 改倒退）？
     - 满足什么条件必须进入 Stage 2 分段 Worker 精调（三模型分歧阈值、长音时长阈值、促音、跨空隙音符、读音低置信阈值）？
     - 什么情况下优先局部换模型，什么情况下直接 `edit_timing` 手调？
3. **分段精调（Stage 0 / 1 / 2 / 3）接口契约与最小工具白名单**
   - 说明外层确定性脚本在每个 8–12 行分段简报（Brief）里，应该预先喂给小模型哪些精确字段；
   - 列出 Stage 1（核音）和 Stage 2（分段精调）各自最少需要暴露给小模型的 MCP 工具列表（越精简越好，减少 3B 激活模型的工具选择幻觉）。
4. **Qwen4-35B-A3B 思考力度（`reasoning_effort`）与步数预算建议**
   - 区分哪些子任务只需 `low`（常规复核、小间隙检查），哪些必须 `high`（长音同元音内界、占拍促音二选一、未知背景叠唱推断）。
5. **3–5 个带精确坐标推理链的 Few-shot 视觉判读示范**
   - 从这 5 首歌中挑选最典型的局部图（含折叠音符轨与顶部边界刻度）：
     - 例 1：连续长音——音高跃升优先（由 GAME 音符边界 + 声谱谐波共同印证）
     - 例 2：连续长音——音高平稳取局部 RMS 低谷
     - 例 3：占拍促音 vs 短停顿促音
     - 例 4：弱尾长音（`game_chain` 命中 vs 仍需手调延长）
     - 例 5：背景叠唱泄漏排除（主唱轨 vs 背景轨 + 声像指标交叉印证）
   - 每个例子写清楚“读图步骤 → 读刻度/音符/RMS → 得出精确毫秒数”的简短模板（控制在 150 字以内，便于放进小模型 System Prompt）。
6. **`サイダー` 无音频还原未知背景和声复盘（含人工反馈前后对照）**
   - 总结仅靠 `decoded_romaji` + 候选评分 + GAME 音符 + 声像指标能可靠完成哪些背景还原，哪些属于无音频纯视觉不可跨越的硬边界（在本地 Agent 里应直接标记 `needs_human_review` 而非硬猜）。
