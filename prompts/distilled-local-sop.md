# Lazulite-Agent 蒸馏 SOP（五曲无音频实战＋人工复核定稿）

> **来源基线**：综合 `j07`（両翼のBrilliance）、`j11`（白い季節）、`j14`（Spica）、`j18`（真紅の刃）、`j21`（サイダー）五首全量盲测与人工听审／参考轴复盘。  
> **核心原则**：**简单性、单一性、零单曲过拟合**。面向小模型（`Qwen4-35B-A3B`）提供强约束与风险聚类切片，面向中高智力模型通过 `ExecutionPolicy` 按需放宽自主性与会话连贯度。

---

## 一、三模型分工与主初轴规范

| 角色 | 固定模型与参数 | 职责定位 |
| :--- | :--- | :--- |
| **唯一日语主初轴（CUR）** | `RomajiASR-v1.0.0` + `smart_extend="auto"`（确保 `GAME` 音符任务完成命中 `game_chain`） | 五曲全部领先（端点 MAE 较另两模型低 10–35 ms、0 跨间奏漂移、同元音与常规行尾最稳）。带背景行曲目整曲对齐传 `line_role="main"`。 |
| **互补参照轨 A（未应用）** | `NextFire-karaoke-ja-Latn`（`smart_extend="off"`） | ① 暴露占拍促音提前起音；② 暴露长音/行尾 `game_chain` 过延（混响/伴奏/吸气）或断链；③ 单音拍异读（如 `い/ゆ`）声学破平局。 |
| **互补参照轨 B（未应用）** | `MMS_FA`（`smart_extend="auto"`） | ① 与 `NextFire` 组成 `CUR-outlier` 同向共识校验；② 纯英文句与快速英文连喊背景词（如 `I'll never die` / `Keep going now`）优先信赖 `MMS_FA`。 |

> **关键顺序约束**：先仅跑主初轴 `RomajiASR` → 执行读音审计 → 若读音改动则重跑主初轴 → 仅在**最终读音修订**上生成 `NextFire` 与 `MMS_FA` 候选，并在首次 `edit_timing` 前完成离线三轨+GAME 对比快照（规避 Studio MCP `compare_alignment_results` 的 `412 revision_conflict` 修订强绑定）。

---

## 二、硬触发决策树（IF-THEN）与止损红线

### 2.1 Stage 1 读音与义训审计（全曲必跑）

1. **IF** 主初轴完成 → **无条件调用** `inspect_alignment_phonetics(detail="summary")`（纯文本 ~4–10 KB）。
2. **IF** 某行出现连续 `>= 2` 个 `low_chars`，或汉字/多音词 `pmax` 极低 → 联网核实非计时歌词后，调用 `inspect_alignment_phonetics(detail="full", candidates=[...])`：
   - 构造 `candidates` 时助词显式写发音（`わ`/`え`/`お`），英文义训注音统一写片假名音拍；
   - **IF** 替代读音 `Δtotal_logp >= +8` 且具合理词义/演唱依据 → 修正读音并重跑一次主初轴；
   - **IF** 单音拍常见异读（如 `い/ゆ`）接近平局（`|Δtotal_logp| < 2`）→ 追加一次 `NextFire` 局部候选评分破平局；
   - **ELSE**（单字清浊/擦音/元音软化且无合法替代读音）→ 判定唱腔噪声，**忽略不改**。

### 2.2 Stage 2 四类正交触发器（外层离线 JSON 筛查，零看图成本）

放弃单曲微阈值与 `max_spread < 80 ms`，所有曲目统一计算 **T1–T4**：

| 编号 | 触发器 | 离线判定条件 | 目标缺陷 |
| :---: | :--- | :--- | :--- |
| **T1** | **结构与异常** | `inspect_alignment_anomalies(mode="balanced")` 命中（短残片/缺时），或行内存在 `0 < gap < 100 ms` | `rms_fallback` 残片、清音尾过短、短隙 |
| **T2** | **占拍促音风险** | 单元含 `っ`/`ッ`，且 ① GAME 在促音前字内存在音符边界，**或** ② `NF.begin_ms <= CUR.begin_ms - 100` | 跨曲全部占拍促音（含平音高占拍型），自动放过短停顿型 |
| **T3** | **跨空隙 / 尾端失配** | ① 单条 GAME 音符横跨 `>= 100 ms` 行内空隙；**或** ② 长音/行尾 `|CUR.end_ms - NF.end_ms| >= 250 ms` | `game_chain` 断链/切缝截断；长混响/伴奏/吸气过延 |
| **T4** | **真 `CUR-outlier`** | `NextFire` 与 `MMS_FA` **同向**偏离 `CUR`，且 `min(|ΔNF|, |ΔMMS|) >= 60 ms` | 主模型单点漂移、半元音提前滑音等真分歧，免疫单侧偏置 |

### 2.3 止损红线与三项通用判读共识

- **免检止损（Do No Harm）**：未命中 T1–T4 的主唱行判定为 `SAFE_SKIP`，**小模型禁止看图或手调**（常规/高基线曲直接跳过 70%–88% 的行）。
- **改动门槛**：命中 T1–T4 也不自动照抄他模；仅当**谐波/共振峰 + RMS + GAME/模型**三方收敛时才做外科手术式 `edit_timing`（优先局部手调单边界，不轻易用 `NextFire`/`MMS_FA` 整行覆盖 `RomajiASR`）。**禁止仅凭 GAME 单音拍滑音/颤音切分去推翻 `RomajiASR` 未塌缩的常规元音内界**。
- **三项通用共识**：
  1. **谐波优先于纯 RMS**：基频谐波骤断后的高频宽带噪声是**吸气声**，高频泛音突灭后的平直单线/低电平残响是**伴奏或长混响尾**，均截在断崖前；平滑渐弱颤音才保留。
  2. **三条基础定界规则**：严格闭合 `<100 ms` 正向间隙；长音连续发音优先音高阶跃、平稳取 RMS 低谷；促音区分占拍延续型与短停顿闭塞型。
  3. **英文喊词与齐唱先验**：快速英文背景连喊优先信赖 `MMS_FA`，禁止凭 RMS 强峰盲挪词；同步副歌齐唱背景以主唱轴为强先验。

---

## 三、分阶段流水线契约、可调自主性与最小工具白名单

### 3.1 `ExecutionPolicy` 三档预设（同一内核、可调约束）

| 维度 | `strict`（本地小模型 `Qwen4-35B-A3B`） | `balanced`（中等模型） | `autonomous`（高智力模型） |
| :--- | :--- | :--- | :--- |
| `bootstrap_stage0` | `True`（确定性脚本备好初轴与离线快照） | `True` | `False`（默认全权连贯接管，可按需开启） |
| `stage_coupling` | `staged`（Stage 0a → 1 → 0b → 2 → 3） | `staged` | `unified`（单会话连贯完成，统一进 Stage 3 收尾） |
| `session_mode` | `risk_clustered`（按 T1–T4 每 **4–6 风险行**聚类；0 风险行直接跳过） | `risk_clustered`（每 8–12 风险行） | `continuous`（`chunk_size=0`，全曲单会话） |
| `filter_mode` | `hard_skip`（仅放行风险行，工具层锁写范围） | `advisory`（全曲风险地图，允许抽查） | `off`（自主探索） |
| `tool_policy` | `minimal`（见下表） | `standard` | `full`（除 `allow_audio_excerpt` 外全开放） |
| `max_images_in_context` | `10` | `16` | `32`（可调，`0` 不折叠） |

### 3.2 `strict` 最小工具白名单（减少 3B 激活模型工具幻觉）

- **Stage 1（读音审计，9 工具）**：`get_project_summary`、`get_lyrics`、`analyze_japanese_reading`、`apply_readings`、`segment_lyrics`、`edit_lyrics`、`inspect_alignment_phonetics`、`web_search`、`web_fetch`。
- **Stage 2（风险簇精调，9 工具）**：`get_lyrics`、`get_acoustics`、`get_timeline_visual`、`edit_timing`、`edit_lyrics`、`list_alignment_models`、`preview_alignment`、`start_alignment`、`get_job_status`（加 `apply_alignment_result`、`acknowledge_job` 共 11 工具；**剔除 `compare_alignment_results`**，改由外层在修订锁定前预缓存 `cmp_L*.png` 与 JSON 坐标随 Brief 注入，彻底杜绝跨簇 `412 revision_conflict`）。

### 3.3 Stage 2 风险簇 Brief 预喂字段

每个风险簇（4–6 条核心风险行 + 各自前后 1 行只读邻行）由外层确定性脚本提供：
- `project_id`、当前最新 `revision`、`core_line_ids`（仅允许修改）、`context_line_ids`（只读）；
- 逐行 T1–T4 触发标签及精确单元级坐标（`unit_id`、`text`、`CUR`/`NF`/`MMS` 起止毫秒、邻近 GAME 音符 `onset_ms..offset_ms` 与音高）；
- 预渲染的三轨对比图 `cmp_L*.png`（直接挂载入上下文，窄窗放大或修后复核再调 `get_timeline_visual(include_game_notes=true)`）。

---

## 四、Qwen4-35B-A3B 思考力度与步数预算

> 硬件与推理前置：`llama-server` 必开 `--image-min-tokens 1024`，`max_tokens` 默认 `65536`（64K，防长思考链截断 tool call），宽窗看 JSON 数值 + 窄窗（0.5–2 s）看图定界。

| 任务类型 | `reasoning_effort` | 单会话步数上限 | 看图上限（折叠阈值） | 说明 |
| :--- | :---: | :---: | :---: | :--- |
| Stage 1 读音与义训审计 | `low` | `24–30` | `0`（纯文本） | `inspect_alignment_phonetics` 为纯文本高信噪比信号，`low` 档即可稳定完成 |
| Stage 2 风险簇精调（促音 / 长音尾 / 跨空隙 / 异常） | `high` | `24–28` / 簇（4–6 风险行） | `10` | 视觉读刻度与多源证据交叉需 `high` 档防止坐标误读 |
| 背景双轨探索 / 未知背景推断（`autonomous` / `balanced`） | `high` | `60–160` | `16–32` | 需跨段落对比与双模型解码综合判断 |

---

## 五、精选 4 例 Few-shot 视觉判读模板（可直接嵌入 System Prompt）

1. **占拍促音 vs 短停顿促音**（参考 `j11` `L10 チケット` vs `L08 ぶって`）
   > 读图：先看 `NOTE` 轨促音前区间与 `NF` 起点。若 `NOTE` 在促音前出现音高阶跃或新音符（如 `G4→D#4 @ 76260 ms`），或 `NF` 提前 `>=100 ms` 且伴有延续元音峰，属**占拍型**，将 `前字|っ` 边界左移至音符/谷值界（`76260 ms`）；若 `NOTE` 为单一平直音符且直接跌入闭塞（如 `L08` `D#4`），属**短停顿型**，保留 `CUR` 纯闭塞不动。

2. **连续同元音边界：音高阶跃优先 vs 平音高取低谷**（参考 `j14` `L12 し|い` + `L04 しょ|う`）
   > 读图：先查 `NOTE` 轨有无音高台阶。`L12` `し|い` 在 `106800 ms` 出现 `B4→A4` 清晰跌落，`CUR`（`106815 ms`）已紧贴台阶，保留不动；`L04` `しょ|う` 为平直 `A4`，看顶部 `RMS` 在 `51100 ms` 有清晰局部浅谷，`CUR`（`51115 ms`）正落谷底，保留不动。`CUR` 未塌缩时，禁止因单音拍起音滑音强改常规元音界。

3. **长音尾端过延／吸气截断 vs 断链补回**（参考 `j14` `L08`/`L31`/`L35`、`j18` `L05`/`L36`、`j21` `L45`）
   > 读图：先查跨空隙 `NOTE` 与声谱基频谐波。若单条 `NOTE` 横跨行内空隙且声谱谐波连续（如 `j18` `L05 を`、`j14` `L31 へ`），向后补回至谐波终点；反之若长尾处高频颤音泛音突灭，后续仅为平直伴奏泄漏线（`j14` `L08`）、低电平长混响（`j21` `L45`）或高频宽带无谐波吸气声（`j18` `L36`、`j07` `L23`），一律截回谐波断裂／RMS 悬崖前。平滑渐弱且颤音持续的尾音（`j14` `L35`）则保留。

4. **背景双轨切换与不确定性止损**（参考 `j07` `L08/L09`/`L52`、`j21` `01` vs `02`）
   > 流程：默认 `backing_stft_mid=true`；查 `list_vocal_results(summary).diagnostics`，若报 `no_vocal_evidence` 或高宽声场区（`side_ratio >= 0.35`）信号极弱，零重推理切 `backing_stft_mid=false` 对比。背景定界前先用 `NOTE` 过滤纯器乐段；英文快速连喊信赖 `MMS_FA` 不按 RMS 盲挪峰；遇到副歌宽立体声主唱和声强混叠或无意义拟声词（`ウ〜` 音色/拍数），直接标 `needs_human_review`。

---

## 六、`サイダー` 无音频还原未知背景和声复盘（人工听审前后对照）

### 6.1 人工真值定量对照结果

- **主唱（490 单元）**：盲调将双端 MAE 从 `25.85 ms` 降至 **`14.82 ms`（-42.7%）**，`<=100 ms` 达 **`97.3%`**，59.4% 单元 `0 ms` 一致，**0 处读音错误**；剩余最大误差为 `L45 ありがとう` 长混响尾 `+1824 ms`（已被本文 T3 覆盖）。
- **未知背景叠唱（盲建 11 条 vs 人工最终 18 段）**：
  - **精确率 11/11（100%，0 误报）**：清晰暴露段（`BG02`/`BG03`/`BG10`/`BG04+05`）起止误差 `0 ms`；低/中置信度推定的卡农回声（`BG06`/`BG07`/`BG08`/`BG11`）全部为真且起点 `0 ms` 误差。
  - **风险预警覆盖**：7 段漏检中有 **5 段**已在盲测清单 `U1–U4` 预警（其中 `U2 平行線` 回声甚至补出了人工初版漏标），有效覆盖 **16/18（88.9%）**；`U5` 三处同步和声正确拒建。

### 6.2 立体声 Mid/Side 物理边界与本地 Agent 行动准则

对 `サイダー` 原始背景轨实测 `mid_stft` / `side_stft` 证明：`bs-karaoke` 已抽走 99%+ 居中干声主唱（主唱轨 `side_ratio = 0.007`），残余泄露进背景轨的主要是**侧置立体声混响与副歌宽声场同步和声（`side_ratio = 0.58–0.75`）**，与真实宽立体声背景（`0.74–0.85`）高度重叠于同一 Side 通道。

因此，无音频纯视觉模式下背景还原的能力边界非常明确：
- **可可靠自动完成**：① 静音隔离或主唱间隙中的重复主歌词回声（GAME 音符门控 + `RomajiASR`/`NextFire` 短窗自由解码与候选打分）；② 清晰孤立的 `ウ〜` 类长和声存在性与起止包络定位。
- **不可跨越的物理硬边界（本地 Agent 必须直接标记 `needs_human_review`，严禁硬猜）**：
  1. **同占 Side 通道的副歌宽声场同步和声与背景 `ウ〜`/回声重度混叠段**；
  2. **无意义拟声和声的细微元音音色（`ウ〜` vs `オ〜`）与切分拍数**；
  3. **词形原文与唱感微偏（如 `振り払う` 唱偏 `ふりはらい`）的最终书面口径裁决**。
