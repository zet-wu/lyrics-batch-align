# 多语言制作、混唱覆盖与自定义读音

非纯日语歌曲缺乏像日语那样成熟的歌唱专用对齐模型，因此本仓库采用两套多语言路线：**汉语及方言/混唱走 `MMS_FA`**，**英语和拉丁字母人造语言走 `Karatimer` 双模型 + `MMS_FA` 三模型中位数**。核心设计是把「正文怎么写」「唱什么读音」「送什么拼写给对齐模型」三件事彻底解耦，并支持在歌曲、行、单字三个层级灵活覆盖。

## 语种路线总览

| 语种 | `--language` | 读音与切分来源 | 对齐路线 |
| --- | --- | --- | --- |
| 纯日语 | `ja` | Studio 日语分词与注音 | 走[日语专用管线](production.md) |
| 粤语、普通话 | `yue`、`zh` | Studio 粤拼/拼音词典打底 + 多音字复核 | `MMS_FA`（粤语默认启用 `yale_like` 映射） |
| 闽南语、潮州话 | `nan-tw`、`nan-teochew` | 沿用台罗、白话字等已有注音（潮州话也可用 Studio 揭阳词典） | `MMS_FA` |
| 英语 | `en` | Karatimer 词表按音节切分，保留词间空格；未收录词按整词处理 | `Karatimer-RomajiASR` + `Karatimer-NEST` + `MMS_FA` 中位数 |
| 人造语言（试验性） | `conlang` | 保留拉丁字母原文，可自定义音节边界与读法 | 同英语三模型中位数，长词和生僻音节需重点回听 |
| 混唱（如日粤混唱） | `yue-ja` 等 | 歌曲定主语种，异语种行或单字逐级覆盖 | `MMS_FA` |

同一张专辑包含多种语言时，打包可省略 `--language`，在 `cleaned_songs/` 中确认每曲的 `language` 字段后再打轴；未确定语种的非日语曲会暂时跳过。无论哪种语言，都建议先做完整歌词校订（查首尾署名、版本、重复段），不要跳过清洗直接对齐。

## 已有人工轴，只想补音译

如果已有逐字 TTML 且主唱注音自带时间，无需音频和 GPU，直接基于原时间生成定时音译副本（需完整 Studio 环境，适用于粤拼、拼音、台罗、白话字）：

```sh
lyric-batch transliterate original.ttml with-roman.ttml --language yue
```

- 加 `--config languages.toml` 可使用自定义音译表。
- 输出路径必须是新文件；原稿已有 `x-roman` 时需加 `--replace-track` 才在副本中替换该轨。
- 一词多注音时每个读音都必须有独立时间；只有整行时间的稿件需先打轴。

## 混唱、方言覆盖与人工锁定

支持在**歌曲 → 歌词行 → 单个字/词**三个层级指定语种、读音和锁定状态：

- **整段换语种**：例如粤语歌的普通话副歌，直接在该行加 `"language": "zh"`。
- **单字换读法或锁定**：写进该行的 `ruby` 数组。例如「我问我自己」里第二个「我」唱普通话并锁定人工确认结果：

```json
{
  "text": "我问我自己",
  "ruby": [
    {"surface": "我", "occurrence": 2, "language": "zh", "reading": "wǒ", "locked": true}
  ]
}
```

- `occurrence` 在行内从 1 数起；省略时按出现顺序匹配。
- `locked: true` 可写在整首、整行或单个 `ruby` 对象上，锁定的位置在后续自动复核中不会被覆盖，未锁定位置仍可继续复核。
- 给整词写一条 `ruby` 按单单元计时；需要逐字时间就逐字标注。
- 日粤混唱可将整曲设为 `yue-ja`，日语行另标 `ja`，**并手动提供日语汉字假名**（Studio 的日语自动分词和猜音仅在纯日语管线中运行）。

## 用 `languages.toml` 定制读音与模型输入

调整前先分清改哪一层：

- **实际唱法与词典不同** → 改 `ruby` 或 `readings`
- **注音正确，但某类声母反复起音偏移** → 改对齐输入（`mapping` / `onsets` / `inputs`）
- **只改跟唱显示的拼写** → 改 `roman`

粤语配合 `MMS_FA` 默认已启用 `yale_like` 映射，直接使用 `yue` 即可（原理与实验数据见[读音映射指南](reading-mapping.md)）。需要自定义时，将配置保存为作业根目录下的 `languages.toml`（与 `manifest.json` 同级），完整示例见仓库的 `examples/languages.toml`：

- **配置声明**：覆盖已有语种写 `[language.yue]`；新建变体写 `[language.local-yue]` 并设 `base = "yue"`（无内置词典的新语种设 `base = "custom"`），再在歌曲/行/注音里将 `language` 设为 `local-yue`。可选 `xml_lang` 控制导出时的语言属性。
- **读音查表（`readings`）**：按正文最长词优先匹配。优先级：`ruby` 逐词手改 > `readings` 词表 > Studio 词典。
- **对齐输入（`mapping` → `onsets` → `inputs`）**：先按 `mapping`（`default` / `raw`，粤语额外支持 `yale_like`）转换；再按 `onsets` 匹配一次最长声母（后需接字母）；最后用 `inputs` 按完整原注音精确覆盖例外。
- **音译显示（`roman`）**：按完整注音指定小写拉丁字母。默认去调（普通话 `ü` 写作 `v`）；正文已是拉丁字母且无注音的单元不重复生成音译。

## 从校订稿到逐字稿

多语言 `prep` 直接读取 Studio 已安装的词典目录（含 `active.json`），无需启动 Studio 服务。已逐字给全读音时可省略 `--dictionary-root`；英语按音节切分需传 `--english-dictionary`：

```sh
job=runs/clean/spring
models="$HOME/models"
dicts="$HOME/dictionaries"

lyric-batch prep --job spring --dictionary-root "$dicts" \
  --english-dictionary "$models/Karatimer-RomajiASR-v2.2.1/english.tsv.gz"
```

先查看 `prep/` 输出，有缺读音的汉字按提示补齐再重试。修改校订稿或 `languages.toml` 后加 `--force` 重跑 `prep`；仅处理部分曲目时在 `prep` 和 `produce` 上均加 `--song-ids S001 S002`。

```sh
lyric-batch produce --job-dir "$job" --music-source "$MUSIC_SOURCE_DIR" \
  --models-root "$models" --bs-dir "$models/bs-karaoke"
```

- **模型要求**：`models` 下需有 `MMS_FA`；含英语或人造语言时还需 `Karatimer-RomajiASR-v2.2.1` 和 `Karatimer-NEST-v2.2.1`；若同批混有纯日语歌，另按[日语指南](production.md)加 `--game-dir`。
- **双人声对照（`--demucs-dir "$models/demucs"`）**：出现人声消失、整句挤压，或希望通过双人声交叉验证进入 T0 时启用，工具会自动按缺时、有效人声长度和分歧择优。无 GPU 时可加 `--device cpu`。
- **现场版尾句偏移（`--bs-input mono16`）**：默认送入 BS Karaoke 的是 44.1 kHz 立体声（`stereo`）。现场录音尾句若跳到掌声或远处人声，可对该曲单跑 `--bs-input mono16`（先转 16 kHz 单声道再分离）。两种模式缓存独立，重跑会覆盖暂存稿，需要并排对比时先另存上一版。

## 多音字复核与选择性重跑

```sh
lyric-batch polyphone pack --job-dir "$job" --sessions 2
# 按各会话 PROMPT.md 复核完毕后（网页端 pack 加 --upload，apply 加 --download）
lyric-batch polyphone apply --job-dir "$job"
```

- 默认只抽取多候选词；加 `--all-readings` 可把所有未锁定注音都交由 AI Agent 复核。没有任务时跳过 `apply`。
- 任务拆为两类文件：`sound` 查声韵差异（影响对齐，优先处理），`tone` 查纯声调差异（预算有限时可延后）。每条均需给出结论（保留、修改或存疑）。
- 查看 `polyphone/apply_report.json`：**`updated_display` 中的曲目仅改显示、直接沿用原时间**；**`produce` 中的曲目需重跑 `produce`**（工具已同步更新校订稿和预处理快照）；`suspect` 留待听审。先完成读音复核，再拆行或手改暂存稿。

## 诊断排查与导出

`align_diag/*_review.json` 按 `L2W1`（第 2 行第 1 个发声单元）列出模型未给时间、相邻插值估算、模型/双人声分歧和过短单元；有原 LRC 时，`line_drift` 列出扣除全曲共同偏移后仍差 ≥ 2.5 秒的行。

只有在同一行内前后边界可靠且间隙合理时，程序才会对缺时单元插值估算；遇到 `unresolved` 先排查文字和人声，修好再重跑。多语言稿在导出时自动生成定时音译轨，后续[拆行](review.md#初轴后的读音复核与长行拆分)会同步维护音译引用。最终按[分级与听审指南](listening.md)核对后归档。
