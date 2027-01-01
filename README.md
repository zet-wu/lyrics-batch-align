# Lazulite Lyrics Batch Align

本仓库是一套工具和 Skill 的合集，旨在高效率地为大批量的歌曲和歌词做逐字/逐音节的对齐，生产出大量直接可用于播放器的 TTML 歌词，同时保证相当的准确度，以及识别异常以备复核和评估分级。

[Lazulite TTML 歌词站](https://ttml.uzewt.de)使用本套工作流，在数天内完成了近千首 TTML 的生成（包含了预实验、流程改进的时间，实际最终批量速度约 50~80 首/h，歌词站的部分歌词使用早期版本的工作流完成，可能在准确率方面有所不足，欢迎指出）。

## 它是怎么工作的

批量做逐字歌词时，最耗精力的是两件事：一是把杂乱的原词（署名、错版、缺段、伴唱、读音）理顺，二是从几百首自动对齐的成品里挑出真正出错的片段。

本仓库把这两类工作拆开，交给各自最擅长的角色：

- **`lyric-batch` 命令行工具**负责确定性的批量操作：曲库盘点、任务打包与回读校验、调用声学模型和词典、管理缓存、生成质量分级报告、校验并归档 TTML。
- **AI Agent（配合 `skills/lyric-batch`）**负责需要理解与判断的环节：核对歌词版本和段落、分唱与伴唱拆解、多音字与特殊读音复核、语义断句，以及跨会话推进整个作业。
- **声学与分词底座**依托 [Lazulite](https://github.com/wuchenyanmo/Lazulite)（人声分离、强制对齐与音符边界模型）和 [Lazulite Studio](https://github.com/zet-wu/Lazulite-studio)（日语分词注音、词典、融合与 TTML 校验导出）。
- **人**只需要集中试听报告里标出的高风险片段，确认结果后归档。

## 为什么不同语言走不同路线

仓库里最核心的架构取舍，是把**日语**和**其他语种**拆成了两条主路线，而不是强行用同一套模型硬扛所有语言：

| 路线 | 适用语种 | 分词与读音 | 对齐方案 | 为什么这样选 |
| --- | --- | --- | --- | --- |
| 日语专用管线 | 纯日语（`ja`） | Lazulite Studio 日语分词、汉字注音与罗马字 | `Karatimer-RomajiASR` + `Karatimer-NEST` + `NextFire-karaoke-ja-Latn` 三模型融合，配合 `GAME` 音符边界；另用 `RomajiASR` 做全曲读音复核 | 日语有多个专门针对歌唱场景训练的高精度对齐模型，独立走三模型融合和读音审计，准确率与异常召回率远高于通用对齐模型 |
| MMS_FA 多语言管线 | 粤语（`yue`）、普通话（`zh`）、闽南语（`nan-tw`）、潮州话（`nan-teochew`）、方言与混唱（如 `yue-ja`） | Studio 词典打底，支持按歌曲/行/单字三级覆盖读音与人工锁定 | `MMS_FA` 强制对齐，可选双人声（BS Karaoke + Demucs）交叉验证 | 汉语方言和混唱缺乏同等级的歌唱专用模型，采用覆盖千余语种的 `MMS_FA` 最现实；同时把显示注音、音译轨和模型输入拆开，便于针对特定方言优化对齐 |
| 英语三模型管线 | 英语（`en`）、拉丁字母人造语言（`conlang`，试验性） | Karatimer 词表按音节切分（人造语言可自定义音节与读法） | `Karatimer-RomajiASR` + `Karatimer-NEST` + `MMS_FA` 取中位数 | 英语在 Karatimer 和 MMS_FA 上都有较好表现，三模型取中位数既能稳住边界，又能用模型分歧筛选异常 |

### 方言拼音方案的兼容

MMS_FA 的训练语料中，最丰富的是英语，普通话也占了相当比例。因此，模型对字母和音素的映射不可避免地会偏向英语，以及大部分语言共享的映射规则。然而，粤语中允许英语和普通话都不存在的 **[ŋ] 作为音节起始**，且粤拼使用 `j` 表示半元音 [j]，与常见的 `y` 不同。这导致直接使用粤拼和 MMS_FA 时这两种音节容易发生起音的偏移。

因此我们设计了 `yale_like` 映射方案，借鉴耶鲁式拼音的部分写法，特别地，将 `ng` 改为 `n`，从而改善了这些音节的对齐。

对于其他方言拼音方案，应当尽量选择与西方人自然拼读习惯一致的拼音方案（如台罗），否则可以按照[读音映射指南](skills/lyric-batch/references/reading-mapping.md)自行设计拼音映射方案。

用仓库自带的示例配置可以直接对比同一个音节在不同方案下的模型输入（注音与音译保持不变）：

```sh
lyric-batch language yue-raw   ngaa4 --config examples/languages.toml
lyric-batch language yue       ngaa4 --config examples/languages.toml
lyric-batch language local-yue ngaa4 --config examples/languages.toml
```

三次输出的 `ruby` 和 `roman` 完全相同，送给 MMS_FA 的 `mms_input` 依次为 `ngaa4`（原拼写）、`na4`（内置 `yale_like`）和 `naa4`（仅改声母的自定义规则）。

## 完整工作流

一次批量制作通常按以下 5 个阶段推进，所有中间文件保存在 `runs/clean/<作业名>/`，随时可以中断或换会话继续：

1. **盘点与打包（`scan` → `pack`）**：扫描曲库音频和已有 TTML，读取内嵌歌词（空缺时读取同目录同名 UTF-8 `.lrc`），把待处理曲目打包成校订任务。
2. **歌词校订与回读（AI Agent / 网页模型 → `pull`）**：检查曲名/署名残留、版本差异、重复副歌、分唱与伴唱，以及单曲/单行/单字的语种和读音例外；回读时由程序校验原文覆盖与时间来源。
3. **预处理与声学打轴（`prep` → `produce`）**：按语种准备分词和读音，分离人声并运行对齐模型，生成逐字暂存稿（写入 `archive_stage/`）和声学诊断。有疑点但正文完整的曲目可以直接试对齐，靠声学结果定位问题比盲审原词更高效。
4. **读音复核与显示拆行（`reading` / `polyphone` → 重跑 → `split` / `romanize`）**：日语用 `emissions` + `reading` 复核汉字读音和合注，汉语等语种用 `polyphone` 区分声韵变化与仅声调变化（后者无需重跑打轴）；确认读音后再做长行拆分和罗马字生成。
5. **分级报告、听审与归档（`report` → 试听 / `confirm` → `archive`）**：按诊断结果自动分成 T0–T3，人只重点听高风险曲目，确认后写入正式成品目录并更新 `index.json`。

### 常用命令速查

| 命令 | 作用 |
| --- | --- |
| `lyric-batch scan` / `status` | 扫描曲库与成品目录、更新或查看 `index.json` |
| `lyric-batch pack` / `pull` | 打包待校订曲目；回读并校验校订结果 |
| `lyric-batch job` | 查看作业当前阶段、缺件、本地启动词（`local_start`）和报告路径 |
| `lyric-batch prep` / `produce` | 准备分词与读音；分离人声并批量对齐到 `archive_stage/` |
| `lyric-batch rescue` / `emissions` | 日语专用：用 Demucs 挽救缺失人声；缓存 `RomajiASR` 全曲读音证据 |
| `lyric-batch reading` / `polyphone` | 打包并应用日语读音复核 / 多语言多音字复核 |
| `lyric-batch split` / `romanize` | 打包并应用长行拆分；合入 Studio 生成的日语定时罗马字 |
| `lyric-batch transliterate` | 保留已有人工 TTML 的字轴，单独补一条定时音译轨 |
| `lyric-batch language` | 预览某个读音在不同配置下的注音、音译与 `mms_input` |
| `lyric-batch report` | 生成整批质量分级报告（`quality.md` / `quality.json`） |
| `lyric-batch confirm` / `archive` | 记录听审确认；校验并归档到正式歌词目录 |

## 快速开始

### 安装环境

本仓库支持两档安装，按实际需要选择：

- **轻量安装（仅文本盘点、校订交接与试跑示例）**：需要 Python 3.11+，无需 GPU 和模型。
- **完整打轴环境**：需要 Python 3.12 或 3.13、CUDA GPU，以及 [Lazulite](https://github.com/wuchenyanmo/Lazulite) 和 [Lazulite Studio](https://github.com/zet-wu/Lazulite-studio)，安装步骤见[打轴与环境准备](skills/lyric-batch/references/production.md#准备环境)。

轻量安装命令：

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

安装完成后，让 AI Agent 读取 [SKILL.md](skills/lyric-batch/SKILL.md)，或把 `skills/lyric-batch` 整个目录复制到 Agent 的技能目录，即可直接下达任务：

> 帮我处理 Music 下的 Sample 专辑，歌词在音频标签和同名 LRC 里。先看看哪些歌有现成的 TTML。剩下的在本地校订，可以用子代理分工。碰到疑似错版或缺段的地方单独列出来。

### 零依赖本地试跑

下面的示例脚本会在 `runs/demo` 生成一条静音音频、两行示例歌词和一份模拟校订结果，全程在本地运行，用来验证安装并熟悉文件结构（演示到歌词校订，实际打轴需要真实人声音频）：

```sh
python examples/demo.py
export MUSIC_SOURCE_DIR=runs/demo/music
export LYRICS_ARCHIVE_DIR=runs/demo/lyrics

lyric-batch scan
lyric-batch pack --job demo --folder Sample --language ja
```

此时可以打开 `runs/clean/demo/input/batch_01.txt` 查看原始输入：第 1 行是标题标签，后 2 行才是演唱正文。正式使用时由 Agent 按作业目录下的 `PROMPT.md` 完成校订并写入 `output/`，这里直接复制示例回复并回读：

```sh
cp runs/demo/batch_01_cleaned.txt runs/clean/demo/output/
echo "无" > runs/clean/demo/output/notes.md
lyric-batch pull --job demo
lyric-batch job --job-dir runs/clean/demo
```

确认 `songs_ok` 为 1 后，打开 `runs/clean/demo/cleaned_songs/S001.json`：标题已归入 `removed_lines`，两行正文保留了原来的起唱时间。

### 处理自己的曲库

将环境变量指向自己的音乐目录和成品歌词目录（已有 TTML 按音频相对路径存放，例如 `Music/Sample/01.m4a` 对应 `Lyrics/Sample/01.ttml`）。`--folder` 指定音乐目录下的一级子目录，处理根目录本身填 `.`：

```sh
export MUSIC_SOURCE_DIR="$HOME/Music"
export LYRICS_ARCHIVE_DIR="$HOME/Lyrics"
lyric-batch scan --dry-run
lyric-batch scan
lyric-batch pack --job spring --folder Sample --language ja
```

默认会包含所有未标记为 `VOCAL_TYPE=instrumental` 且标题不含明显伴奏字样的曲目；如果曲库已用 `VOCAL_TYPE=vocal` 完整标记人声曲，可加 `--only-tagged-vocal` 仅选择已标记曲目。打包后先核对 `manifest.json` 里的选曲范围（尤其是伴奏、短版和现场版）。每批任务使用新的作业名。

## 批量校订与跨会话交接

**批量处理时，把「管进度」和「读歌词」拆到不同会话。** 一张专辑的原词、逐行修改和备注很容易撑满上下文。主会话只负责盘点、派发、收件和打轴；校订会话专注读词并把结果写入 `output/`，完成后只向主会话汇报数量、缺件和待听曲号。

不同工具对嵌套子代理的支持不同，按当前环境选择分工方式：

- **支持两层嵌套子代理**：主会话把任务目录交给校订子代理，由它继续按整曲拆给下级子代理并发核查。
- **仅支持一层子代理**：另开一个独立校订会话，把 `lyric-batch job --job-dir runs/clean/<作业名>` 输出的 `local_start` 发给它，让它把这一层子代理留给逐曲核查。
- **有闲置 Gemini 网页额度**：打包时加 `--upload` 通过 rclone 同步文本与提示词到 Google Drive（音频始终留在本机），用多个网页会话并行校订，完成后 `--download` 收件；没有网盘也可直接传附件。

换会话续做时，只要把作业目录路径告诉新会话（例如「继续 `runs/clean/spring`，网页端读音复核已完成」），工具会从本地 `locations.json` 恢复曲库路径，Agent 通过 `lyric-batch job` 即可查明缺件和当前阶段。详细分工与各客户端嵌套限制见[校订分工指南](skills/lyric-batch/references/review.md)。

## 质量分级与听审优先级

打轴完成后运行 `report`，工具会结合整行挤压、极短单元、原轴漂移、模型/双人声分歧和伴唱情况自动分级，输出供人阅读的 `quality.md` 和供 Agent 读取的 `quality.json`：

```sh
lyric-batch report --job-dir runs/clean/spring
```

这里刻意把 **T2 拆成了「局部待核」和「伴唱待核」两类**：同样是 T2，一首主唱很准、只是有伴唱待确认的歌，和一首有几行歌词挤在一瞬间的歌，需要投入的复核精力完全不同。时间有限时，按以下顺序听审即可：

| 制作分级 | 含义与建议听审重点 |
| --- | --- |
| **T3** | 存在大范围挤压、漂移或高风险单元；先查歌词版本、演唱结构和人声分离 |
| **T2 局部待核** | 有明显的局部时间异常；直接按报告给出的时间定位挤压或漂移的句子 |
| **T2 伴唱待核** | 主唱指标正常，但含未核实的伴唱；重点听主唱与伴唱衔接和声部分配 |
| **T1** | 少量局部疑点；抽查报告标出的个别读音、补时位置或模型分歧点 |
| **T0** | 各项指标在安全范围内；抽听开头、结尾和段落转换即可 |

归档前的成品暂存在 `archive_stage/`，听审确认后再通过 `lyric-batch archive --write` 写入正式目录。各档阈值与听审排查方式见[分级与听审指南](skills/lyric-batch/references/listening.md)。

## 文档导航

| 主题 | 文档 |
| --- | --- |
| AI Agent 主指南（全流程调度与核心取舍） | [skills/lyric-batch/SKILL.md](skills/lyric-batch/SKILL.md) |
| 逐字歌词制作规则（默认个人习惯，可按需修改） | [RULES.md](RULES.md) |
| 校订分工（本地子代理、独立会话、Gemini 网页端与拆行） | [skills/lyric-batch/references/review.md](skills/lyric-batch/references/review.md) |
| 日语专用打轴管线与完整环境准备 | [skills/lyric-batch/references/production.md](skills/lyric-batch/references/production.md) |
| 多语言制作、混唱逐词覆盖、人工轴补音译与多音字复核 | [skills/lyric-batch/references/languages.md](skills/lyric-batch/references/languages.md) |
| 读音映射设计与实验依据（MMS_FA、`yale_like`、方言迁移） | [skills/lyric-batch/references/reading-mapping.md](skills/lyric-batch/references/reading-mapping.md) |
| 质量分级规则、阈值调整与听审排查方法 | [skills/lyric-batch/references/listening.md](skills/lyric-batch/references/listening.md) |
| 自定义语种与读音映射配置示例 | [examples/languages.toml](examples/languages.toml) |

## 致谢

- 感谢本工作流所用到的所有模型的开发者，以及这些模型的训练数据的提供者与整理者。
- 特别感谢 @Jerry-at-GH 在 [karatimer](https://github.com/Jerry-at-GH/karatimer) 中所提供的模型以及多模型融合的思路。
- 感谢已逝的麻枝准先生，你那振奋人心的歌曲慰藉和激励了我的心灵，令我领略到了音乐的力量。