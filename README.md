# Lazulite Lyrics Batch Align

本仓库是一套工具和 Skill 的合集，旨在高效率地为大批量的歌曲和歌词做逐字/逐音节的对齐，生产出大量直接可用于播放器的 TTML 歌词，同时保证相当的准确度，以及识别异常以备复核和评估分级。

[Lazulite TTML 歌词站](https://ttml.uzewt.de)使用本套工作流，在数天内完成了近千首 TTML 的生成（包含了预实验、改进的时间，实际最终批量速度约 50~80 首/h）。

你可以把选曲、校订、打轴和复核交给正在使用的 AI Agent，自己集中试听那些容易出错的地方。你可以让 Agent 列出值得试听的片段，写明歌名、时间和需要判断的问题。

歌词处理用 `lyric-batch` 命令行工具，分词、注音和对齐依托 [Lazulite](https://github.com/wuchenyanmo/Lazulite) 与 [Lazulite Studio](https://github.com/zet-wu/Lazulite-studio)。日语有独立的分词和注音流程。粤语、普通话可以从词典取读音，英语可以按音节打轴。遇到混唱、方言或人造语言，你还可以指定某个字的实际唱法，或为整张专辑写一份读音表。

## 先试一张专辑

建议在仓库根目录新建 Python 虚拟环境。文本处理需要 Python 3.11 或更高版本。如果准备在同一个环境中打轴，直接用 Python 3.12 或 3.13。

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

让 Agent 读取 [SKILL.md](skills/lyric-batch/SKILL.md)，或把 `skills/lyric-batch` 整个目录安装到对应 Agent 的技能目录。然后就可以直接描述任务，例如：

> 帮我处理 Music 下的 Sample 专辑，歌词在音频标签和同名 LRC 里。先看看哪些歌有现成的 TTML。剩下的在本地校订，可以用子代理分工。碰到疑似错版或缺段的地方单独列出来。

工具优先读取内嵌歌词，空缺时读取同目录、同文件名的 UTF-8 `.lrc`。已有 TTML 按音频的相对路径存放，例如 `Music/Sample/01.m4a` 对应 `Lyrics/Sample/01.ttml`。工作文件放在 `runs/clean/<作业名>/`，随时可以换会话继续。

比如一首粤语歌的副歌换成了普通话，你可以让 Agent 只改这一段。即使一句话里同一个字唱了两种读音，也能分别标注。已经听过并确认的读音可以锁定，留给 Agent 复核其余位置。

### 用示例试跑

下面的命令适用于 Bash 和 Zsh。示例脚本会在 `runs/demo` 创建一个静音文件、一份两行歌词和一份模拟校订结果。整个示例在本地运行，无需 GPU、模型账号或云盘。

```sh
python examples/demo.py
export MUSIC_SOURCE_DIR=runs/demo/music
export LYRICS_ARCHIVE_DIR=runs/demo/lyrics

lyric-batch scan
lyric-batch pack --job demo --folder Sample --include-untagged --language ja
```

打开 `runs/clean/demo/input/batch_01.txt` 看看原文。第一行是标题，后面两行才是演唱内容。实际使用时，Agent 按照作业目录下的 `PROMPT.md` 校订，把结果写进 `output/`。这里用准备好的示例代替这一步。

```sh
cp runs/demo/batch_01_cleaned.txt runs/clean/demo/output/
echo "无" > runs/clean/demo/output/notes.md
lyric-batch pull --job demo
lyric-batch job --job-dir runs/clean/demo
```

看到 `songs_ok` 为 1 后，打开 `runs/clean/demo/cleaned_songs/S001.json`。标题归入了 `removed_lines`，两行正文保留了原来的起唱时间。这个例子演示到歌词校订，实际打轴需要有演唱的音频。

## 处理自己的曲库

把两个环境变量换成你的音乐目录和成品目录。建议先预览，再建立索引。`--folder` 选择音乐目录下的一级子目录，直接处理根目录中的歌曲时填 `.`。

```sh
export MUSIC_SOURCE_DIR="$HOME/Music"
export LYRICS_ARCHIVE_DIR="$HOME/Lyrics"
lyric-batch scan --dry-run
lyric-batch scan
lyric-batch pack --job spring --folder Sample --include-untagged --language ja
```

如果曲库已经用 `VOCAL_TYPE=vocal` 标记人声曲，去掉 `--include-untagged` 即可只选人声曲。没有这类标签时，先检查 `manifest.json` 中的选曲范围，尤其是伴奏、短版和现场版。每批使用一个新作业名。

| 接下来想做什么 | 从哪里开始 |
| --- | --- |
| 分配校订任务，选择子代理、独立会话或网页模型 | [本地和网页复核指南](skills/lyric-batch/references/review.md) |
| 处理粤语、普通话、英语、方言和人造语言，或自定义读音 | [多语言制作指南](skills/lyric-batch/references/languages.md) |
| 给已有人工轴补一条定时音译 | [保留原来的字轴](skills/lyric-batch/references/languages.md#有人工轴只想补音译) |
| 给日语歌分离人声、生成逐字时间和定时罗马字 | [日语批量打轴与环境准备](skills/lyric-batch/references/production.md) |
| 查错版、漏词、读音和伴唱问题 | [听审与修正](skills/lyric-batch/references/listening.md) |
| 了解分词、标点、译文和歌手的处理习惯 | [制作规则](RULES.md) |

### 哪些歌值得先听

打完轴后，可以让 Agent 把整批歌曲按复核顺序列出来。

```sh
lyric-batch report --job-dir runs/clean/spring
```

打开作业目录里的 `quality.md`，就能看到各档有多少首、每首为什么分到这一档，以及建议从哪里开始听。比如两首歌都分到 T2，一首可能只是有伴唱需要确认，另一首却有好几行歌词挤在一瞬间。时间有限时，可以先听后者。

| 制作分级 | 建议怎么听 |
| --- | --- |
| T3 | 先确认歌词版本和演唱结构，再检查有没有整段错轴 |
| T2 局部待核 | 对照报告中的时间，检查挤在一起或明显偏移的句子 |
| T2 伴唱待核 | 听主唱和伴唱衔接的地方，确认分唱和时间 |
| T1 | 重点听个别读音、补出的时间和模型判断不一致的地方 |
| T0 | 抽听开头、结尾和段落转换 |

Agent 可以从 `quality.json` 里按曲号取出完整的疑点清单。想统计已归档的曲库，或了解各档的判断依据，见[分级与听审指南](skills/lyric-batch/references/listening.md)。

### 方言拼音方案的兼容

MMS_FA 的训练语料中，最丰富的是英语，普通话也占了相当比例。因此，模型对字母和音素的映射不可避免地会偏向英语，以及大部分语言共享的映射规则。然而，粤语中允许英语和普通话都不存在的 [ŋ] 作为音节起始，且粤拼使用 `j` 表示半元音 [j]，与常见的 `y` 不同。这导致直接使用粤拼和 MMS_FA 时这两种音节容易发生起音的偏移。

因此我们设计了 `yale_like` 映射方案，借鉴耶鲁式拼音的部分写法，特别地，将 `ng` 改为 `n`，从而改善了这些音节的对齐。

对于其他方言拼音方案，应当尽量选择与西方人自然拼读习惯一致的拼音方案（如台罗），否则可以按照[读音映射指南](skills/lyric-batch/references/reading-mapping.md)自行设计拼音映射方案

```sh
lyric-batch language yue-raw   ngaa4 --config examples/languages.toml
lyric-batch language yue       ngaa4 --config examples/languages.toml
lyric-batch language local-yue ngaa4 --config examples/languages.toml
```

三次的注音和音译相同，模型输入 `mms_input` 依次是 `ngaa4`、`na4`、`naa4`。

### 交接和续做

**批量校订时，把读歌词和管进度分到不同会话。** 一张专辑的原词、逐行修改和复核意见很容易占满上下文。让主会话负责选曲、分工、收件和打轴，校订会话把详细结果写进文件，只报进度和疑点。

如果 Agent 能让子代理继续分工，可以直接把一份任务交给一个校订子代理。只支持一层子代理时，另开一个能访问同一目录的新会话，把下面命令返回的 `local_start` 发给它。这样，新会话仍能按整首歌分给子代理核查。只试一两首时，留在原会话里也可以。

```sh
lyric-batch job --job-dir runs/clean/spring
```

每个任务目录交给一个会话。完成后回到主会话说「校订完成」，Agent 会检查缺件并导入结果。各工具的嵌套限制和操作示例见[校订分工指南](skills/lyric-batch/references/review.md)。

如果有闲置的 Gemini 网页额度，可以分几个网页会话并行校订。没有云盘也可以手工传递附件。选择 `--upload` 才会通过 rclone 上传任务说明和文本，音频留在本机。

换会话时，把作业目录的完整路径告诉新会话。工具会在本地的 `locations.json` 里记下音乐和成品目录。例如「继续 `runs/clean/spring`，网页端读音复核已完成」。新会话的 Agent 可以用 `lyric-batch job --job-dir runs/clean/spring` 查缺件和阶段报告。逐字稿先存到作业下的 `archive_stage/`，听审后再归档。
