# lyric-agent

把一张专辑或整个本地曲库的歌词做成逐字 TTML。你可以把选曲、校订、打轴和复核交给正在使用的 AI 助手，自己集中试听那些容易出错的地方。

例如，现场版多了一段观众合唱，原来的逐行歌词从这里开始就对不上了。助手可以先核对版本和段落，再用分离出的人声重新打轴。你可以让助手列出值得试听的片段，写明歌名、时间和需要判断的问题。

歌词处理用 `lyric-batch` 命令行工具，分词、注音和对齐依托 [Lazulite](https://github.com/wuchenyanmo/Lazulite) 与 [Lazulite Studio](https://github.com/zet-wu/Lazulite-studio)。目前完整的批量打轴流程面向**日语歌曲**。其他语种可以做文本校订和长行拆分，粤语等另有[读音处理工具](skills/lyric-batch/references/languages.md)。

## 先试一张专辑

建议在仓库根目录新建 Python 虚拟环境。文本处理需要 Python 3.11 或更高版本。如果准备在同一个环境中打轴，直接用 Python 3.12 或 3.13。

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

让助手读取 [SKILL.md](skills/lyric-batch/SKILL.md)，或把 `skills/lyric-batch` 整个目录安装到助手的技能目录。然后就可以直接描述任务。

> 帮我处理 Music 下的 Sample 专辑，歌词在音频标签和同名 LRC 里。先看看哪些歌有现成的 TTML。剩下的由你在本地校订，碰到疑似错版或缺段的地方单独列出来。

工具优先读取内嵌歌词，空缺时读取同目录、同文件名的 UTF-8 `.lrc`。已有 TTML 按音频的相对路径存放，例如 `Music/Sample/01.m4a` 对应 `Lyrics/Sample/01.ttml`。工作文件放在 `runs/clean/<作业名>/`，随时可以换会话继续。

### 用示例试跑

下面的命令适用于 Bash 和 Zsh。示例脚本会在 `runs/demo` 创建一个静音文件、一份两行歌词和一份模拟校订结果。整个示例在本地运行，无需 GPU、模型账号或云盘。

```sh
python examples/demo.py
export MUSIC_SOURCE_DIR=runs/demo/music
export LYRICS_ARCHIVE_DIR=runs/demo/lyrics

lyric-batch scan
lyric-batch pack --job demo --folder Sample --include-untagged --language ja
```

打开 `runs/clean/demo/input/batch_01.txt` 看看原文。第一行是标题，后面两行才是演唱内容。实际使用时，助手按照作业目录下的 `PROMPT.md` 校订，把结果写进 `output/`。这里用准备好的示例代替这一步。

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
| 用当前助手校订，或把一部分工作交给网页模型 | [本地和网页复核指南](skills/lyric-batch/references/review.md) |
| 分离人声、生成逐字时间和定时罗马字 | [日语批量打轴与环境准备](skills/lyric-batch/references/production.md) |
| 查错版、漏词、读音和伴唱问题 | [听审与修正](skills/lyric-batch/references/listening.md) |
| 了解分词、标点、译文和歌手的处理习惯 | [制作规则](RULES.md) |

**默认由当前助手在本地读写任务文件。** 如果有闲置的 Gemini 网页额度，可以分几个会话并行校订。没有云盘也可以手工传递附件。选择 `--upload` 才会通过 rclone 上传任务说明和文本，音频留在本机。

换会话时，把作业目录的完整路径告诉助手。工具会在本地的 `locations.json` 里记下音乐和成品目录。例如「继续 `runs/clean/spring`，网页端读音复核已完成」。助手可以用 `lyric-batch job --job-dir runs/clean/spring` 查缺件和阶段报告。逐字稿先存到作业下的 `archive_stage/`，听审后再归档。
