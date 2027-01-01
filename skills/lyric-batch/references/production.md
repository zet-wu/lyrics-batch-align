# 从校订稿到日语逐字 TTML

## 准备环境

批量打轴用到 Lazulite 的声学模型和 Studio 的分词、注音、融合与导出功能。下面按 Linux、Python 3.13、CUDA、Node.js 和 pnpm 举例。建议使用 Studio 的服务端环境，把三个项目放在同一个父目录下。已有可运行的 Studio 源码环境可直接复用。

从 Lazulite Lyrics Batch Align 仓库根目录开始，按实际目录调整路径。

```sh
agent="$PWD"
studio="$(cd ../LazuliteStudio && pwd)"
engine="$(cd ../Lazulite && pwd)"
cd "$studio"
git submodule update --init vendor/Lazulite
python -m venv server/.venv
source server/.venv/bin/activate
python -m pip install -r server/requirements.txt -r server/requirements-alignment.txt
python -m pip install -e "$engine" -e "${agent}[alignment]"
pnpm --dir mcp install --frozen-lockfile
pnpm --dir mcp build
cd "$agent"
export PYTHONPATH="$studio:$engine/src${PYTHONPATH:+:$PYTHONPATH}"
```

模型文件按以下用途准备，目录指向各自的实际权重。可以沿用 Studio 已安装的模型。人声和声学缓存默认放在作业目录，先确认磁盘空间。需要内存盘时，可以把整个工作目录放到容量足够的临时存储，关机前保存校订结果、诊断和成品。

- `models` 下放 `Karatimer-RomajiASR-v2.2.1`、`Karatimer-NEST-v2.2.1`、`NextFire-karaoke-ja-Latn`，以及读音复核用的 `RomajiASR-v1.0.0`。
- `bs` 指向 BS Karaoke，`game` 指向 GAME-1.0-medium。选做的人声对照另需 Demucs。

## 先生成可听审的初稿

沿用清洗时的 `MUSIC_SOURCE_DIR` 和 `LYRICS_ARCHIVE_DIR`。以下的 `spring` 是作业名。`prep` 会启动临时 Studio 和 MCP 服务，默认占用 18000 和 18174 端口，完成后关闭。

```sh
job=runs/clean/spring
models="$HOME/models"
bs="$models/bs-karaoke"
game="$models/GAME-1.0-medium"
lyric-batch prep --job spring --studio-root "$studio" --preview-pending
lyric-batch produce --job-dir "$job" --music-source "$MUSIC_SOURCE_DIR" \
  --models-root "$models" --bs-dir "$bs" --game-dir "$game"
```

`--preview-pending` 允许有正文、原行对应完整的待核曲试对齐。先检查 `prep-result.json`、`prep/` 里的猜音和漏注音，再看 `align_diag/` 中整行挤压、极短词和大幅漂移的位置。已有用户修订时先保存副本。`produce` 会更新所选曲目的暂存 TTML。

想比较不同模型或人声分离方法，可以用 [lyric-auto-report 的日语测试集](https://github.com/zet-wu/lyric-auto-report/tree/main/datasets)。`j01` 到 `j20` 都有录音和人工 TTML。`j14` 和 `j15` 是同一首歌的两种编曲，适合听配器变化后哪些字更难对准。

人声几乎消失或多行连续挤在一起时，可以指定曲号做 Demucs 对照。先比较诊断，决定采用时才追加 `--apply`。只和原 LRC 不一致时先听唱段。

```sh
lyric-batch rescue --job-dir "$job" --music-source "$MUSIC_SOURCE_DIR" \
  --models-root "$models" --game-dir "$game" --demucs-dir "$models/demucs" \
  --song-ids S003 S008 --mode auto
lyric-batch emissions --job-dir "$job" --model-dir "$models/RomajiASR-v1.0.0"
```

`emissions` 根据 `vocal_routes.json` 中最终选择的人声生成全曲读音证据。接着做[读音复核](review.md)。改词或改音后，先对受影响的曲号执行 `prep --force`，再用相同的曲号重跑 `produce`。两条命令均支持 `--song-ids S003 S008`。重跑会重新计算歌词对应的时间，音频和模型未变时复用声学缓存。

## 拆行、罗马字与归档

先做[长行拆分](review.md)，再生成罗马字。保留已校订的歌词、译文和伴唱，只合入 Studio 生成的音译轨。

```sh
lyric-batch romanize --studio-root "$studio" --job-dir "$job" --lyrics-archive "$job/archive_stage"
```

对试对齐时留下的疑点，确认原文无误后记录依据。下面仅演示格式，按实际听审结果填写。后续改词、改读音会让旧确认失效。

    lyric-batch confirm --job-dir "$job" --song-ids S001 --reason "已试听开头，首句是演唱内容"
    lyric-batch archive --job-dir "$job" --lyrics-archive "$LYRICS_ARCHIVE_DIR" --song-ids S001

`archive` 默认运行 Studio 输出校验并列出目标。处理完[听审清单](listening.md)后，给确认入库的曲目追加 `--write`。已有稿、未确认的校订、校订后未重跑的曲目会阻止本次写入。只归档一部分时显式列出曲号。暂存稿保留，便于对照。
