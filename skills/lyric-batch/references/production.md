# 日语专用打轴管线与环境准备

纯日语歌曲（`ja`）单独走一条生产管线，原因很直接：日语拥有多个专门针对歌唱/卡拉 OK 场景训练的高精度对齐模型，配合 Lazulite Studio 成熟的日语分词、汉字注音和罗马字流程，可以通过**三模型融合 + GAME 音符边界 + `RomajiASR` 全曲读音复核**获得远高于通用模型的准确度和异常召回率。

本指南前半部分说明完整打轴环境的搭建（日语与多语言共用），后半部分说明纯日语的批量打轴、挽救、罗马字合入与归档步骤。

## 准备环境

批量打轴依赖 [Lazulite](https://github.com/wuchenyanmo/Lazulite) 的声学模型与 [Lazulite Studio](https://github.com/zet-wu/Lazulite-studio) 的分词、注音、融合和导出能力。以下以 Linux、Python 3.13、CUDA、Node.js 和 pnpm 为例，建议将三个仓库放在同一个父目录下并复用 Studio 的服务端虚拟环境：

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

### 模型目录准备

人声与声学缓存默认保存在作业目录下，请预留足够磁盘空间；使用内存盘加速时，关机前务必拷贝出校订结果、诊断和成品。

| 路径参数 | 所需模型 | 用途 |
| --- | --- | --- |
| `--models-root` | `Karatimer-RomajiASR-v2.2.1`、`Karatimer-NEST-v2.2.1`、`NextFire-karaoke-ja-Latn` | 日语三模型融合对齐 |
| `--models-root`（另备） | `RomajiASR-v1.0.0` | `emissions` 生成全曲自由解码读音证据 |
| `--bs-dir` | BS Karaoke | 默认人声分离 |
| `--game-dir` | `GAME-1.0-medium` | 日语专用：音符边界检测 |
| `--demucs-dir`（可选） | Demucs | 备选人声分离，用于挽救人声缺失曲目 |

可以直接指向 Lazulite Studio 已下载的模型权重目录。

## 生成可听审的初稿

沿用清洗时的 `MUSIC_SOURCE_DIR` 和 `LYRICS_ARCHIVE_DIR`（以下以作业名 `spring` 为例）。`prep` 会拉起临时 Studio 和 MCP 服务（默认占用 18000 和 18174 端口），完成后自动关闭：

```sh
job=runs/clean/spring
models="$HOME/models"
bs="$models/bs-karaoke"
game="$models/GAME-1.0-medium"

lyric-batch prep --job spring --studio-root "$studio" --preview-pending
lyric-batch produce --job-dir "$job" --music-source "$MUSIC_SOURCE_DIR" \
  --models-root "$models" --bs-dir "$bs" --game-dir "$game"
```

- **`--preview-pending`**：允许正文完整但有轻微文本疑点的曲目先试对齐。拿到初轴后再结合声学诊断查问题，比在清洗阶段盲审更准。
- **初轴后先看两份诊断**：先查 `prep-result.json` 与 `prep/` 里的猜音、漏注音，再看 `align_diag/` 里的整行挤压、极短词和大幅漂移。已有手工修订的暂存稿先另存副本，`produce` 会覆盖所选曲目的暂存 TTML。
- **基准对照**：想对比不同模型或人声分离效果，可使用 [lyric-auto-report 日语测试集](https://github.com/zet-wu/lyric-auto-report/tree/main/datasets)（`j01`–`j20` 含音频与人工 TTML，其中 `j14`/`j15` 为同曲不同编曲，适合观察配器对对齐的影响）。

## 人声挽救与读音证据

发现个别曲目人声分离缺失或连续多行挤在一起时，用 Demucs 做单曲对照。先不加 `--apply` 对比诊断结果，确认更好后再追加 `--apply` 切换人声路线；如果只是与原 LRC 时间不一致，先试听确认是否为原 LRC 漂移：

```sh
lyric-batch rescue --job-dir "$job" --music-source "$MUSIC_SOURCE_DIR" \
  --models-root "$models" --game-dir "$game" --demucs-dir "$models/demucs" \
  --song-ids S003 S008 --mode auto
```

人声路线确定后，按 `vocal_routes.json` 生成全曲读音证据，供后续[读音复核](review.md#初轴后的读音复核与长行拆分)使用：

```sh
lyric-batch emissions --job-dir "$job" --model-dir "$models/RomajiASR-v1.0.0"
```

读音复核或改词结束后，对受影响的曲号重跑预处理与对齐（音频和模型未变时自动复用声学缓存）：

```sh
lyric-batch prep --job spring --studio-root "$studio" --force --song-ids S003 S008
lyric-batch produce --job-dir "$job" --music-source "$MUSIC_SOURCE_DIR" \
  --models-root "$models" --bs-dir "$bs" --game-dir "$game" --song-ids S003 S008
```

## 拆行、罗马字与归档

顺序固定为：**先[长行拆分](review.md#初轴后的读音复核与长行拆分)，再生成定时罗马字**。`romanize` 保留已校订的歌词、译文和伴唱，只合入 Studio 生成的音译轨：

```sh
lyric-batch romanize --studio-root "$studio" --job-dir "$job" --lyrics-archive "$job/archive_stage"
```

通过[分级与听审](listening.md)确认成品后，先对试对齐阶段的疑点曲记录确认依据（后续若再改词或改读音，旧确认会自动失效），再校验并写入正式目录：

```sh
lyric-batch confirm --job-dir "$job" --song-ids S001 --reason "已试听开头，首句是演唱内容"
lyric-batch archive --job-dir "$job" --lyrics-archive "$LYRICS_ARCHIVE_DIR" --song-ids S001
# 校验无误后追加 --write 实际写入
```

`archive` 默认只做 Studio 输出校验并列出目标路径，不写文件。已有成品、未确认的疑点曲、以及改词后未重跑的曲目都会阻止写入。暂存稿保留在 `archive_stage/` 便于对照。
