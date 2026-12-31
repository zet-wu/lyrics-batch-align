# 让谁来校订

每个阶段都可以单独选择执行者。清洗需要读完整首歌，初轴后的读音复核只看可疑位置和上下文，拆行只看过长的句子。用户已经有可用的助手时，直接在作业目录工作即可。

## 本地处理

读本阶段的 `PROMPT.md` 和 `input/`，在对应 `output/` 新建结果。第一遍核对曲名、版本、首句和尾段。第二遍检查移出行、重复段、义训、分唱、译文和伴唱。只要原文有改动，就保留改动理由。每个会话写一份 `notes.md`，按曲号分节，记录已处理事项和待听位置。影响自动应用的问题还要写进结构化状态。

```sh
lyric-batch pull --job spring
```

查看 `verify_report.json` 和 `cleaned_songs/`。检查哪些行改了字、哪些时间失去了原文依据。原件留在 output。若校验后要修订，在作业副本内处理并记录理由。已确认的曲、行或已有 ruby 对象可以加 `"locked": true`，读音应用会跳过包含人工锁定读音的整行。

## 用 Gemini 网页端分工

适合有空闲网页额度、能读写自己云盘的用户。先在本机用 `rclone listremotes` 确认已配置的 Google Drive 远端名。下面用 `gdrive` 举例。先确认用户同意上传选中的歌词、曲目信息和备注。

```sh
lyric-batch pack --job summer --session s1:AlbumA --session s2:AlbumB,AlbumC \
  --include-untagged --language ja --batch-size 20 --max-bytes 90000 \
  --focus "核对现场版的口白、观众应答和重复副歌。" \
  --rclone-remote gdrive --upload
```

1. 每个会话有独立目录。上例中第一个目录是 `Lazulite-Lyric-Clean/summer/sessions/s1/`。把本地对应的 `START.md` 内容直接交给用户粘贴。一个会话可以处理多个文件。
2. 网页端能用 Task 时，建议按整首歌分成小组并行。子任务只读分配到的曲目，主任务统一写回、核对编号和文件数量。无法并行就顺序完成各组。
3. 保留 `input/` 原样，在 `output/` 写新文件。清洗结果使用 `batch_01_cleaned.txt` 这样的文件名，读音和拆行沿用输入文件名。Google 文档也可导出为纯文本。
4. 用户通知完成后，执行 `lyric-batch pull --job summer --download --rclone-remote gdrive`。若发现同名多份，用 `rclone lsjson` 查远端 ID，分别留存比较，确认采用哪份后再导入。不要仅按时间选最新文件。

本地输入、提示词、已校订正文和拆行前的 TTML 都可能在等待期间改变。遇到版本冲突，保留两份材料，比较受影响的位置再决定是否重新派发。已应用过的任务从报告继续。重做某个阶段时，先把原阶段目录移到作业的备份目录，并换用空的远端输出目录或新作业。

## 额度不同，怎么调

- **网页能传附件，不能用 Drive**。省去上传和下载选项。交给用户 `PROMPT.md` 和对应的输入文件，下载结果后放进各自的 `output/`。只支持粘贴文本时，先试一两首。
- **上下文或输出长度有限**。先减小每个文件的曲数和字节数，观察返回是否完整。整首的输出可能达到输入的数倍。单首超过限制时会独立成包。会话数取决于可用并发，和文件数分开设置。
- **按量计费或使用本地模型**。每首都检查首尾、署名、版本和重复段。日常读音交给词典，把预算留给特殊读法、错行、多人分唱和声学异常。可以跳过整轮显示拆行，并明确记录。已派发的包需要逐项回报，无法判断的条目标记存疑。
- **完全离线**。用已有原文和本地音频互相核对。遇到缺词或版本不符，保留原始输入，列出需要补充的材料。

## 初轴后的两次复核

下例使用本地文件。网页交接时在 scan 或 pack 命令上加 `--upload`，在 apply 上加 `--download`。`--sessions` 按整曲分配，`--chunk-size` 控制每个文件的大致条数。同曲的读音、补查和合注分给同一个会话。

```sh
job=runs/clean/spring
lyric-batch reading scan --job-dir "$job" --lyrics-archive "$job/archive_stage" \
  --romajiasr-cache-dir "$job/romajiasr_full" --sessions 2 --chunk-size 60
# 完成 reading-review 下的全部任务后
lyric-batch reading apply --job-dir "$job"
```

整行核查时重点看前后句、同词的各次出现和自由解码。先确定实际读音，再决定能否按字拆开。同形词可能在两段副歌中唱得不同。看 `reading-review/apply_report.json` 中的冲突、未决项和 `touched_songs`，按[打轴说明](production.md)重跑。检查 `missing_cache`，未扫描的歌曲需要补查。

```sh
lyric-batch split pack --job-dir "$job" --lyrics-archive "$job/archive_stage" \
  --min-visual-len 15 --sessions 2
# 完成 line-split 下的全部任务后
lyric-batch split apply --job-dir "$job" --lyrics-archive "$job/archive_stage"
```

先备份暂存稿。断句先看语义，再看空格和停顿。没有合适断点可以保留整行。检查 `line-split/apply_report.json` 的跳过项和 `line_map.json` 中改动曲目的新行号。到这一步发现错词，回到原文修正。
