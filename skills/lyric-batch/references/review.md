# 怎样分配校订任务

批量作业里，**让调度会话记住整批进度，让校订会话读歌词。** 清洗需要通读整首歌，读音复核要对照前后句，拆行要核对重复段。每个阶段都可以另开会话，靠作业文件续接。

## 先决定在哪里分组

从调度会话出发，先派一个校订子代理，再由它按曲分给其他子代理，需要两层。能同时开几个子代理和能往下分几层是两件事。先看用户允许怎样分工，再查当前会话还剩几层、校订者能否分派任务、能否读写同一份作业目录。

- **能用两层**。每个任务目录交给一个校订子代理。它按整曲分组，收齐各组判断后统一写文件。调度会话只收简报。
- **只能用一层，或不清楚限制**。如果校订还要并行，请用户在同一工作区新开独立会话，把下文的启动词发给它。新会话从顶层开始，可以把这一层留给逐曲核查。也可以由调度会话直接把几个目录分别交给子代理，每个子代理在自己的目录里逐组完成。
- **没有子代理**。独立会话逐组完成，处理完一批就写文件。原会话只试一两首时也可直接校订。

### 常用工具能否继续分派

| 工具 | 怎样判断 |
| --- | --- |
| [Codex](https://github.com/openai/codex/blob/rust-v0.177.3/codex-rs/core/src/config/mod.rs#L287) | 0.177.3 的 `agents.max_depth` 默认是 1。顶层调度加两层分工需要至少 2，还要有可用的并发名额。 |
| [Claude Code](https://code.claude.com/docs/en/sub-agents) | [2.1.219 版](https://code.claude.com/docs/en/changelog)把默认深度改为 3。核对安装版本、`CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH` 和校订者的 `Agent` 工具权限。 |
| [Antigravity 应用与命令行](https://antigravity.google/docs/subagents/#inter-agent-communication-and-nesting-limits) | 支持嵌套，上限 10 层。确认校订者能调用 `invoke_subagent` 并访问原作业目录。[Antigravity SDK](https://antigravity.google/docs/sdk/subagents/) 默认只有一层，多层需配置 `max_subagent_depth` 和中间代理的调用工具。 |
| [Gemini CLI](https://geminicli.com/docs/core/subagents/#isolation-and-recursion-protection) | 子代理不能再调用子代理。想让校订者分组时用独立会话。Gemini 网页端另看当前界面提供的功能。 |
| [OpenCode](https://github.com/anomalyco/opencode/blob/v1.14.30/packages/opencode/src/tool/task.ts#L54-L87) | 1.14.30 会检查校订代理自身的 `task` 权限。未明确配置时，子代理默认不能继续分派。 |

## 本地交接

调度会话打包后运行下面的命令。续做时也从这里开始。

```sh
lyric-batch job --job-dir runs/clean/spring
```

1. 在当前阶段的 `sessions` 中看 `directory`、`missing_files` 和 `local_start`。单个任务包可以直接放在作业或阶段目录，多份任务包会分到 `sessions/s1/` 等目录。逐个把 `local_start` 的文字交给校订者，省去聊天历史、整批歌词和其他目录的内容。若用户要自行开新会话，直接给出可粘贴的启动词。
2. 每个目录只由一个校订会话写入。按整曲分组，同一首歌跨文件的疑点放在一起看。分派时只给各组对应的材料、规则和曲号。各组把判断交回校订会话，由它按原顺序核对编号，在 `output/` 新建结果并回读。每个目录共用一份 `output/notes.md`，按曲号记录依据和待听位置。影响自动应用的问题也写进结构化状态。
3. 清洗时先核对曲名、版本、首句和尾段，再查移出行、重复段、义训、分唱、译文和伴唱。改字要保留理由。校订者完成后只报数量、缺件和待听曲号，例如「已写回 3 份文件，共 18 首。无缺件，S004、S012 待听。」
4. 调度会话收到完成通知后再查 `job`。途中中断时先确认原会话已经停下。部分文件已交回时，新的启动词只列缺少结果的输入。文件都在但内容有误时，根据校验报告单独返修。已经交给网页端的目录要先收件，避免本地重复派发。

### 由调度会话导入

清洗完成后运行 `pull`，其他阶段分别运行 `reading apply`、`polyphone apply` 或 `split apply`。大批量时将命令的标准输出保存到文件，再从报告中按需提取数量和疑点。例如在 Bash 中可以这样检查清洗结果。

```sh
job=runs/clean/spring
lyric-batch pull --job spring > "$job/pull.log" &&
python -c 'import json,sys; r=json.load(open(sys.argv[1])); print({k:r[k] for k in ("songs_ok","songs_review","songs_not_found")})' "$job/verify_report.json"
```

只打开相关曲号的 `cleaned_songs/` 文件和备注，检查哪些行改了字、哪些时间失去了原文依据。原件留在 `output/`。若校验后要修订，在作业副本内处理并记录理由。已确认的曲、行或已有 ruby 对象可以加 `"locked": true`，读音应用会跳过包含人工锁定读音的整行。

## 用 Gemini 网页端分工

适合有空闲网页额度、能读写自己云盘的用户。先在本机用 `rclone listremotes` 确认已配置的 Google Drive 远端名。下面用 `gdrive` 举例。先确认用户同意上传选中的歌词、曲目信息和备注。

```sh
lyric-batch pack --job summer --session s1:AlbumA --session s2:AlbumB,AlbumC \
  --include-untagged --language ja --batch-size 20 --max-bytes 90000 \
  --focus "核对现场版的口白、观众应答和重复副歌。" \
  --rclone-remote gdrive --upload
```

1. 每个会话有独立目录。上例中第一个目录是 `Lazulite-Lyric-Clean/summer/sessions/s1/`。把本地对应的 `START.md` 内容直接交给用户粘贴。一个会话可以处理多个文件。
2. 网页端能用 Task 时，建议按整首歌分成小组并行。子任务只读分配到的曲目，网页校订会话统一写回、核对编号和文件数量。无法并行就顺序完成各组。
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
