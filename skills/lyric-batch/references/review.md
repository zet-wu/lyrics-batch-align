# 校订分工、嵌套子代理与网页端交接

批量校订时，**把「调度进度」和「通读歌词」拆到不同会话**。清洗需要逐行核对整首歌，读音复核要对照上下文，拆行要核对重复段，全部塞进主会话很快会撑满上下文。所有阶段都通过作业目录文件交接，随时可换会话续做。

## 本地分工：先看工具能嵌套几层子代理

从调度会话派发一个「校订子代理」，再由它按整曲分给多个「分组核查子代理」，一共需要**两层嵌套**。不同客户端对子代理嵌套的支持不同，派发前先确认上限：

| 工具 | 嵌套子代理支持 |
| --- | --- |
| [Codex](https://github.com/openai/codex/blob/rust-v0.177.3/codex-rs/core/src/config/mod.rs#L287) | 0.177.3 默认 `agents.max_depth = 1`；需调至 ≥ 2 并确认并发名额才支持两层 |
| [Claude Code](https://code.claude.com/docs/en/sub-agents) | [2.1.219 起](https://code.claude.com/docs/en/changelog)默认深度为 3；核对版本、`CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH` 及子代理的 `Agent` 工具权限 |
| [Antigravity 应用与 CLI](https://antigravity.google/docs/subagents/#inter-agent-communication-and-nesting-limits) | 支持嵌套，上限 10 层；确认校订者有 `invoke_subagent` 与工作区读写权限。[Antigravity SDK](https://antigravity.google/docs/sdk/subagents/) 默认 1 层，需配置 `max_subagent_depth` |
| [Gemini CLI](https://geminicli.com/docs/core/subagents/#isolation-and-recursion-protection) | 禁止子代理再调用子代理，分组并行需开独立会话 |
| [OpenCode](https://github.com/anomalyco/opencode/blob/v1.14.30/packages/opencode/src/tool/task.ts#L54-L87) | 1.14.30 取决于校订代理自身的 `task` 权限，未显式配置时默认不能嵌套 |

据此选择分工方式：

- **支持两层嵌套**：调度会话把每个任务目录交给一个校订子代理 → 校订子代理按整曲分组派发下级子代理 → 收齐后统一写回 `output/`，只向调度会话回报简报。
- **仅支持一层（或不确定）**：在同一工作区另开独立校订会话，把 `local_start` 发给它，让它把这一层子代理留给逐曲并发核查；或者由调度会话把多个目录分别交给一层子代理各自顺序完成。
- **无子代理**：独立校订会话逐组处理并写文件。只处理 1–2 首小样时，直接在原会话做即可。

## 本地交接与收件流程

打包完成后，调度会话用 `job` 查看任务目录、缺件和启动词（续做时也从这条命令开始）：

```sh
lyric-batch job --job-dir runs/clean/spring
```

1. **派发**：读取当前阶段 `sessions` 中的 `directory`、`missing_files` 和 `local_start`（单包在作业/阶段根目录，多包在 `sessions/s1/` 等子目录）。只把 `local_start` 交给校订者，不要附带聊天历史或整批歌词。同一目录只派发一次，中断重派前先确认原会话已停止。
2. **校订执行**：每个目录仅由一个校订会话写入。按**整曲**分组（同一首歌跨文件的疑点放一起），下级子代理只看分到的材料和曲号；校订会话统一核对编号、写入 `output/` 并回读。目录共用一份 `output/notes.md` 记录依据和待听位置，影响自动应用的问题同步写入结构化状态。
3. **回报与收件**：校订会话只回报数量、缺件和待听曲号（如「已写回 3 份文件，共 18 首。无缺件，S004、S012 待听」）。调度会话复查 `job` 后执行导入：清洗用 `pull`，其余阶段用 `reading apply`、`polyphone apply` 或 `split apply`。

大批量导入时把标准输出重定向到日志文件，用脚本抽查统计结果，避免刷屏上下文：

```sh
job=runs/clean/spring
lyric-batch pull --job spring > "$job/pull.log" &&
python -c 'import json,sys; r=json.load(open(sys.argv[1])); print({k:r[k] for k in ("songs_ok","songs_review","songs_not_found")})' "$job/verify_report.json"
```

只打开有疑点的 `cleaned_songs/` 文件和备注检查改字与时间依据，保留 `output/` 原件。对已人工确认的曲、行或单个 `ruby` 对象可加 `"locked": true`，读音应用会自动跳过含锁定读音的行。

## 用 Gemini 网页端并行校订

适合有闲置网页额度、且已配置 Google Drive 的 `rclone` 远端（先用 `rclone listremotes` 确认远端名，下例为 `gdrive`）。仅在用户同意上传选中文本时加 `--upload`（音频始终留在本机）：

```sh
lyric-batch pack --job summer --session s1:AlbumA --session s2:AlbumB,AlbumC \
  --language ja --batch-size 20 --max-bytes 90000 \
  --focus "核对现场版的口白、观众应答和重复副歌。" \
  --rclone-remote gdrive --remote-root lyric-batch --upload
```

1. **三层拆分**：`--session` 控制并行网页会话数（按额度和并发），`--batch-size` / `--max-bytes` 控制单文件大小（防止输出截断——清洗输出体积可达输入的 3–4 倍），会话内部再按整曲分成子任务。
2. **启动**：把本地各会话目录下的 `START.md` 直接交给用户粘贴到对应网页会话（默认远端路径如 `lyric-batch/summer/sessions/s1/`，可通过 `--remote-root` 自定义）。支持 Task 时按整曲并行，否则顺序处理。
3. **写回规范**：保持 `input/` 不动，在 `output/` 新建结果（清洗命名为 `batch_01_cleaned.txt`，读音和拆行沿用输入文件名；Google 文档可导出为纯文本）。
4. **收件与冲突处理**：完成后执行 `lyric-batch pull --job summer --download --rclone-remote gdrive`。若远端出现同名多份，用 `rclone lsjson` 查 ID 分别留存比对，不要仅按时间戳覆盖。重做某阶段前，先把原阶段目录移到备份目录并换用新的远端目录或作业名。

## 按预算与工具条件调整

| 条件 | 推荐做法 |
| --- | --- |
| 网页能传附件但无 Drive | 去掉 `--upload` / `--download`，手工上传 `PROMPT.md` 与输入文件，下载结果放回 `output/` |
| 上下文或输出长度受限 | 调小 `--batch-size` 与 `--max-bytes` 观察是否截断；单首超限时会自动独立成包 |
| 按量计费或本地模型 | 每首必查首尾、署名、版本与重复段；常规读音交给词典，预算集中在特殊读法、错行、分唱和声学异常；可跳过整轮显示拆行并记录 |
| 完全离线 | 结合原词与本地音频核对，缺词或错版保留原始输入并列出缺口 |

## 初轴后的读音复核与长行拆分

以下以本地交接为例（网页端在 `scan`/`pack` 加 `--upload`，在 `apply` 加 `--download`）。`--sessions` 按整曲分配，同曲的各类疑点始终归同一会话；`--chunk-size` 控制单文件大致条数。

### 日语读音复核（`reading`）

```sh
job=runs/clean/spring
lyric-batch reading scan --job-dir "$job" --lyrics-archive "$job/archive_stage" \
  --romajiasr-cache-dir "$job/romajiasr_full" --sessions 2 --chunk-size 60
# 完成 reading-review 下全部任务后
lyric-batch reading apply --job-dir "$job"
```

整行核查时结合前后句、同词多次出现和 `RomajiASR` 自由解码：先定实际读音，再定能否逐字拆开（同形词在不同副歌可能唱法不同）。应用后查看 `reading-review/apply_report.json` 中的冲突、未决项、`missing_cache` 和 `touched_songs`，按[日语打轴指南](production.md)重跑受影响曲目。

### 长行拆分（`split`）

务必在读音定稿、重跑完成后再拆行，拆行前先备份 `archive_stage/`：

```sh
lyric-batch split pack --job-dir "$job" --lyrics-archive "$job/archive_stage" \
  --min-visual-len 15 --sessions 2
# 完成 line-split 下全部任务后
lyric-batch split apply --job-dir "$job" --lyrics-archive "$job/archive_stage"
```

断句优先按语义，其次看空格和停顿，没有自然断点就保留整行。检查 `line-split/apply_report.json` 的跳过项及 `line_map.json` 记录的新旧行号映射；若此时才发现错词，回到校订稿修正。
