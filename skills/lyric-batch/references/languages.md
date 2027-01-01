# 不同语言的歌词怎么做

先看整首歌的版本和段落，尤其是开头的署名、现场版加唱和末尾重复的副歌。再决定哪些字需要注音。用户指定的简繁、方言拼法和人工读音优先保留。

| 歌曲 | 打包时的 `--language` | 准备读音和时间 |
| --- | --- | --- |
| 纯日语 | `ja` | 走[日语流程](production.md)，用 Studio 分词、注音和生成罗马字 |
| 粤语、普通话 | `yue`、`zh` | 用 Studio 的粤拼或拼音词典打底，再听多音字。MMS_FA 负责对齐 |
| 英语 | `en` | 用 Karatimer 词表拆音节，保留词间空格。查不到的词先整词处理 |
| 人造语言 | `conlang` | 先保留原来的拉丁字母拼写。可以自行给出音节边界和读法 |
| 闽南语、潮州话 | `nan-tw`、`nan-teochew` | 分别沿用台罗、白话字等已有注音。潮州话也可以尝试 Studio 揭阳词典。注意地区差异 |

一张专辑里各首歌语言不同，可以省略 `--language`，核对每曲从索引或校订结果取得的 `language`。确认 `cleaned_songs/` 中的语种后再打轴。没有确定语言的非日语歌曲会暂时跳过。

## 有人工轴，只想补音译

如果已有 TTML，主唱的注音也有时间，可以直接沿用这些时间生成音译。下面的命令读原文件，另写一份新稿，适合粤拼、拼音、台罗和白话字。需要完整的 Studio 执行环境，无需音频和显卡。

    lyric-batch transliterate original.ttml with-roman.ttml --language yue

可以加 `--config languages.toml` 使用自己的音译表。输出文件名要选一个还没有用过的。原稿已有 `x-roman` 时，加 `--replace-track` 才会在副本中替换这一轨。一个词里有多个注音时，每个读音都要有自己的时间。只有整行时间的稿件需要先打轴。

## 先标出例外

以粤语为主的歌，整段改唱普通话时，给对应的行加 `"language": "zh"`。只有一个字换读法时，直接写进这一行的 `ruby`。例如同一个「我」出现两次，第二次改唱普通话。

```json
{
  "text": "我问我自己",
  "ruby": [
    {"surface": "我", "occurrence": 2, "language": "zh", "reading": "wǒ", "locked": true}
  ]
}
```

`occurrence` 在本行内从 1 数起。没有写次数的注音按顺序匹配。`locked` 可以加在整首、整行或单个注音上。只锁第二个字，其他位置仍可复核。给整词写一条注音时按一个单元计时，需要逐字时间就逐字写。

混唱使用 MMS_FA。日粤混唱可以用 `yue-ja` 作为以粤语为主的分类，日语行另标 `ja`。请给混唱里的日语汉字提供假名，纯日语的自动分词和猜音仅用于日语专用流程。

## 为一张专辑定制读音

先分清需要改的是哪个地方。歌手唱的读音和词典不同，改 `ruby` 或 `readings`。注音正确，但某个声母的时间总是偏早，试改模型输入。只想调整跟唱时看到的拼写，改 `roman`。

**粤拼配合 MMS_FA 默认使用 `yale_like`。** 直接用 `yue` 即可。想知道为什么把 `jyu4` 写成 `yu4`、哪些 `ng` 要保留，以及怎样为别的拼音选择规则，见[读音映射的实测和试用方法](reading-mapping.md)。

仓库的 `examples/languages.toml` 同时演示了原始粤拼、内置方案、自选规则和人造语言读音表。把需要的部分放在作业根目录的 `languages.toml`，和 `manifest.json` 放在一起。修改现有作业时先备份原配置。

- **选用配置**。要给已有粤语歌统一调整规则，写 `[language.yue]`。要为少数歌曲或段落另设规则，写 `[language.local-yue]` 和 `base = "yue"`，再把对应歌曲、行或注音的 `language` 设为 `local-yue`。自定义名称需要明确选用才会生效。没有内置词典的语言可以用 `base = "custom"`。可选的 `xml_lang` 决定导出时标注的语言。
- **确定读音**。`readings` 按正文查找，优先匹配长词。逐词手改优先于读音表，读音表优先于词典。
- **调整对齐拼写**。`mapping = "default"` 使用该语言的默认规则。粤语也可明确写 `"yale_like"`。要从原拼写开始试验，写 `"raw"`。接下来 `onsets` 在这一步的结果上只匹配一次最长声母，后面需跟字母。最后 `inputs` 按完整的原注音查找例外，命中时直接采用指定拼写。
- **调整音译**。`roman` 以完整注音为键，指定小写拉丁字母。默认去调，普通话的 ü 写成 v。正文已经是拉丁字母且没有注音的单元不重复制作音译。

## 从校订稿到逐字稿

先按[环境准备](production.md)安装打轴依赖。多语言预处理可以直接读取 Studio 已安装的词典，不需要启动服务。`dicts` 指向含 `active.json` 的目录。已逐字给出读音时可省略 `--dictionary-root`。英语拆音节需要 `english.tsv.gz`，省略词表时按词处理。

```sh
job=runs/clean/spring
models="$HOME/models"
dicts="$HOME/dictionaries"
lyric-batch prep --job spring --dictionary-root "$dicts" \
  --english-dictionary "$models/Karatimer-RomajiASR-v2.2.1/english.tsv.gz"
```

先看 `prep/` 中的逐词结果。缺少汉字读音时，按提示的位置补齐再试。改过校订稿或 `languages.toml` 后用同样的命令加 `--force` 重新准备。需要只做一部分时在准备和打轴命令中加 `--song-ids S001 S002`。

```sh
lyric-batch produce --job-dir "$job" --music-source "$MUSIC_SOURCE_DIR" \
  --models-root "$models" --bs-dir "$models/bs-karaoke"
```

模型目录需要 `MMS_FA`。英语和拉丁字母书写的人造语言还会用 `Karatimer-RomajiASR-v2.2.1`、`Karatimer-NEST-v2.2.1`，取各模型可用起止时间的中位数。这条路线对人造语言属于试验，尤其要回听长词和不常见的音节。若同批含纯日语歌，另按日语指南准备 Studio 和 `--game-dir`。

默认用 BS Karaoke 分离人声。发现人声消失、整句挤在一起时，可加 `--demucs-dir "$models/demucs"` 对照两份人声，工具会按缺失时间、有效人声长度和模型分歧选一份。没有显卡可试 `--device cpu`。

现场录音的尾句如果突然跳到掌声或远处的人声里，可以只重跑这一首，加 `--bs-input mono16`。这个选项先把音频转成 16 kHz 单声道，再分离人声。默认的 `stereo` 用 44.1 kHz 立体声。两种模式独立缓存人声，重跑会更新暂存稿，想并排试听请先另存上一份。

## 复核多音字

```sh
lyric-batch polyphone pack --job-dir "$job" --sessions 2
# 按各会话 PROMPT.md 完成复核后
lyric-batch polyphone apply --job-dir "$job"
```

默认只挑有多个候选的词。`--all-readings` 可把未锁定的已有注音也交给 AI Agent 检查。没有任务时略过 apply。`sound` 文件优先查声韵，`tone` 文件查声调。用[网页端](review.md)时，打包加 `--upload`，收件加 `--download`。每条都要报告结论，保留、修改或存疑。

查看 `polyphone/apply_report.json`。`updated_display` 中的曲目沿用时间，`produce` 中的曲号需再打轴，`suspect` 中的词留待试听。工具同时更新校订稿和准备结果，可以直接重跑 `produce`。先复核读音，再拆行或手改暂存稿。

## 导出前再听一遍

`align_diag/` 下的 `*_review.json` 会列出模型没给时间、按邻字估算、模型分歧和过短的位置。已有逐行时间时，`line_drift` 列出扣除全曲共同偏移后仍相差至少 2.5 秒的行。`L2W1` 表示第 2 行第 1 个发声单元。缺时间的字只有在同一行内前后都有可靠边界、间隙合适时才估算。遇到 `unresolved` 先核对文字和人声，解决后重新打轴。

新稿先按待听处理。多语言稿在导出时生成定时音译，随后[拆行](review.md)会同步调整音译引用。按[听审指南](listening.md)核对后再[归档](production.md)。
