"""Filter non-standard gikun ruby pairs for loanword katakana conversion and apply losslessly."""
from __future__ import annotations

import gzip
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

_TTML_NS = "http://www.w3.org/ns/ttml"
_TTM_NS = "http://www.w3.org/ns/ttml#metadata"
_TTS_NS = "http://www.w3.org/ns/ttml#styling"
_AMLL_NS = "http://www.example.com/ns/amll"
_ITUNES_NS = "http://music.apple.com/lyric-ttml-internal"

_FOREIGN_KANA_RE = re.compile(
    r"[ー・ゔ]|(?:ふ[ぁぃぇぉ]|てぃ|でぃ|う[ぃぇぉ]|つ[ぁぃぇぉ]|ちぇ|じぇ|しぇ|でゅ|てゅ)"
)
_PURE_DIGITS_RE = re.compile(r"^[0-9０-９]+$")
_JP_NUMBER_READINGS = {
    "いち", "に", "さん", "よん", "し", "ご", "ろく", "なな", "しち", "はち", "きゅう", "く",
    "じゅう", "ひゃく", "せん", "まん", "おく", "れい",
}

GIKUN_KATAKANA_PROMPT_TEMPLATE = """# 外来语义训片假名规范任务（v4）

本任务的 Google Drive 目录为 `{remote_folder}/gikun-katakana/`。请处理 `input/` 下的全部输入文件（共 {total_items} 条从全批日语歌筛出的非标准/义训注音对），在同级 `output/` 新建同名文件（保存为 Google 文档也可以）。

{file_list}

## 判定规则

每条输入包含 `id`、`base`（词面）、`reading`（当前平假名注音）、`count`、`songs`、`example`（所在原文例句）。请结合日语歌词惯例与词源，将每条分为三类之一：

1. **`status: "katakana"`（外来语 / 外文词源义训）**：
   - 该注音来自英语、法语、德语、意大利语、拉丁语、中文/外语专名、音乐术语或英文符号/数字读法（如 `痛み(しぐなる)→シグナル`、`魂(そうる)→ソウル`、`情報(のいず)→ノイズ`、`旋律(めろでぃー)→メロディー`、`運命(れーる)→レール`、`真実(りある)→リアル`、`貴さは義務を伴う(のぶれす・おぶりーじゅ)→ノブレス・オブリージュ`、`sfz(すふぉるつぁんど)→スフォルツァンド`、`前夜(いゔ)→イヴ`、`0(ぜろ)→ゼロ`、`%(ぱー)→パー`、`+(ぷらす)→プラス`、`音楽(ばべる)→バベル`）。
   - 填写 `new_reading` 为对应片假名。**必须严格保持与原 `reading` 逐字一一对应的平→片转换**（长度完全相同，长音符 `ー` 与中点 `・` 原样保留，`ゔ→ヴ`），以便机器无损原地替换时间戳。
2. **`status: "hiragana"`（和语 / 汉语 / 古语 / 日语数字词）**：
   - 保持平假名不变（如 `運命(さだめ)`、`未来(あす)`、`宇宙(そら)`、`情熱(ほのお)`、`剣(つるぎ)`、`羽(はば)`、`還らむ(かえらん)`、`1000(せん)`、`0(れい)`、`×(かける)`），`new_reading` 填原 `reading`。
3. **`status: "error_reading"`（明显错读/错字）**：
   - 仅当现有 `reading` 本身在例句里明显读错或异常（如 `正義(まさよし)`、`燃(を)`、`達(とおる)` 等）时标记，给出建议的 `new_reading` 和简短 `note`，本地将人工核实处理，不自动硬改。

## 输出格式

每行只输出一个 JSON 对象，按原 `id` 顺序，不加代码围栏、标题或说明：
- 外来语义训：`{{"id":"G001","status":"katakana","new_reading":"シグナル"}}`
- 保持平假名：`{{"id":"G002","status":"hiragana","new_reading":"さだめ"}}`
- 明显错读：`{{"id":"G003","status":"error_reading","new_reading":"せいぎ","note":"常规读せいぎ而非人名まさよし"}}`
"""

_FILE_HEADER = (
    "请判断下列非标准/义训注音对是否属于外来语义训：外来语填 status='katakana' 并给出等长逐字对应的片假名 new_reading；"
    "和语/汉语/古语填 status='hiragana'；明显错读填 status='error_reading' 并附 note。每行单行 JSON，禁止省略 id。\n"
)


def to_hiragana(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if 0x30A1 <= ord(c) <= 0x30F6 else c for c in s)


def to_katakana(s: str) -> str:
    return "".join(chr(ord(c) + 0x60) if 0x3041 <= ord(c) <= 0x3096 else c for c in s)


def _load_jmdict_pairs(jmdict_gz: Path) -> set[tuple[str, str]]:
    with gzip.open(jmdict_gz, "rt", encoding="utf-8-sig") as f:
        data = json.load(f)
    pairs: set[tuple[str, str]] = set()
    for entry in data:
        txt = entry.get("text", "")
        rd = entry.get("reading", "")
        if txt and rd:
            pairs.add((txt, rd))
        for seg in entry.get("furigana", []):
            rb = seg.get("ruby", "")
            rt = seg.get("rt", "")
            if rb and rt:
                pairs.add((rb, rt))
    return pairs


def package_gikun_katakana(
    *,
    job_dir: Path,
    lyrics_archive: Path,
    jmdict_gz: Path,
    chunk_size: int = 350,
    rclone_remote: str = "gdrive",
    upload: bool = False,
) -> dict[str, Any]:
    """Filter non-standard / gikun (base, reading) pairs across all JP TTMLs for Neon katakana classification."""
    std_pairs = _load_jmdict_pairs(jmdict_gz)
    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))

    out_dir = job_dir / "gikun-katakana"
    in_dir = out_dir / "input"
    in_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "output").mkdir(parents=True, exist_ok=True)
    for old in in_dir.glob("*.txt"):
        old.unlink()

    counts: Counter[tuple[str, str]] = Counter()
    songs_map: dict[tuple[str, str], set[str]] = {}
    example_map: dict[tuple[str, str], str] = {}

    for m in manifest:
        sid = m["song_id"]
        diag_file = job_dir / "align_diag" / f"{sid}_diag.json"
        if not diag_file.is_file():
            continue
        diag = json.loads(diag_file.read_text(encoding="utf-8"))
        if diag.get("metrics", {}).get("non_japanese"):
            continue
        ttml_path = lyrics_archive / diag["archive_path"]
        if not ttml_path.is_file():
            continue
        root = ET.parse(ttml_path).getroot()
        for p in root.findall(f".//{{{_TTML_NS}}}body//{{{_TTML_NS}}}p"):
            ltxt = "".join(
                (
                    "".join(s.text or "" for s in ch.iter(f"{{{_TTML_NS}}}span") if s.get(f"{{{_TTS_NS}}}ruby") == "base")
                    if ch.get(f"{{{_TTS_NS}}}ruby") == "container"
                    else (ch.text or "")
                )
                + (ch.tail or "")
                for ch in p
                if ch.tag == f"{{{_TTML_NS}}}span" and ch.get(f"{{{_TTM_NS}}}role") not in {"x-bg", "x-translation", "x-roman"}
            ).strip()
            for ch in p.iter(f"{{{_TTML_NS}}}span"):
                if ch.get(f"{{{_TTS_NS}}}ruby") != "container":
                    continue
                base = "".join(s.text or "" for s in ch.iter(f"{{{_TTML_NS}}}span") if s.get(f"{{{_TTS_NS}}}ruby") == "base")
                rt = "".join(s.text or "" for s in ch.iter(f"{{{_TTML_NS}}}span") if s.get(f"{{{_TTS_NS}}}ruby") == "text")
                if not base or not rt or base in {"ゝ", "ゞ", "ヽ", "ヾ"}:
                    continue
                rth = to_hiragana(rt)
                # Skip leading/trailing paren-wrapped standard dictionary entries (e.g. "(守" -> "まも" in x-bg)
                clean_base = base.strip("()（）「」『』")
                in_std = (base, rth) in std_pairs or (bool(clean_base) and (clean_base, rth) in std_pairs)
                has_foreign_cue = bool(_FOREIGN_KANA_RE.search(rth))
                if in_std and not has_foreign_cue:
                    continue
                # Skip pure Arabic numerals with ordinary Japanese number readings (keep 0->ぜろ etc.)
                if _PURE_DIGITS_RE.fullmatch(clean_base) and rth in _JP_NUMBER_READINGS:
                    continue
                key = (clean_base or base, rt)
                counts[key] += 1
                songs_map.setdefault(key, set()).add(sid)
                if key not in example_map and ltxt:
                    example_map[key] = ltxt

    # Sort foreign-cue items first, then by frequency desc
    ordered = sorted(
        counts.items(),
        key=lambda kv: (0 if _FOREIGN_KANA_RE.search(to_hiragana(kv[0][1])) else 1, -kv[1], kv[0][0], kv[0][1]),
    )
    items: list[dict[str, Any]] = []
    for idx, ((base, rt), cnt) in enumerate(ordered, 1):
        items.append({
            "id": f"G{idx:03d}",
            "base": base,
            "reading": rt,
            "count": cnt,
            "songs": sorted(songs_map[(base, rt)])[:5],
            "example": example_map.get((base, rt), ""),
        })

    file_lines: list[str] = []
    for i in range(0, len(items), chunk_size):
        chunk = items[i : i + chunk_size]
        fname = f"gikun-{1 + i // chunk_size:02d}.txt"
        (in_dir / fname).write_text(
            _FILE_HEADER + "\n".join(json.dumps(r, ensure_ascii=False) for r in chunk) + "\n",
            encoding="utf-8",
        )
        file_lines.append(f"- `{fname}` 共 {len(chunk)} 条")

    remote_folder = f"Lazulite-Lyric-Clean/{job_dir.name}"
    prompt = GIKUN_KATAKANA_PROMPT_TEMPLATE.format(
        remote_folder=remote_folder,
        total_items=len(items),
        file_list="\n".join(file_lines) or "- （无待审项）",
    )
    (out_dir / "PROMPT.md").write_text(prompt, encoding="utf-8")
    summary = {
        "total_items": len(items),
        "total_occurrences": sum(counts.values()),
        "num_files": len(file_lines),
    }
    (out_dir / "scan_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if upload:
        remote_base = f"{rclone_remote}:{remote_folder}/gikun-katakana"
        subprocess.run(["rclone", "mkdir", f"{remote_base}/input"], check=True)
        subprocess.run(["rclone", "mkdir", f"{remote_base}/output"], check=True)
        subprocess.run(["rclone", "sync", str(in_dir), f"{remote_base}/input"], check=True)
        subprocess.run(["rclone", "copyto", str(out_dir / "PROMPT.md"), f"{remote_base}/PROMPT.md"], check=True)

    return summary


def convert_ruby_container_reading(container: ET.Element, new_reading: str) -> bool:
    """Losslessly replace ruby text spans in-place when hiragana-normalized strings match 1-to-1."""
    rt_spans = [
        sub for sub in container.iter(f"{{{_TTML_NS}}}span")
        if sub.get(f"{{{_TTS_NS}}}ruby") == "text"
    ]
    old_rt = "".join(s.text or "" for s in rt_spans)
    if len(old_rt) != len(new_reading) or to_hiragana(old_rt) != to_hiragana(new_reading):
        return False
    pos = 0
    for s in rt_spans:
        n = len(s.text or "")
        s.text = new_reading[pos : pos + n]
        pos += n
    return True


def apply_katakana_gikun(
    *,
    job_dir: Path,
    lyrics_archive: Path,
    rclone_remote: str = "gdrive",
    skip_download: bool = False,
) -> dict[str, Any]:
    """Pull Neon gikun-katakana outputs and losslessly convert loanword ruby spans to katakana."""
    ET.register_namespace("", _TTML_NS)
    ET.register_namespace("ttm", _TTM_NS)
    ET.register_namespace("tts", _TTS_NS)
    ET.register_namespace("amll", _AMLL_NS)
    ET.register_namespace("itunes", _ITUNES_NS)

    gk_dir = job_dir / "gikun-katakana"
    out_dir = gk_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not skip_download:
        remote = f"{rclone_remote}:Lazulite-Lyric-Clean/{job_dir.name}/gikun-katakana/output"
        subprocess.run(["rclone", "copy", "--drive-export-formats", "txt", remote, str(out_dir)], check=True)

    expected: dict[str, dict[str, Any]] = {}
    for f in sorted((gk_dir / "input").glob("*.txt")):
        for line in f.read_text(encoding="utf-8").splitlines()[1:]:
            if line.strip():
                obj = json.loads(line)
                expected[obj["id"]] = obj

    seen: set[str] = set()
    convert_map: dict[tuple[str, str], str] = {}
    flagged_errors: list[dict[str, Any]] = []
    mismatched_len: list[dict[str, Any]] = []

    for f in sorted(out_dir.glob("*.txt")):
        for raw in f.read_text(encoding="utf-8-sig").splitlines():
            s = raw.strip()
            if not s or s.startswith("```"):
                continue
            obj = json.loads(s)
            rid = obj["id"]
            seen.add(rid)
            src = expected.get(rid)
            if not src:
                continue
            status = obj.get("status")
            if status == "katakana":
                new_rd = str(obj.get("new_reading") or "").strip()
                old_rd = str(src["reading"])
                # Auto-coerce 1-to-1 if hiragana matches; otherwise record mismatch without corrupting timing
                if len(new_rd) == len(old_rd) and to_hiragana(new_rd) == to_hiragana(old_rd):
                    convert_map[(src["base"], old_rd)] = new_rd
                else:
                    mismatched_len.append({"id": rid, "base": src["base"], "old": old_rd, "new": new_rd})
            elif status == "error_reading":
                flagged_errors.append({
                    "id": rid,
                    "base": src["base"],
                    "old": src["reading"],
                    "suggested": obj.get("new_reading"),
                    "songs": src.get("songs"),
                    "example": src.get("example"),
                    "note": obj.get("note", ""),
                })

    missing = [k for k in expected if k not in seen]
    converted_occ = 0
    touched_songs: list[str] = []

    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
    for m in manifest:
        sid = m["song_id"]
        diag_file = job_dir / "align_diag" / f"{sid}_diag.json"
        if not diag_file.is_file():
            continue
        diag = json.loads(diag_file.read_text(encoding="utf-8"))
        if diag.get("metrics", {}).get("non_japanese"):
            continue
        ttml_path = lyrics_archive / diag["archive_path"]
        if not ttml_path.is_file():
            continue
        root = ET.parse(ttml_path).getroot()
        changed = False
        for ch in root.iter(f"{{{_TTML_NS}}}span"):
            if ch.get(f"{{{_TTS_NS}}}ruby") != "container":
                continue
            base = "".join(s.text or "" for s in ch.iter(f"{{{_TTML_NS}}}span") if s.get(f"{{{_TTS_NS}}}ruby") == "base")
            rt = "".join(s.text or "" for s in ch.iter(f"{{{_TTML_NS}}}span") if s.get(f"{{{_TTS_NS}}}ruby") == "text")
            clean_base = base.strip("()（）「」『』")
            new_rd = convert_map.get((base, rt)) or convert_map.get((clean_base, rt))
            if new_rd and new_rd != rt:
                if convert_ruby_container_reading(ch, new_rd):
                    converted_occ += 1
                    changed = True
        if changed:
            ttml_path.write_text(ET.tostring(root, encoding="unicode", xml_declaration=False) + "\n", encoding="utf-8")
            touched_songs.append(sid)

    report = {
        "expected_ids": len(expected),
        "seen_ids": len(seen),
        "missing_ids": missing,
        "katakana_pairs": len(convert_map),
        "converted_occurrences": converted_occ,
        "touched_songs": touched_songs,
        "mismatched_length": mismatched_len,
        "flagged_errors": flagged_errors,
    }
    (gk_dir / "apply_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Filter non-standard gikun pairs for katakana conversion and apply losslessly")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Scan non-JmdictFurigana gikun pairs and pack for Neon")
    p_pack.add_argument("--job-dir", required=True)
    p_pack.add_argument("--lyrics-archive", required=True)
    p_pack.add_argument("--jmdict-gz", required=True)
    p_pack.add_argument("--upload", action="store_true")

    p_app = sub.add_parser("apply", help="Pull Neon katakana classifications and apply 1-to-1 in-place")
    p_app.add_argument("--job-dir", required=True)
    p_app.add_argument("--lyrics-archive", required=True)
    p_app.add_argument("--skip-download", action="store_true")

    a = ap.parse_args()
    if a.cmd == "pack":
        res = package_gikun_katakana(
            job_dir=Path(a.job_dir).resolve(),
            lyrics_archive=Path(a.lyrics_archive).resolve(),
            jmdict_gz=Path(a.jmdict_gz).resolve(),
            upload=a.upload,
        )
    else:
        res = apply_katakana_gikun(
            job_dir=Path(a.job_dir).resolve(),
            lyrics_archive=Path(a.lyrics_archive).resolve(),
            skip_download=a.skip_download,
        )
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
