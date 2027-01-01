"""Read-only quality review of job diagnostics or an archived library index."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from .handoff import component, digest, read, save
from .line_split import _ms_to_clock
from .multilingual import config_digest
from .quality import STATUS

# Ordered by the next action, with missing or stale drafts first.
LABELS = {
    "pending": ("未分级", None, "补齐诊断或重新打轴"),
    "T3": ("T3", None, "先查版本、重叠声部和整段错轴"),
    "T2_anomaly": ("T2 局部待核", "C", "检查挤压、漂移和极短音节"),
    "T2_bg": ("T2 伴唱待核", "C", "核对主唱和伴唱"),
    "T1": ("T1", "B", "试听局部疑点"),
    "T0": ("T0", "B", "抽查首尾和段落转换"),
    "A": ("AI 精制", "A", "按需抽查"),
    "S": ("人工精校", "S", "按需抽查"),
}
BY_STATUS = {v: k for k, v in STATUS.items()} | {"human_done": "S", "gpt_no_review": "A"}


def clock(value):
    if value is None:
        return None
    t = _ms_to_clock(value)
    return t if t.count(":") == 2 else "00:" + t


def japanese_words(prep):
    draft = prep.get("snapshot", {}).get("lyrics", {}).get("draftTtml")
    if not draft:
        return {}
    words = {}
    for i, line in enumerate(ET.fromstring(draft).findall(".//{*}p"), 1):
        for j, span in enumerate(line.findall("{*}span"), 1):
            base = span.find("{*}span[@{http://www.w3.org/ns/ttml#styling}ruby='base']")
            text = base.text if base is not None else span.text
            for obj in span.iter():
                oid = obj.get("{urn:lazulite:studio:draft}id")
                if oid:
                    words[oid] = (i, j, text)
    return words


def findings(diag, prep, mapping):
    m = diag["metrics"]
    times = diag.get("times", {})
    sid = diag["song_id"]
    lines = prep.get("lines", [])
    words = japanese_words(prep)

    def point(reason, line, word=None, ms=None, text=None):
        if word and 0 < line <= len(lines) and word <= len(lines[line-1]["units"]):
            text = lines[line-1]["units"][word-1]["surface"]
        return dict(reason=reason, line=line, word=word, text=text, time=clock(ms),
                    split_lines=mapping.get(f"{sid}-L{line}"))

    for line in m.get("collapsed_lines", []):
        yield point("整行挤压", line, ms=m.get("collapsed_starts", {}).get(str(line), times.get(f"L{line}W1", [None])[0]))
    for drift in m.get("line_drift", []):
        i = drift["line"]
        yield point("偏离原轴", i, ms=drift.get("begin_ms", times.get(f"L{i}W1", [None])[0]))
    background = m.get("background_lines")
    if background is None and m.get("has_bg"):
        background = [dict(line=i) for i, src in enumerate(prep.get("source_lines", {}).values(), 1)
                      if src.get("bg") or src.get("background_ids")]
    for row in background or []:
        yield point("核对伴唱", row["line"], ms=row.get("begin_ms"))
    for key, label in (("interpolated", "插值补时"), ("short_units", "不足 25 毫秒"),
                       ("disagreement", "模型分歧超过 300 毫秒"),
                       ("source_disagreement", "人声分歧超过 300 毫秒"),
                       ("incomplete_comparison", "缺少对照")):
        for uid in m.get(key, []):
            i, j = map(int, re.fullmatch(r"L(\d+)W(\d+)", uid).groups())
            yield point(label, i, j, times[uid][0])
    candidates = []
    for item in diag.get("review", []):
        line = re.fullmatch(r"line-(\d+)", item.get("line_id") or "")
        if line:
            values = [v for v in (item.get("candidates_ms") or {}).values() if isinstance(v, list) and len(v)==2]
            spread = max((max(x)-min(x) for x in zip(*values)), default=0)
            if spread > 150 or any("unresolved" in r or "forced_1ms" in r for r in item.get("reasons", [])):
                i, j, text = words.get(item.get("object_id"), (int(line[1]), None, None))
                label = f"模型分歧 {spread} 毫秒" if spread > 150 else "对齐缺口"
                candidates.append((spread, point(label, i, j, (item.get("final_ms") or [None])[0], text)))
    for _, item in sorted(candidates, key=lambda pair: -pair[0]):
        yield item


def job_rows(job):
    base = job / "align_diag"
    line_map = job / "line-split/line_map.json"
    mapping = read(line_map) if line_map.exists() else {}
    for entry in read(job / "manifest.json"):
        sid = component(entry["song_id"])
        path = base / f"{sid}_diag.json"
        review = base / f"{sid}_review.json"
        pending = read(review).get("unresolved") if review.exists() else None
        diag = read(path) if path.is_file() else {}
        clean = job / "cleaned_songs" / f"{sid}.json"
        reason = None
        if pending:
            reason = f"尚有 {len(pending)} 处缺少时间"
        elif not diag:
            reason = "缺少歌词" if clean.is_file() and read(clean).get("status") == "not_found" else "尚无对齐诊断"
        elif diag.get("source_digest") and (not clean.exists() or digest(clean) != diag["source_digest"]):
            reason = "校订稿已变化"
        elif "config_digest" in diag and diag["config_digest"] != config_digest(job):
            reason = "读音配置已变化"
        elif "config_digest" in diag and not diag["metrics"].get("grade_reasons"):
            reason = "旧版多语言诊断缺少分级依据，请重新打轴"
        points = []
        if reason:
            diag = {"metrics": {"grade_reasons": [reason]}}
        else:
            prep = job / "prep" / f"{sid}_snapshot.json"
            detail = read(prep) if prep.is_file() else {}
            if detail.get("source_digest") != diag.get("source_digest"):
                detail = {}
            points = list(findings(diag, detail, mapping))
        yield sid, entry.get("title") or entry.get("rel_path") or sid, diag, points


def build(rows):
    songs = []
    for sid, title, diag, points in rows:
        key = BY_STATUS.get(diag.get("status"), "pending")
        label, grade, action = LABELS[key]
        metrics = diag.get("metrics") or {}
        reasons = metrics.get("grade_reasons") or []
        if not reasons:
            labels = {"total_units": "单元数", "gt300_ms": "分歧超过 300 毫秒",
                      "lrc_drift_lines": "漂移行数", "exported_lt25": "不足 25 毫秒",
                      "collapsed_lines": "挤压行号"}
            reasons = [f"{label} {metrics[k]}" for k, label in labels.items() if metrics.get(k)]
        songs.append(dict(id=sid, title=title, category=key, label=label, site_grade=grade,
                          tier_final=key[:2] if key.startswith("T") else None,
                          status=diag.get("status"), action=action, reasons=reasons, findings=points))
    songs.sort(key=lambda s: (list(LABELS).index(s["category"]), -len(s["findings"])))
    counts = Counter(s["category"] for s in songs)
    return {"total": len(songs), "summary": {k: dict(count=counts[k], percent=round(
        100 * counts[k] / max(1, len(songs)), 2)) for k in LABELS if counts[k]}, "songs": songs}


def markdown(report):
    out = ["# Lazulite Lyrics Batch Align · 质量报告", "",
           f"共 {report['total']} 首，按复核优先级排列。自动诊断以打轴时的稿件为准。", "",
           "| 分级 | 首数 | 占比 |", "| --- | ---: | ---: |"]
    for key, item in report["summary"].items():
        out.append(f"| {LABELS[key][0]} | {item['count']} | {item['percent']}% |")
    for song in report["songs"]:
        title = str(song["title"]).replace("\n", " ")
        out.extend(["", f"## {song['site_grade'] or '—'} · {song['label']} · {song['id']} · {title}", "", song["action"] + "。"])
        if song["reasons"]:
            out.append("。".join(song["reasons"]) + "。")
        for p in song["findings"][:5]:
            where = f"第 {p['line']} 行"
            if p["word"]:
                where += f"第 {p['word']} 个单元"
            if p["text"]:
                where += f"「{p['text']}」"
            if p["split_lines"]:
                where += "（拆行后第 " + "、".join(map(str,p["split_lines"])) + " 行）"
            out.append(f"- {p['time'] or ''} {where}，{p['reason']}")
        if len(song["findings"]) > 5:
            out.append(f"另有 {len(song['findings'])-5} 项，详见 JSON 报告。")
    return "\n".join(out) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="lyric-batch report")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--job-dir", type=Path)
    group.add_argument("--index", type=Path, help="Library index.json with archived grades")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args(argv)
    if args.index:
        tracks = read(args.index)["tracks"]
        report = build((path, row.get("title") or path, row, [])
                       for path, row in tracks.items() if row.get("status") in BY_STATUS)
    else:
        report = build(job_rows(args.job_dir))
    out = args.out_dir or args.job_dir or Path.cwd()
    if args.index and args.index.resolve() == (out / "quality.json").resolve():
        raise ValueError("Choose a different output directory to preserve the source index")
    out.mkdir(parents=True, exist_ok=True)
    save(out / "quality.json", report)
    (out / "quality.md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps(dict(total=report["total"], summary=report["summary"], directory=str(out))))
