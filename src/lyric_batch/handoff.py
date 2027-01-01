"""Local review packets. rclone is only used for explicit transfers."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .review_notes import NOTES_PROMPT, input_name, result_files

DEFAULT_REMOTE_ROOT = "lyric-batch"


def component(value: str) -> str:
    if not re.fullmatch(r"[\w][\w.-]*", value):
        raise ValueError(f"Invalid job or session name: {value!r}")
    return value


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def packets(root: Path):
    listing = root / "sessions.json"
    if not listing.exists():
        return [root]
    return [root / "sessions" / component(x["session"]) for x in read(listing)]


def form_groups(rows, limit, key):
    """Keep repeated occurrences from a song together, even if it exceeds the limit."""
    if limit < 1:
        raise ValueError("chunk size must be positive")
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    chunk = []
    for group in groups.values():
        if chunk and len(chunk) + len(group) > limit:
            yield chunk
            chunk = []
        chunk.extend(group)
    if chunk:
        yield chunk


def write_packet(folder, remote, stage, count, focus="", upload=None, width=15):
    files = sorted((folder / "input").glob("*.txt"))
    (folder / "output").mkdir(exist_ok=True)
    template = (Path(__file__).parent / "prompts" / f"{stage}.md").read_text(encoding="utf-8")
    listing = "\n".join(f"- {p.name}" for p in files)
    template = template.replace("{file_list}", listing).replace("{width}", f"{width:g}")
    if focus:
        template += f"\n## 本批重点\n\n{focus.strip()}\n"
    (folder / "PROMPT.md").write_text(template + NOTES_PROMPT, encoding="utf-8")
    unit = "首" if stage == "clean" else "条"
    name = {"clean": "歌词清洗", "reading-review": "读音复核", "polyphone": "多音字复核", "line-split": "拆行"}[stage]
    start = (
        f"请阅读随附的 PROMPT.md，完成 input 下全部 {len(files)} 个文件的{name}，共 {count} {unit}。"
        "按整首歌分组。支持并允许使用子代理时，让各组独立核查，否则逐组处理。"
        "由你统一核对编号，每完成一个文件就在 output 新建结果并回读。"
        "把详细发现记在 output/notes.md，只回复完成数量、缺件和待听曲号。"
    )
    if upload:
        start = f"本次任务在 Google Drive 的 {remote}/。\n" + start
    (folder / "START.md").write_text(start + "\n", encoding="utf-8")
    save(folder / "packet.json", {
        "stage": stage, "count": count, "remote": remote,
        "inputs": {p.name: digest(p) for p in files},
        "prompt": digest(folder / "PROMPT.md"),
    })
    if upload and files:
        dest = f"{upload}:{remote}"
        for sub in ("input", "output"):
            subprocess.run(["rclone", "mkdir", f"{dest}/{sub}"], check=True)
        remote_files = subprocess.run(["rclone", "lsjson", f"{dest}/output"], capture_output=True,
                                      text=True, check=True)
        if json.loads(remote_files.stdout):
            raise FileExistsError(f"Existing remote output: {dest}/output")
        for path in [*files, folder / "PROMPT.md"]:
            subprocess.run(["rclone", "copyto", "--immutable", str(path),
                            f"{dest}/{path.relative_to(folder).as_posix()}"], check=True)
        subprocess.run(["rclone", "check", str(folder / "input"), f"{dest}/input"], check=True)


def song_id(row):
    return row.get("song_id") or row["id"].split("-")[0]


def package_rows(job, stage, sources, *, sessions, chunk_size, focus, upload, targets, width=15,
                 remote_root=DEFAULT_REMOTE_ROOT):
    """Distribute by song across task types, then by output file within a session."""
    if sessions < 1 or chunk_size < 1:
        raise ValueError("sessions and chunk size must be positive")
    root = job / stage
    if any(root.glob("**/input/*.txt")) or (root / "sessions.json").exists() or any(root.glob("**/output/*")):
        raise FileExistsError(f"Keep the existing review. Move {root} aside before repacking.")
    root.mkdir(exist_ok=True)
    weights = defaultdict(int)
    for _, rows in sources.values():
        for row in rows:
            weights[song_id(row)] += len(json.dumps(row, ensure_ascii=False).encode())
    loads = [0] * max(1, min(sessions, len(weights)))
    owner = {}
    for sid in sorted(weights, key=weights.get, reverse=True):
        which = min(range(len(loads)), key=loads.__getitem__)
        loads[which] += weights[sid]
        owner[sid] = which
    listing = []
    total_files = 0
    save(root / "targets.json", {sid: digest(targets[sid]) for sid in weights if targets[sid].is_file()})
    for i in range(len(loads)):
        folder = root if len(loads) == 1 else root / "sessions" / f"s{i+1}"
        dest = folder / "input"
        dest.mkdir(parents=True, exist_ok=True)
        count = 0
        for prefix, (header, rows) in sources.items():
            group = [r for r in rows if owner[song_id(r)] == i]
            for j, chunk in enumerate(form_groups(group, chunk_size, song_id), 1):
                filename = f"{prefix}-{j:02d}.txt"
                if prefix == "compound-ruby" and len(group) <= chunk_size:
                    filename = "compound-ruby.txt"
                seen = set()
                with (dest / filename).open("x", encoding="utf-8") as f:
                    f.write(header.rstrip() + "\n")
                    for row in chunk:
                        sid = song_id(row)
                        if sid in seen:
                            row = {k: v for k, v in row.items() if k != "prior_notes"}
                        seen.add(sid)
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += len(chunk)
                total_files += 1
        remote = f"{remote_root.strip('/')}/{component(job.name)}/{folder.relative_to(job).as_posix()}"
        write_packet(folder, remote, stage, count, focus, upload, width)
        listing.append({"session": folder.name, "count": count})
    if len(loads) > 1:
        save(root / "sessions.json", listing)
    return total_files


def receive(folder, remote=None):
    """Validate the packet before importing files. Refuse to replace previous replies."""
    packet = folder / "packet.json"
    if packet.exists():
        meta = read(packet)
        actual = {p.name: digest(p) for p in (folder / "input").glob("*.txt")}
        if actual != meta["inputs"] or digest(folder / "PROMPT.md") != meta["prompt"]:
            raise ValueError(f"Review input changed: {folder}")
    output = folder / "output"
    output.mkdir(exist_ok=True)
    if remote:
        from .clean_io import _check_remote_duplicates
        _check_remote_duplicates(remote)
        with TemporaryDirectory(dir=folder) as tmp:
            subprocess.run(["rclone", "copy", "--drive-export-formats", "txt", remote, tmp], check=True)
            for p in Path(tmp).iterdir():
                if p.is_file() and p.suffix in {".txt", ".md"}:
                    dest = output / p.name
                    if dest.exists() and digest(dest) != digest(p):
                        raise ValueError(f"Conflicting replies: {dest}")
                    if not dest.exists():
                        p.rename(dest)
    names = [input_name(p) for p in result_files(output)]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate result files: {output}")


def begin_review(job, stage, remote, archive=None, remote_root=DEFAULT_REMOTE_ROOT):
    root = job / stage
    if not root.is_dir():
        raise FileNotFoundError(root)
    groups = packets(root)
    for folder in groups:
        packet = folder / "packet.json"
        saved_remote = read(packet).get("remote") if packet.is_file() else None
        remote_path = saved_remote or f"{remote_root.strip('/')}/{job.name}/{folder.relative_to(job).as_posix()}"
        source = f"{remote}:{remote_path}/output"
        receive(folder, source if remote else None)
    if (root / "targets.json").exists():
        for sid, expected in read(root / "targets.json").items():
            if archive is None:
                path = job / "cleaned_songs" / f"{sid}.json"
            else:
                path = archive / read(job / "align_diag" / f"{sid}_diag.json")["archive_path"]
            if digest(path) != expected:
                raise ValueError(f"{sid}: target changed since packing. Keep the current edits and review again.")
    return groups


def local_start(folder: Path, remaining: list[str], *, resume: bool) -> str:
    scope = "处理 input/ 的全部文件"
    if resume:
        scope = "本次只补做 input/ 中的 " + "、".join(remaining)
    return (
        f"你负责本地校订，任务目录是「{folder.resolve()}」。先读该目录的 PROMPT.md，{scope}。"
        "允许时请用子代理按整首歌分组核查，每组只读分到的材料。无法分派就逐组处理。"
        "由你核对编号，只在本目录的 output/ 新建缺少的结果并回读，补充 output/notes.md，保留已有内容。"
        "不要执行 pull、apply 或归档。只回复完成数量、缺件和待听曲号，详细发现留在文件里。"
    )


def status(job):
    manifest = read(job / "manifest.json")
    result = {"job": str(job), "songs": len(manifest), "stages": {}}
    if (job / "decisions.json").exists():
        from .multilingual import config_digest
        result["confirmed"] = sorted(sid for sid, record in read(job / "decisions.json").items()
                                     if digest(job / "cleaned_songs" / f"{sid}.json") == record["source_digest"]
                                     and record.get("config_digest") == config_digest(job))
    if (job / "locations.json").exists():
        result["locations"] = read(job / "locations.json")
    for stage in ("clean", "reading-review", "polyphone", "line-split"):
        root = job if stage == "clean" else job / stage
        if not root.exists():
            continue
        report = root / ("verify_report.json" if stage == "clean" else "apply_report.json")
        stage_info = {"report": str(report) if report.exists() else None, "sessions": []}
        for folder in packets(root):
            names = {input_name(p) for p in result_files(folder / "output")}
            pending = [p.name for p in sorted((folder / "input").glob("*.txt")) if p.name not in names]
            session = {"directory": str(folder), "missing_files": pending}
            if pending and not report.exists() and (folder / "PROMPT.md").is_file():
                session["local_start"] = local_start(folder, pending, resume=bool(names))
            if stage == "clean":
                session["missing_files"] = [name.removesuffix(".txt") + "_cleaned.txt" for name in pending]
            stage_info["sessions"].append(session)
        result["stages"][stage] = stage_info
    for key, sub, suffix in (("prepared", "prep", "_snapshot.json"), ("aligned", "align_diag", "_diag.json")):
        result[key] = sum((job / sub / (m["song_id"] + suffix)).is_file() for m in manifest)
    return result
