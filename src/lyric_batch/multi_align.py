"""Decode prepared multilingual units and preserve the correspondence with visible text."""
from pathlib import Path
from statistics import median
import xml.etree.ElementTree as ET

from .quality import grade, multilingual_metrics
from .handoff import digest, read, save
from .line_split import (_parse_clock_ms, _TTML_NS, _TTM_NS, _ITUNES_NS, _TTS_NS, _XML_ID, _XML_LANG,
                         _ms_to_clock, _serialize_unprefixed_ttml)
from .multilingual import config_digest
from .ttml_builder import build_initial_ttml

TT = "{" + _TTML_NS + "}"
ROLE = "{" + _TTM_NS + "}role"
RUBY = "{" + _TTS_NS + "}ruby"
IT = "{" + _ITUNES_NS + "}"


def sequence(prep):
    for line, row in enumerate(prep["lines"], 1):
        for word, unit in enumerate(row["units"], 1):
            yield f"L{line}W{word}", line, unit


def decode(prep, model, acoustic, prepared, audio):
    from lazulite.alignment.japanese.run import JapaneseConfig, decode_japanese, finalize_japanese
    from lazulite.models.japanese import JapaneseAlignmentRequest, JapaneseLine, JapaneseUnit
    from server.alignment_postprocessing import object_timings

    mms = model == "mms"
    lines = []
    mapping = []
    for li, line in enumerate(prep["lines"], 1):
        units = []
        for wi, u in enumerate(line["units"], 1):
            uid = f"L{li}W{wi}"
            start = u["start"]
            code = u["kind"] if u["kind"] in {"ja", "en"} else "latin"
            units.append(JapaneseUnit(uid, (start, start + len(u["surface"])),
                                      u["model"] if mms else u["reading"] or u["surface"],
                                      code, "ruby" if u["reading"] else "body"))
            mapping.append({"unit_id": uid, "object_id": uid, "line": li})
        lines.append(JapaneseLine(f"L{li}", line["text"], tuple(units)))
    cfg = JapaneseConfig(latin_normalize=True, strip_tone_digits=mms, completion=True)
    dec = decode_japanese(acoustic, JapaneseAlignmentRequest(tuple(lines)), config=cfg, prepared=prepared)
    result = finalize_japanese(dec, completion=True)
    return object_timings(result, mapping, audio, smart_extend=mms, segments=prepared.segments, notes=None)


def fuse(prep, models):
    """Use integer milliseconds throughout export. Estimate only bounded, short gaps."""
    times = {}
    missing, estimated, spread, incomplete = [], [], [], []
    gt150 = 0
    for key, _, _ in sequence(prep):
        candidates = []
        for model in models:
            t = model.get(key)
            if t and t.get("start") and t.get("end"):
                a, b = (round(t[k]["time"] * 1000) for k in ("start", "end"))
                if 0 <= a < b:
                    candidates.append((a, b))
        if len(candidates) < len(models):
            incomplete.append(key)
        if not candidates:
            missing.append(key)
            continue
        delta = max(max(v) - min(v) for v in zip(*candidates))
        gt150 += delta > 150
        if delta > 300:
            spread.append(key)
        times[key] = [round(median(v)) for v in zip(*candidates)]
    for li, line in enumerate(prep["lines"], 1):
        keys = [f"L{li}W{i}" for i in range(1, len(line["units"])+1)]
        last = None
        for i, key in enumerate(keys):
            if key not in times:
                continue
            if last is not None:
                prev = times[keys[last]]
                current = times[key]
                count = i - last - 1
                gap = current[0] - prev[1]
                if count and 25 * count <= gap <= 500 * count:
                    for j in range(count):
                        mid = keys[last+1+j]
                        times[mid] = [prev[1] + gap * n // count for n in (j, j+1)]
                        estimated.append(mid)
                if gap < 0:
                    prev[1] = current[0]
                    if prev[1] <= prev[0]:
                        raise ValueError(f"{key}: incompatible timing order, check vocals")
            last = i
    return times, dict(missing=missing, gt150_ms=gt150, incomplete_comparison=incomplete, interpolated=estimated, disagreement=spread,
                       unresolved=[k for k in missing if k not in times])


def render(prep, song, times):
    root = ET.fromstring(build_initial_ttml(dict(song, opening={}), album=prep["album"], language=prep["xml_lang"]))
    paragraphs = root.findall(f".//{TT}body//{TT}p")
    track = None
    for i, (p, row, original) in enumerate(zip(paragraphs, prep["lines"], song["lines"], strict=True), 1):
        key = f"line-{i}"
        start, end = times[f"L{i}W1"][0], times[f"L{i}W{len(row['units'])}"][1]
        p.attrib.update({_XML_ID: key, IT+"key": key, _XML_LANG: row["xml_lang"],
                         "begin": _ms_to_clock(start), "end": _ms_to_clock(end)})
        p.text = None
        extras = list(p)
        for child in extras:
            p.remove(child)
        parent = p
        if original.get("bg"):
            parent = next(child for child in extras if child.get(ROLE) == "x-bg")
            parent.text = None
        pos = 0
        roman = []
        for j, u in enumerate(row["units"], 1):
            if pos < u["start"]:
                ET.SubElement(parent, TT+"span").text = row["text"][pos:u["start"]]
            pos = u["start"] + len(u["surface"])
            a, b = times[f"L{i}W{j}"]
            bounds = {"begin": _ms_to_clock(a), "end": _ms_to_clock(b)}
            span = ET.SubElement(parent, TT+"span", bounds)
            if u["xml_lang"] != row["xml_lang"]:
                span.set(_XML_LANG, u["xml_lang"])
            if u["reading"]:
                span.set(RUBY, "container")
                ET.SubElement(span, TT+"span", {RUBY: "base"}).text = u["surface"]
                rt = ET.SubElement(span, TT+"span", {RUBY: "textContainer"})
                ET.SubElement(rt, TT+"span", {RUBY: "text", **bounds}).text = u["reading"]
            else:
                span.text = u["surface"]
            if u["roman"]:
                roman.append((bounds, u["roman"]))
        if pos < len(row["text"]):
            ET.SubElement(parent, TT+"span").text = row["text"][pos:]
        p.extend(extras)
        if roman:
            if track is None:
                meta = root.find(f"{TT}head/{TT}metadata")
                container = ET.SubElement(meta, IT+"iTunesMetadata")
                group = ET.SubElement(container, IT+"transliterations")
                track = ET.SubElement(group, IT+"transliteration", {_XML_LANG: "x-roman"})
            text = ET.SubElement(track, IT+"text", {"for": key})
            for j, (bounds, value) in enumerate(roman):
                ET.SubElement(text, TT+"span", bounds).text = value + (" " if j < len(roman)-1 else "")
    return _serialize_unprefixed_ttml(root)


def save_draft(job, prep, times, metrics):
    from server.publish import validate_output_ttml
    sid = prep["song_id"]
    clean = job / "cleaned_songs" / f"{sid}.json"
    if prep["source_digest"] != digest(clean) or prep["config_digest"] != config_digest(job):
        raise ValueError(f"{sid}: lyrics or language rules changed, run prep --force")
    rel = Path(prep["rel_path"]).with_suffix(".ttml")
    stage = job / "archive_stage"
    dest = stage / rel
    if rel.is_absolute() or not dest.resolve().is_relative_to(stage.resolve()):
        raise ValueError(f"Invalid destination: {rel}")
    multilingual_metrics(prep, times, metrics)
    tier, status, metrics["grade_reasons"] = grade(metrics)
    song = read(clean)
    metrics["background_lines"] = [
        dict(line=i, begin_ms=times[f"L{i}W1"][0])
        for i, line in enumerate(song["lines"], 1) if line.get("bg") or line.get("bg_spans")
    ]
    xml = render(prep, song, times)
    validate_output_ttml(xml, xml=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".ttml.tmp")
    tmp.write_text(xml, encoding="utf-8")
    tmp.replace(dest)
    diag = dict(song_id=sid, source_digest=prep["source_digest"], config_digest=prep["config_digest"],
                language=prep["language"], archive_path=rel.as_posix(), metrics=metrics, times=times,
                draft_digest=digest(dest), tier_final=tier, status=status)
    save(job / "align_diag" / f"{sid}_diag.json", diag)
    return diag



def demucs_stems(job, args, ids, target):
    from lazulite.audio.io import decode_audio
    from lazulite.audio.separation import DemucsConfig, DemucsSeparator
    from .demucs_rescue import _save_stem_and_segments
    target.mkdir(parents=True, exist_ok=True)
    separator = DemucsSeparator(DemucsConfig(model_name="htdemucs", device=args.device,
                                             model_repo=str(args.demucs_dir)))
    try:
        for entry in read(job / "manifest.json"):
            sid = entry["song_id"]
            if sid not in ids or ((target / f"{sid}.flac").exists() and (target / f"{sid}_segments.json").exists()):
                continue
            audio = decode_audio(args.music_source / entry["rel_path"], sample_rate=44100, channels=2)
            stem = separator.separate(audio)
            _save_stem_and_segments(target, sid, stem.samples, stem.sample_rate, audio.duration)
    finally:
        separator.close()


def line_drift(song, times):
    offsets = {}
    for i, line in enumerate(song["lines"], 1):
        boundary = times.get(f"L{i}W1")
        if line.get("time") and boundary:
            offsets[i] = boundary[0] - _parse_clock_ms(line["time"])
    baseline = median(offsets.values()) if len(offsets) > 2 else 0
    return [{"line": i, "offset_ms": value} for i, value in offsets.items() if abs(value - baseline) >= 2500]


def produce_group(job, args, ids, route):
    from .gpu_batch import DEFAULT_MODELS, stage2_align_models
    models = [("mms", "MMS_FA")]
    if route == "english":
        models.extend(DEFAULT_MODELS[:2])
    bs = "bs_mono16" if args.bs_input == "mono16" else "bs"
    sources = {bs: job / ("vocals_mono16" if bs == "bs_mono16" else "vocals_cache")}
    if args.demucs_dir:
        sources["demucs"] = job / "demucs" / "vocals_cache"
        demucs_stems(job, args, ids, sources["demucs"])
    for label, vocals in sources.items():
        stage2_align_models(job, args.models_root, ids, args.device, vocals_cache_dir=vocals, force=True,
                            acoustic_cache_dir=job / "acoustics" / label, models=models,
                            prediction_dir=job / "preds" / label)
    reports = {}
    for sid in ids:
        prep = read(job / "prep" / f"{sid}_snapshot.json")
        results = {}
        lengths = {}
        for label, vocals in sources.items():
            raw = [read(job / "preds" / label / model / f"{sid}.json")["timings"] for model, _ in models]
            segments = read(vocals / f"{sid}_segments.json")["segments"]
            lengths[label] = sum(s["endMs"] - s["beginMs"] for s in segments)
            results[label] = fuse(prep, raw)
        song = read(job / "cleaned_songs" / f"{sid}.json")
        for times, metrics in results.values():
            metrics["line_drift"] = line_drift(song, times)

        def rank(label):
            stats = results[label][1]
            return (len(stats["unresolved"]), len(stats["missing"]),
                    lengths[label] < .7 * max(lengths.values()), len(stats["line_drift"]), len(stats["disagreement"]))

        chosen = min(sources, key=rank)
        times, metrics = results[chosen]
        metrics.update(non_japanese=True, route=route, vocal_source=chosen, vocal_ms=lengths,
                       short_units=[k for k, (a, b) in times.items() if b - a < 25])
        if "demucs" in results:
            a, b = results[bs][0], results["demucs"][0]
            if route == "mms":
                metrics["incomplete_comparison"] = sorted(set(results[bs][1]["missing"]) |
                                                          set(results["demucs"][1]["missing"]))
            differences = {k: max(abs(x-y) for x, y in zip(a[k], b[k])) for k in a.keys() & b.keys()}
            if route == "mms":
                metrics["gt150_ms"] = sum(ms > 150 for ms in differences.values())
            metrics["source_disagreement"] = sorted(
                (k for k, ms in differences.items() if ms > 300), key=lambda k: (-differences[k], k))
        if not metrics["unresolved"]:
            diag = save_draft(job, prep, times, metrics)
            reports[sid] = dict(metrics, tier_final=diag["tier_final"], status=diag["status"])
        else:
            reports[sid] = metrics
        save(job / "align_diag" / f"{sid}_review.json", metrics)
    failed = [sid for sid in ids if reports[sid]["unresolved"]]
    if failed:
        raise ValueError(f"Missing times, check align_diag/*_review.json: {failed}")
    return {"exported": len(ids), "route": route, "reports": reports}
