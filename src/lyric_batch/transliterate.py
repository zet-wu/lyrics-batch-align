"""Add timed romanization to a copy of a hand-timed TTML document."""
import argparse
import json
import re
from pathlib import Path
import xml.etree.ElementTree as ET

from .languages import load_profiles, pronunciation, to_ascii_26_roman
from .line_split import _XML_LANG, _XML_ID, _parse_clock_ms, _serialize_unprefixed_ttml
from .multi_align import TT, ROLE, RUBY, IT


def add_track(xml, language, profiles, replace=False):
    root = ET.fromstring(xml)
    head = root.find(TT+"head")
    if head is None:
        head = ET.Element(TT+"head")
        root.insert(0, head)
    parent = head
    for tag in (TT+"metadata", IT+"iTunesMetadata", IT+"transliterations"):
        found = parent.find(tag)
        parent = ET.SubElement(parent, tag) if found is None else found
    previous = [t for t in parent.findall(IT+"transliteration") if t.get(_XML_LANG) == "x-roman"]
    if previous and not replace:
        raise ValueError("An x-roman track exists. Use --replace-track to update it in the new copy.")
    for t in previous:
        parent.remove(t)
    track = ET.SubElement(parent, IT+"transliteration", {_XML_LANG: "x-roman"})
    used = {name for el in root.iter() for name in (el.get(_XML_ID), el.get(IT+"key")) if name}
    count = 0
    for index, p in enumerate(root.findall(f".//{TT}body//{TT}p"), 1):
        records = []
        for span in p.findall(TT+"span"):
            if span.get(ROLE) in {"x-bg", "x-translation", "x-roman"}:
                continue
            readings = span.findall(f".//{TT}span[@{RUBY}='text']")
            for rt in readings:
                text = "".join(rt.itertext()).strip()
                if not text:
                    continue
                begin, end = rt.get("begin"), rt.get("end")
                if len(readings) == 1:
                    begin, end = begin or span.get("begin"), end or span.get("end")
                if not begin or not end or _parse_clock_ms(begin) >= _parse_clock_ms(end):
                    raise ValueError(f"Line {index}: reading needs its own time")
                code = span.get(_XML_LANG) or p.get(_XML_LANG) or language
                if code not in profiles and code != language:
                    code = {"zh-Hans": "zh", "zh-Hant": "zh", "yue-Hant": "yue",
                            "yue-Hans": "yue", "nan": language, "art": "conlang"}.get(code, code)
                records.append((text, code, begin, end))
        if not records:
            continue
        kana = [bool(re.fullmatch(r"[ぁ-ヿー]+", r[0])) for r in records]
        roman = []
        if any(kana):
            from lazulite.alignment.japanese.profile import JaHepburnProfile
            values = [r[0] if flag else "" for r, flag in zip(records, kana)]
            roman = JaHepburnProfile().unit_texts(values, ["ja"] * len(values), [[]] * len(values))
        parts = []
        for i, (text, code, begin, end) in enumerate(records):
            value = to_ascii_26_roman(roman[i]) if kana[i] else pronunciation(text, code, profiles)["roman"]
            if value:
                parts.append((begin, end, value))
            elif text in {"ー", "〜", "～"} and parts:
                parts[-1] = (parts[-1][0], end, parts[-1][2])
            else:
                raise ValueError(f"Line {index}: provide an explicit romanization for {text}")
        key = p.get(IT+"key") or p.get(_XML_ID)
        if not key:
            key = f"line-{index}"
            while key in used:
                key += "-new"
            used.add(key)
            p.set(_XML_ID, key)
        row = ET.SubElement(track, IT+"text", {"for": key})
        for j, (a, b, value) in enumerate(parts):
            ET.SubElement(row, TT+"span", {"begin": a, "end": b}).text = value + (" " if j+1 < len(parts) else "")
            count += 1
    if not count:
        raise ValueError("No timed main-vocal ruby readings")
    return _serialize_unprefixed_ttml(root), count


def main(argv=None):
    parser = argparse.ArgumentParser(prog="lyric-batch transliterate")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--language", required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--replace-track", action="store_true")
    args = parser.parse_args(argv)
    try:
        from server.publish import validate_output_ttml
    except ModuleNotFoundError as exc:
        raise SystemExit("Use the Studio environment to validate the new TTML. See the multilingual guide.") from exc
    profiles = load_profiles(args.config) if args.config else {}
    xml, count = add_track(args.source.read_text(encoding="utf-8-sig"), args.language, profiles, args.replace_track)
    validate_output_ttml(xml, xml=True)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(xml + "\n")
    print(json.dumps({"file": str(args.output), "romanized": count}, ensure_ascii=False))
