"""Split compound ruby without changing the selected pronunciation or mora timing."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from functools import lru_cache
import re
import xml.etree.ElementTree as ET

_KANJI = re.compile(r"[一-鿿々]{2,}")
_HIRA = re.compile(r"[ぁ-ゖー]+")
_SMALL = "ぁぃぅぇぉゃゅょゎゕゖー"
_RUBY = "{http://www.w3.org/ns/ttml#styling}ruby"
_ID = "{urn:lazulite:studio:draft}id"

# Preserve inseparable groups within a longer compound, including voiced suffixes.
_PARTS = {
    ("浪漫", "ろうまん"): (("浪", "ろう"), ("漫", "まん")),
    ("十六夜月", "いざよいづき"): (("十六夜", "いざよい"), ("月", "づき")),
    ("黄昏空", "たそがれぞら"): (("黄昏", "たそがれ"), ("空", "ぞら")),
    ("居心地", "いごこち"): (("居", "い"), ("心地", "ごこち")),
    ("猛々", "たけだけ"): (("猛", "たけ"), ("々", "だけ")),
    ("現世", "うつしよ"): (("現", "うつし"), ("世", "よ")),
    ("花弁", "はなびら"): (("花", "はな"), ("弁", "びら")),
    ("一途", "いちず"): (("一", "いち"), ("途", "ず")),
}


@lru_cache(maxsize=1)
def _evidence():
    from server.furigana import load_index

    counts = defaultdict(Counter)
    stems = defaultdict(set)
    for (word, reading), parts in load_index().items():
        for base, rt in parts:
            if len(base) == 1 and _HIRA.fullmatch(rt):
                counts[base][rt] += 1
        # e.g. 色褪せる supplies the exact split of the inflecting stem 色褪.
        tail = re.search(r"[ぁ-ゖ]+$", word)
        if tail and reading.endswith(tail[0]) and parts[-1] == (tail[0], tail[0]):
            stem = word[:tail.start()]
            if _KANJI.fullmatch(stem):
                stems[stem, reading[:-len(tail[0])]].add(parts[:-1])
    return counts, stems


@lru_cache(maxsize=8192)
def compound_parts(base: str, reading: str) -> tuple[tuple[str, str], ...]:
    """Empty means keep together. Exact whole-word entries outrank character guesses."""
    if not _KANJI.fullmatch(base) or not _HIRA.fullmatch(reading):
        return ()
    key = base, reading
    if key in _PARTS:
        return _PARTS[key]
    try:
        from server.furigana import load_index
    except ModuleNotFoundError as exc:
        if exc.name not in {"server", "server.furigana"}:
            raise
        return ()
    exact = load_index().get(key)
    if exact:
        return exact if len(exact) > 1 else ()
    counts, stems = _evidence()
    if key in stems:
        choices = stems[key]
        match = next(iter(choices))
        return match if len(choices) == 1 and len(match) > 1 else ()

    # Keep at most two paths per offset. A second valid path makes the cut ambiguous.
    paths = {0: [()]}
    for ch in base:
        following = defaultdict(list)
        for start, prefixes in paths.items():
            for end in range(start + 1, len(reading) + 1):
                rt = reading[start:end]
                if rt[0] in _SMALL or not counts[ch].get(rt):
                    continue
                for prefix in prefixes:
                    if len(following[end]) < 2:
                        following[end].append(prefix + ((ch, rt),))
        paths = following
    valid = paths.get(len(reading), [])
    if len(valid) != 1 or any(counts[ch][rt] < 2 for ch, rt in valid[0]):
        return ()
    return valid[0]


def split_container(node: ET.Element) -> list[ET.Element]:
    """Only cut between existing timed ruby leaves. Never interpolate a boundary."""
    if node.get(_RUBY) != "container" or len(node) != 2:
        return []
    base, group = node
    if base.get(_RUBY) != "base" or group.get(_RUBY) != "textContainer" or len(base):
        return []
    if not all(x.get(_RUBY) == "text" and x.text and x.get("begin") and x.get("end") for x in group):
        return []
    parts = compound_parts(base.text or "", "".join(x.text for x in group))
    if not parts or any(key.endswith("}id") and key != _ID for key in node.attrib):
        return []
    if any(key.endswith("}id") for el in (base, group) for key in el.attrib):
        return []
    result = []
    i = 0
    for surface, rt in parts:
        start = i
        text = ""
        while i < len(group) and len(text) < len(rt):
            text += group[i].text
            i += 1
        if text != rt:
            return []
        child = deepcopy(node)
        if start and _ID in child.attrib:
            child.set(_ID, f"{node.get(_ID)}:part:{start}")
        child[0].text = surface
        child[1][:] = child[1][start:i]
        child.set("begin", group[start].get("begin"))
        child.set("end", group[i-1].get("end"))
        child.tail = node.tail if i == len(group) else None
        result.append(child)
    return result
