"""Keep display readings independent of MMS model input."""
import argparse
import json
import re
import unicodedata


def strip_diacritics(s: str) -> str:
    nfd = unicodedata.normalize("NFD", s.lower())
    return "".join(c for c in nfd if not unicodedata.category(c).startswith("M"))


def to_ascii_26_roman(reading: str) -> str:
    s = unicodedata.normalize("NFD", reading.strip()).replace("\u0358", "o").replace("ⁿ", "nn")
    plain = strip_diacritics(s)
    plain = re.sub(r"[^a-z\s]", "", plain)
    return re.sub(r"\s+", " ", plain).strip()


def remap_for_mms(reading: str, lang: str) -> str:
    """Internal phonetic remapping for MMS_FA decoding only (Ruby and x-roman stay untouched)."""
    s = reading.strip()
    if not s:
        return s
    # For Mandarin (zh), keep Pinyin as-is (uroman + strip_tone_digits)
    if lang not in ("yue", "nan-tw"):
        return s
    # For Taiwanese Hokkien (nan-tw): only rewrite onset ng + vowel -> n + vowel
    if lang == "nan-tw":
        plain = re.sub(r"[^a-z]", "", strip_diacritics(s))
        if re.match(r"^ng[aeiouy]", plain):
            m = re.match(r"^(\s*)(ng)(.+)$", s, re.I)
            if m:
                return f"{m.group(1)}n{m.group(3)}"
        return s
    # For Cantonese / Yue / Yue-opera: apply yale_like mapping on Jyutping syllables
    m = re.match(r"^([a-zA-Z]+)([1-6]?)$", s)
    if not m:
        return s
    body, tone = m.group(1).lower(), m.group(2)
    if re.match(r"^ng[aeiouy]", body):
        body = "n" + body[2:]
    if body.startswith("jyu"):
        body = "yu" + body[3:]
    elif body.startswith("j"):
        body = "y" + body[1:]
    elif body.startswith("c"):
        body = "ch" + body[1:]
    elif body.startswith("z"):
        body = "j" + body[1:]
    body = body.replace("aa", "a").replace("eo", "eu").replace("oe", "eu")
    return body + tone


def pronunciation(reading: str, lang: str) -> dict:
    return {
        "ruby": reading,
        "roman": to_ascii_26_roman(reading),
        "mms_input": remap_for_mms(reading, lang),
    }


def review_change(current, proposed, lang, *, locked=False):
    """Only reuse times if the tone-stripped alignment input is identical."""
    if locked or current == proposed:
        return "keep"
    before, after = (pronunciation(r, lang) for r in (current, proposed))
    def alignment_text(item):
        return re.sub("[0-9]", "", strip_diacritics(item["mms_input"]))
    if (alignment_text(before) == alignment_text(after) and before["roman"] == after["roman"]):
        return "update_display"
    return "realign"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Preview Ruby, romanization and MMS_FA input")
    parser.add_argument("lang", choices=["yue", "zh", "nan-tw", "nan-teochew"])
    parser.add_argument("readings", nargs="+")
    args = parser.parse_args(argv)
    print(json.dumps([pronunciation(r, args.lang) for r in args.readings], ensure_ascii=False, indent=2))
