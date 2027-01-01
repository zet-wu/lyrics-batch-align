"""Keep display readings independent of MMS model input."""
import argparse
import json
import re
import unicodedata
import tomllib
from pathlib import Path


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


BUILTIN = {"ja", "yue", "zh", "nan-tw", "nan-teochew", "en", "conlang", "custom"}
SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


def load_profiles(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if set(data) != {"language"} or not isinstance(data["language"], dict):
        raise ValueError("Expected [language.code] in languages.toml")
    profiles = data["language"]
    for lang, spec in profiles.items():
        if not re.fullmatch(r"[a-z][a-z0-9-]*", lang) or not isinstance(spec, dict):
            raise ValueError(f"Invalid language: {lang}")
        if set(spec) - {"base", "mapping", "readings", "inputs", "onsets", "roman", "xml_lang"}:
            raise ValueError(f"{lang}: unknown language option")
        base = spec.get("base", lang)
        if not isinstance(base, str) or base not in BUILTIN:
            raise ValueError(f"{lang}: unknown base language")
        mappings = ("raw", "default", "yale_like") if base == "yue" else ("raw", "default")
        if spec.get("mapping", "default") not in mappings:
            raise ValueError(f"{lang}: choose mapping from {', '.join(mappings)}")
        if "xml_lang" in spec and (not isinstance(spec["xml_lang"], str) or not re.fullmatch(r"[A-Za-z]+(?:-[A-Za-z0-9]+)*", spec["xml_lang"])):
            raise ValueError(f"{lang}: invalid xml_lang")
        for name in ("readings", "inputs", "onsets", "roman"):
            table = spec.get(name, {})
            if not isinstance(table, dict) or not all(
                k.strip() and isinstance(v, str) and v.strip() and
                (name != "roman" or re.fullmatch("[a-z]+(?: [a-z]+)*", v)) for k, v in table.items()
            ):
                raise ValueError(f"{lang}: invalid {name} table")
    return profiles


def base_language(lang, profiles):
    if not isinstance(lang, str):
        raise ValueError("Language must be a string")
    base = profiles.get(lang, {}).get("base", "yue" if lang == "yue-ja" else lang)
    if base not in BUILTIN:
        raise ValueError(f"Unknown language {lang}. Define it in languages.toml")
    return base


def xml_language(lang, profiles):
    base = base_language(lang, profiles)
    return profiles.get(lang, {}).get("xml_lang", {
        "nan-tw": "nan", "nan-teochew": "nan", "conlang": "art", "custom": "und",
    }.get(base, base))


def segmental(reading, lang):
    # Mandarin ü and ê, Taiwanese nasalization and vowel quality are not tones.
    value = unicodedata.normalize("NFD", reading.lower().translate(SUPERSCRIPTS))
    if lang not in {"zh", "yue", "nan-tw", "nan-teochew"}:
        return reading
    marks = "\u0300\u0301\u0304\u030c"
    if lang in {"nan-tw", "nan-teochew"}:
        marks += "\u0302\u030d\u0306"
    value = "".join(c for c in value if c not in marks and not c.isdigit())
    return unicodedata.normalize("NFC", value)


def pronunciation(reading: str, lang: str, profiles=None) -> dict:
    profiles = profiles or {}
    base = base_language(lang, profiles)
    spec = profiles.get(lang, {})
    plain = segmental(reading, base)
    ascii_reading = plain.replace("ü", "v") if base == "zh" else reading
    roman = spec.get("roman", {}).get(reading, to_ascii_26_roman(ascii_reading))
    model = reading if spec.get("mapping") == "raw" else remap_for_mms(reading, base)
    # Apply only one rule. A syllabic nasal such as ng5 has no following vowel.
    onsets = spec.get("onsets", {})
    prefix = max((k for k in onsets if model.startswith(k) and model[len(k):len(k)+1].isalpha()),
                 key=len, default="")
    if prefix:
        model = onsets[prefix] + model[len(prefix):]
    return {"ruby": reading, "roman": roman, "mms_input": spec.get("inputs", {}).get(reading, model)}


def review_change(current, proposed, lang, *, locked=False, profiles=None):
    if locked or current == proposed:
        return "keep"
    base = base_language(lang, profiles or {})

    def key(value):
        model = pronunciation(value, lang, profiles)["mms_input"]
        return segmental(value, base), segmental(model, base)

    return "update_display" if key(current) == key(proposed) else "realign"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Preview Ruby, romanization and MMS_FA input")
    parser.add_argument("lang")
    parser.add_argument("readings", nargs="+")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    profiles = load_profiles(args.config) if args.config else {}
    print(json.dumps([pronunciation(r, args.lang, profiles) for r in args.readings], ensure_ascii=False, indent=2))
