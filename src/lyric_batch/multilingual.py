"""Build a language-aware sequence of singable units without changing the source text."""
import re
from pathlib import Path

from .handoff import digest, read
from .languages import base_language, load_profiles, pronunciation, xml_language

HAN = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")


def config_digest(job):
    path = job / "languages.toml"
    return digest(path) if path.exists() else None


def is_multilingual(song):
    lang = song.get("language") or "ja"
    return lang != "ja" or any(
        line.get("language", lang) != lang or any(
            r.get("language", lang) != lang
            for r in line.get("ruby") or []
        ) for line in song.get("lines") or []
    )


def overrides(line):
    """Return disjoint ranges. An explicit occurrence counts matches from the left."""
    text = line["text"]
    explicit = {}
    cursor = 0
    for ruby in line.get("ruby") or []:
        surface = ruby.get("surface")
        if not surface or not isinstance(ruby.get("reading"), str) or not ruby["reading"].strip():
            raise ValueError("Provide surface and reading for each override")
        if "occurrence" in ruby:
            n = ruby["occurrence"]
            starts = [m.start() for m in re.finditer(re.escape(surface), text)]
            if type(n) is not int or not 1 <= n <= len(starts):
                raise ValueError(f"Invalid occurrence for {surface}")
            start = starts[n-1]
        else:
            start = text.find(surface, cursor)
        end = start + len(surface)
        if start < 0 or any(start < i + len(r["surface"]) and end > i for i, r in explicit.items()):
            raise ValueError(f"Unknown or overlapping override: {surface}")
        explicit[start] = ruby
        cursor = end
    return explicit


class LanguagePrep:
    def __init__(self, job, dictionary_root=None, english_dictionary=None):
        self.job = Path(job)
        self.config = config_digest(self.job)
        self.profiles = load_profiles(self.job / "languages.toml") if self.config else {}
        self.dictionary_root = dictionary_root
        self.english = english_dictionary
        self.dictionaries = {}

    def dictionary(self, base):
        if not self.dictionary_root:
            return None
        name = {"zh": "zh-pinyin", "yue": "yue-jyutping",
                "nan-teochew": "teochew-jieyang-puj"}.get(base)
        if name and name not in self.dictionaries:
            from server.dictionary_engine import DictionaryIndex
            installed = read(self.dictionary_root / "active.json")["installed"]
            if name not in installed:
                raise ValueError(f"Install {name} in Studio or supply readings directly")
            self.dictionaries[name] = DictionaryIndex(self.dictionary_root / installed[name], installed=True)
        return self.dictionaries.get(name)

    def annotate(self, song, line, number):
        text = line["text"]
        lang = line.get("language", song.get("language") or "ja")
        base = base_language(lang, self.profiles)
        fixed = overrides(line)
        guesses = {}
        table = self.profiles.get(lang, {}).get("readings", {})
        dictionary = self.dictionary(base) if HAN.search(text) else None
        if dictionary:
            for item in dictionary.analyze(text):
                pos = item["base_start"]
                surface, readings = item["base"], item.get("units") or []
                if not text.startswith(surface, pos):
                    raise ValueError(f"Dictionary changed text at line {number}")
                if len(surface) == len(readings):
                    for j, value in enumerate(readings):
                        alternatives = [v[j] for v in item.get("alternatives", []) if len(v) == len(surface)]
                        guesses[pos+j] = value, sorted(set(alternatives) - {value})

        units = []
        i = 0
        while i < len(text):
            rule = fixed.get(i, {})
            code = rule.get("language", lang)
            kind = base_language(code, self.profiles)
            boundary = min((x for x in fixed if x > i), default=len(text))
            word = WORD.match(text, i, boundary)
            choices = []
            parts = None
            if rule:
                surface = rule["surface"]
                value = rule["reading"]
            elif key := max((k for k in table if text.startswith(k, i, boundary)), key=len, default=""):
                surface, value = key, table[key]
            elif i in guesses:
                surface = text[i]
                value, choices = guesses[i]
            elif word:
                surface = word.group()
                value = None
                if kind == "en" and self.english:
                    from lazulite.alignment.japanese.karatimer_english import word_syllables
                    pieces = word_syllables(surface, self.english)
                    if pieces and "".join(p for p, _ in pieces) == surface:
                        parts = [p for p, _ in pieces if p]
            elif text[i].isalnum():
                surface = text[i]
                value = None
                if HAN.fullmatch(surface):
                    raise ValueError(f"Line {number}, character {i+1}: supply a reading for {surface}")
            else:
                i += 1
                continue
            for piece in parts or [surface]:
                info = pronunciation(value or piece, code, self.profiles)
                units.append(dict(surface=piece, start=i, language=code, xml_lang=xml_language(code, self.profiles),
                                  kind=kind, reading=value, roman=info["roman"] if value else "",
                                  model=info["mms_input"], alternatives=choices,
                                  locked=bool(song.get("locked") or line.get("locked") or rule.get("locked"))))
                i += len(piece)
        if not units:
            raise ValueError(f"Line {number}: supply a reading for the sung text")
        if any(u["kind"] == "ja" for u in units):
            from lazulite.alignment.japanese.profile import JaHepburnProfile
            readings = [(u["reading"] or u["surface"]) if u["kind"] == "ja" else "" for u in units]
            roman = JaHepburnProfile().unit_texts(readings, ["ja"] * len(units), [[]] * len(units))
            for unit, value in zip(units, roman):
                if unit["kind"] == "ja" and not unit["roman"]:
                    unit["roman"] = value
        return dict(language=lang, xml_lang=xml_language(lang, self.profiles), text=text, units=units)

    def prepare(self, song, sid, rel, source_digest, album=""):
        lang = song.get("language") or "ja"
        kind = base_language(lang, self.profiles)
        if not song["lines"]:
            raise ValueError("No lyrics")
        lines = [self.annotate(song, row, n) for n, row in enumerate(song["lines"], 1)]
        english = kind in {"en", "conlang"} and all(
            base_language(u["language"], self.profiles) in {"en", "conlang"}
            for line in lines for u in line["units"]
        )
        return dict(song_id=sid, rel_path=rel, source_digest=source_digest, language=lang,
                    config_digest=self.config, xml_lang=xml_language(lang, self.profiles),
                    is_japanese=False, route="english" if english else "mms", lines=lines,
                    album=album, has_bg=any(l.get("bg") or l.get("bg_spans") for l in song["lines"]))
