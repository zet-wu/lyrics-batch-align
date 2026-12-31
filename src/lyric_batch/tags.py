"""Read audio metadata and normalize multi-value artist fields."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

from mutagen import File as MutagenFile

_LRC_TS_RE = re.compile(r"\[\d{1,2}:\d{2}(?:\.\d{1,3})?\]")
_WORD_LRC_RE = re.compile(r"<\d{1,2}:\d{2}(?:\.\d{1,3})?>|\(\d+,\d+\)")
_MULTI_CV_GROUP_RE = re.compile(r"^(.+?)\s*[（(](CV[:：.]\s*)(.+?)[）)]\s*$", re.I)
_PAIR_CV_SPLIT_RE = re.compile(r"(?<=[）)])\s*[×・、]\s*")


@dataclass
class TrackInfo:
    rel_path: str
    folder: str
    filename: str
    vocal_type: str | None
    title: str
    artist_raw: str
    artists_search: list[str]
    artists_suggested: list[str]
    album: str
    duration_s: float | None
    lyricist: list[str]
    composer: list[str]
    arranger: list[str]
    language: list[str]
    lyric_kind: str
    raw_lyrics: str
    sidecar: bool = False


def _decode_list(vals: Any) -> list[str]:
    if not vals:
        return []
    out: list[str] = []
    if isinstance(vals, (str, bytes)):
        vals = [vals]
    for v in vals:
        s = v.decode("utf-8", "ignore") if isinstance(v, (bytes, bytearray)) else str(v)
        s = s.strip()
        if s:
            out.append(s)
    return out


def parse_metadata_artists(art_raw: str) -> list[str]:
    """Derive clean multi-value TTML metadata artists from ©ART.

    Rules:
    - Group names (e.g. 'ツヴァイウィング') stay intact as one value.
    - CV-as-self (e.g. '水樹奈々') stays as one value.
    - Single character song '立花響(CV:悠木碧)' stays as one value.
    - Paired multi-character song 'A×B(CV:X×Y)' splits into ['A(CV:X)', 'B(CV:Y)'].
    - Inline paired format 'A(CV.X)・B(CV.Y)' splits into ['A(CV.X)', 'B(CV.Y)'].
    """
    s = art_raw.strip()
    if not s:
        return []

    # Case 1: 'A(CV.X)・B(CV.Y)' or 'A(CV:X)×B(CV:Y)'
    if _PAIR_CV_SPLIT_RE.search(s):
        parts = [p.strip() for p in _PAIR_CV_SPLIT_RE.split(s) if p.strip()]
        if len(parts) > 1:
            return parts

    # Case 2: 'A×B×C(CV:X×Y×Z)'
    m = _MULTI_CV_GROUP_RE.match(s)
    if m:
        chars_part, cv_prefix, cvs_part = m.group(1).strip(), m.group(2), m.group(3).strip()
        if "×" in chars_part and "×" in cvs_part:
            chars = [c.strip() for c in chars_part.split("×") if c.strip()]
            cvs = [c.strip() for c in cvs_part.split("×") if c.strip()]
            if len(chars) == len(cvs):
                prefix = cv_prefix.strip()
                return [f"{ch}({prefix}{cv})" for ch, cv in zip(chars, cvs)]
        return [s]

    # Case 3: Plain 'A×B' without CV block
    if "×" in s:
        return [p.strip() for p in s.split("×") if p.strip()]

    return [s]


def read_track_info(audio_path: str, music_root: str) -> TrackInfo:
    rel_path = os.path.relpath(audio_path, music_root).replace(os.sep, "/")
    folder = rel_path.split("/")[0] if "/" in rel_path else "."
    filename = os.path.basename(audio_path)

    audio = MutagenFile(audio_path)
    tags = audio.tags if (audio and audio.tags) else {}
    duration_s = round(float(audio.info.length), 2) if (audio and getattr(audio, "info", None)) else None

    def first(*keys: str) -> str:
        for key in keys:
            value = tags.get(key)
            values = _decode_list(getattr(value, "text", value))
            if values:
                return values[0]
        return ""

    vt_list = _decode_list(tags.get("----:com.apple.iTunes:VOCAL_TYPE") or tags.get("vocal_type"))
    vocal_type = vt_list[0] if vt_list else None

    title = first("©nam", "title", "TIT2") or os.path.splitext(filename)[0]
    artist_raw = first("©ART", "artist", "TPE1")
    artists_search = _decode_list(tags.get("----:com.apple.iTunes:ARTISTS"))
    artists_suggested = parse_metadata_artists(artist_raw)
    album = first("©alb", "album", "TALB")

    lyricist = _decode_list(tags.get("----:com.apple.iTunes:LYRICIST"))
    composer = _decode_list(tags.get("\xa9wrt"))
    arranger = _decode_list(tags.get("----:com.apple.iTunes:arranger"))
    language = _decode_list(tags.get("----:com.apple.iTunes:LANGUAGE"))

    raw_lyrics = first("©lyr", "lyrics", "unsyncedlyrics", *(k for k in tags if k.startswith("USLT:")))
    sidecar = os.path.splitext(audio_path)[0] + ".lrc"
    use_sidecar = not raw_lyrics.strip() and os.path.isfile(sidecar)
    if use_sidecar:
        with open(sidecar, encoding="utf-8-sig") as stream:
            raw_lyrics = stream.read()
    has_stpp = "STPP" in tags
    if has_stpp or "<tt " in raw_lyrics or "<tt>" in raw_lyrics:
        lyric_kind = "ttml"
    elif not raw_lyrics.strip():
        lyric_kind = "empty"
    elif _WORD_LRC_RE.search(raw_lyrics):
        lyric_kind = "word_timed_lrc"
    elif _LRC_TS_RE.search(raw_lyrics):
        lyric_kind = "line_lrc"
    else:
        lyric_kind = "plain_text"

    return TrackInfo(
        rel_path=rel_path,
        folder=folder,
        filename=filename,
        vocal_type=vocal_type,
        title=title,
        artist_raw=artist_raw,
        artists_search=artists_search,
        artists_suggested=artists_suggested,
        album=album,
        duration_s=duration_s,
        lyricist=lyricist,
        composer=composer,
        arranger=arranger,
        language=language,
        lyric_kind=lyric_kind,
        raw_lyrics=raw_lyrics,
        sidecar=use_sidecar,
    )
