"""Convert Helium cleaned song JSON into AMLL-compatible initial TTML for Studio import."""
from __future__ import annotations

import html
import re
from typing import Any

_ELLIPSIS_RE = re.compile(r"\.{3,}")
_STRAY_COLON_RE = re.compile(r"(?<=[^\x00-\x7f]):(?=\s)")
_CJK_TO_WEST_RE = re.compile(r"([\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff])([A-Za-z0-9])")
_WEST_TO_CJK_RE = re.compile(r"([A-Za-z0-9])([\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff])")


def _esc(s: str) -> str:
    return html.escape(s, quote=True)


def strip_outer_lrc_brackets(text: str) -> str:
    """Strip one outer full-width 【...】 wrapper when the opening 【 matches the closing 】."""
    s = text.strip()
    while len(s) >= 2 and s[0] == "【" and s[-1] == "】":
        depth = 0
        matched_end = False
        for idx, ch in enumerate(s):
            if ch == "【":
                depth += 1
            elif ch == "】":
                depth -= 1
                if depth == 0:
                    matched_end = idx == len(s) - 1
                    break
        if not matched_end:
            break
        s = s[1:-1].strip()
    return s


def normalize_body_text(text: str) -> str:
    """Normalize half-width '...' to full-width '…', strip stray colons in CJK text,
    and insert a separating space between adjacent CJK and Western characters."""
    s = _ELLIPSIS_RE.sub("…", text)
    s = _STRAY_COLON_RE.sub("", s)
    s = _CJK_TO_WEST_RE.sub(r"\1 \2", s)
    s = _WEST_TO_CJK_RE.sub(r"\1 \2", s)
    return s


def _is_leaked_title_credit_line(text: str, title: str, artists: list[str]) -> bool:
    """Detect leaked LRC first-line headers like 'Title - Artist' or 'Title: Artist'."""
    t = text.strip()
    if not t or not title:
        return False
    norm = lambda s: re.sub(r"[\s\-:：・!?！？?～〜()（）]+", "", s).lower()
    nt = norm(t)
    ntitle = norm(title)
    if not ntitle or ntitle not in nt:
        return False
    if " - " in t or ": " in t or "：" in t:
        return True
    for a in artists:
        na = norm(a)
        if na and na in nt:
            return True
    return False


def _format_lrc_time(ts: str | None) -> str | None:
    if not ts:
        return None
    s = ts.strip()
    m = re.match(r"^(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?$", s)
    if not m:
        return None
    mm = int(m.group(1))
    ss = int(m.group(2))
    frac = (m.group(3) or "0").ljust(3, "0")[:3]
    return f"{mm:02d}:{ss:02d}.{frac}"


def _should_assign_singers(song: dict[str, Any]) -> bool:
    """Only assign ttm:agent when singer attribution is reliable across the song.

    Rule: If many lines in a multi-singer song are uncertain ('all' / empty), omit singers for the whole song.
    """
    lines = [l for l in (song.get("lines") or []) if (l.get("text") or "").strip()]
    if not lines:
        return False
    named_sets = []
    uncertain_lines = 0
    unique_named: set[str] = set()
    for l in lines:
        singers = [str(s).strip() for s in (l.get("singers") or []) if str(s).strip()]
        named = [s for s in singers if s.lower() != "all"]
        if not named:
            uncertain_lines += 1
        else:
            unique_named.update(named)
            named_sets.append(tuple(named))

    if not unique_named:
        return False
    # Solo song with 1 named singer: always assign
    if len(unique_named) == 1 and uncertain_lines == 0:
        return True
    # Multi-singer song: if >25% of lines are 'all'/missing, omit singers for the whole song
    if uncertain_lines / len(lines) > 0.25:
        return False
    return True


def build_initial_ttml(song: dict[str, Any], *, album: str = "", language: str = "ja") -> str:
    """Build clean AMLL TTML from a cleaned song JSON object.

    Note: Helium's ruby list is NOT pre-locked here so that Studio's segmentation and
    Sudachi reading analysis can split regular multi-kanji on-yomi compounds per character
    (e.g. 街(がい)+灯(とう), 不(ふ)+安(あん)). True gikun overrides from Helium are applied
    afterwards in prep_cpu.py.
    """
    meta = song.get("metadata") or {}
    lines = song.get("lines") or []

    assign_singers = _should_assign_singers(song)
    singer_ids: dict[str, str] = {}
    if assign_singers:
        for line in lines:
            for s in line.get("singers") or []:
                s_clean = str(s).strip()
                if s_clean and s_clean.lower() != "all" and s_clean not in singer_ids:
                    singer_ids[s_clean] = f"v{len(singer_ids) + 1}"

    meta_parts: list[str] = []
    title = str(song.get("title") or "").strip()
    if title:
        meta_parts.append(f'<amll:meta key="musicName" value="{_esc(title)}"/>')
    for a in meta.get("artists") or []:
        if str(a).strip():
            meta_parts.append(f'<amll:meta key="artists" value="{_esc(str(a).strip())}"/>')
    if album.strip():
        meta_parts.append(f'<amll:meta key="album" value="{_esc(album.strip())}"/>')
    for k_json, k_ttml in (("lyricist", "lyricist"), ("composer", "composer"), ("arranger", "arranger")):
        for v in meta.get(k_json) or []:
            if str(v).strip():
                meta_parts.append(f'<amll:meta key="{k_ttml}" value="{_esc(str(v).strip())}"/>')

    for name, aid in singer_ids.items():
        meta_parts.append(f'<ttm:agent xml:id="{aid}" type="person"><ttm:name>{_esc(name)}</ttm:name></ttm:agent>')

    p_parts: list[str] = []
    parsed_times = [_format_lrc_time(l.get("time")) for l in lines]

    artists_list = [str(a).strip() for a in (meta.get("artists") or []) if str(a).strip()]
    for i, line in enumerate(lines):
        raw_text = str(line.get("text") or "").strip()
        # Numbered imports have an explicit opening decision. Dropping another
        # line here would also shift the relation between lyrics and source times.
        if "opening" not in song and i == 0 and raw_text and _is_leaked_title_credit_line(raw_text, title, artists_list):
            continue
        text = normalize_body_text(raw_text) if raw_text else ""
        bg_spans = [normalize_body_text(str(x).strip()) for x in (line.get("bg_spans") or []) if str(x).strip()]
        if not text and not bg_spans:
            continue

        attrs: list[str] = []
        begin = parsed_times[i]
        if begin:
            attrs.append(f'begin="{begin}"')
            next_t = None
            for j in range(i + 1, len(parsed_times)):
                if parsed_times[j] and parsed_times[j] > begin:
                    next_t = parsed_times[j]
                    break
            if next_t:
                attrs.append(f'end="{next_t}"')

        if assign_singers:
            singers = [str(s).strip() for s in (line.get("singers") or []) if str(s).strip()]
            refs = [singer_ids[s] for s in singers if s in singer_ids]
            if refs:
                attrs.append(f'ttm:agent="{" ".join(refs)}"')

        inner_parts: list[str] = []
        body_html = _esc(text) if text else ""
        if line.get("bg"):
            inner_parts.append(f'<span ttm:role="x-bg">{body_html}</span>')
        else:
            if body_html:
                inner_parts.append(body_html)
            if bg_spans:
                inner_parts.append(f'<span ttm:role="x-bg">{_esc(" ".join(bg_spans))}</span>')

        trans = line.get("translation")
        if trans and str(trans).strip():
            clean_trans = strip_outer_lrc_brackets(str(trans))
            if clean_trans:
                inner_parts.append(f'<span ttm:role="x-translation" xml:lang="zh-Hans">{_esc(clean_trans)}</span>')

        attr_str = (" " + " ".join(attrs)) if attrs else ""
        p_parts.append(f"<p{attr_str}>{''.join(inner_parts)}</p>")

    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        f'<tt xmlns="http://www.w3.org/ns/ttml" '
        f'xmlns:tts="http://www.w3.org/ns/ttml#styling" '
        f'xmlns:ttm="http://www.w3.org/ns/ttml#metadata" '
        f'xmlns:amll="http://www.example.com/ns/amll" '
        f'xml:space="preserve" xml:lang="{_esc(language)}">'
        f'<head><metadata>{"".join(meta_parts)}</metadata></head>'
        f'<body><div>{"".join(p_parts)}</div></body>'
        f"</tt>\n"
    )
