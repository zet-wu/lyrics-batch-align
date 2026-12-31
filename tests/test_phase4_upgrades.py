"""Targeted behavior tests for Phase 4 upgrades (shape normalization, P0 readings, P2 min-duration floor)."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

pytest.importorskip("torch")
pytest.importorskip("lazulite")
pytest.importorskip("server.reading")

from lyric_batch.clean_io import normalize_japanese_shapes
from lyric_batch.gpu_batch import _apply_timings_and_rules_to_ttml, _merge_touching_segments
from lyric_batch.line_split import split_p_element
from lyric_batch.prep_cpu import (
    _guess_single_kanji,
    _local_sudachi,
    _rescue_katakana_okurigana,
    _resolve_kana_iteration_marks,
    _split_ruby_okurigana,
)
from lazulite.models.audio import VocalSegment
from server.reading import JapaneseReadingSnapshot, ReadingLine, analyze_snapshot


def test_shape_normalization_preserves_translation_and_skips_cantonese():
    jp_song = {
        "lines": [
            {
                "text": "もっと高く 太阳よりも高く 笑颜の练习して",
                "bg_spans": ["绝対離さない"],
                "ruby": [{"surface": "太阳", "reading": "たいよう"}],
                "translation": "比太阳更高 练习微笑",
            },
            {"text": "かなひらがなカタカナ十分な長さ", "bg_spans": [], "ruby": [], "translation": None},
        ]
    }
    changed = normalize_japanese_shapes(jp_song)
    assert changed > 0
    assert jp_song["lines"][0]["text"] == "もっと高く 太陽よりも高く 笑顔の練習して"
    assert jp_song["lines"][0]["bg_spans"] == ["絶対離さない"]
    assert jp_song["lines"][0]["ruby"][0]["surface"] == "太陽"
    # Chinese translation MUST stay Simplified
    assert jp_song["lines"][0]["translation"] == "比太阳更高 练习微笑"

    yue_song = {
        "lines": [{"text": "凭自我硬汉子拼出一生痴", "bg_spans": [], "ruby": [], "translation": None}]
    }
    assert normalize_japanese_shapes(yue_song) == 0
    assert yue_song["lines"][0]["text"] == "凭自我硬汉子拼出一生痴"


def test_katakana_okurigana_rescue_and_iteration_kanji():
    proposer = _local_sudachi()
    assert proposer is not None

    for text, expected in [
        ("滅びて帰ル", [("帰", "かえ")]),
        ("始マル終ワル", [("始", "はじ"), ("終", "お")]),
        ("壊レタ傷ンダ失クシタ", [("壊", "こわ"), ("傷", "いた"), ("失", "な")]),
    ]:
        analysis = analyze_snapshot(JapaneseReadingSnapshot(lines=[ReadingLine(id="1", text=text)]), proposer)
        ranges = [r.model_dump() for r in analysis.ranges]
        rescued = _rescue_katakana_okurigana(text, ranges)
        got = [(r["base"], r["readings"][0]) for r in rescued]
        assert got == expected, f"{text}: got {got}"

    rd, reason = _guess_single_kanji("迷い惑い尽きぬ日々よ", 8, prev_reading="ひ")
    assert rd == "び"
    assert reason == "iteration_jmdict"


def test_merge_touching_segments():
    segs = (
        VocalSegment("a", None, 10.0, 19.372, 10.0, 19.372, None, None),
        VocalSegment("b", None, 19.372, 25.0, 19.372, 25.0, None, None),
        VocalSegment("c", None, 28.0, 32.0, 28.0, 32.0, None, None),
    )
    merged = _merge_touching_segments(segs)
    assert len(merged) == 2
    assert (merged[0].core_start, merged[0].core_end) == (10.0, 25.0)
    assert (merged[1].core_start, merged[1].core_end) == (28.0, 32.0)


def test_min_unit_duration_floor_eliminates_ultra_short_units():
    draft = (
        '<tt xmlns="http://www.w3.org/ns/ttml" xmlns:st="urn:lazulite:studio:draft">'
        '<body><div>'
        '<p xml:id="L1">'
        '<span st:id="u1">し</span><span st:id="u2">ん</span>'
        '<span st:id="u3">じ</span><span st:id="u4">て</span>'
        '</p>'
        '<p xml:id="L2">'
        '<span st:id="u5">ゆ</span><span st:id="u6">め</span>'
        '</p>'
        '</div></body></tt>'
    )
    # u1 is 7ms (ultra-short), u2-u4 normal; line 2 starts at 2.000s
    fused = {
        "u1": {"start": {"time": 1.000}, "end": {"time": 1.007}},
        "u2": {"start": {"time": 1.007}, "end": {"time": 1.250}},
        "u3": {"start": {"time": 1.250}, "end": {"time": 1.500}},
        "u4": {"start": {"time": 1.500}, "end": {"time": 1.510}},
        "u5": {"start": {"time": 2.000}, "end": {"time": 2.200}},
        "u6": {"start": {"time": 2.200}, "end": {"time": 2.400}},
    }
    out_xml, metrics = _apply_timings_and_rules_to_ttml(draft, fused, min_unit_ms=45)
    assert metrics["exported_lt25"] == 0
    assert metrics["exported_lt45"] == 0
    # Verify strict monotonicity & no cross-line overlap
    root = ET.fromstring(out_xml)
    ps = root.findall(".//{http://www.w3.org/ns/ttml}p")
    assert ps[0].get("end") <= ps[1].get("begin")


def test_kana_iteration_marks_and_okurigana_ruby_splitting():
    # ゝ / ゞ auto-reading
    sp1 = _resolve_kana_iteration_marks("あゝ風に鳴るは", {})
    assert [(s["base"], s["readings"][0]) for s in sp1] == [("ゝ", "あ")]
    sp2 = _resolve_kana_iteration_marks("いすゞ", {})
    assert [(s["base"], s["readings"][0]) for s in sp2] == [("ゞ", "ず")]

    # Okurigana stripping & internal kana anchor splitting
    def split_pairs(surf, rd):
        return [(s["base"], s["readings"][0]) for s in _split_ruby_okurigana(0, surf, rd)]

    assert split_pairs("奏で", "かなで") == [("奏", "かな")]
    assert split_pairs("お愿い", "おねがい") == [("愿", "ねが")]
    assert split_pairs("音奏デ", "おとかなで") == [("音奏", "おとかな")]
    assert split_pairs("一ツ", "ひとつ") == [("一", "ひと")]
    assert split_pairs("彼の日", "かのひ") == [("彼", "か"), ("日", "ひ")]
    assert split_pairs("揹負って", "せおって") == [("揹負", "せお")]
    assert split_pairs("突キ落卜セ", "つきおとせ") == [("突", "つ"), ("落卜", "おと")]
    # Cross-okurigana gikun and archaic spelling preserved intact!
    assert split_pairs("痛み", "しぐなる") == [("痛み", "しぐなる")]
    assert split_pairs("還らむ", "かえらん") == [("還らむ", "かえらん")]
    assert split_pairs("咲ひて", "さいて") == [("咲ひ", "さい")]
    assert split_pairs("Virtual", "やすらぎ") == [("Virtual", "やすらぎ")]


def test_lossless_line_split_preserves_timings_and_splits_translation():
    p = ET.fromstring(
        '<p xmlns="http://www.w3.org/ns/ttml" xmlns:ttm="http://www.w3.org/ns/ttml#metadata" '
        'xmlns:tts="http://www.w3.org/ns/ttml#styling" begin="00:10.000" end="00:14.000" ttm:agent="v1">'
        '<span tts:ruby="container" begin="00:10.000" end="00:11.000">'
        '<span tts:ruby="base">遠</span><span tts:ruby="textContainer">'
        '<span tts:ruby="text" begin="00:10.000" end="00:10.500">と</span>'
        '<span tts:ruby="text" begin="00:10.500" end="00:11.000">お</span>'
        '</span></span>'
        '<span begin="00:11.000" end="00:11.500">い</span>'
        '<span> </span>'
        '<span tts:ruby="container" begin="00:12.000" end="00:14.000">'
        '<span tts:ruby="base">空</span><span tts:ruby="textContainer">'
        '<span tts:ruby="text" begin="00:12.000" end="00:13.000">そ</span>'
        '<span tts:ruby="text" begin="00:13.000" end="00:14.000">ら</span>'
        '</span></span>'
        '<span ttm:role="x-translation" xml:lang="zh-CN">遥远的 天空</span>'
        '</p>'
    )
    out = split_p_element(p, ["遠い", "空"], ["遥远的", "天空"])
    assert out is not None and len(out) == 2
    assert (out[0].get("begin"), out[0].get("end")) == ("00:10.000", "00:11.500")
    assert (out[1].get("begin"), out[1].get("end")) == ("00:12.000", "00:14.000")
    assert out[0].get("{http://www.w3.org/ns/ttml#metadata}agent") == "v1"
    # Verify boundary mismatch returns None instead of corrupting
    assert split_p_element(p, ["遠", "い空"]) is not None
    assert split_p_element(p, ["間違", "い"]) is None


def test_lossless_line_split_splits_plain_punctuation_span():
    p = ET.fromstring(
        '<p xmlns="http://www.w3.org/ns/ttml" begin="01:20.000" end="01:22.000">'
        '<span begin="01:20.000" end="01:21.000">ろ</span>'
        '<span begin="01:21.000" end="01:21.200">?「</span>'
        '<span begin="01:21.200" end="01:22.000">大</span>'
        '</p>'
    )
    out = split_p_element(p, ["ろ?", "「大"])
    assert out is not None and len(out) == 2
    assert (out[0].get("begin"), out[0].get("end")) == ("01:20.000", "01:21.100")
    assert (out[1].get("begin"), out[1].get("end")) == ("01:21.100", "01:22.000")
    assert "".join(c.text or "" for c in out[0]) == "ろ?"
    assert "".join(c.text or "" for c in out[1]) == "「大"


def test_romanize_detects_untimed_background():
    from lyric_batch.romanize import _has_untimed_background

    untimed_xml = (
        '<tt xmlns="http://www.w3.org/ns/ttml" xmlns:ttm="http://www.w3.org/ns/ttml#metadata">'
        '<body><div><p begin="00:01.000" end="00:03.000">'
        '<span begin="00:01.000" end="00:02.000">あ</span>'
        '<span ttm:role="x-bg"><span>メ</span><span>ロ</span></span>'
        '</p></div></body></tt>'
    )
    timed_xml = (
        '<tt xmlns="http://www.w3.org/ns/ttml" xmlns:ttm="http://www.w3.org/ns/ttml#metadata">'
        '<body><div><p begin="00:01.000" end="00:03.000">'
        '<span begin="00:01.000" end="00:02.000">あ</span>'
        '<span ttm:role="x-bg" begin="00:02.000" end="00:03.000">'
        '<span begin="00:02.000" end="00:02.500">メ</span>'
        '<span begin="00:02.500" end="00:03.000">ロ</span></span>'
        '</p></div></body></tt>'
    )
    assert _has_untimed_background(untimed_xml) is True
    assert _has_untimed_background(timed_xml) is False


def test_katakana_gikun_preserved_in_prep_and_lossless_converter():
    from lyric_batch.katakana_gikun import convert_ruby_container_reading

    # _split_ruby_okurigana keeps katakana intact and strips matching okurigana
    sp1 = _split_ruby_okurigana(0, "痛み", "シグナル")
    assert sp1 == [{"base_start": 0, "base_end": 2, "base": "痛み", "readings": ["シグナル"]}]
    sp2 = _split_ruby_okurigana(0, "旋律を", "メロディーを")
    assert sp2 == [{"base_start": 0, "base_end": 2, "base": "旋律", "readings": ["メロディー"]}]

    # Lossless 1-to-1 XML conversion preserves all ruby span timestamps
    c = ET.fromstring(
        '<span xmlns="http://www.w3.org/ns/ttml" xmlns:tts="http://www.w3.org/ns/ttml#styling" tts:ruby="container">'
        '<span tts:ruby="base">痛み</span>'
        '<span tts:ruby="textContainer">'
        '<span tts:ruby="text" begin="00:01.000" end="00:01.200">し</span>'
        '<span tts:ruby="text" begin="00:01.200" end="00:01.400">ぐ</span>'
        '<span tts:ruby="text" begin="00:01.400" end="00:01.600">な</span>'
        '<span tts:ruby="text" begin="00:01.600" end="00:01.800">る</span>'
        '</span></span>'
    )
    assert convert_ruby_container_reading(c, "シグナル") is True
    rts = [s.text for s in c.iter("{http://www.w3.org/ns/ttml}span") if s.get("{http://www.w3.org/ns/ttml#styling}ruby") == "text"]
    assert rts == ["シ", "グ", "ナ", "ル"]
    assert convert_ruby_container_reading(c, "エラー") is False
