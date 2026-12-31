import pytest

pytest.importorskip("server.furigana")
import xml.etree.ElementTree as ET

from lyric_batch.compound_ruby import compound_parts, split_container
from lyric_batch.prep_cpu import _expand_known_compound_range, _split_ruby_okurigana


def test_sudachi_and_override_agree():
    expected = [("茜", "あかね"), ("空", "ぞら")]
    for spans in (_expand_known_compound_range("茜空", "あかねぞら", 3, 5),
                  _split_ruby_okurigana(3, "茜空", "あかねぞら")):
        assert [(s["base"], s["readings"][0]) for s in spans] == expected
        assert [(s["base_start"], s["base_end"]) for s in spans] == [(3, 4), (4, 5)]
    assert compound_parts("色褪", "いろあ") == (("色", "いろ"), ("褪", "あ"))
    assert compound_parts("黄昏空", "たそがれぞら") == (("黄昏", "たそがれ"), ("空", "ぞら"))


def test_preserve_whole_readings():
    for key in [("一人", "ひとり"), ("二人", "ふたり"), ("大人", "おとな"),
                ("明日", "あした"), ("地球", "ほし"), ("前奏詩", "プロローグ")]:
        assert not compound_parts(*key)


def test_timed_split_keeps_leaves_and_skips_unaligned_cut():
    def container(leaves):
        leaf_xml = "".join(f'<span tts:ruby="text" begin="{i}s" end="{i+1}s">{s}</span>'
                           for i, s in enumerate(leaves))
        return ET.fromstring(
            '<span xmlns:tts="http://www.w3.org/ns/ttml#styling" tts:ruby="container">'
            '<span tts:ruby="base">茜空</span><span tts:ruby="textContainer">'
            + leaf_xml + '</span></span>')
    node = container("あかねぞら")
    parts = split_container(node)
    assert [x[0].text for x in parts] == ["茜", "空"]
    assert parts[0].get("end") == parts[1].get("begin") == "3s"
    assert [ET.tostring(m) for x in parts for m in x[1]] == [ET.tostring(m) for m in node[1]]
    assert not split_container(container(["あか", "ねぞ", "ら"]))
