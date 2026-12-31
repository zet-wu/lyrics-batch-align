from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

from lyric_batch.line_split import apply_line_splits
from lyric_batch.ttml_builder import build_initial_ttml, strip_outer_lrc_brackets


def test_strip_outer_lrc_brackets():
    assert strip_outer_lrc_brackets("【消逝远去的行迹云】") == "消逝远去的行迹云"
    assert strip_outer_lrc_brackets("【飞向【天空】】") == "飞向【天空】"
    assert strip_outer_lrc_brackets("【甲】与【乙】") == "【甲】与【乙】"
    assert strip_outer_lrc_brackets("普通译文") == "普通译文"


def test_build_initial_ttml_strips_outer_lrc_brackets():
    song = {
        "title": "Test",
        "lines": [
            {"text": "空へ", "translation": "【飞向天空】"},
            {"text": "星へ", "translation": "【星】与【海】"},
        ],
    }
    xml_text = build_initial_ttml(song)
    assert ">飞向天空<" in xml_text
    assert ">【星】与【海】<" in xml_text


def test_apply_line_splits_preserves_bg_translation_and_merges_single_track(tmp_path: Path):
    archive = tmp_path / "archive"
    archive.mkdir()
    ttml_path = archive / "song.ttml"
    ttml_path.write_text(
        '<tt xmlns="http://www.w3.org/ns/ttml" xmlns:ttm="http://www.w3.org/ns/ttml#metadata" '
        'xmlns:itunes="http://music.apple.com/lyric-ttml-internal" xml:lang="ja">'
        '<head><metadata><iTunesMetadata xmlns="http://music.apple.com/lyric-ttml-internal">'
        '<translations>'
        '<translation type="subtitle" xml:lang="zh-Hans"><text for="line-1">前半句 后半句</text></translation>'
        '<translation type="subtitle" xml:lang="zh-Hans"><text for="line-2"><span ttm:role="x-bg" for="line-2-bg">背景译文</span></text></translation>'
        '</translations>'
        '</iTunesMetadata></metadata></head>'
        '<body><div>'
        '<p xml:id="line-1" itunes:key="line-1" begin="00:01.000" end="00:04.000">'
        '<span begin="00:01.000" end="00:02.000">前半</span> <span begin="00:02.500" end="00:04.000">後半</span>'
        '</p>'
        '<p xml:id="line-2" itunes:key="line-2" begin="00:05.000" end="00:07.000">'
        '<span ttm:role="x-bg" xml:id="line-2-bg" begin="00:05.000" end="00:07.000"><span begin="00:05.000" end="00:07.000">(背景)</span></span>'
        '</p>'
        '</div></body></tt>',
        encoding="utf-8",
    )

    job_dir = tmp_path / "job"
    (job_dir / "align_diag").mkdir(parents=True)
    (job_dir / "line-split" / "input").mkdir(parents=True)
    (job_dir / "line-split" / "output").mkdir(parents=True)
    (job_dir / "manifest.json").write_text(json.dumps([{"song_id": "S001", "title": "Test"}]), encoding="utf-8")
    (job_dir / "align_diag" / "S001_diag.json").write_text(
        json.dumps({"archive_path": "song.ttml"}), encoding="utf-8"
    )
    (job_dir / "line-split" / "input" / "split-01.txt").write_text(
        "# header\n" + json.dumps({"id": "S001-L1", "text": "前半 後半"}) + "\n", encoding="utf-8"
    )
    (job_dir / "line-split" / "output" / "split-01.txt").write_text(
        json.dumps(
            {
                "id": "S001-L1",
                "status": "split",
                "parts": ["前半", "後半"],
                "translations": ["前半句", "后半句"],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    report = apply_line_splits(job_dir=job_dir, lyrics_archive=archive, skip_download=True)
    assert report["applied_splits"] == 1

    root = ET.parse(ttml_path).getroot()
    itunes = "{http://music.apple.com/lyric-ttml-internal}"
    ttm = "{http://www.w3.org/ns/ttml#metadata}"
    translations = root.findall(f".//{itunes}translations/{itunes}translation")
    assert len(translations) == 1
    texts = translations[0].findall(f"{itunes}text")
    assert [(t.get("for"), t.text) for t in texts[:2]] == [("line-1", "前半句"), ("line-2", "后半句")]
    bg_text = texts[2]
    assert bg_text.get("for") == "line-3"
    bg_span = bg_text.find(f"{itunes}span")
    assert bg_span is not None
    assert bg_span.get(f"{ttm}role") == "x-bg"
    assert bg_span.get("for") == "line-3-bg"
    assert bg_span.text == "背景译文"
