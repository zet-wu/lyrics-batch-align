import json
from threading import Barrier

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("lazulite")
pytest.importorskip("torch")
from lazulite.audio.concat import ConcatMap, Piece
from lazulite.alignment.japanese.stages import AcousticResult, FrameMap
from lyric_batch import acoustic_cache as ac, visual_refine as vr
from lyric_batch.prep_cpu import map_draft_lines


def test_acoustic_roundtrip(tmp_path):
    path = tmp_path / "cache.npz"
    src = tmp_path / "song.flac"
    src.write_bytes(b"test")
    key = ac.cache_key(src, {"segment": [0, 100]}, {"version": "a"}, "cuda")
    lp = np.log(np.array([[0.25, 0.75], [0.2, 0.8]], np.float32))
    obj = AcousticResult(
        lp,
        {"a": 1, "b": 0},
        0,
        FrameMap(16000, 320, 400),
        ConcatMap(16000, 760, (Piece(160, 920, 0, 760),)),
        0.1,
        np.array([0.1, 0.4], np.float32),
        {"backend": {"input_unit": "kana_phoneme"}},
        ("b",),
        {"kana": lp, "voice": np.ones((2, 2), np.float32)},
        {"english": "table"},
        ((0.01, 0.0575),),
    )
    ac.save(path, key, obj)
    saved = ac.load(path, key)
    assert (
        saved.mapping == obj.mapping
        and saved.frames == obj.frames
        and saved.special_tokens == obj.special_tokens
    )
    assert (
        saved.input_resources == obj.input_resources
        and saved.timing_segments == obj.timing_segments
    )
    assert saved.description == obj.description and saved.vocabulary == obj.vocabulary
    np.testing.assert_array_equal(saved.log_probabilities, lp, strict=True)
    np.testing.assert_array_equal(saved.rest, obj.rest, strict=True)
    for k, v in obj.timing_evidence.items():
        np.testing.assert_array_equal(saved.timing_evidence[k], v, strict=True)
    assert (
        ac.load(
            path, ac.cache_key(src, {"segment": [0, 101]}, {"version": "a"}, "cuda")
        )
        is None
    )
    assert (
        ac.load(
            path, ac.cache_key(src, {"segment": [0, 100]}, {"version": "b"}, "cuda")
        )
        is None
    )
    src.write_bytes(b"new")
    assert (
        ac.load(
            path, ac.cache_key(src, {"segment": [0, 100]}, {"version": "a"}, "cuda")
        )
        is None
    )
    path.write_bytes(path.read_bytes()[:34])
    assert ac.load(path, key) is None


def test_source_mapping():
    song = {
        "lines": [
            dict(src=4, time="00:01.11", text="灯"),
            dict(src=6, time=None, text="歌う"),
        ]
    }
    xml = '<tt xmlns:ttm="http://www.w3.org/ns/ttml#metadata"><p xml:id="line-1" begin="00:01.110">灯<span ttm:role="x-bg" xml:id="line-1-bg">夜</span></p><p xml:id="line-3">歌う</p></tt>'
    m = map_draft_lines(song, xml)
    assert m["line-1"]["background_ids"] == ["line-1-bg"]
    assert m["line-3"]["line_number"] == 2 and m["line-3"]["src"] == 6
    with pytest.raises(ValueError):
        map_draft_lines(song, xml.replace("歌う", "笑う"))


def visual_metadata():
    units = [
        dict(index=i, line_id=lid, begin_ms=a, end_ms=b, text="a")
        for i, lid, a, b in [
            (1, "L1", 0, 10),
            (2, "L2", 50, 60),
            (3, "L2", 60, 200),
            (4, "L2", 200, 400),
            (5, "L2", 400, 410),
        ]
    ]
    return dict(
        actual_range_ms=[0, 405], units=units, lines=[dict(line_number=2, line_id="L2")]
    )


def test_target_edits():
    units, idx = vr._visual_units(visual_metadata(), 2, 25)
    assert idx == [2]
    edits = [
        dict(
            index=i,
            text="a",
            old_begin_ms=a,
            old_end_ms=b,
            new_begin_ms=c,
            new_end_ms=d,
        )
        for i, a, b, c, d in [
            (2, 50, 60, 50, 110),
            (3, 60, 200, 110, 200),
            (4, 200, 400, 230, 400),
            (1, 0, 10, 0, 40),
        ]
    ]
    assert vr._checked_edits(units, idx, edits) == edits[:2]
    edits[0]["old_end_ms"] = 63
    assert vr._checked_edits(units, idx, edits) == []


def test_shared_pool(tmp_path, monkeypatch):
    # Both songs must enter the worker pool before either can finish.
    names = ["S001", "S002"]
    (tmp_path / "manifest.json").write_text(
        json.dumps([dict(song_id=sid, rel_path=sid + ".m4a") for sid in names])
    )
    for d in ["align_diag", "prep", "vocals_cache"]:
        (tmp_path / d).mkdir()
    for sid in names:
        (tmp_path / f"align_diag/{sid}_diag.json").write_text("{}")
        (tmp_path / f"prep/{sid}_snapshot.json").write_text(
            '{"snapshot":{"lyrics":{}}}'
        )
        (tmp_path / f"vocals_cache/{sid}.flac").touch()
        (tmp_path / f"{sid}.ttml").write_text(
            '<tt xmlns="http://www.w3.org/ns/ttml"><p/><p begin="00:00.050" end="00:00.060"><span begin="00:00.050" end="00:00.060">a</span></p></tt>'
        )
    monkeypatch.setattr(vr, "_load_ustc_env", lambda *_: ("", "", ""))
    monkeypatch.setattr(vr, "ensure_visual_cli", lambda *_: None)
    monkeypatch.setattr(
        vr, "_render_line_visual", lambda *_: ("test.png", visual_metadata())
    )
    barrier = Barrier(2, timeout=3)

    def call(*args):
        barrier.wait()
        return []

    monkeypatch.setattr(vr, "_call_qwen_visual", call)
    results = vr.visual_refine_songs(
        tmp_path, tmp_path, tmp_path, tmp_path, names, max_workers=2, dry_run=True
    )
    assert len(results) == 2
    for result in results:
        row = result["line_results"][0]
        assert "error" not in row and row["short_indices"] == [2]


def test_visual_target_in_shifted_line_or_ambiguous():
    meta = visual_metadata()
    target = dict(text="a", begin_ms=50, end_ms=60)
    # A background line shifted the paragraph's visual line number.
    assert vr._visual_units(meta, 1, 25, [target])[1] == [2]
    meta["units"].append(dict(target, index=6, line_id="L1"))
    assert vr._visual_units(meta, 1, 25, [target]) == ([], [])


def test_same_surface_in_line_uses_requested_draft_word():
    from lyric_batch.refine_qwen import (
        _apply_reading_override_to_draft_ttml,
        _extract_lines_with_readings,
    )

    xml = '<tt xmlns="http://www.w3.org/ns/ttml"><p xml:id="line-9"><span>空</span><span>と</span><span>空</span></p></tt>'
    changed, ok = _apply_reading_override_to_draft_ttml(
        xml, "line-9", "空", "そら", word_number=3
    )
    assert ok and changed.index(">と<") < changed.index(">そ<")
    assert _extract_lines_with_readings(changed)[0]["text"] == "空と空"
    assert _apply_reading_override_to_draft_ttml(
        xml, "line-9", "空", "そら", word_number=2
    ) == (xml, False)


def test_visual_cannot_extend_across_next_line():
    xml = '<tt xmlns="http://www.w3.org/ns/ttml"><p begin="00:32.961" end="00:32.962"><span begin="00:32.961" end="00:32.962">み</span></p><p begin="00:32.971" end="00:33.500"><span begin="00:32.971" end="00:33.500">あ</span></p></tt>'
    change = dict(
        text="み",
        old_begin_ms=32961,
        old_end_ms=32962,
        new_begin_ms=32961,
        new_end_ms=33000,
    )
    request = dict(line_number=1, actual_range_ms=[31000, 34000], edits=[change])
    assert vr._apply_visual_edits_to_ttml(xml, [request])[1] == 0
    xml = xml.replace("00:32.971", "00:33.000")
    assert vr._apply_visual_edits_to_ttml(xml, [request])[1] == 1
