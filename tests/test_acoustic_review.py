import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("lazulite")
pytest.importorskip("torch")
from lazulite.audio.concat import ConcatMap, Piece
from lazulite.alignment.japanese.stages import AcousticResult, FrameMap
from lyric_batch import acoustic_cache as ac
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
