import json
import xml.etree.ElementTree as ET

import pytest

from lyric_batch import polyphone
from lyric_batch.handoff import digest, read, save, status
from lyric_batch.languages import load_profiles, pronunciation, review_change
from lyric_batch.line_split import apply_line_splits, package_overlong_lines
from lyric_batch.multi_align import fuse, render, save_draft, IT, TT
from lyric_batch.multilingual import LanguagePrep
from lyric_batch.prep_cpu import prep_job
from lyric_batch.production import archive_job


RULES = """
[language.local]
base = "yue"
mapping = "raw"
[language.local.readings]
"我" = "ngo5"
"如" = "jyu4"
[language.local.inputs]
"jyu4" = "yu4"
[language.local.roman]
"jyu4" = "yu"
"""


def test_distinct_vowels_and_custom_model_input(tmp_path):
    assert review_change("lǜ", "lù", "zh") == "realign"
    assert review_change("lǜ", "lü³", "zh") == "update_display"
    assert review_change("huá", "hua²", "zh") == "update_display"
    assert review_change("ó͘", "ó", "nan-tw") == "realign"
    assert pronunciation("lǜ", "zh")["roman"] == "lv"
    path = tmp_path / "languages.toml"
    path.write_text(RULES)
    cfg = load_profiles(path)
    assert pronunciation("jyu4", "local", cfg) == dict(ruby="jyu4", roman="yu", mms_input="yu4")
    assert pronunciation("ngo5", "local", cfg)["mms_input"] == "ngo5"
    assert review_change("jyu4", "jyu5", "local", profiles=cfg) == "realign"
    path.write_text("[language.local]\nbase='invalid'")
    with pytest.raises(ValueError):
        load_profiles(path)


@pytest.fixture
def prepared(tmp_path):
    job = tmp_path / "sample"
    for folder in ("cleaned_songs", "align_diag", "archive_stage"):
        (job / folder).mkdir(parents=True)
    (job / "languages.toml").write_text(RULES)
    save(tmp_path / "index.json", {"tracks": {"example.wav": {"status": "cleaned"}}})
    save(job / "manifest.json", [{"song_id": "S001", "title": "Example", "rel_path": "example.wav"}])
    song = dict(language="local", status="ok", title="Example", lines=[
        dict(text="我我如", ruby=[dict(surface="我", occurrence=2, reading="wǒ", language="zh", locked=True)]),
        dict(text="路", language="zh", ruby=[dict(surface="路", reading="lù")]),
    ])
    save(job / "cleaned_songs/S001.json", song)
    report = prep_job(tmp_path, tmp_path, "sample")
    assert not report["errors"] and report["prepared"] == 1
    return job, song, read(job / "prep/S001_snapshot.json")


def test_word_line_song_precedence_and_gaps(prepared):
    job, song, prep = prepared
    units = prep["lines"][0]["units"]
    assert [u["model"] for u in units] == ["ngo5", "wǒ", "yu4"]
    assert prep["lines"][1]["units"][0]["language"] == "zh"
    def span(a,b):
        return dict(start=dict(time=a), end=dict(time=b))
    values = dict(L1W1=span(0,.1), L1W3=span(.25,.5))
    times, report = fuse(prep, [values])
    assert times["L1W2"] == [100,250]
    assert report["interpolated"] == ["L1W2"]
    assert report["unresolved"] == ["L2W1"]
    assert report["missing"] == ["L1W2", "L2W1"]
    bad = dict(text="我", ruby=[dict(surface="我", occurrence=2, reading="ngo5")])
    with pytest.raises(ValueError, match="occurrence"):
        LanguagePrep(job).annotate(song, bad, 1)
    with pytest.raises(ValueError, match="supply a reading"):
        LanguagePrep(job).annotate(song, dict(text="光"), 1)


def test_dictionary_choices_and_repeated_words(tmp_path):
    class Dictionary:
        def analyze(self, text):
            return [dict(base_start=i, base="行", units=["hang4"], alternatives=[["hang4"],["hong4"]]) for i in range(2)]
    maker = LanguagePrep(tmp_path)
    maker.dictionary = lambda lang: Dictionary()
    row = maker.annotate(dict(language="yue"), dict(text="行行", ruby=[
        dict(surface="行", occurrence=2, language="zh", reading="háng")]), 1)
    assert row["units"][0]["alternatives"] == ["hong4"]
    assert row["units"][1]["reading"] == "háng"


def test_fusion_and_english_spacing(tmp_path):
    song = dict(language="en", lines=[dict(text="Hey, you!")])
    prep = LanguagePrep(tmp_path).prepare(song, "S001", "a.wav", "rev")
    assert prep["route"] == "english"
    times, report = fuse(prep, [
        {"L1W1": dict(start=dict(time=t), end=dict(time=t+.1)),
         "L1W2": dict(start=dict(time=1), end=dict(time=1.2))}
        for t in [0, .2, .7]
    ])
    assert times["L1W1"] == [200,300] and report["disagreement"] == ["L1W1"]
    root = ET.fromstring(render(prep, song, times))
    assert "".join(root.find(f".//{TT}p").itertext()) == "Hey, you!"
    assert root.find(f".//{IT}transliterations") is None


def reply(job, changes):
    inputs = list((job / "polyphone/input").glob("*.txt"))
    assert inputs
    for path in inputs:
        rows = [json.loads(r) for r in path.read_text().splitlines()[1:]]
        assert "S001-L1W2" not in {r["id"] for r in rows}
        results = []
        for r in rows:
            rid = r["id"]
            obj = dict(id=rid, status="keep")
            if rid in changes:
                obj.update(status="change", old=r["old"], new=changes[rid])
            results.append(json.dumps(obj))
        (job / "polyphone/output" / path.name).write_text("\n".join(results))


def test_review_protects_locked_occurrence_and_rejects_stale(prepared):
    job, song, prep = prepared
    assert polyphone.pack(job, include_all=True)["sound"] == 3
    with pytest.raises(ValueError, match="Incomplete"):
        polyphone.apply(job)
    reply(job, {"S001-L1W1": "ngo4", "S001-L2W1": "lǜ"})
    assert not status(job)["stages"]["polyphone"]["sessions"][0]["missing_files"]
    assert polyphone.apply(job)["produce"] == ["S001"]
    first, second = read(job / "cleaned_songs/S001.json")["lines"][0]["ruby"]
    assert first["reading"] == "ngo4" and first["occurrence"] == 1
    assert second["locked"] and second["occurrence"] == 2 and second["reading"] == "wǒ"
    with pytest.raises(ValueError, match="target changed"):
        polyphone.apply(job)


def test_tone_edit_split_and_archive(prepared):
    publish = pytest.importorskip("server.publish")
    job, song, prep = prepared
    stage = job / "archive_stage"
    times = dict(L1W1=[10,200], L1W2=[200,300], L1W3=[300,450], L2W1=[600,900])
    save_draft(job, prep, times, dict(non_japanese=True))
    polyphone.pack(job, include_all=True)
    reply(job, {"S001-L1W1":"ngo4"})
    report = polyphone.apply(job)
    assert report["updated_display"] == ["S001"] and not report["produce"]
    assert read(job / "align_diag/S001_diag.json")["times"] == times
    path = stage / "example.ttml"
    xml = path.read_text()
    assert "ngo4" in xml and "wǒ" in xml and 'xml:lang="zh"' in xml
    package_overlong_lines(job_dir=job, lyrics_archive=stage, min_visual_len=2)
    (job / "line-split/output/split-01.txt").write_text(
        json.dumps(dict(id="S001-L1", status="split", parts=["我我","如"])))
    apply_line_splits(job_dir=job, lyrics_archive=stage)
    publish.validate_output_ttml(path)
    track = ET.parse(path).find(f".//{IT}transliteration")
    assert [(p.get("for"), "".join(p.itertext()).strip()) for p in track] == [
        ("line-1", "ngo wo"), ("line-2", "yu"), ("line-3", "lu")]
    (job / "languages.toml").write_text(RULES + "\n")
    with pytest.raises(ValueError, match="language rules"):
        archive_job(job, job.parent)
    (job / "languages.toml").write_text(RULES)
    assert archive_job(job, job.parent, write=True)["written"]
    assert read(job.parent / "index.json")["tracks"]["example.wav"]["language"] == "local"
    assert digest(path) == digest(job.parent / "example.ttml")



def test_example_onsets_and_exact_exceptions():
    from pathlib import Path
    cfg = load_profiles(Path(__file__).resolve().parents[1] / "examples/languages.toml")
    for value, expected in (("ngaa4", "naa4"), ("ng5", "ng5"), ("ngo5", "ngo5"), ("jyu4", "yu4")):
        result = pronunciation(value, "local-yue", cfg)
        assert result["ruby"] == value and result["mms_input"] == expected
    assert pronunciation("lúmi", "island", cfg)["roman"] == "lumi"


def test_numbered_roundtrip_preserves_explicit_second_occurrence(tmp_path):
    from lyric_batch.clean_io import _restore_numbered_song
    song = dict(status="ok", language="yue", opening={"first_src": 1, "review": False},
                lines=[dict(src=1, text="我我", ruby=[
                    dict(surface="我", occurrence=2, reading="ngo4", locked=True)])])
    _restore_numbered_song(song, dict(title="test", rel_path="x", song_id="S001", source_count=1), "1|我我")
    assert song["lines"][0]["ruby"][0]["occurrence"] == 2


def test_polyphone_stale_config_and_hand_edits(prepared):
    job, _, _ = prepared
    polyphone.pack(job, include_all=True)
    reply(job, {"S001-L1W1": "ngo4"})
    config = job / "languages.toml"
    config.write_text(RULES + "\n")
    with pytest.raises(ValueError, match="preparation changed"):
        polyphone.apply(job)
    config.write_text(RULES)
    clean, _ = polyphone.paths(job, "S001")
    edited = dict(read(clean), locked=True)
    save(clean, edited)
    with pytest.raises(ValueError, match="target changed"):
        polyphone.apply(job)
    assert read(clean) == edited


def test_polyphone_does_not_replace_studio_edits(prepared):
    pytest.importorskip("server.publish")
    job, _, prep = prepared
    times = dict(L1W1=[10,200], L1W2=[200,300], L1W3=[300,450], L2W1=[600,900])
    save_draft(job, prep, times, dict(non_japanese=True))
    polyphone.pack(job, include_all=True)
    reply(job, {"S001-L1W1":"ngo4"})
    draft = job / "archive_stage/example.ttml"
    draft.write_text("local changes")
    clean, _ = polyphone.paths(job, "S001")
    before = digest(clean)
    with pytest.raises(ValueError, match="edited or split"):
        polyphone.apply(job)
    assert digest(clean) == before and draft.read_text() == "local changes"


def test_add_track_keeps_existing_metadata_and_body(prepared):
    from lyric_batch.transliterate import add_track
    job, song, prep = prepared
    times = dict(L1W1=[10,200], L1W2=[200,300], L1W3=[300,450], L2W1=[600,900])
    original = render(prep, song, times)
    with pytest.raises(ValueError, match="exists"):
        add_track(original, "local", load_profiles(job / "languages.toml"))
    root = ET.fromstring(original)
    root.find(f".//{IT}transliteration").set("{http://www.w3.org/XML/1998/namespace}lang", "x-other")
    xml, count = add_track(ET.tostring(root, encoding="unicode"), "local", load_profiles(job / "languages.toml"))
    result = ET.fromstring(xml)
    assert count == 4
    assert len(result.findall(f".//{IT}transliteration")) == 2
    assert ET.tostring(result.find(TT+"body")) == ET.tostring(root.find(TT+"body"))


def test_add_track_refuses_to_borrow_whole_word_time_for_multiple_syllables():
    from lyric_batch.transliterate import add_track
    xml = """<tt xmlns="http://www.w3.org/ns/ttml" xmlns:tts="http://www.w3.org/ns/ttml#styling">
      <body><div><p><span begin="00:01.0" end="00:02.0"><span tts:ruby="text">li</span>
      <span tts:ruby="text">lu</span></span></p></div></body></tt>"""
    with pytest.raises(ValueError, match="needs its own time"):
        add_track(xml, "zh", {})


def test_drift_relative_to_common_offset():
    from lyric_batch.multi_align import line_drift
    source = {"lines": [{"time": f"00:0{i}.000"} for i in range(1, 5)]}
    times = {f"L{i}W1": [(i+5)*1000, (i+5)*1000+100] for i in range(1, 5)}
    assert not line_drift(source, times)
    times["L4W1"] = [13000, 13500]
    assert line_drift(source, times) == [{"line": 4, "offset_ms": 9000}]


def test_japanese_word_in_cantonese_song(tmp_path):
    pytest.importorskip("lazulite.alignment.japanese.profile")
    song = dict(language="yue-ja", lines=[dict(text="我空", ruby=[
        dict(surface="我", reading="ngo5"), dict(surface="空", language="ja", reading="そら")])])
    prep = LanguagePrep(tmp_path).prepare(song, "S001", "test.wav", "rev")
    assert [u["roman"] for u in prep["lines"][0]["units"]] == ["ngo", "sora"]
    assert prep["language"] == "yue-ja" and prep["xml_lang"] == "yue"


@pytest.mark.parametrize("source,expected", [
    ("ngo5", "no5"), ("ng5", "ng5"), ("ngaa4", "na4"),
    ("jyu4", "yu4"), ("jat1", "yat1"), ("cin1", "chin1"), ("zi6", "ji6"),
    ("seon3", "seun3"), ("hoeng1", "heung1"),
])
def test_yale_like_examples_only_change_model_input(source, expected):
    from pathlib import Path
    profiles = load_profiles(Path(__file__).resolve().parents[1] / "examples/languages.toml")
    raw = pronunciation(source, "yue-raw", profiles)
    assert raw["mms_input"] == source
    assert pronunciation(source, "yue", profiles) == pronunciation(source, "yue") == {
        **raw, "mms_input": expected,
    }


def test_yale_like_requires_a_cantonese_base(tmp_path):
    path = tmp_path / "languages.toml"
    path.write_text('[language.zh]\nmapping = "yale_like"\n')
    with pytest.raises(ValueError, match="mapping"):
        load_profiles(path)
