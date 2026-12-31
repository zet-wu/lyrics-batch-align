import json

import pytest

from lyric_batch.reading_audit import apply_neon_reading_reviews
from lyric_batch.review_notes import collect_notes
from lyric_batch.prep_cpu import _apply_readings_with_gikun
from lyric_batch.line_split import apply_line_splits

BODY = "夜空と夜空"
PARTS = [{"surface": "夜", "reading": "よ"}, {"surface": "空", "reading": "ぞら"}]


def paired(root, name, request, reply):
    for folder, data in [("input", request), ("output", reply)]:
        path = root / folder
        path.mkdir(exist_ok=True, parents=True)
        (path / name).write_text(("header\n" if folder == "input" else "") + json.dumps(data) + "\n")


@pytest.fixture
def job(tmp_path):
    (tmp_path / "cleaned_songs").mkdir()
    song = tmp_path / "cleaned_songs/S001.json"
    song.write_text(json.dumps({"lines": [{"text": BODY}]}))
    root = tmp_path / "reading-review"
    paired(root, "compound-ruby.txt",
           dict(id="C001", body=BODY, song_id="S001", line=1, surface="夜空", occurrence=2, reading="そら"),
           dict(id="C001", status="correct", reading="よぞら", parts=PARTS))
    return root, song


def test_compound_override_reaches_stage_zero(job):
    root, path = job
    report = apply_neon_reading_reviews(job_dir=root.parent, skip_download=True)
    assert report["applied_changes"] == 1
    song = json.loads(path.read_text())
    assert song["lines"][0]["ruby"][0]["occurrence"] == 2

    class Studio:
        def call_tool(self, tool, payload):
            if tool == "analyze_japanese_reading":
                return {"lines": [dict(line_id="a", text=BODY, ranges=[
                    dict(base_start=i, base_end=i+2, base="夜空", reading="そら") for i in (0, 3)])]}
            if payload["overwrite_existing"]:
                self.spans = payload["operations"][0]["spans"]
            return {}

    studio = Studio()
    _apply_readings_with_gikun(studio, "test", song)
    assert [(s["base_start"], s["base"]) for s in studio.spans] == [(3, "夜"), (4, "空")]


def test_conflicting_compound_does_not_overwrite_reading(job):
    root, path = job
    paired(root, "priority-01.txt", dict(id="S001-L1", body=BODY),
           dict(id="S001-L1", status="建议修改", changes=[
               dict(surface="夜空", occurrence=2, reading="ほし"),
               dict(surface="夜空", occurrence=1, reading="そら")]))
    report = apply_neon_reading_reviews(job_dir=root.parent, skip_download=True)
    assert report["skipped_changes"][0]["reason"] == "review_conflict"
    assert [r["reading"] for r in json.loads(path.read_text())["lines"][0]["ruby"]] == ["そら", "ほし"]


def test_reject_bad_parts(job):
    root, path = job
    before = path.read_bytes()
    (root / "output/compound-ruby.txt").write_text(json.dumps(
        dict(id="C001", status="split", parts=PARTS)))
    report = apply_neon_reading_reviews(job_dir=root.parent, skip_download=True)
    assert report["flagged_other"][0]["error"] == "invalid_compound"
    assert path.read_bytes() == before


def test_missing_or_duplicate_never_applies(job):
    root, path = job
    before = path.read_bytes()
    result = root / "output/compound-ruby.txt"
    result.write_text(result.read_text() * 2)
    with pytest.raises(ValueError, match="duplicate"):
        apply_neon_reading_reviews(job_dir=root.parent, skip_download=True)
    result.write_text("")
    with pytest.raises(ValueError, match="Incomplete"):
        apply_neon_reading_reviews(job_dir=root.parent, skip_download=True)
    assert path.read_bytes() == before


def test_notes_follow_song_and_stage(tmp_path):
    clean = tmp_path / "sessions/s1/output"
    clean.mkdir(parents=True)
    (clean / "notes.md").write_text("S001 A\nfirst\n## S002 B\nsecond")
    root = tmp_path / "line-split"
    paired(root, "split-01.txt", dict(id="S001-L1"), dict(id="S001-L1", status="keep"))
    (root / "output/notes.txt").write_text("## S001 A\nthird")
    notes = collect_notes(tmp_path, before="line-split")
    assert "first" in notes["S001"][0] and "second" not in notes["S001"][0]
    apply_line_splits(job_dir=tmp_path, lyrics_archive=tmp_path, skip_download=True)
    assert "third" in (tmp_path / "review-notes.md").read_text()


def test_context_passes_between_stages(tmp_path, monkeypatch):
    pytest.importorskip("lazulite")
    from lyric_batch import reading_audit as audit
    from lyric_batch.line_split import package_overlong_lines
    for name in ["output", "prep", "align_diag", "romajiasr_full"]:
        (tmp_path / name).mkdir()
    (tmp_path / "output/notes.md").write_text("## S001 A\n待听审 first")
    (tmp_path / "manifest.json").write_text('[{"song_id":"S001","title":"A"}]')
    (tmp_path / "prep/S001_snapshot.json").write_text(json.dumps({
        "guessed_readings": [{"line_number": 2, "surface": "夜空", "reading": "そら"}]}))
    (tmp_path / "align_diag/S001_diag.json").write_text('{"archive_path":"a.ttml"}')
    (tmp_path / "romajiasr_full/S001.npz").touch()
    monkeypatch.setattr(audit, "load_emissions_cache", lambda _: None)
    monkeypatch.setattr(audit, "score_line_peaks", lambda *_: None)
    p = '<p><span tts:ruby="container"><span tts:ruby="base">夜空</span><span tts:ruby="text">そら</span></span></p>'
    (tmp_path / "a.ttml").write_text(
        f'<tt xmlns="{audit._TTML_NS}" xmlns:tts="{audit._TTS_NS}"><body><div>{p*3}</div></body></tt>')
    audit.scan_and_package_readings(job_dir=tmp_path, lyrics_archive=tmp_path)
    review = tmp_path / "reading-review"
    entry = json.loads((review / "input/priority-01.txt").read_text().splitlines()[1])
    assert entry["previous"] == entry["next"] == "夜空"
    assert len(entry["repeats"]["夜空"]) == 3 and "first" in entry["prior_notes"][0]
    assert (review / "input/compound-ruby.txt").read_text().count('"song_id"') == 3
    (review / "output/notes.txt").write_text("## S001 A\n已处理 second")
    package_overlong_lines(job_dir=tmp_path, lyrics_archive=tmp_path, min_visual_len=1)
    split = tmp_path / "line-split"
    second = json.loads((split / "input/split-01.txt").read_text().splitlines()[1])
    assert len(second["prior_notes"]) == 2 and "second" in second["prior_notes"][1]
    for stage in [review, split]:
        assert "notes.md" in (stage / "PROMPT.md").read_text()
