import json
import wave
import shutil

import pytest

from lyric_batch import handoff as h
from lyric_batch.clean_io import pack_batches, pull_and_verify
from lyric_batch.languages import pronunciation, review_change
from lyric_batch.line_split import apply_line_splits, package_overlong_lines
from lyric_batch.production import archive_job, confirm
from lyric_batch.reading_audit import apply_neon_reading_reviews
from lyric_batch.romanize import merge_romanization
from lyric_batch.scan import scan_library, update_tracks


@pytest.fixture
def library(tmp_path):
    music = tmp_path / "music"
    album = music / "Sample"
    album.mkdir(parents=True)
    for name in ["a", "b"]:
        with wave.open(str(album / (name + ".wav")), "wb") as f:
            f.setparams((1, 2, 8000, 0, "NONE", ""))
            f.writeframes(bytes(16000))
        (album / (name + ".lrc")).write_text("[00:00.12]夜空\n", encoding="utf-8")
    return music, tmp_path / "archive"


def test_scan_safe_preview_and_rescan(library):
    music, archive = library
    scan_library(music, archive, dry_run=True)
    assert not archive.exists()
    scan_library(music, archive)
    update_tracks(archive / "index.json", {"Sample/a.wav": {"language": "ja", "extra": [1]}})
    before = h.digest(archive / "index.json")
    (music / "Sample/a.wav").rename(music / "a.wav")
    draft = scan_library(music, archive, dry_run=True)
    assert before == h.digest(archive / "index.json")
    assert draft["summary"]["missing_sources"] == 1
    row = scan_library(music, archive)["tracks"]["Sample/a.wav"]
    assert row["source_missing"] and row["language"] == "ja" and row["extra"] == [1]
    with pytest.raises(NotADirectoryError):
        scan_library(music / "absent", archive)


def test_late_reply_cannot_take_over_another_job(library):
    music, archive = library
    scan_library(music, archive)
    path = archive / "index.json"
    update_tracks(path, {"Sample/b.wav": {"clean_file": "new/S001.json"}})
    before = h.digest(path)
    with pytest.raises(ValueError, match="another job"):
        update_tracks(path, {"Sample/a.wav": {"clean_file": "old/S001.json"},
                             "Sample/b.wav": {"clean_file": "old/S002.json"}})
    assert h.digest(path) == before


def test_local_packet_and_missing_reply(tmp_path, library):
    music, archive = library
    scan_library(music, archive)
    res = pack_batches(music, archive, tmp_path, "album", folder="Sample", language="ja",
                       include_untagged=True, max_bytes=1, focus="核对短版")
    assert res["num_batches"] == 2
    job = tmp_path / "album"
    assert h.read(job / "manifest.json")[0]["origin"] == "sidecar"
    assert "核对短版" in (job / "PROMPT.md").read_text()
    assert "Google Drive" not in (job / "START.md").read_text()
    assert str(job) not in (job / "START.md").read_text()
    start = h.status(job)["stages"]["clean"]["sessions"][0]["local_start"]
    assert str(job.resolve()) in start and "PROMPT.md" in start and "output/" in start
    assert "子代理" in start and "夜空" not in start and "核对短版" not in start
    assert "夜空" in (job / "input/batch_01.txt").read_text()
    first = {"song_id": "S001", "status": "ok", "opening": {"first_src": 1, "review": True},
             "metadata": {"artists": ["A"]}, "pre_tier": "solo", "lines": [{"src": 1, "text": "夜空"}]}
    h.save(job / "output/batch_01_cleaned.txt", [first])
    with pytest.raises(ValueError, match="Incomplete"):
        pull_and_verify(archive, tmp_path, "album")
    assert not any((job / "cleaned_songs").iterdir())
    session = h.status(job)["stages"]["clean"]["sessions"][0]
    assert session["missing_files"] == ["batch_02_cleaned.txt"]
    assert "batch_02.txt" in session["local_start"] and "batch_01.txt" not in session["local_start"]
    h.save(job / "output/batch_02_cleaned.txt.txt", [dict(first, song_id="S002")])
    assert "local_start" not in h.status(job)["stages"]["clean"]["sessions"][0]
    report = pull_and_verify(archive, tmp_path, "album")
    assert report["songs_review"] == 2
    path = job / "cleaned_songs/S001.json"
    assert h.read(path)["can_preview"]
    h.save(path, dict(h.read(path), locked=True))
    with pytest.raises(ValueError, match="existing cleaned"):
        pull_and_verify(archive, tmp_path, "album")
    with pytest.raises(FileExistsError):
        pack_batches(music, archive, tmp_path, "album")
    (job / "input/batch_02.txt").write_text("changed")
    with pytest.raises(ValueError, match="input changed"):
        pull_and_verify(archive, tmp_path, "album")


@pytest.mark.parametrize("stage", ["reading-review", "polyphone", "line-split"])
def test_local_review_prompt_is_scoped_to_one_pending_packet(tmp_path, stage):
    job = tmp_path / "local jobs" / "spring"
    job.mkdir(parents=True)
    rows = [{"song_id": sid, "text": "夜空"} for sid in ["S001", "S002"]]
    h.save(job / "manifest.json", rows)
    h.package_rows(job, stage, {"items": ("header", rows)}, sessions=2, chunk_size=1,
                   focus="", upload=None, targets={row["song_id"]: job / "manifest.json" for row in rows})
    first, second = h.packets(job / stage)
    (first / "output/items-01.txt").write_text("[]")
    done, pending = h.status(job)["stages"][stage]["sessions"]
    assert "local_start" not in done
    assert str(second.resolve()) in pending["local_start"]
    assert str(first.resolve()) not in pending["local_start"]
    assert "夜空" not in pending["local_start"]
    h.save(job / stage / "apply_report.json", {})
    assert "local_start" not in h.status(job)["stages"][stage]["sessions"][1]


def test_same_song_stays_together_and_respects_locks(tmp_path):
    (tmp_path / "cleaned_songs").mkdir()
    targets = {}
    pri, comp = [], []
    for i in range(1, 4):
        sid = f"S{i:03d}"
        targets[sid] = tmp_path / "cleaned_songs" / f"{sid}.json"
        h.save(targets[sid], {"lines": [{"text": "夜空", "locked": i == 1}]})
        pri.append(dict(id=sid + "-L1", body="夜空"))
        comp.append(dict(id=f"C{i:04d}", song_id=sid, line=1, body="夜空", surface="夜空", occurrence=1))
    h.package_rows(tmp_path, "reading-review", {"priority": ("head", pri), "compound-ruby": ("head", comp)},
                   sessions=2, chunk_size=1, focus="", upload=None, targets=targets)
    root = tmp_path / "reading-review"
    owners = {}
    for packet in h.packets(root):
        for p in (packet / "input").iterdir():
            src = json.loads(p.read_text().splitlines()[1])
            assert owners.setdefault(h.song_id(src), packet) == packet
            reply = dict(id=src["id"], status="keep")
            if reply["id"].startswith("S"):
                reply.update(status="建议修改", changes=[dict(surface="夜空", reading="よぞら")])
            (packet / "output" / p.name).write_text(json.dumps(reply) + "\n")
    assert len(set(owners.values())) == 2
    report = apply_neon_reading_reviews(job_dir=tmp_path)
    assert report["seen_ids"] == 6
    assert report["touched_songs"] == ["S002", "S003"]
    assert report["skipped_changes"][0]["reason"] == "manual_lock"
    with pytest.raises(ValueError, match="target changed"):
        apply_neon_reading_reviews(job_dir=tmp_path)


def test_split_rejects_stale_target_and_duplicate_replies(tmp_path):
    h.save(tmp_path / "manifest.json", [{"song_id": "S001", "title": "A"}])
    (tmp_path / "align_diag").mkdir()
    h.save(tmp_path / "align_diag/S001_diag.json", {"archive_path": "a.ttml"})
    path = tmp_path / "a.ttml"
    path.write_text('<tt xmlns="http://www.w3.org/ns/ttml"><body><div><p><span>夜</span><span>空</span></p></div></body></tt>')
    package_overlong_lines(job_dir=tmp_path, lyrics_archive=tmp_path, min_visual_len=1)
    out = tmp_path / "line-split/output"
    for ext in (".txt", ".txt.txt"):
        (out / ("split-01" + ext)).write_text('{"id":"S001-L1","status":"keep"}')
    with pytest.raises(ValueError, match="Duplicate result"):
        apply_line_splits(job_dir=tmp_path, lyrics_archive=tmp_path)
    (out / "split-01.txt.txt").unlink()
    path.write_text("manual")
    with pytest.raises(ValueError, match="target changed"):
        apply_line_splits(job_dir=tmp_path, lyrics_archive=tmp_path)
    assert path.read_text() == "manual"


def test_display_and_alignment_are_independent():
    assert pronunciation("jyu4", "yue") == {"ruby": "jyu4", "roman": "jyu", "mms_input": "yu4"}
    assert pronunciation("ng5", "yue")["mms_input"] == "ng5"
    assert pronunciation("ngo5", "yue")["mms_input"] == "no5"
    assert pronunciation("ó͘", "nan-tw")["roman"] == "oo"
    assert review_change("sang1", "saang1", "yue") == "realign"
    assert review_change("wui5", "wui6", "yue") == "update_display"
    assert review_change("sang1", "saang1", "yue", locked=True) == "keep"


def test_romanization_does_not_replace_original_metadata():
    original = ('<tt xmlns="http://www.w3.org/ns/ttml"><head><metadata>'
                '<iTunesMetadata xmlns="http://music.apple.com/lyric-ttml-internal">'
                '<translations>saved</translations></iTunesMetadata></metadata></head>'
                '<body><div><p xml:id="line-1">body</p></div></body></tt>')
    exported = original.replace("<translations>saved</translations>",
        '<transliterations><transliteration><text for="line-1">ruby</text></transliteration></transliterations>')
    merged = merge_romanization(original, exported)
    assert "saved" in merged and "body" in merged and "ruby" in merged
    with pytest.raises(ValueError, match="Unknown transliteration"):
        merge_romanization(original, exported.replace('for="line-1"', 'for="missing"'))


def test_archive_requires_fresh_inputs_and_refuses_overwrite(tmp_path):
    pytest.importorskip("server.publish")
    job = tmp_path / "job"
    for sub in ("archive_stage", "align_diag", "cleaned_songs"):
        (job / sub).mkdir(parents=True)
    archive = tmp_path / "library"
    archive.mkdir()
    h.save(archive / "index.json", {"tracks": {"a.wav": {"status": "cleaned"}}})
    h.save(job / "manifest.json", [{"rel_path": "a.wav", "song_id": "S001"}])
    clean = job / "cleaned_songs/S001.json"
    h.save(clean, {"status": "ok"})
    h.save(job / "align_diag/S001_diag.json", dict(archive_path="a.ttml", tier_final="T0",
           metrics={}, status="aligned_t0", source_digest=h.digest(clean)))
    (job / "archive_stage/a.ttml").write_text('<tt xmlns="http://www.w3.org/ns/ttml"><body><div><p begin="00:01.000" end="00:03.000">Text</p></div></body></tt>')
    assert not archive_job(job, archive)["written"]
    assert not (archive / "a.ttml").exists()
    h.save(clean, {"status": "ok", "lines": []})
    with pytest.raises(ValueError, match="realignment"):
        archive_job(job, archive, write=True)
    h.save(clean, {"status": "ok"})
    assert archive_job(job, archive, write=True)["written"]
    with pytest.raises(FileExistsError):
        archive_job(job, archive, write=True)

def test_confirmation_expires_even_after_realignment(tmp_path):
    pytest.importorskip("server.publish")
    job = tmp_path / "job"
    for sub in ("archive_stage", "align_diag", "cleaned_songs"):
        (job / sub).mkdir(parents=True)
    h.save(tmp_path / "index.json", {"tracks": {"a.wav": {"status": "clean_review"}}})
    h.save(job / "manifest.json", [{"rel_path": "a.wav", "song_id": "S001"}])
    clean = job / "cleaned_songs/S001.json"
    h.save(clean, {"status": "needs_review", "can_preview": False})
    with pytest.raises(ValueError, match="structural"):
        confirm(job, ["S001"], "已听")
    (job / "archive_stage/a.ttml").write_text('<tt xmlns="http://www.w3.org/ns/ttml"><body><div><p begin="00:01.000" end="00:03.000">Text</p></div></body></tt>')
    for text in ("夜空", "星空"):
        h.save(clean, {"status": "needs_review", "can_preview": True, "lines": [{"text": text}]})
        h.save(job / "align_diag/S001_diag.json", dict(archive_path="a.ttml", source_digest=h.digest(clean)))
        with pytest.raises(ValueError, match="review"):
            archive_job(job, tmp_path)
        confirm(job, ["S001"], "已核对首句")
        assert "S001" in archive_job(job, tmp_path)["files"]


@pytest.mark.skipif(not shutil.which("rclone"), reason="rclone is optional")
def test_rclone_local_roundtrip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RCLONE_CONFIG", str(tmp_path / "empty.conf"))
    monkeypatch.setenv("RCLONE_CONFIG_LYRICFIXTURE_TYPE", "local")
    job = tmp_path / "job"
    (job / "input").mkdir(parents=True)
    (job / "input/batch_01.txt").write_text("sample")
    (job / "locations.json").write_text("{}")
    h.write_packet(job, "fixture", "clean", 1, upload="lyricfixture")
    remote = tmp_path / "fixture"
    assert sorted(p.name for p in remote.iterdir()) == ["PROMPT.md", "input", "output"]
    file = remote / "output/batch_01_cleaned.txt"
    file.write_text("[]")
    h.receive(job, "lyricfixture:fixture/output")
    assert (job / "output" / file.name).read_text() == "[]"
    file.write_text("[{}]")
    with pytest.raises(ValueError, match="Conflicting"):
        h.receive(job, "lyricfixture:fixture/output")
    assert (job / "output" / file.name).read_text() == "[]"
