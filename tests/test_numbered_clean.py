import json
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest
from lyric_batch import clean_io
from lyric_batch.ttml_builder import build_initial_ttml


@pytest.fixture
def job(tmp_path, monkeypatch):
    track = dict(rel_path="a.m4a", vocal_type="vocal", status="pending")
    data = {"tracks": {"a.m4a": track}}
    clean_io.save_index(tmp_path / "index.json", data)
    info = SimpleNamespace(
        title="星☆便り",
        artist_raw="森野",
        artists_suggested=["森野"],
        album="A",
        duration_s=25,
        lyricist=[],
        composer=[],
        arranger=[],
        lyric_kind="line_lrc",
        raw_lyrics="[ti:星☆便り]\n[00:00.01]星?便り - 森野\n[灯：星☆便り：届け！]\n[00:03.21]夜空\n[00:03.21]届け\n【到达】\n[00:06.00]",
    )
    monkeypatch.setattr(clean_io, "read_track_info", lambda *args: info)
    clean_io.pack_batches(tmp_path, tmp_path, tmp_path, "clean")
    folder = tmp_path / "clean"
    (folder / "opening_reference.json").write_text('{"S001":3}')
    song = dict(
        song_id="S001",
        status="ok",
        opening=dict(first_src=3, review=False),
        metadata=dict(artists=["森野"]),
        pre_tier="solo",
        removed_lines=[dict(src=1, reason="tag"), dict(src=2, reason="title_artist")],
        lines=[
            dict(src=3, text="星☆便り：届け！"),
            dict(
                src=4,
                text="夜空",
                time="99:00",
                ruby=[dict(surface="夜空", reading="そら")],
            ),
            dict(src=5, text="届け", translation_src=6, translation="到达"),
        ],
    )
    return folder, song


def pull(folder, songs):
    (folder / "output/batch_01_cleaned.txt").write_text(json.dumps(songs))
    return clean_io.pull_and_verify(
        folder.parent, folder.parent, "clean", skip_download=True
    )


def test_numbered_roundtrip(job):
    folder, song = job
    report = pull(folder, [song])
    assert report["songs_ok"] == 1 and not report["songs_warnings"]
    clean = json.loads((folder / "cleaned_songs/S001.json").read_text())
    assert [l["time"] for l in clean["lines"]] == [None, "00:03.21", "00:03.21"]
    assert clean["removed_lines"][1] == dict(
        src=2, time="00:00.01", text="星?便り - 森野", reason="title_artist"
    )
    paragraphs = ET.fromstring(build_initial_ttml(clean)).findall(".//{*}p")
    assert len(paragraphs) == 3 and paragraphs[0].text == "星☆便り：届け！"
    assert paragraphs[1].get("begin") == "00:03.210"


@pytest.mark.parametrize(
    ("mutate", "issue"),
    [
        (lambda s: s["opening"].update(review=True), "check_opening"),
        (lambda s: s["opening"].update(first_src=2), "check_opening"),
        (lambda s: s["lines"].pop(1), "unaccounted_src:4"),
        (lambda s: s["lines"][2].update(translation_src=4), "duplicate_src:4"),
        (lambda s: s["lines"][2].update(translation_src="6"), "unknown_src:6"),
        (lambda s: s["lines"][1]["ruby"][0].update(surface="空気"), "invalid_ruby:4"),
        (lambda s: s["lines"][0].update(text="星?便り - 森野"), "text_mismatch:3"),
        (lambda s: s["lines"].reverse(), "out_of_order:4"),
        (lambda s: s["removed_lines"][1].update(reason="empty"), "nonempty_src:2"),
    ],
)
def test_review(job, mutate, issue):
    folder, song = job
    mutate(song)
    report = pull(folder, [song])
    assert report["songs_review"] == 1
    assert issue in report["songs_warnings"][0]["warnings"]
    assert (
        json.loads((folder / "cleaned_songs/S001.json").read_text())["status"]
        == "needs_review"
    )
    assert (
        clean_io.load_index(folder.parent / "index.json")["tracks"]["a.m4a"]["status"]
        == "clean_review"
    )


@pytest.mark.parametrize("first", [2, 4])
def test_self_consistent_bad_opening(job, first):
    folder, song = job
    song["opening"]["first_src"] = first
    if first == 2:
        song["removed_lines"].pop()
        song["lines"].insert(0, dict(src=2, text="星?便り - 森野"))
    else:
        song["lines"].pop(0)
        song["removed_lines"].append(dict(src=3, reason="tag"))
    report = pull(folder, [song])
    assert report["songs_warnings"][0]["warnings"] == [
        f"unexpected_first_src:{first},expected:3"
    ]


def test_repeated_song(job):
    folder, song = job
    with pytest.raises(ValueError, match="duplicate"):
        pull(folder, [song, song])
    assert not (folder / "cleaned_songs/S001.json").exists()


def test_legacy(job):
    folder, song = job
    (folder / "packet.json").unlink()  # pre-packet format
    (folder / "opening_reference.json").unlink()
    manifest = json.loads((folder / "manifest.json").read_text())
    del manifest[0]["source_count"]
    (folder / "manifest.json").write_text(json.dumps(manifest))
    (folder / "input/batch_01.txt").write_text("=== not numbered")
    del song["opening"]
    assert pull(folder, [song])["songs_ok"] == 1
    assert (
        len(
            ET.fromstring(build_initial_ttml(song | {"title": "星☆便り"})).findall(
                ".//{*}p"
            )
        )
        == 2
    )


def test_multiple_timestamps():
    assert (
        clean_io._expand_multi_timestamp_lrc("[00:05][00:01]a\n[00:03]b")
        == "[00:01]a\n[00:03]b\n[00:05]a"
    )


def test_empty_song():
    assert not clean_io._restore_numbered_song(
        dict(status="not_found", lines=[], opening=dict(first_src=None, review=False)),
        dict(title="A", rel_path="a", source_count=0),
        "<EMPTY>",
    )


@pytest.mark.parametrize(
    ("text", "reason"),
    [("…", "pause_marker:1"), ("空へ【飞向【天空】】", "check_translation:1")],
)
def test_cleanup_residue(text, reason):
    song = dict(
        status="ok",
        opening=dict(first_src=1, review=False),
        lines=[dict(src=1, text=text)],
    )
    issues = clean_io._restore_numbered_song(
        song, dict(title="A", rel_path="a", source_count=1), "1|" + text
    )
    assert issues == [reason]


def test_possible_enclosed_reading_is_flagged_without_deleting_text():
    text = "夜空ーソラーへ"
    song = dict(
        status="ok",
        opening=dict(first_src=1, review=False),
        lines=[dict(src=1, text=text)],
    )
    issues = clean_io._restore_numbered_song(
        song, dict(title="A", rel_path="a", source_count=1), "1|" + text
    )
    assert issues == ["check_inline_reading:1"]
    assert song["lines"][0]["text"] == text


def test_pack_folders_and_fetched_lyrics(job, monkeypatch):
    folder, _ = job
    root = folder.parent
    tracks = {
        name: dict(rel_path=name, folder=name, status="pending" if name == "a" else "untagged_vocal_type",
                   vocal_type="vocal" if name == "a" else None)
        for name in "abc"
    }
    clean_io.save_index(root / "index.json", {"tracks": tracks})
    info = clean_io.read_track_info()
    info.raw_lyrics = ""
    info.lyric_kind = "empty"
    info.vocal_type = None
    (root / "S001.lrc").write_text("[00:01.00]星")
    options = dict(folders=["b", "a"], fetched_lyrics=root)
    assert clean_io.pack_batches(root, root, root, "clean", **options)["total_selected"] == 1
    clean_io.pack_batches(root, root, root, "clean", include_untagged=True, **options)
    rows = json.loads((folder / "manifest.json").read_text())
    assert [(r["rel_path"], r["origin"]) for r in rows] == [("b", "fetched"), ("a", "empty")]
    assert "<EMPTY_FETCH_WEB>" in (folder / "input/batch_01.txt").read_text()
    info.vocal_type = "instrumental"
    assert clean_io.pack_batches(root, root, root, "clean", include_untagged=True, **options)["total_selected"] == 1
    with pytest.raises(ValueError):
        clean_io.pack_batches(root, root, root, "clean", include_untagged=True)


def test_web_source_rows():
    song = dict(status="ok", lines=[dict(src=1, text="星")], opening=dict(first_src=1, review=False))
    manifest = dict(title="A", rel_path="a", source_count=0)
    assert clean_io._restore_numbered_song(song, manifest, "<EMPTY_FETCH_WEB>") == ["missing_web_source"]
    song.update(source="web_fetched", source_url="https://example.org/song", source_lines=["星"])
    assert not clean_io._restore_numbered_song(song, manifest, "<EMPTY_FETCH_WEB>")
    assert song["lines"][0]["time"] is None


def test_session_groups_pack_and_pull(job):
    folder, _ = job
    root = folder.parent
    tracks = {
        "f1/a.m4a": dict(rel_path="f1/a.m4a", folder="f1", title="Song A", status="pending", vocal_type="vocal"),
        "f2/b.m4a": dict(rel_path="f2/b.m4a", folder="f2", title="Song B", status="pending", vocal_type="vocal"),
    }
    clean_io.save_index(root / "index.json", {"tracks": tracks})
    fetched = root / "fetched"
    fetched.mkdir()
    (fetched / "by_rel.json").write_text(json.dumps({"f2/b.m4a": "[00:02.00]光"}), encoding="utf-8")
    info = clean_io.read_track_info()
    info.raw_lyrics = ""
    info.lyric_kind = "empty"
    info.artists_suggested = ["A", "B"]

    res = clean_io.pack_batches(
        root, root, root, "sessjob",
        batch_size=1,
        fetched_lyrics=fetched,
        session_groups=[("s1", ["f1"]), ("s2", ["f2"])],
    )
    assert res["total_selected"] == 2
    assert res["overlap_candidates"] == 2
    assert (root / "sessjob/sessions/s1/input/batch_01.txt").is_file()
    assert (root / "sessjob/sessions/s2/input/batch_01.txt").is_file()
    assert "overlap_check: true" in (root / "sessjob/sessions/s2/input/batch_01.txt").read_text(encoding="utf-8")

    s1_out = [dict(
        song_id="S001", status="not_found", pre_tier="solo",
        opening=dict(first_src=None, review=False),
        metadata=dict(artists=["A"]), removed_lines=[], lines=[],
    )]
    s2_out = [dict(
        song_id="S002", status="ok", pre_tier="multi_alternate",
        opening=dict(first_src=1, review=False),
        metadata=dict(artists=["A", "B"]), removed_lines=[],
        lines=[dict(src=1, text="光", singers=["A"], bg=False, bg_spans=[], ruby=[], translation=None)],
    )]
    (root / "sessjob/sessions/s1/output/batch_01_cleaned.txt").write_text(json.dumps(s1_out), encoding="utf-8")
    (root / "sessjob/sessions/s2/output/batch_01_cleaned.txt").write_text(json.dumps(s2_out), encoding="utf-8")
    rep = clean_io.pull_and_verify(root, root, "sessjob", skip_download=True)
    assert rep["songs_ok"] == 1 and rep["songs_not_found"] == 1 and not rep["missing_songs"]


def test_pack_skips_pre_existing_archive(job):
    folder, _ = job
    root = folder.parent
    (root / "pre/human-align").mkdir(parents=True)
    (root / "pre/human-align/Song A.ttml").write_text("<tt/>", encoding="utf-8")
    tracks = {
        "f1/01 - Song A.m4a": dict(rel_path="f1/01 - Song A.m4a", folder="f1", title="Song A", status="pending", vocal_type="vocal"),
        "f1/02 - Song B.m4a": dict(rel_path="f1/02 - Song B.m4a", folder="f1", title="Song B", status="pending", vocal_type="vocal"),
    }
    clean_io.save_index(root / "index.json", {"tracks": tracks})
    res = clean_io.pack_batches(root, root, root, "precheck", folder="f1")
    assert res["total_selected"] == 1
    assert len(res["skipped_pre_existing"]) == 1


def test_remote_duplicate_detection_and_rescue_adoption(monkeypatch):

    class FakeProc:
        stdout = json.dumps([
            {"Name": "batch_01_cleaned.txt", "ID": "id1", "ModTime": "t1", "IsDir": False},
            {"Name": "batch_01_cleaned.txt", "ID": "id2", "ModTime": "t2", "IsDir": False},
        ])

    monkeypatch.setattr(clean_io.subprocess, "run", lambda *a, **kw: FakeProc())
    with pytest.raises(RuntimeError, match="Duplicate remote files"):
        clean_io._check_remote_duplicates("gdrive:test")

def test_rescue_adoption():
    pytest.importorskip("torch")
    pytest.importorskip("lazulite")
    from lyric_batch.demucs_rescue import should_adopt_rescue

    bs = {"tier_final": "T3", "metrics": {"collapsed_lines": [1, 2], "lrc_drift_lines": 3, "exported_lt25": 1, "true_risk_300": 10, "unresolved_gaps": 0}}
    dm_good = {"tier_final": "T1", "metrics": {"collapsed_lines": [], "lrc_drift_lines": 1, "exported_lt25": 0, "true_risk_300": 4, "unresolved_gaps": 0}}
    dm_bad = {"tier_final": "T2", "metrics": {"collapsed_lines": [1, 2, 3], "lrc_drift_lines": 0, "exported_lt25": 0, "true_risk_300": 2, "unresolved_gaps": 0}}
    assert should_adopt_rescue(bs, dm_good) is True
    assert should_adopt_rescue(bs, dm_bad) is False


def test_sanitize_redundant_and_ocr_ruby():
    song = {
        "lines": [
            {
                "text": "満杯にふくらむス一ツケ一スに キミ一人だけ",
                "ruby": [
                    {"surface": "一", "reading": "ー"},
                    {"surface": "一", "reading": "ー"},
                    {"surface": "一", "reading": "ひと"},
                ],
            },
            {
                "text": "カタカナとひらがな",
                "ruby": [
                    {"surface": "カタ", "reading": "かた"},
                    {"surface": "ー", "reading": "ー"},
                ],
            },
        ]
    }
    n = clean_io.sanitize_redundant_and_ocr_ruby(song)
    assert n == 3
    assert song["lines"][0]["text"] == "満杯にふくらむスーツケースに キミ一人だけ"
    assert song["lines"][0]["ruby"] == [{"surface": "一", "reading": "ひと"}]
    assert song["lines"][1]["ruby"] == [{"surface": "ー", "reading": "ー"}] or song["lines"][1]["ruby"] == []


def test_edit_block_and_drive_notes(job):
    folder, song = job
    song["lines"][1:] = [dict(srcs=[4, 5], lines=[
        dict(anchor_src=4, text="夜"),
        dict(anchor_src=None, text="空届け", translation_src=6, translation="到达"),
    ])]
    out = folder / "output"
    (out / "notes.md.txt").write_text("## S001 星☆便り\n待听审")
    (out / "batch_01_cleaned.txt.txt").write_text(json.dumps([song]))
    report = clean_io.pull_and_verify(folder.parent, folder.parent, "clean", skip_download=True)
    assert report["songs_ok"] == 1
    result = json.loads((folder / "cleaned_songs/S001.json").read_text())
    assert [line["time"] for line in result["lines"]] == [None, "00:03.21", None]
    assert "待听审" in (folder / "review-notes.md").read_text()


def test_changed_text_and_invalid_anchor_need_review(job):
    folder, song = job
    song["lines"][1] = dict(srcs=[4], lines=[dict(anchor_src=5, text="夜半")])
    warnings = pull(folder, [song])["songs_warnings"][0]["warnings"]
    assert {"check_edit:4", "invalid_anchor:5"} <= set(warnings)


def test_track_patch_preserves_other_updates(tmp_path):
    path = tmp_path / "index.json"
    clean_io.save_index(path, {"tracks": {"a": {"status": "pending"}, "b": {"status": "pending"}}})
    clean_io.update_tracks(path, {"b": {"status": "cleaned"}})
    clean_io.update_tracks(path, {"a": {"tier_pre": "solo"}})
    assert clean_io.load_index(path)["tracks"]["b"]["status"] == "cleaned"
