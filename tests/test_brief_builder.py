from __future__ import annotations

from pathlib import Path

from lazulite_agent.brief_builder import (
    build_advisory_map,
    build_chunks,
    build_risk_clusters,
    evaluate_all_lines,
    extract_reading_leaves,
)


def _mk_line(idx: int, leaves: list[tuple[str, int, int]], *, bg: bool = False) -> dict:
    words = [
        {"word_id": f"w{idx}_{i}", "text": t, "begin_ms": b, "end_ms": e}
        for i, (t, b, e) in enumerate(leaves)
    ]
    return {
        "line_id": f"L{idx}",
        "text": "".join(t for t, _, _ in leaves),
        "begin_ms": leaves[0][1],
        "end_ms": leaves[-1][2],
        "background_of": f"L{idx - 1}" if bg else None,
        "words": words,
    }


def _mk_cmp_snapshot(
    line_id: str,
    units: list[dict],
    *,
    game_notes: list[dict] | None = None,
    image_path: Path | None = None,
) -> dict:
    snap: dict = {
        "tracks": [
            {"id": "current_saved", "label": "CUR", "name": "current_saved_timeline"},
            {"id": "A", "label": "A", "model_name": "NextFire-karaoke-ja-Latn"},
            {"id": "B", "label": "B", "model_name": "MMS_FA"},
        ],
        "lines": [{"line_id": line_id}],
        "units": units,
        "game_notes": game_notes or [],
    }
    if image_path is not None:
        snap["_image_path"] = str(image_path)
    return snap


def test_extract_reading_leaves_supports_studio_ruby_and_skips_quotes():
    line = {
        "line_id": "L1",
        "words": [
            {"word_id": "w0", "text": "『", "begin_ms": None, "end_ms": None},
            {
                "word_id": "w1",
                "text": "切符",
                "ruby_units": [
                    {"ruby_id": "r1", "reading": "チ", "begin_ms": 1000, "end_ms": 1200},
                    {"ruby_id": "r2", "reading": "ケ", "begin_ms": 1200, "end_ms": 1500},
                ],
            },
            {"word_id": "w2", "text": "ー", "begin_ms": 1500, "end_ms": 1800},
            {"word_id": "w3", "text": "』", "begin_ms": None, "end_ms": None},
        ],
    }
    leaves = extract_reading_leaves(line)
    assert [(lf["id"], lf["text"]) for lf in leaves] == [("r1", "チ"), ("r2", "ケ"), ("w2", "ー")]


def test_build_chunks_slices_with_overlap_and_flags_risks():
    lines = [
        _mk_line(1, [("あ", 1000, 1200), ("っ", 1250, 1400), ("た", 1400, 2600)]),  # gap 50ms, sokuon, long 1200ms
        _mk_line(2, [("い", 3000, 3200), ("く", 3200, 3400)]),  # clean except anomaly
        _mk_line(3, [("う", 4000, 4300)], bg=True),  # bg
    ]
    chunks = build_chunks(
        lines,
        project_id="p1",
        revision="rev1",
        candidate_job_ids=["jobA", "jobB"],
        anomalies_payload={"anomalies": [{"line_id": "L2", "reasons": ["short_unit"]}]},
        phonetics_payload={"lines": [{"line_id": "L1", "low_chars": ["a"]}]},
        chunk_size=2,
        chunk_overlap=1,
    )
    assert len(chunks) == 2
    assert chunks[0].core_line_ids == ["L1", "L2"]
    assert chunks[0].context_line_ids == ["L1", "L2", "L3"]
    assert chunks[1].core_line_ids == ["L3"]
    assert chunks[1].context_line_ids == ["L2", "L3"]

    p1 = chunks[0].profiles[0]
    assert len(p1.long_units) == 1
    assert len(p1.sokuon_units) == 1
    assert len(p1.short_gaps) == 1
    assert p1.needs_review is True
    assert "T1" in p1.triggers
    assert "short_unit" in chunks[0].profiles[1].anomaly_reasons
    assert "Chunk 1" in chunks[0].brief_markdown


def test_t1_to_t4_offline_triage_and_scheme_b_risk_clustering(tmp_path: Path):
    cmp_png = tmp_path / "cmp_L2.png"
    cmp_png.write_bytes(b"\x89PNG\r\n\x1a\n")

    lines = [
        # L1: clean line with short-pause sokuon (flat GAME note, NF near CUR) -> SAFE SKIP
        _mk_line(1, [("ぶ", 1000, 1400), ("っ", 1400, 1500), ("て", 1500, 1800)]),
        # L2: occupied-beat sokuon (GAME note boundary at 2280 inside prev mora) -> T2
        _mk_line(2, [("ケ", 2000, 2400), ("ッ", 2400, 2500), ("ト", 2500, 2900)]),
        # L3: clean line with opposite-direction NF/MMS bias -> SAFE SKIP
        _mk_line(3, [("か", 3000, 3200), ("ぜ", 3200, 3500)]),
        # L4: T3 game_span_gap + T3 tail mismatch
        _mk_line(4, [("を", 4000, 4200), ("か", 4350, 5600)]),
        # L5: T4 true CUR-outlier (both NF and MMS shift +80/+100ms)
        _mk_line(5, [("ち", 6000, 6200), ("を", 6200, 6500)]),
        # L6: background child of L5 -> BG, must stay bound in same cluster as L5
        _mk_line(6, [("ち", 6020, 6500)], bg=True),
        # L7: clean trailing neighbor -> SAFE SKIP
        _mk_line(7, [("お", 7000, 7400)]),
    ]

    snaps = [
        _mk_cmp_snapshot(
            "L1",
            [
                {
                    "unit_id": "w1_1",
                    "line_id": "L1",
                    "text": "っ",
                    "current_saved": {"begin_ms": 1400, "end_ms": 1500},
                    "candidates": {
                        "A": {"in_scope": True, "begin_ms": 1420, "end_ms": 1480, "delta_begin_ms": 20, "delta_end_ms": -20},
                        "B": {"in_scope": True, "begin_ms": 1380, "end_ms": 1500, "delta_begin_ms": -20, "delta_end_ms": 0},
                    },
                }
            ],
            game_notes=[{"onset_ms": 1000, "offset_ms": 1520, "pitch": 63.0}],
        ),
        _mk_cmp_snapshot(
            "L2",
            [
                {
                    "unit_id": "w2_1",
                    "line_id": "L2",
                    "text": "ッ",
                    "current_saved": {"begin_ms": 2400, "end_ms": 2500},
                    "candidates": {
                        "A": {"in_scope": True, "begin_ms": 2420, "end_ms": 2480, "delta_begin_ms": 20, "delta_end_ms": -20},
                        "B": {"in_scope": True, "begin_ms": 2390, "end_ms": 2500, "delta_begin_ms": -10, "delta_end_ms": 0},
                    },
                }
            ],
            game_notes=[
                {"onset_ms": 2000, "offset_ms": 2280, "pitch": 67.0},
                {"onset_ms": 2280, "offset_ms": 2520, "pitch": 63.0},
            ],
            image_path=cmp_png,
        ),
        _mk_cmp_snapshot(
            "L3",
            [
                {
                    "unit_id": "w3_1",
                    "line_id": "L3",
                    "text": "ぜ",
                    "current_saved": {"begin_ms": 3200, "end_ms": 3500},
                    "candidates": {
                        "A": {"in_scope": True, "begin_ms": 3100, "end_ms": 3400, "delta_begin_ms": -100, "delta_end_ms": -100},
                        "B": {"in_scope": True, "begin_ms": 3320, "end_ms": 3520, "delta_begin_ms": 120, "delta_end_ms": 20},
                    },
                }
            ],
        ),
        _mk_cmp_snapshot(
            "L4",
            [
                {
                    "unit_id": "w4_1",
                    "line_id": "L4",
                    "text": "か",
                    "current_saved": {"begin_ms": 4350, "end_ms": 5600},
                    "candidates": {
                        "A": {"in_scope": True, "begin_ms": 4350, "end_ms": 5100, "delta_begin_ms": 0, "delta_end_ms": -500},
                        "B": {"in_scope": True, "begin_ms": 4350, "end_ms": 5600, "delta_begin_ms": 0, "delta_end_ms": 0},
                    },
                }
            ],
            game_notes=[{"onset_ms": 4010, "offset_ms": 4390, "pitch": 60.0}],
        ),
        _mk_cmp_snapshot(
            "L5",
            [
                {
                    "unit_id": "w5_1",
                    "line_id": "L5",
                    "text": "を",
                    "current_saved": {"begin_ms": 6200, "end_ms": 6500},
                    "candidates": {
                        "A": {"in_scope": True, "begin_ms": 6280, "end_ms": 6500, "delta_begin_ms": 80, "delta_end_ms": 0},
                        "B": {"in_scope": True, "begin_ms": 6300, "end_ms": 6500, "delta_begin_ms": 100, "delta_end_ms": 0},
                    },
                }
            ],
        ),
        _mk_cmp_snapshot("L6", []),
        _mk_cmp_snapshot("L7", []),
    ]

    profiles = evaluate_all_lines(lines, compare_snapshots=snaps)
    by_id = {p.line_id: p for p in profiles}
    assert by_id["L1"].needs_review is False
    assert by_id["L3"].needs_review is False
    assert by_id["L7"].needs_review is False
    assert "T2" in by_id["L2"].triggers
    assert "T3" in by_id["L4"].triggers
    assert "T4" in by_id["L5"].triggers
    assert "BG" in by_id["L6"].triggers

    # Cluster size 2 -> Cluster 1: [L2, L4], Cluster 2: [L5, L6] (parent+bg kept together)
    clusters = build_risk_clusters(
        lines,
        project_id="p1",
        revision="rev1",
        compare_snapshots=snaps,
        risk_cluster_size=2,
        filter_mode="hard_skip",
    )
    assert len(clusters) == 2
    assert clusters[0].core_line_ids == ["L2", "L4"]
    assert clusters[0].context_line_ids == ["L1", "L2", "L3", "L4", "L5"]
    assert clusters[0].cached_images == [("L2 (L2)", cmp_png)]
    assert clusters[1].core_line_ids == ["L5", "L6"]
    assert clusters[1].context_line_ids == ["L4", "L5", "L6", "L7"]

    _, adv_md = build_advisory_map(lines, compare_snapshots=snaps)
    assert "命中 4 行" in adv_md
    assert "安全跳过建议 3 行" in adv_md


def test_build_risk_clusters_returns_empty_when_all_safe():
    lines = [_mk_line(1, [("あ", 1000, 1200)]), _mk_line(2, [("い", 1500, 1800)])]
    snaps = [_mk_cmp_snapshot("L1", []), _mk_cmp_snapshot("L2", [])]
    clusters = build_risk_clusters(lines, project_id="p1", revision="rev1", compare_snapshots=snaps)
    assert clusters == []
