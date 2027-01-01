import pytest

from lyric_batch.handoff import read, save, digest
from lyric_batch.quality import grade, multilingual_metrics, collapsed_line
from lyric_batch.report import main


def japanese(**updates):
    metrics = dict(total_units=100, collapsed_lines=[], lrc_drift_lines=0, ultra_short_ratio=0,
                   gt150_ms=12, true_risk_300=2, unresolved_gaps=0, guessed_readings=0,
                   unannotated_kanji=0, phonetic_low_conf_lines=0, non_japanese=False)
    metrics.update(updates)
    return metrics


def test_japanese_tiers_and_priority():
    assert grade(japanese())[0] == "T0"
    assert grade(japanese(gt150_ms=13))[0] == "T1"
    assert grade(japanese(guessed_readings=1))[0] == "T1"
    assert grade(japanese(has_bg=True))[1] == "aligned_t2_pending_bg"
    assert grade(japanese(has_bg=True, collapsed_lines=[2,3]))[1] == "aligned_t2_anomaly"
    assert grade(japanese(true_risk_300=7), "multi_overlap")[0] == "T3"
    assert grade(japanese(lrc_drift_lines=6))[0] == "T3"
    assert grade(japanese(ultra_short_ratio=.08))[0] == "T3"
    assert collapsed_line([40]*4 + [300]*6)
    assert not collapsed_line([30]*3)


@pytest.mark.parametrize("route,key,limit", [("english","disagreement",4),("mms","source_disagreement",8)])
def test_multilingual_grading(route, key, limit):
    prep = dict(route=route, has_bg=False, lines=[dict(units=[{}]*100)])
    times = {f"L1W{i+1}":[i*100,i*100+100] for i in range(100)}
    def classify(**values):
        multilingual_metrics(prep, times, values)
        return grade(values)
    if route == "mms":
        assert classify()[0] == "T1"
    assert classify(**{key:list(times)[:limit-1]})[0] == "T0"
    assert classify(**{key:list(times)[:limit]})[0] == "T1"
    assert classify(**{key:[]}, interpolated=["L1W2"])[0] == "T1"
    assert classify(**{key:[]}, incomplete_comparison=["L1W3"])[0] == "T1"
    prep["has_bg"] = True
    assert classify()[1] == "aligned_t2_pending_bg"
    assert classify(line_drift=[{}, {}])[1] == "aligned_t2_anomaly"
    for i in range(8):
        times[f"L1W{i+1}"][1] -= 80
    assert classify()[0] == "T3"


def test_report_pending_split_and_stale(tmp_path):
    job = tmp_path
    for name in ("align_diag", "cleaned_songs", "line-split", "prep"):
        (job/name).mkdir()
    save(job/"manifest.json", [dict(song_id=s) for s in ("S001","S002")])
    clean = job/"cleaned_songs/S001.json"
    save(clean, {})
    save(job/"line-split/line_map.json", {"S001-L1":[1,2]})
    save(job/"prep/S001_snapshot.json", dict(source_digest=digest(clean),lines=[dict(units=[dict(surface="字")])]))
    save(job/"align_diag/S001_diag.json", dict(song_id="S001", source_digest=digest(clean),
         status="aligned_t1_pending_refine", metrics=dict(interpolated=["L1W1"]),
         times=dict(L1W1=[1234,1600])))
    main(["--job-dir", str(job)])
    data = read(job/"quality.json")
    assert data["summary"]["T1"]["percent"] == 50
    point = data["songs"][1]["findings"][0]
    assert point["split_lines"] == [1,2] and point["text"] == "字"
    assert "00:00:01.234" in (job/"quality.md").read_text()
    save(clean, {"changed": True})
    main(["--job-dir", str(job)])
    assert read(job/"quality.json")["summary"]["pending"]["count"] == 2


def test_index_grades(tmp_path):
    index = tmp_path/"index.json"
    save(index, {"tracks": {k: {"status": k} for k in
          ["human_done","gpt_no_review","aligned_t0","aligned_t2_anomaly","degraded_t3","pending"]}})
    before = digest(index)
    main(["--index",str(index),"--out-dir",str(tmp_path)])
    rows = read(tmp_path/"quality.json")["songs"]
    assert [r["site_grade"] for r in rows] == [None,"C","B","A","S"]
    assert digest(index) == before
