from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _is_nonpronouncing_text(text: str) -> bool:
    """Match Studio's nonpronouncing() rule: whitespace + Unicode punctuation, excluding prolonged sound marks."""
    if not text or not text.strip():
        return True
    for ch in text:
        if ch in {"ー", "〜", "～", "~"}:
            return False
        if ch.isspace():
            continue
        if not unicodedata.category(ch).startswith("P"):
            return False
    return True


@dataclass
class LineRiskProfile:
    line_number: int
    line_id: str
    text: str
    begin_ms: int | None
    end_ms: int | None
    is_background: bool
    background_of: str | None
    leaf_count: int
    triggers: list[str] = field(default_factory=list)  # e.g. ["T1", "T2", "T3", "T4", "BG"]
    trigger_details: list[dict[str, Any]] = field(default_factory=list)
    long_units: list[dict[str, Any]] = field(default_factory=list)
    sokuon_units: list[dict[str, Any]] = field(default_factory=list)
    short_gaps: list[dict[str, Any]] = field(default_factory=list)
    anomaly_reasons: list[str] = field(default_factory=list)
    phonetics_flags: list[str] = field(default_factory=list)
    compare_image_path: Path | None = None
    needs_review: bool = False


@dataclass
class ChunkSpec:
    chunk_index: int
    start_line_num: int
    end_line_num: int
    core_line_ids: list[str]
    context_line_ids: list[str]
    profiles: list[LineRiskProfile]
    brief_markdown: str
    cached_images: list[tuple[str, Path]] = field(default_factory=list)


def extract_reading_leaves(line: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract the pronouncing reading-leaf stream (ruby leaves if present, else pronouncing body words)."""
    leaves: list[dict[str, Any]] = []
    for word in line.get("words") or []:
        word_id = word.get("word_id") or word.get("id")
        rubies = word.get("ruby_units") or word.get("ruby") or []
        if rubies:
            for r in rubies:
                leaves.append(
                    {
                        "id": r.get("ruby_id") or r.get("id"),
                        "word_id": word_id,
                        "text": str(r.get("reading") or r.get("text") or ""),
                        "begin_ms": r.get("begin_ms"),
                        "end_ms": r.get("end_ms"),
                        "kind": "ruby",
                    }
                )
        else:
            text = str(word.get("text") or "")
            if _is_nonpronouncing_text(text):
                continue
            leaves.append(
                {
                    "id": word_id,
                    "word_id": word_id,
                    "text": text,
                    "begin_ms": word.get("begin_ms"),
                    "end_ms": word.get("end_ms"),
                    "kind": "word",
                }
            )
    return leaves


def _resolve_model_labels(tracks: list[dict[str, Any]]) -> tuple[str | None, str | None]:
    """Identify candidate labels ('A'/'B') corresponding to NextFire and MMS_FA."""
    nf_label: str | None = None
    mms_label: str | None = None
    other_labels: list[str] = []
    for tr in tracks:
        label = str(tr.get("label") or tr.get("id") or "")
        if label in {"CUR", "current_saved", ""}:
            continue
        model_name = str(tr.get("model_name") or tr.get("name") or "").lower()
        if "nextfire" in model_name and nf_label is None:
            nf_label = label
        elif "mms" in model_name and mms_label is None:
            mms_label = label
        else:
            other_labels.append(label)
    if nf_label is None and other_labels:
        nf_label = other_labels.pop(0)
    if mms_label is None and other_labels:
        mms_label = other_labels.pop(0)
    return nf_label, mms_label


def index_comparison_snapshots(
    snapshots: list[dict[str, Any]] | dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Normalize compare_alignment_results payloads into a per-line lookup map."""
    if not snapshots:
        return {}
    rows = list(snapshots.values()) if isinstance(snapshots, dict) else list(snapshots)
    by_line: dict[str, dict[str, Any]] = {}
    for snap in rows:
        if not isinstance(snap, dict):
            continue
        nf_label, mms_label = _resolve_model_labels(snap.get("tracks") or [])
        notes = [n for n in (snap.get("game_notes") or []) if isinstance(n, dict)]
        img_raw = snap.get("_image_path") or snap.get("image_path")
        img_path = Path(img_raw) if img_raw else None

        units_by_line: dict[str, list[dict[str, Any]]] = {}
        for u in snap.get("units") or []:
            if not isinstance(u, dict):
                continue
            lid = str(u.get("line_id") or "")
            if lid:
                units_by_line.setdefault(lid, []).append(u)

        target_lids = list(units_by_line.keys())
        if not target_lids:
            for ln in snap.get("lines") or []:
                if isinstance(ln, dict) and ln.get("line_id"):
                    target_lids.append(str(ln["line_id"]))

        for lid in target_lids:
            entry = by_line.setdefault(
                lid,
                {
                    "units_by_id": {},
                    "game_notes": [],
                    "nf_label": nf_label,
                    "mms_label": mms_label,
                    "image_path": None,
                },
            )
            if nf_label:
                entry["nf_label"] = nf_label
            if mms_label:
                entry["mms_label"] = mms_label
            if img_path is not None and entry["image_path"] is None:
                entry["image_path"] = img_path
            for u in units_by_line.get(lid, []):
                uid = str(u.get("unit_id") or "")
                if uid:
                    entry["units_by_id"][uid] = u
            if notes:
                existing_keys = {(n.get("onset_ms"), n.get("offset_ms")) for n in entry["game_notes"]}
                for n in notes:
                    key = (n.get("onset_ms"), n.get("offset_ms"))
                    if key not in existing_keys:
                        entry["game_notes"].append(n)
                        existing_keys.add(key)
    return by_line


def _index_anomalies(anomalies_payload: dict[str, Any] | None) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    if not isinstance(anomalies_payload, dict):
        return out
    for key in ("anomalies", "candidates", "flagged_lines", "lines", "items"):
        rows = anomalies_payload.get(key)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            lid = str(row.get("line_id") or row.get("id") or "")
            if not lid:
                continue
            reasons = row.get("reasons") or row.get("flags") or ([row["reason"]] if row.get("reason") else ["flagged"])
            out.setdefault(lid, []).extend(str(r) for r in reasons)
    return out


def _index_phonetics(phonetics_payload: dict[str, Any] | None) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    if not isinstance(phonetics_payload, dict):
        return out
    for row in phonetics_payload.get("lines") or []:
        if not isinstance(row, dict):
            continue
        lid = str(row.get("line_id") or "")
        if not lid:
            continue
        low_chars = row.get("low_chars") or []
        if low_chars:
            out.setdefault(lid, []).append(f"low_chars={len(low_chars)}")
        if row.get("warning") or row.get("mismatch"):
            out.setdefault(lid, []).append(str(row.get("warning") or "phonetic_mismatch"))
    return out


def _cand_info(unit_cmp: dict[str, Any] | None, label: str | None) -> dict[str, Any] | None:
    if not unit_cmp or not label:
        return None
    cand = (unit_cmp.get("candidates") or {}).get(label)
    if not isinstance(cand, dict) or cand.get("in_scope") is False:
        return None
    return cand


def analyze_line_risk(
    line: dict[str, Any],
    line_number: int,
    *,
    anomaly_by_line: dict[str, list[str]] | None = None,
    phonetics_by_line: dict[str, list[str]] | None = None,
    compare_by_line: dict[str, dict[str, Any]] | None = None,
    long_unit_threshold_ms: int = 1000,
    sokuon_nf_early_ms: int = 100,
    tail_nf_diff_ms: int = 250,
    cur_outlier_ms: int = 60,
) -> LineRiskProfile:
    """Evaluate unified T1-T4 risk triggers for a single lyric line using offline JSON data."""
    line_id = str(line.get("id") or line.get("line_id") or "")
    leaves = extract_reading_leaves(line)
    long_units: list[dict[str, Any]] = []
    sokuon_units: list[dict[str, Any]] = []
    short_gaps: list[dict[str, Any]] = []
    triggers: list[str] = []
    trigger_details: list[dict[str, Any]] = []
    missing_timing = False

    cmp_entry = (compare_by_line or {}).get(line_id)
    units_by_id: dict[str, dict[str, Any]] = (cmp_entry or {}).get("units_by_id") or {}
    game_notes: list[dict[str, Any]] = (cmp_entry or {}).get("game_notes") or []
    nf_label: str | None = (cmp_entry or {}).get("nf_label")
    mms_label: str | None = (cmp_entry or {}).get("mms_label")
    compare_image_path: Path | None = (cmp_entry or {}).get("image_path")

    def _add_trigger(code: str, detail: dict[str, Any]) -> None:
        if code not in triggers:
            triggers.append(code)
        trigger_details.append({"trigger": code, **detail})

    timed_indices = [
        idx
        for idx, lf in enumerate(leaves)
        if lf["begin_ms"] is not None and lf["end_ms"] is not None and lf["end_ms"] > lf["begin_ms"]
    ]
    last_timed_idx = timed_indices[-1] if timed_indices else -1

    prev_leaf: dict[str, Any] | None = None
    for idx, leaf in enumerate(leaves):
        uid = str(leaf.get("id") or "")
        b = leaf["begin_ms"]
        e = leaf["end_ms"]
        text = leaf["text"]
        unit_cmp = units_by_id.get(uid)
        nf = _cand_info(unit_cmp, nf_label)
        mms = _cand_info(unit_cmp, mms_label)

        if b is None or e is None or e <= b:
            missing_timing = True
            _add_trigger("T1", {"kind": "missing_or_invalid_timing", "unit_id": uid, "text": text})
            continue

        dur = e - b
        if dur >= long_unit_threshold_ms:
            long_units.append({"id": uid, "text": text, "begin_ms": b, "end_ms": e, "duration_ms": dur})

        # Inline gap checks (T1 short gap <100ms, T3 GAME note bridging >=100ms gap)
        if prev_leaf is not None and prev_leaf["end_ms"] is not None:
            gap = b - prev_leaf["end_ms"]
            if 0 < gap < 100:
                short_gaps.append({"prev": prev_leaf["text"], "next": text, "gap_ms": gap, "at_ms": b})
                _add_trigger(
                    "T1",
                    {
                        "kind": "short_gap_lt_100ms",
                        "prev_unit_id": prev_leaf["id"],
                        "next_unit_id": uid,
                        "gap_ms": gap,
                        "at_ms": b,
                    },
                )
            elif gap >= 100 and game_notes:
                gap_start = prev_leaf["end_ms"]
                gap_end = b
                bridging = [
                    n
                    for n in game_notes
                    if n.get("onset_ms") is not None
                    and n.get("offset_ms") is not None
                    and n["onset_ms"] < gap_start + 50
                    and n["offset_ms"] > gap_end - 50
                    and (n["offset_ms"] - n["onset_ms"]) >= 100
                ]
                if bridging:
                    _add_trigger(
                        "T3",
                        {
                            "kind": "game_span_gap",
                            "prev_unit_id": prev_leaf["id"],
                            "prev_text": prev_leaf["text"],
                            "next_unit_id": uid,
                            "next_text": text,
                            "gap_ms": gap,
                            "gap_range_ms": [gap_start, gap_end],
                            "bridging_notes": bridging[:2],
                        },
                    )

        # T2: Occupied-beat sokuon risk (GAME boundary inside preceding mora OR NF >= 100ms earlier)
        if "っ" in text or "ッ" in text:
            sokuon_units.append({"id": uid, "text": text, "begin_ms": b, "end_ms": e})
            nf_b = nf.get("begin_ms") if nf else None
            nf_early = (b - nf_b) if isinstance(nf_b, int) else None
            inner_note_bounds: list[int] = []
            if prev_leaf is not None and prev_leaf["begin_ms"] is not None and game_notes:
                lo = prev_leaf["begin_ms"] + 80
                hi = b - 30
                if lo <= hi:
                    for n in game_notes:
                        for edge in (n.get("onset_ms"), n.get("offset_ms")):
                            if isinstance(edge, (int, float)) and lo <= edge <= hi:
                                edge_i = int(round(edge))
                                if edge_i not in inner_note_bounds:
                                    inner_note_bounds.append(edge_i)
            if inner_note_bounds or (nf_early is not None and nf_early >= sokuon_nf_early_ms):
                _add_trigger(
                    "T2",
                    {
                        "kind": "sokuon_beat_bearing_risk",
                        "unit_id": uid,
                        "text": text,
                        "cur": [b, e],
                        "nf": [nf.get("begin_ms"), nf.get("end_ms")] if nf else None,
                        "mms": [mms.get("begin_ms"), mms.get("end_ms")] if mms else None,
                        "game_inner_boundaries_ms": sorted(inner_note_bounds),
                        "nf_early_ms": nf_early,
                    },
                )
            elif cmp_entry is None:
                # Without comparison / GAME data, keep sokuon visible for manual review.
                _add_trigger(
                    "T2",
                    {
                        "kind": "sokuon_unverified",
                        "unit_id": uid,
                        "text": text,
                        "cur": [b, e],
                    },
                )

        # T3 (tail/long-unit mismatch): |CUR.end - NF.end| >= 250ms on line end or >=500ms unit
        if nf and isinstance(nf.get("end_ms"), int):
            nf_e = nf["end_ms"]
            end_diff = e - nf_e
            is_long_or_tail = (idx == last_timed_idx) or (dur >= 500) or ((nf_e - b) >= 500)
            if is_long_or_tail and abs(end_diff) >= tail_nf_diff_ms:
                _add_trigger(
                    "T3",
                    {
                        "kind": "tail_or_long_mismatch",
                        "direction": "cur_longer" if end_diff > 0 else "nf_longer",
                        "unit_id": uid,
                        "text": text,
                        "is_line_end": idx == last_timed_idx,
                        "cur": [b, e],
                        "nf": [nf.get("begin_ms"), nf_e],
                        "mms": [mms.get("begin_ms"), mms.get("end_ms")] if mms else None,
                        "cur_minus_nf_end_ms": end_diff,
                    },
                )

        # T4: True CUR-outlier (NF and MMS deviate from CUR in the same direction by >= 60ms)
        if nf and mms:
            for side, key in (("begin", "delta_begin_ms"), ("end", "delta_end_ms")):
                d_nf = nf.get(key)
                d_mms = mms.get(key)
                if isinstance(d_nf, int) and isinstance(d_mms, int):
                    if (d_nf > 0 and d_mms > 0) or (d_nf < 0 and d_mms < 0):
                        if min(abs(d_nf), abs(d_mms)) >= cur_outlier_ms:
                            _add_trigger(
                                "T4",
                                {
                                    "kind": f"cur_outlier_{side}",
                                    "unit_id": uid,
                                    "text": text,
                                    "cur": [b, e],
                                    "delta_nf_ms": d_nf,
                                    "delta_mms_ms": d_mms,
                                    "nf": [nf.get("begin_ms"), nf.get("end_ms")],
                                    "mms": [mms.get("begin_ms"), mms.get("end_ms")],
                                },
                            )

        prev_leaf = leaf

    anomalies = list((anomaly_by_line or {}).get(line_id, []))
    if anomalies:
        _add_trigger("T1", {"kind": "studio_anomaly", "reasons": anomalies})
    if missing_timing and "missing_or_invalid_timing" not in anomalies:
        anomalies.append("missing_or_invalid_timing")

    phonetics = list((phonetics_by_line or {}).get(line_id, []))
    bg_of = line.get("background_of")
    is_bg = bool(bg_of or line.get("is_background"))
    if is_bg:
        _add_trigger("BG", {"kind": "background_line", "background_of": bg_of})

    # When offline comparison data exists, rely strictly on T1-T4 + BG (do not trigger on clean long notes).
    # Without comparison data, preserve legacy fallback visibility for long_units / phonetics.
    if compare_by_line:
        needs_review = bool(triggers)
    else:
        needs_review = bool(triggers or long_units or sokuon_units or short_gaps or anomalies or phonetics or is_bg)

    return LineRiskProfile(
        line_number=line_number,
        line_id=line_id,
        text=str(line.get("text") or ""),
        begin_ms=line.get("begin_ms"),
        end_ms=line.get("end_ms"),
        is_background=is_bg,
        background_of=str(bg_of) if bg_of else None,
        leaf_count=len(leaves),
        triggers=triggers,
        trigger_details=trigger_details,
        long_units=long_units,
        sokuon_units=sokuon_units,
        short_gaps=short_gaps,
        anomaly_reasons=anomalies,
        phonetics_flags=phonetics,
        compare_image_path=compare_image_path,
        needs_review=needs_review,
    )


def _format_brief(
    *,
    title: str,
    project_id: str,
    revision: str,
    candidate_job_ids: list[str] | None,
    core: list[LineRiskProfile],
    context_only: list[LineRiskProfile],
    filter_mode: str,
) -> str:
    lines_md = [
        f"## {title}",
        "",
        f"- `project_id`: `{project_id}`",
        f"- `revision`（进入本段前）: `{revision}`",
        f"- `filter_mode`: `{filter_mode}`",
        f"- 核心负责 `core_line_ids`（{'仅允许修改这些行' if filter_mode == 'hard_skip' else '优先检查这些行'}）: `{json.dumps([p.line_id for p in core])}`",
        f"- 只读上下文 `context_line_ids`: `{json.dumps([p.line_id for p in context_only])}`",
    ]
    if candidate_job_ids:
        lines_md.append(f"- 候选对齐任务 `job_ids`（注意绑定初轴修订）: `{json.dumps(candidate_job_ids)}`")

    lines_md.extend(
        [
            "",
            "### 核心行风险画像",
            "| 行号 | line_id | 范围 (ms) | 类型 | 命中触发器 | 正文 |",
            "| ---: | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for p in core:
        tag_str = ", ".join(p.triggers) if p.triggers else "无显著风险"
        rng = f"{p.begin_ms}-{p.end_ms}" if p.begin_ms is not None and p.end_ms is not None else "MISSING"
        lines_md.append(
            f"| L{p.line_number} | `{p.line_id}` | {rng} | {'背景' if p.is_background else '主唱'} | {tag_str} | {p.text} |"
        )

    if context_only:
        lines_md.extend(
            [
                "",
                "### 只读邻行区间参考",
                "| 行号 | line_id | 范围 (ms) | 正文 |",
                "| ---: | :--- | :--- | :--- |",
            ]
        )
        for p in context_only:
            rng = f"{p.begin_ms}-{p.end_ms}" if p.begin_ms is not None and p.end_ms is not None else "MISSING"
            lines_md.append(f"| L{p.line_number} | `{p.line_id}` | {rng} | {p.text} |")

    detailed_items = [
        {
            "line_number": p.line_number,
            "line_id": p.line_id,
            "triggers": p.triggers,
            "details": p.trigger_details,
            **({"compare_image": p.compare_image_path.name} if p.compare_image_path else {}),
        }
        for p in core
        if p.trigger_details or p.needs_review
    ]
    if detailed_items:
        lines_md.extend(
            [
                "",
                "### 命中单元精确坐标与触发明细（JSON）",
                "```json",
                json.dumps(detailed_items, ensure_ascii=False, indent=2),
                "```",
            ]
        )
    return "\n".join(lines_md)


def evaluate_all_lines(
    lyrics_lines: list[dict[str, Any]],
    *,
    anomalies_payload: dict[str, Any] | None = None,
    phonetics_payload: dict[str, Any] | None = None,
    compare_snapshots: list[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
) -> list[LineRiskProfile]:
    anomaly_map = _index_anomalies(anomalies_payload)
    phonetics_map = _index_phonetics(phonetics_payload)
    compare_map = index_comparison_snapshots(compare_snapshots)
    return [
        analyze_line_risk(
            line,
            idx + 1,
            anomaly_by_line=anomaly_map,
            phonetics_by_line=phonetics_map,
            compare_by_line=compare_map,
        )
        for idx, line in enumerate(lyrics_lines)
    ]


def build_risk_clusters(
    lyrics_lines: list[dict[str, Any]],
    *,
    project_id: str,
    revision: str,
    candidate_job_ids: list[str] | None = None,
    anomalies_payload: dict[str, Any] | None = None,
    phonetics_payload: dict[str, Any] | None = None,
    compare_snapshots: list[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
    risk_cluster_size: int = 5,
    filter_mode: str = "hard_skip",
) -> list[ChunkSpec]:
    """Scheme B: cluster only T1-T4 flagged risk lines (binding parent/bg pairs) with +-1 read-only neighbors."""
    if not lyrics_lines:
        return []
    risk_cluster_size = max(1, risk_cluster_size)
    all_profiles = evaluate_all_lines(
        lyrics_lines,
        anomalies_payload=anomalies_payload,
        phonetics_payload=phonetics_payload,
        compare_snapshots=compare_snapshots,
    )
    risk_indices = [i for i, p in enumerate(all_profiles) if p.needs_review]
    if not risk_indices:
        return []

    # Group parent main line and its background_of child lines into indivisible atomic units.
    risk_set = set(risk_indices)
    idx_by_id = {p.line_id: i for i, p in enumerate(all_profiles)}
    visited: set[int] = set()
    atomic_groups: list[list[int]] = []
    for idx in risk_indices:
        if idx in visited:
            continue
        p = all_profiles[idx]
        group = [idx]
        visited.add(idx)
        # If this is a background line whose parent is also in risk_set, attach parent.
        if p.background_of and p.background_of in idx_by_id:
            parent_idx = idx_by_id[p.background_of]
            if parent_idx in risk_set and parent_idx not in visited:
                group.append(parent_idx)
                visited.add(parent_idx)
        # Attach any background children of lines currently in group.
        group_ids = {all_profiles[g].line_id for g in group}
        for other_idx in risk_indices:
            if other_idx in visited:
                continue
            if all_profiles[other_idx].background_of in group_ids:
                group.append(other_idx)
                visited.add(other_idx)
        group.sort()
        atomic_groups.append(group)

    # Pack atomic groups into clusters of ~risk_cluster_size.
    packed_clusters: list[list[int]] = []
    current: list[int] = []
    for grp in atomic_groups:
        if current and len(current) + len(grp) > risk_cluster_size:
            packed_clusters.append(current)
            current = list(grp)
        else:
            current.extend(grp)
    if current:
        packed_clusters.append(current)

    n = len(all_profiles)
    chunks: list[ChunkSpec] = []
    for c_idx, core_indices in enumerate(packed_clusters):
        core_indices.sort()
        core_set = set(core_indices)
        ctx_indices_set: set[int] = set()
        for i in core_indices:
            if i - 1 >= 0 and (i - 1) not in core_set:
                ctx_indices_set.add(i - 1)
            if i + 1 < n and (i + 1) not in core_set:
                ctx_indices_set.add(i + 1)
        core = [all_profiles[i] for i in core_indices]
        ctx_only = [all_profiles[i] for i in sorted(ctx_indices_set)]
        all_ctx_ids = [all_profiles[i].line_id for i in sorted(core_set | ctx_indices_set)]
        cached_images = [
            (f"L{p.line_number} ({p.line_id})", p.compare_image_path)
            for p in core
            if p.compare_image_path is not None and p.compare_image_path.is_file()
        ]
        title = (
            f"风险簇精调简报 — Cluster {c_idx + 1}/{len(packed_clusters)} "
            f"（共 {len(core)} 条风险行：L{core[0].line_number}–L{core[-1].line_number}）"
        )
        brief_md = _format_brief(
            title=title,
            project_id=project_id,
            revision=revision,
            candidate_job_ids=candidate_job_ids if filter_mode != "hard_skip" else None,
            core=core,
            context_only=ctx_only,
            filter_mode=filter_mode,
        )
        chunks.append(
            ChunkSpec(
                chunk_index=c_idx,
                start_line_num=core[0].line_number,
                end_line_num=core[-1].line_number,
                core_line_ids=[p.line_id for p in core],
                context_line_ids=all_ctx_ids,
                profiles=core,
                brief_markdown=brief_md,
                cached_images=cached_images,
            )
        )
    return chunks


def build_chunks(
    lyrics_lines: list[dict[str, Any]],
    *,
    project_id: str,
    revision: str,
    candidate_job_ids: list[str] | None = None,
    anomalies_payload: dict[str, Any] | None = None,
    phonetics_payload: dict[str, Any] | None = None,
    compare_snapshots: list[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
    chunk_size: int = 10,
    chunk_overlap: int = 1,
    filter_mode: str = "advisory",
    skip_clean_chunks: bool = False,
) -> list[ChunkSpec]:
    """Fixed-size line chunking (optionally skipping zero-risk chunks)."""
    if not lyrics_lines:
        return []
    chunk_size = max(1, chunk_size)
    chunk_overlap = max(0, min(chunk_overlap, chunk_size - 1))
    all_profiles = evaluate_all_lines(
        lyrics_lines,
        anomalies_payload=anomalies_payload,
        phonetics_payload=phonetics_payload,
        compare_snapshots=compare_snapshots,
    )

    chunks: list[ChunkSpec] = []
    start = 0
    chunk_idx = 0
    n = len(all_profiles)
    while start < n:
        end = min(n, start + chunk_size)
        ctx_start = max(0, start - chunk_overlap)
        ctx_end = min(n, end + chunk_overlap)
        core = all_profiles[start:end]
        if skip_clean_chunks and not any(p.needs_review for p in core):
            start = end
            continue
        core_id_set = {p.line_id for p in core}
        ctx = all_profiles[ctx_start:ctx_end]
        ctx_only = [p for p in ctx if p.line_id not in core_id_set]
        cached_images = [
            (f"L{p.line_number} ({p.line_id})", p.compare_image_path)
            for p in core
            if p.needs_review and p.compare_image_path is not None and p.compare_image_path.is_file()
        ]
        title = f"分段精调简报 — Chunk {chunk_idx + 1}（核心负责行 L{core[0].line_number}–L{core[-1].line_number}）"
        brief_md = _format_brief(
            title=title,
            project_id=project_id,
            revision=revision,
            candidate_job_ids=candidate_job_ids,
            core=core,
            context_only=ctx_only,
            filter_mode=filter_mode,
        )
        chunks.append(
            ChunkSpec(
                chunk_index=chunk_idx,
                start_line_num=core[0].line_number,
                end_line_num=core[-1].line_number,
                core_line_ids=[p.line_id for p in core],
                context_line_ids=[p.line_id for p in ctx],
                profiles=core,
                brief_markdown=brief_md,
                cached_images=cached_images,
            )
        )
        start = end
        chunk_idx += 1

    return chunks


def build_advisory_map(
    lyrics_lines: list[dict[str, Any]],
    *,
    anomalies_payload: dict[str, Any] | None = None,
    phonetics_payload: dict[str, Any] | None = None,
    compare_snapshots: list[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
) -> tuple[list[LineRiskProfile], str]:
    """Build a compact whole-song T1-T4 risk map for continuous/autonomous sessions."""
    profiles = evaluate_all_lines(
        lyrics_lines,
        anomalies_payload=anomalies_payload,
        phonetics_payload=phonetics_payload,
        compare_snapshots=compare_snapshots,
    )
    flagged = [p for p in profiles if p.needs_review]
    md_lines = [
        f"### 全曲离线 T1–T4 风险地图（共 {len(profiles)} 行，命中 {len(flagged)} 行，安全跳过建议 {len(profiles) - len(flagged)} 行）",
        "",
    ]
    if not flagged:
        md_lines.append("全曲未命中 T1–T4 高危触发器，常规行保持克制。")
    else:
        md_lines.extend(
            [
                "| 行号 | line_id | 范围 (ms) | 类型 | 触发器 | 正文 |",
                "| ---: | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for p in flagged:
            rng = f"{p.begin_ms}-{p.end_ms}" if p.begin_ms is not None and p.end_ms is not None else "MISSING"
            md_lines.append(
                f"| L{p.line_number} | `{p.line_id}` | {rng} | {'背景' if p.is_background else '主唱'} | "
                f"{', '.join(p.triggers)} | {p.text} |"
            )
    return profiles, "\n".join(md_lines)
