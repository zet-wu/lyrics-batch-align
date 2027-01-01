"""Per-song alignment grades. Keep backing vocals separate from timing defects."""

# Upper bounds are exclusive. Calibrate against reviewed recordings for new models.
T0_DISAGREEMENT_LIMIT = {"mms": .08, "english": .04}

STATUS = {
    "T0": "aligned_t0", "T1": "aligned_t1_pending_refine",
    "T2_bg": "aligned_t2_pending_bg", "T2_anomaly": "aligned_t2_anomaly",
    "T3": "degraded_t3",
}


def grade(metrics, pre_tier=None):
    """Return the index tier, detailed status and evidence used to decide it."""
    m = metrics
    route = m.get("route", "ja")
    total = max(1, m["total_units"])
    collapsed = len(m["collapsed_lines"])
    drift = m["lrc_drift_lines"]
    short = m["ultra_short_ratio"]
    reasons = []
    severe = anomaly = False
    if collapsed:
        reasons.append(f"{collapsed} 行时间挤压")
    if drift:
        reasons.append(f"{drift} 行偏离原轴至少 2.5 秒")
    if short >= .03:
        reasons.append(f"极短单元占 {short:.1%}")
    if m.get("has_bg"):
        reasons.append("伴唱待核")
    if route == "ja":
        gaps = m["unresolved_gaps"]
        risk = (m["true_risk_300"] + gaps) / total
        spread = (m["gt150_ms"] + gaps) / total
        if risk > .02:
            reasons.append(f"高风险单元占 {risk:.1%}")
        if spread > .12:
            reasons.append(f"分歧超过 150 毫秒或缺失的单元占 {spread:.1%}")
        for key, label in (("guessed_readings", "猜音"), ("unannotated_kanji", "未注音"),
                           ("unresolved_gaps", "未解决的缺口"), ("phonetic_low_conf_lines", "低置信读音行")):
            if m[key]:
                reasons.append(f"{label} {m[key]} 处")
        severe = risk > .15 or m["non_japanese"]
        if m["non_japanese"]:
            reasons.append("日语流程中假名过少，请检查语种")
        if pre_tier == "multi_overlap" and (risk > .06 or collapsed >= 2 or drift >= 3):
            severe = True
            reasons.append("重叠声部伴有对齐异常")
    else:
        if m.get("interpolated"):
            reasons.append(f"插值补时 {len(m['interpolated'])} 处")
        if m.get("short_units"):
            reasons.append(f"不足 25 毫秒 {len(m['short_units'])} 处")
        if route == "mms" and "source_disagreement" not in m:
            reasons.append("仅一路人声，缺少交叉验证")
        if m.get("incomplete_comparison"):
            reasons.append(f"{len(m['incomplete_comparison'])} 个单元缺少对照")
        limit = T0_DISAGREEMENT_LIMIT[route]
        ratio = m["gt300_ms"] / total
        if ratio >= limit:
            reasons.append(f"{'双人声' if route == 'mms' else '模型'}分歧超过 300 毫秒占 {ratio:.1%}")
        anomaly = collapsed > 0
    if severe or collapsed >= 5 or short >= .08 or drift >= 6:
        key = "T3"
    elif anomaly or collapsed >= 2 or short >= .05 or drift >= 2:
        key = "T2_anomaly"
    elif m.get("has_bg"):
        key = "T2_bg"
    elif reasons:
        key = "T1"
    else:
        key = "T0"
    return key[:2], STATUS[key], reasons or ["各项指标在抽查范围内"]


def collapsed_line(durations):
    if len(durations) < 4:
        return False
    run = 0
    for duration in durations:
        run = run + 1 if duration <= 45 else 0
        if run >= 4:
            return True
    return (sum(durations) < 65 * len(durations)
            or 2 * sum(d <= 45 for d in durations) >= len(durations))


def multilingual_metrics(prep, times, metrics):
    durations = {key: b - a for key, (a, b) in times.items()}
    collapsed = []
    for i, row in enumerate(prep["lines"], 1):
        values = [durations[f"L{i}W{j}"] for j in range(1, len(row["units"]) + 1)]
        if collapsed_line(values):
            collapsed.append(i)
    route = prep["route"]
    metrics.update(route=route, has_bg=prep["has_bg"], total_units=len(times),
                   gt300_ms=len(metrics.get("source_disagreement" if route == "mms" else "disagreement", [])),
                   short_units=[k for k, d in durations.items() if d < 25],
                   ultra_short_ratio=sum(d <= 35 for d in durations.values()) / max(len(times), 1),
                   lrc_drift_lines=len(metrics.get("line_drift", [])), collapsed_lines=collapsed)
