"""Compare CPET processes under one frozen model and query."""
from datetime import datetime
import numpy as np
from .patent import template_hash


def compare_retest(baseline, followup, query):
    if template_hash(query) != query.get("sha256"):
        raise ValueError("Frozen query checksum mismatch")
    if query.get("load_unit") != "W" or query.get("time_unit") != "s":
        raise ValueError("Frozen query requires watts and seconds")
    for key in ("subject_id", "model_sha256", "template_sha256", "normalization_sha256"):
        if not baseline.get(key) or baseline[key] != followup.get(key):
            raise ValueError(f"Retest comparison requires identical {key}")
    if baseline["template_sha256"] != query["sha256"]:
        raise ValueError("Query checksum does not match the comparison records")
    if not baseline.get("exam_id") or not followup.get("exam_id") or baseline["exam_id"] == followup["exam_id"]:
        raise ValueError("Retest requires two distinct actual examinations")
    first = datetime.fromisoformat(baseline["exam_time"])
    second = datetime.fromisoformat(followup["exam_time"])
    if first.tzinfo is None or second.tzinfo is None or second <= first:
        raise ValueError("Actual examination times require time zones and chronological order")
    time = np.asarray(query["time_seconds"], float)
    load = np.asarray(query["load_w"], float)
    phase = np.asarray(query["phase"])
    raw = np.asarray(query["raw_mask"], bool)
    if not np.isfinite(time).all() or np.any(np.abs(np.diff(time) - 10) > 1e-6):
        raise ValueError("Frozen query requires a continuous ten-second time grid")
    curves = [np.asarray(record["curve"], float) for record in (baseline, followup)]
    masks = [np.asarray(record["output_mask"], bool) for record in (baseline, followup)]
    if any(x.shape != (len(time), 5) for x in (*curves, *masks)):
        raise ValueError("Retest curves and output masks must have five aligned channels")
    common = masks[0] & masks[1] & np.isfinite(curves[0]) & np.isfinite(curves[1])
    common &= np.asarray(query["net_mask"], bool)[:, None]
    exercise = np.flatnonzero(raw & (phase == 1))
    recovery = np.flatnonzero(raw & (phase == 2))
    if not len(exercise) or not len(recovery):
        raise ValueError("Frozen query lacks exercise or recovery boundaries")
    exercise_window = (time >= time[exercise[0]]) & (time <= time[exercise[-1]])
    end, start = time[exercise[-1]], time[recovery[0]]
    late = (time > end - 30) & (time <= end)
    early = (time >= start) & (time < start + 60)
    summaries = {}

    def summarize(name, channels, calculation, unit):
        support = common[:, channels].all(axis=1) & exercise_window
        expected = int(exercise_window.sum())
        observed = int(support.sum())
        coverage = observed / expected
        reason = None if coverage >= 0.8 and observed else "insufficient_common_exercise_support"
        values = []
        if reason is None:
            for curve in curves:
                value = calculation(curve, support)
                if value is None or not np.isfinite(value):
                    reason = "insufficient_regression_support_or_zero_variance"
                    break
                values.append(float(value))
        summaries[name] = dict(unit=unit, baseline=values[0] if reason is None else None,
                               followup=values[1] if reason is None else None,
                               delta=values[1] - values[0] if reason is None else None,
                               coverage=coverage, common_positions=observed, expected_positions=expected, reason=reason)

    def slope(x, y):
        if len(x) < 3:
            return None
        centered = x - x.mean()
        denominator = np.square(centered).sum()
        return np.dot(centered, y - y.mean()) / denominator if denominator > 0 else None

    summarize("vo2_load_slope", [0], lambda y, m: slope(load[m], y[m, 0]), "mL/min/W")
    summarize("hr_exercise_mean", [3], lambda y, m: y[m, 3].mean(), "bpm")
    summarize("vco2_exercise_mean", [1], lambda y, m: y[m, 1].mean(), "mL/min")
    summarize("ve_vco2_slope", [1, 2], lambda y, m: slope(y[m, 1] / 1000, y[m, 2]), "dimensionless")
    for channel, name in ((0, "vo2_recovery_drop_fraction"), (3, "hr_recovery_drop_fraction")):
        before, after = common[:, channel] & late, common[:, channel] & early
        valid = late.sum() == 3 and early.sum() == 6 and before.sum() >= 3 and after.sum() >= 5
        reason = None if valid else "insufficient_common_recovery_support"
        values = []
        if valid:
            for curve in curves:
                reference = np.median(curve[before, channel])
                if reference <= 1e-6:
                    reason = "nonpositive_recovery_reference"
                    break
                values.append(float((reference - curve[after, channel].mean()) / reference))
        summaries[name] = dict(unit="fraction", baseline=values[0] if reason is None else None,
                               followup=values[1] if reason is None else None,
                               delta=values[1] - values[0] if reason is None else None,
                               exercise_end_common_positions=int(before.sum()),
                               recovery_common_positions=int(after.sum()), reason=reason)
    return dict(subject_id=baseline["subject_id"], baseline_exam_id=baseline["exam_id"],
                followup_exam_id=followup["exam_id"], template_sha256=query["sha256"],
                model_sha256=baseline["model_sha256"], summaries=summaries,
                interpretation="generated process summaries in frozen query coordinates")
