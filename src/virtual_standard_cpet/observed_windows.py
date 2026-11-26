"""Source-observed ten-second windows; no estimated time-coverage gate."""
import numpy as np
import pandas as pd

CHANNELS = ("VO2", "VCO2", "VE", "HR", "SpO2")


def time_seconds(values):
    def parse(value):
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        text = str(value).strip().replace(",", ".")
        try:
            parts = [float(part) for part in text.split(":")]
            if len(parts) == 1:
                return parts[0]
            if len(parts) in (2, 3):
                return sum(part * 60 ** index for index, part in enumerate(reversed(parts)))
        except (ValueError, TypeError):
            pass
        return np.nan
    return np.asarray([parse(value) for value in values], dtype=float)


def numeric(values):
    decoded = [v.decode("utf-8") if isinstance(v, bytes) else v for v in values]
    return pd.to_numeric(pd.Series(decoded), errors="coerce").to_numpy(dtype=float)


def aggregate_observed_windows(times, fields):
    """Aggregate valid measurements while retaining empty/transition positions.

    Inputs already use the standardized source units. Positive physiological
    channels and blood oxygen in (0, 100] follow the source usability rules.
    Actual zero workload is retained. Duplicate timestamps contribute equally.
    """
    times = np.asarray(times, dtype=float)
    usable_time = np.isfinite(times) & (times >= 0)
    if not usable_time.any():
        raise ValueError("No finite nonnegative source timestamps")
    positions = np.flatnonzero(usable_time)
    positions = positions[np.argsort(times[positions], kind="stable")]
    ts = times[positions]
    bins = np.maximum(0, np.ceil((ts - 1e-6) / 10)).astype(np.int64)
    first, last = int(bins.min()), int(bins.max())
    ends = np.arange(first, last + 1) * 10.0
    index = bins - first
    size = len(ends)
    raw_phase = np.asarray(fields.get("Load_Phase", np.full(len(times), np.nan)))[positions]
    phase_valid = np.isfinite(raw_phase) & np.isin(raw_phase, [0, 1, 2])
    phase_pos = np.flatnonzero(phase_valid)
    phases = np.full(size, np.nan)
    segment_start = np.full(size, np.nan)
    transition = np.zeros(size, bool)
    if phase_pos.size:
        source_phase = raw_phase[phase_pos]
        source_time = ts[phase_pos]
        changes = np.r_[True, np.diff(source_phase) != 0]
        starts = np.maximum.accumulate(np.where(changes, source_time, -np.inf))
        chosen = np.searchsorted(source_time, ends + 1e-6, side="right") - 1
        supported = chosen >= 0
        phases[supported] = source_phase[chosen[supported]]
        segment_start[supported] = starts[chosen[supported]]
        change_time = source_time[np.flatnonzero(changes)[1:]]
        for t in change_time:
            slot = int(max(0, np.ceil((t - 1e-6) / 10))) - first
            if 0 <= slot < size:
                transition[slot] = True
    values = {"Time": ends, "Load_Phase": phases}
    masks = {"Time": np.ones(size, bool), "Load_Phase": np.isfinite(phases)}
    for name in (*CHANNELS, "Power_Load"):
        raw = np.asarray(fields.get(name, np.full(len(times), np.nan)), dtype=float)[positions]
        valid = np.isfinite(raw)
        if name in CHANNELS:
            valid &= raw > 0
        if name == "SpO2":
            valid &= raw <= 100
        result = np.full(size, np.nan)
        if name in CHANNELS[:4]:
            counts = np.bincount(index[valid], minlength=size)
            total = np.bincount(index[valid], weights=raw[valid], minlength=size)
            np.divide(total, counts, out=result, where=counts > 0)
        else:
            for slot in np.flatnonzero(np.bincount(index, minlength=size)):
                candidates = np.flatnonzero(valid & (index == slot))
                if name == "Power_Load" and np.isfinite(phases[slot]):
                    candidates = candidates[(raw_phase[candidates] == phases[slot])
                                            & (ts[candidates] >= segment_start[slot] - 1e-6)]
                if candidates.size:
                    result[slot] = raw[candidates[-1]]
        values[name] = result
        masks[name] = np.isfinite(result)
    masks["transition"] = transition
    masks["empty"] = np.bincount(index, minlength=size) == 0
    return values, masks
