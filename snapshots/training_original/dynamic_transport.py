"""Opt-in CPET dynamic descriptors and phase/load-local supervision support.

No outcome labels, external statistics, or interpolated patient truth are used.
Lag features are response coefficients at fixed lags, NOT clinical delay estimates.
"""
from __future__ import annotations

import numpy as np
import torch


def dynamic_descriptors(dataset):
    """Masked phase/load-bin means and within-phase 10/30/60 s response coefficients."""
    if hasattr(dataset, "_dynamic_descriptors"):
        return dataset._dynamic_descriptors
    records = dataset.records
    y = np.asarray(dataset.y, dtype=np.float32)
    mask = records.y_mask & records.seq_mask[:, :, None]
    power = records.load[:, :, 0]
    # All groups use the same training-reference-derived physical load scale.
    scale = max(float(dataset.stats.target_load_p95), 1.0)
    features, validity = [], []
    for phase in range(3):
        for low, high in [(0., .25), (.25, .5), (.5, .75), (.75, np.inf)]:
            valid = mask & ((records.phase == phase) & (power / scale >= low) & (power / scale < high))[:, :, None]
            count = valid.sum(axis=1)
            features.append((y * valid).sum(axis=1) / np.maximum(count, 1))
            validity.append(count >= 3)
    for lag in (1, 3, 6):
        du = (power[:, lag:] - power[:, :-lag]) / scale
        dy = y[:, lag:] - y[:, :-lag]
        same = records.phase[:, lag:] == records.phase[:, :-lag]
        contiguous = np.ones_like(same)
        for offset in range(lag + 1):
            contiguous &= records.seq_mask[:, offset:records.y.shape[1] - lag + offset]
            contiguous &= records.phase[:, offset:records.y.shape[1] - lag + offset] == records.phase[:, :-lag]
        valid = mask[:, lag:] & mask[:, :-lag] & (same & contiguous & (np.abs(du) >= .02))[:, :, None]
        denominator = (du[:, :, None] ** 2 * valid).sum(axis=1)
        features.append((du[:, :, None] * dy * valid).sum(axis=1) / np.maximum(denominator, 1e-6))
        validity.append((valid.sum(axis=1) >= 3) & (denominator >= 1e-5))
    value = np.concatenate(features, axis=1).astype(np.float32)
    valid = np.concatenate(validity, axis=1) & np.isfinite(value)
    value = np.where(valid, value, 0.).astype(np.float32)
    # Fit only on this training dataset; descriptors are used for train transport.
    scales = np.ones(value.shape[1], dtype=np.float32)
    for k in range(value.shape[1]):
        sample = value[valid[:, k], k]
        if len(sample) > 1:
            scales[k] = max(float(np.std(sample)), .1)
    result = (torch.from_numpy(value / scales), torch.from_numpy(valid))
    dataset._dynamic_descriptors = result
    return result


def masked_pair_distance(source, source_mask, target, target_mask):
    """Pairwise MSE on jointly observed dimensions; no-overlap is a penalty."""
    sm, tm = source_mask.float(), target_mask.float()
    x, z = source.float() * sm, target.float() * tm
    count = sm @ tm.T
    numerator = x.square() @ tm.T + sm @ z.square().T - 2 * x @ z.T
    distance = numerator.clamp_min(0) / count.clamp_min(1)
    observed = count >= 5
    finite = distance[observed]
    penalty = finite.max().clamp_min(1.) + 1. if finite.numel() else distance.new_tensor(100.)
    return torch.where(observed, distance, penalty)


def phase_progress(phase, seq_mask):
    progress = torch.zeros_like(phase, dtype=torch.float32)
    for p in range(3):
        valid = (phase == p) & seq_mask
        rank = valid.long().cumsum(dim=1) - 1
        total = valid.sum(dim=1, keepdim=True)
        progress = torch.where(valid, rank.float() / (total - 1).clamp_min(1), progress)
    return progress


def local_support_mask(source, target, load_std: float, tolerance_watts: float = 20.):
    """Keep target observations with a source observation at same phase, nearby
    physical load (<=20 W) and phase progress (<=0.25). Not DTW or interpolation.
    Preserves each target curve and load; never splices endpoints.
    """
    sp = phase_progress(source["phase"], source["seq_mask"])
    tp = phase_progress(target["phase"], target["seq_mask"])
    blocks = []
    for start in range(0, len(sp), 32):
        sl = slice(start, start + 32)
        power = (target["load"][sl, :, 0, None] - source["load"][sl, None, :, 0]).abs() * load_std
        eligible = (target["phase"][sl, :, None] == source["phase"][sl, None, :])
        eligible &= power <= tolerance_watts
        eligible &= (tp[sl, :, None] - sp[sl, None, :]).abs() <= .25
        eligible &= source["seq_mask"][sl, None, :]
        channel_support = torch.stack([
            (eligible & source["y_mask"][sl, None, :, k]).any(dim=-1)
            for k in range(target["y_mask"].shape[-1])
        ], dim=-1)
        blocks.append(channel_support & target["y_mask"][sl] & target["seq_mask"][sl, :, None])
    return torch.cat(blocks)
