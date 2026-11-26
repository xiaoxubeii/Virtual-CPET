"""Common evaluations for the independent generator and frozen main models.

Raw arrays are private diagnostic artifacts. Distribution tests compare distinct
people and must never be described as individual conversion ground truth.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .channels import physical_bounds
from .config import load_config
from .data import CPETTensorDataset, NormalizationStats, load_h5_split
from .evaluate import _batch, _channel_metrics
from .independent_generator import ConditionalCycleGAN
from .model import VirtualStandardCPET
from .patent import standard_condition, query_support_mask
from .utils import atomic_json, file_sha256, set_seed


ROUTES = ("internal_reference", "internal_source_cycle", "external_source_cycle", "external_reference")


class Predictor:
    def __init__(self, kind, model, seed):
        self.kind, self.model, self.seed = kind, model, seed

    @torch.no_grad()
    def __call__(self, source, query, internal_self=False, draws=4):
        if self.kind == "anchor_only":
            return source["y"].clone() if internal_self else self.model.source_anchor(source, query)
        if self.kind == "cyclegan":
            return self.model(source, query)
        condition = dict(query)
        encoded = self.model.encode(source, adversarial_alpha=0.)
        condition["anchor"] = source["y"] if internal_self else self.model.source_anchor(source, query)
        if self.model.cfg.condition_on_device_state:
            condition["source_device_state"] = encoded["device_state"]
        return torch.stack([self.model.generate(encoded["state"], condition, steps=16)
                            for _ in range(draws)]).mean(0)


def error_metrics(prediction, target, mask, channel_names, equal_examination=False):
    if not np.isfinite(prediction[mask]).all() or not np.isfinite(target[mask]).all():
        raise ValueError("Nonfinite supported evaluation cell")
    channels = _channel_metrics(torch.from_numpy(prediction), torch.from_numpy(target),
                                torch.from_numpy(mask), channel_names)
    # Arrays here are in common training-SD units, before physical conversion.
    if equal_examination:
        denominator = mask[:, :, :3].sum((1, 2))
        if (denominator == 0).any():
            raise ValueError("No gas observations in an evaluation examination")
        numerator = np.where(mask[:, :, :3], np.abs(prediction[:, :, :3] - target[:, :, :3]), 0.).sum((1, 2))
        gas = float(np.mean(numerator / denominator))
    else:
        gas = float(np.mean([channels[c]["mae"] for c in channel_names[:3]]))
    return {"normalized_gas_mae": gas, "channels": channels,
            "records": len(prediction), "observed_cells": mask.sum((0, 1)).tolist()}


def range_metrics(prediction, sequence, stats, channels):
    physical = prediction * np.asarray(stats.y_std) + np.asarray(stats.y_mean)
    low, high = map(np.asarray, physical_bounds(channels))
    finite = np.isfinite(physical)
    invalid = (~finite | (physical < low) | (physical > high)) & sequence[..., None]
    per_channel = []
    for i, name in enumerate(channels):
        selected = physical[:, :, i][sequence]
        per_channel.append({"channel": name, "points": int(sequence.sum()),
            "flagged_points": int(invalid[:, :, i].sum()),
            "flagged_examinations": int(invalid[:, :, i].any(1).sum()),
            "minimum": float(selected.min()), "maximum": float(selected.max())})
    return {"screening_bounds_are_not_clinical_normal_ranges": True, "channels": per_channel}


def endpoint_metrics(prediction, target, mask, phase, sequence, stats):
    # Reuse the frozen paper endpoint implementation rather than redefine peaks.
    from evaluate_generalization_extension import ENDPOINTS, endpoint_matrix
    mean, std = np.asarray(stats.y_mean), np.asarray(stats.y_std)
    observed = endpoint_matrix(target * std + mean, mask, phase, sequence)
    produced = endpoint_matrix(prediction * std + mean, mask, phase, sequence)
    result = []
    for i, name in enumerate(ENDPOINTS):
        valid = np.isfinite(observed[:, i]) & np.isfinite(produced[:, i])
        errors = produced[valid, i] - observed[valid, i]
        result.append({"endpoint": name, "n": int(valid.sum()),
                       "mae": float(np.abs(errors).mean()) if len(errors) else None,
                       "bias": float(errors.mean()) if len(errors) else None})
    return result


def conditional_source_map(source_records, query_records, stats):
    """Match input conditions only. No physiological outcome or target statistic."""
    source = source_records.static
    query = query_records.static
    scale = np.asarray(stats.static_std)
    source_peak = np.max(np.where(source_records.seq_mask, source_records.load[..., 0], -np.inf), 1)
    query_peak = np.max(np.where(query_records.seq_mask, query_records.load[..., 0], -np.inf), 1)
    mapping, distances = [], []
    for static, peak in zip(query, query_peak):
        valid = np.isfinite(source) & np.isfinite(static)[None]
        delta = np.where(valid, (source - static) / scale, 0.)
        cost = (delta * delta).sum(1) / valid.sum(1).clip(1)
        cost += ((source_peak - peak) / stats.load_std) ** 2
        # Age/sex matching preferences are input conditions, not clinical pairing.
        cost += np.where(valid[:, 0] & (source[:, 0] != static[0]), 100., 0.)
        selected = int(np.argmin(cost))
        mapping.append(selected)
        distances.append(float(cost[selected]))
    return np.asarray(mapping), np.asarray(distances)


def descriptors(values, mask, phase, sequence):
    """Gas phase means and upper quantiles; no model encoder defines the score."""
    result = np.full((len(values), 18), np.nan)
    for row in range(len(values)):
        column = 0
        for stage in range(3):
            for channel in range(3):
                eligible = sequence[row] & (phase[row] == stage) & mask[row, :, channel]
                x = values[row, eligible, channel]
                if len(x):
                    result[row, column:column + 2] = (np.mean(x), np.quantile(x, .95))
                column += 2
    return result


def fit_distribution_scale(training_dataset):
    ref = training_dataset.records.reference_indices()
    r = training_dataset.records
    d = descriptors(training_dataset.y[ref], r.y_mask[ref], r.phase[ref], r.seq_mask[ref])
    mean, std = np.nanmean(d, 0), np.nanstd(d, 0)
    std = np.where(std > 1.e-6, std, 1.)
    complete = np.isfinite(d).all(1)
    x = ((d - mean) / std)[complete][:512]
    if len(x) < 2:
        raise ValueError("Insufficient complete training reference descriptors")
    distance = np.square(x[:, None] - x[None]).sum(-1)
    bandwidth = float(np.median(distance[np.triu_indices(len(x), 1)]))
    return {"mean": mean.tolist(), "std": std.tolist(), "bandwidth_squared": max(bandwidth, 1.e-6),
            "fitting_records": len(ref), "complete_fitting_records": int(complete.sum()),
            "fitting_population": "internal training reference only"}


def distribution_metrics(prediction, target, mask, phase, sequence, scaling):
    a, b = [descriptors(v, mask, phase, sequence) for v in (prediction, target)]
    eligible = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    mean, std = np.asarray(scaling["mean"]), np.asarray(scaling["std"])
    a, b = ((v[eligible] - mean) / std for v in (a, b))
    if len(a) < 2:
        raise ValueError("Insufficient reference query support for MMD")
    def kernel_mean(left, right):
        total = 0.
        for start in range(0, len(left), 128):
            distance = np.square(left[start:start + 128, None] - right[None]).sum(-1)
            total += np.exp(-distance / (2 * scaling["bandwidth_squared"])).sum()
        return float(total / (len(left) * len(right)))
    mmd = kernel_mean(a, a) + kernel_mean(b, b) - 2 * kernel_mean(a, b)
    return {"mmd_squared_biased": max(0., mmd), "records": int(eligible.sum()),
        "total_queries": len(prediction), "descriptor_mean_shift_l2": float(np.linalg.norm(a.mean(0) - b.mean(0))),
        "interpretation": "unpaired distribution compatibility; not patient conversion accuracy",
        "eligible": eligible.tolist()}


def source_sensitivity(predictor, source, query):
    """Fixed cyclic source permutation; preserve each original target condition."""
    generated = predictor(source, query)
    changed = {k: (torch.roll(v, 1, 0) if isinstance(v, torch.Tensor) else v) for k, v in source.items()}
    # Common random numbers ensure stochastic noise is not mistaken for input use.
    state = torch.random.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    a = predictor(source, query)
    torch.random.set_rng_state(state)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)
    b = predictor(changed, query)
    return generated, float((a - b).abs()[query["seq_mask"]].mean())


@torch.no_grad()
def evaluate_method(plan_path, kind, seed, output, model_path=None):
    plan = json.loads(Path(plan_path).read_text())
    cfg = load_config(plan["native_config"])
    stats = NormalizationStats.load(plan["normalization"])
    data = plan["data"]
    records = (
        load_h5_split(data["internal_h5"]["path"], "train", cfg.data),
        load_h5_split(data["internal_h5"]["path"], "val", cfg.data),
        load_h5_split(data["external_h5"]["path"], "test", cfg.data),
        load_h5_split(data["external_reference"]["path"], "test", cfg.data))
    datasets = [CPETTensorDataset(r, stats) for r in records]
    if kind == "cyclegan":
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        settings = checkpoint["settings"]
        model = ConditionalCycleGAN(len(cfg.data.channels), settings["width"], settings["blocks"])
        if checkpoint["normalization"] != stats.__dict__:
            raise ValueError("Baseline and main model training normalization disagree")
    else:
        selected = next(x for x in plan["comparators"] if x["kind"] == ("direct" if kind == "anchor_only" else kind) and x["seed"] == seed)
        native_cfg = load_config(selected["config"])
        model = VirtualStandardCPET(native_cfg.model, len(cfg.data.channels), 4)
        checkpoint = torch.load(selected["checkpoint"], map_location="cpu", weights_only=False)
    if kind != "anchor_only":
        model.load_state_dict(checkpoint["model"])
    model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    device = next(model.parameters()).device
    predictor = Predictor(kind, model, seed)
    set_seed(seed + 5000)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    summary = {"kind": kind, "seed": seed, "routes": {}, "normalization_sha256": file_sha256(plan["normalization"])}
    routes = {
        "internal_reference": (datasets[1], records[1].reference_indices(), False),
        "internal_source_cycle": (datasets[1], records[1].source_indices(), True),
        "external_source_cycle": (datasets[2], records[2].source_indices(), True),
        "external_reference": (datasets[3], np.arange(len(records[3])), False)}
    for name, (dataset, indices, cycle) in routes.items():
        predictions, targets, masks, forward_values, query_masks, query_phases = [], [], [], [], [], []
        started = time.perf_counter()
        for offset in range(0, len(indices), 32):
            idx = indices[offset:offset + 32]
            source = _batch(dataset, idx, device)
            if cycle:
                query = standard_condition(source, dataset.records, stats, idx)
                forward = predictor(source, query)
                generated = dict(query, y=forward)
                pred = predictor(generated, source, draws=1)
                forward_values.append(forward.cpu().numpy())
                query_masks.append(query["seq_mask"].cpu().numpy())
                query_phases.append(query["phase"].cpu().numpy())
            else:
                pred = predictor(source, source, internal_self=name == "internal_reference")
            predictions.append(pred.cpu().numpy())
            targets.append(source["y"].cpu().numpy())
            masks.append((source["y_mask"] & source["seq_mask"][..., None]).cpu().numpy())
        pred, target, valid = map(np.concatenate, (predictions, targets, masks))
        seq, phase = dataset.records.seq_mask[indices], dataset.records.phase[indices]
        arrays = dict(prediction=pred, target=target, mask=valid, phase=phase, seq=seq,
                      exam_ids=dataset.records.exam_ids[indices].astype(str))
        if cycle:
            arrays.update(forward=np.concatenate(forward_values), query_seq=np.concatenate(query_masks),
                          query_phase=np.concatenate(query_phases))
        np.savez_compressed(out / f"{name}.npz", **arrays)
        metric = error_metrics(pred, target, valid, cfg.data.channels, name == "external_reference")
        metric["seconds"] = time.perf_counter() - started
        metric["output_quality"] = range_metrics(pred, seq, stats, cfg.data.channels)
        metric["source_endpoint_preservation"] = endpoint_metrics(pred, target, valid, phase, seq, stats)
        if cycle:
            metric["forward_output_quality"] = range_metrics(arrays["forward"], arrays["query_seq"], stats, cfg.data.channels)
        summary["routes"][name] = metric
    # Independent unpaired protocol-conditioned distribution diagnostic.
    mapping, distances = conditional_source_map(records[2], records[3], stats)
    scaling = fit_distribution_scale(datasets[0])
    generated, targets, masks, changes = [], [], [], []
    changed_query = []
    for offset in range(0, len(mapping), 32):
        ids = np.arange(offset, min(offset + 32, len(mapping)))
        source = _batch(datasets[2], mapping[ids], device)
        query = _batch(datasets[3], ids, device)
        # Target measured physiology never enters any predictor.
        condition = {k: v for k, v in query.items() if k != "y"}
        condition["static"] = source["static"]
        pred, shift = source_sensitivity(predictor, source, condition)
        altered = dict(condition, load=condition["load"] * .8 - .2 * stats.load_mean / stats.load_std,
                       phase=condition["phase"].clone())
        cpu_rng = torch.random.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        original = predictor(source, condition)
        torch.random.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        modified = predictor(source, altered)
        changed_query.append(float((original - modified).abs()[query["seq_mask"]].mean()))
        # The same source-supported and target-observed positions for every method.
        support = query_support_mask(source, condition) & query["y_mask"]
        generated.append(pred.cpu().numpy())
        targets.append(query["y"].cpu().numpy())
        masks.append(support.cpu().numpy())
        changes.append(shift)
    pred, target, valid = map(np.concatenate, (generated, targets, masks))
    phase, seq = records[3].phase, records[3].seq_mask
    np.savez_compressed(out / "distribution.npz", prediction=pred, target=target, mask=valid,
        phase=phase, seq=seq, source_indices=mapping, input_distance=distances,
        query_ids=records[3].exam_ids.astype(str), source_ids=records[2].exam_ids[mapping].astype(str),
        source_permutation_change=np.asarray(changes), query_change=np.asarray(changed_query))
    summary["distribution"] = distribution_metrics(pred, target, valid, phase, seq, scaling)
    summary["distribution_scaling"] = scaling
    summary["source_permutation_change"] = float(np.mean(changes))
    summary["query_change"] = float(np.mean(changed_query))
    summary["all_query_output_quality"] = range_metrics(pred, seq, stats, cfg.data.channels)
    summary["parameters"] = sum(p.numel() for p in model.parameters()) if kind != "anchor_only" else 0
    atomic_json(out / "metrics.json", summary)
    return summary
