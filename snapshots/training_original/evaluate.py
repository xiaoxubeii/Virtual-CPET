from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import default_collate

from .config import load_config
from .data import (
    CPETRecords,
    CPETTensorDataset,
    NormalizationStats,
    load_h5_split,
    load_study_splits,
    make_standard_query,
    physiology_summaries,
)
from .model import VirtualStandardCPET
from .utils import atomic_json, move_batch, set_seed, utc_now


def _batch(dataset: CPETTensorDataset, indices: np.ndarray, device: torch.device) -> dict[str, Any]:
    return move_batch(default_collate([dataset[int(i)] for i in indices]), device)


def _denormalize(value: torch.Tensor, stats: NormalizationStats) -> torch.Tensor:
    mean = torch.tensor(stats.y_mean, device=value.device, dtype=value.dtype)
    std = torch.tensor(stats.y_std, device=value.device, dtype=value.dtype)
    return value * std + mean


def _channel_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    channels: list[str],
) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for i, name in enumerate(channels):
        valid = mask[:, :, i]
        if not valid.any():
            result[name] = {"mae": float("nan"), "rmse": float("nan"), "n": 0}
            continue
        error = prediction[:, :, i][valid] - target[:, :, i][valid]
        result[name] = {
            "mae": float(error.abs().mean().cpu()),
            "rmse": float(error.square().mean().sqrt().cpu()),
            "n": int(valid.sum().cpu()),
        }
    return result


@torch.no_grad()
def _target_reconstruction(
    model: VirtualStandardCPET,
    dataset: CPETTensorDataset,
    indices: np.ndarray,
    stats: NormalizationStats,
    device: torch.device,
    batch_size: int,
    ode_steps: int,
    noise_samples: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    predictions = []
    targets = []
    masks = []
    uncertainties = []
    states = []
    for start in range(0, len(indices), batch_size):
        idx = indices[start : start + batch_size]
        batch = _batch(dataset, idx, device)
        encoded = model.encode(batch, adversarial_alpha=0.0)
        state = encoded["state"]
        states.append(state.cpu().numpy())
        condition = dict(batch)
        if model.cfg.condition_on_device_state:
            condition["source_device_state"] = encoded["device_state"]
        if model.cfg.source_anchor:
            condition["anchor"] = batch["y"]
        samples = [model.generate(state, condition, steps=ode_steps) for _ in range(noise_samples)]
        stack = torch.stack(samples, dim=0)
        prediction = stack.mean(dim=0) if model.cfg.source_anchor else stack.median(dim=0).values
        predictions.append(_denormalize(prediction, stats).cpu())
        targets.append(_denormalize(batch["y"], stats).cpu())
        masks.append(batch["y_mask"].cpu())
        uncertainties.append(stack.std(dim=0).mean(dim=(1, 2)).cpu())
    pred = torch.cat(predictions)
    target = torch.cat(targets)
    mask = torch.cat(masks)
    uncertainty = torch.cat(uncertainties).numpy()
    result = {
        "records": len(indices),
        "channels": _channel_metrics(pred, target, mask, dataset.records.channels),
        "uncertainty_mean": float(np.mean(uncertainty)),
        "uncertainty_p95": float(np.percentile(uncertainty, 95)),
    }
    return result, np.concatenate(states), uncertainty


@torch.no_grad()
def _standardize_and_cycle(
    model: VirtualStandardCPET,
    dataset: CPETTensorDataset,
    indices: np.ndarray,
    stats: NormalizationStats,
    device: torch.device,
    batch_size: int,
    ode_steps: int,
    noise_samples: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    cycle_predictions = []
    targets = []
    masks = []
    standard_summaries = []
    uncertainties = []
    states = []
    example: dict[str, np.ndarray] | None = None
    rejected_ids = []
    for start in range(0, len(indices), batch_size):
        idx = indices[start : start + batch_size]
        source = _batch(dataset, idx, device)
        from .patent import standard_condition
        condition = standard_condition(source, dataset.records, stats, idx)
        if stats.standard_query:
            accepted = condition["y_mask"][:, :, :4].any(dim=1).all(dim=1)
            rejected_ids.extend(np.asarray(source["exam_id"])[~accepted.cpu().numpy()].tolist())
            if not accepted.any():
                continue
            def keep(batch):
                return {k: (v[accepted] if isinstance(v, torch.Tensor) else np.asarray(v)[accepted.cpu().numpy()].tolist()) for k, v in batch.items()}
            source, condition = keep(source), keep(condition)
        encoded = model.encode(source, adversarial_alpha=0.0)
        state = encoded["state"]
        states.append(state.cpu().numpy())
        if model.cfg.source_anchor:
            condition["anchor"] = model.source_anchor(source, condition)
        if model.cfg.condition_on_device_state:
            condition["source_device_state"] = encoded["device_state"]
        samples = [model.generate(state, condition, steps=ode_steps) for _ in range(noise_samples)]
        stack = torch.stack(samples)
        standard = stack.mean(dim=0) if model.cfg.source_anchor else stack.median(dim=0).values
        channel_support = condition["y_mask"]
        if stats.standard_query:
            condition["y_mask"] = channel_support & torch.isfinite(_denormalize(standard, stats))
            if not condition["y_mask"][:, :, :4].any(dim=1).all(dim=1).all():
                raise ValueError("Evaluation request lacks necessary channel support; use generate_standardized for per-request rejection")
        uncertainties.append(stack.std(dim=0).mean(dim=(1, 2)).cpu())
        standard_batch = dict(condition)
        standard_batch["y"] = standard
        standard_encoded = model.encode(standard_batch, adversarial_alpha=0.0)
        standard_state = standard_encoded["state"]
        reverse = dict(source)
        if model.cfg.source_anchor:
            reverse["anchor"] = model.source_anchor(standard_batch, source)
        if model.cfg.condition_on_device_state:
            reverse["source_device_state"] = standard_encoded["device_state"]
        cycle = model.generate(standard_state, reverse, steps=ode_steps)
        cycle_predictions.append(_denormalize(cycle, stats).cpu())
        targets.append(_denormalize(source["y"], stats).cpu())
        masks.append(source["y_mask"].cpu())
        physical_standard = _denormalize(standard, stats)
        if example is None:
            take = min(8, len(idx))
            point_uncertainty = stack.std(dim=0) * torch.tensor(
                stats.y_std, device=device, dtype=stack.dtype
            )
            example = {
                "exam_ids": np.asarray(source["exam_id"][:take], dtype=str),
                "standard_y": physical_standard[:take].cpu().numpy().astype(np.float32),
                "standard_y_uncertainty": point_uncertainty[:take].cpu().numpy().astype(np.float32),
                "standard_load": (
                    condition["load"][:take].cpu().numpy() * stats.load_std + stats.load_mean
                ).astype(np.float32),
                "standard_phase": condition["phase"][:take].cpu().numpy().astype(np.int8),
                "standard_support": condition["seq_mask"][:take].cpu().numpy(),
                "standard_channel_support": channel_support[:take].cpu().numpy(),
                "standard_output_mask": (condition["y_mask"][:take] & torch.isfinite(standard[:take])).cpu().numpy(),
            }
        query_valid = condition["y_mask"] if stats.standard_query else condition["seq_mask"][:, :, None].expand_as(physical_standard)
        means = physical_standard.masked_fill(~query_valid, 0).sum(dim=1) / query_valid.sum(dim=1).clamp_min(1)
        standard_summaries.append(means.cpu().numpy())
    if not cycle_predictions:
        raise ValueError(f"All {len(rejected_ids)} requests lack fixed-query support; no comparative metrics are valid")
    cycle_pred = torch.cat(cycle_predictions)
    target = torch.cat(targets)
    mask = torch.cat(masks)
    uncertainty = torch.cat(uncertainties).numpy()
    summary = np.concatenate(standard_summaries)
    result = {
        "records": len(indices) - len(rejected_ids),
        "rejected_for_query_support": len(rejected_ids),
        "cycle_channels": _channel_metrics(cycle_pred, target, mask, dataset.records.channels),
        "standard_uncertainty_mean": float(np.mean(uncertainty)),
        "standard_uncertainty_p95": float(np.percentile(uncertainty, 95)),
        "standard_physiology": {
            "all_nonnegative_fraction": float(np.mean(summary[:, :4] >= 0.0)),
        },
    }
    if "SpO2" in dataset.records.channels:
        spo2 = summary[:, dataset.records.channels.index("SpO2")]
        result["standard_physiology"]["spo2_in_range_fraction"] = float(
            np.mean((spo2 > 50.0) & (spo2 <= 100.0)))
    if example is None:
        raise ValueError("No examples were generated")
    return result, np.concatenate(states), uncertainty, summary, example


def _summary_distance(generated: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pooled = np.vstack([generated, target])
    scale = np.std(pooled, axis=0)
    scale[scale < 1.0e-6] = 1.0
    mean_distance = float(np.linalg.norm((generated.mean(axis=0) - target.mean(axis=0)) / scale))
    x = torch.from_numpy((generated / scale).astype(np.float32))
    y = torch.from_numpy((target / scale).astype(np.float32))
    bandwidth = torch.median(torch.cdist(torch.cat([x, y]), torch.cat([x, y]))).clamp_min(1.0e-6)
    kxx = torch.exp(-torch.cdist(x, x).square() / (2.0 * bandwidth.square())).mean()
    kyy = torch.exp(-torch.cdist(y, y).square() / (2.0 * bandwidth.square())).mean()
    kxy = torch.exp(-torch.cdist(x, y).square() / (2.0 * bandwidth.square())).mean()
    return {"standardized_mean_distance": mean_distance, "standardized_mmd": float(kxx + kyy - 2.0 * kxy)}


def _metrics_markdown(metrics: dict[str, Any]) -> str:
    lines = ["# Virtual-standard CPET validation", "", f"Run: `{metrics['run_id']}`", ""]
    lines += ["## COSMED held-out reconstruction", "", "| Channel | MAE | RMSE | Valid points |", "|---|---:|---:|---:|"]
    for name, values in metrics["cosmed_validation"]["channels"].items():
        lines.append(f"| {name} | {values['mae']:.4f} | {values['rmse']:.4f} | {values['n']} |")
    for section in ["internal_non_cosmed", "external_shanghai_feike"]:
        lines += ["", f"## {section}", "", "| Channel | Cycle MAE | Cycle RMSE | Valid points |", "|---|---:|---:|---:|"]
        for name, values in metrics[section]["cycle_channels"].items():
            lines.append(f"| {name} | {values['mae']:.4f} | {values['rmse']:.4f} | {values['n']} |")
        lines.append("")
        lines.append(f"Gate pass rate: {metrics[section]['gate_pass_rate']:.3f}")
    lines += ["", "## Distributional validation", ""]
    for key, value in metrics["distribution"].items():
        lines.append(f"- {key}: {value:.6f}")
    lines += ["", "External results are unpaired distribution/cycle evidence, not patient-level cross-device ground truth."]
    return "\n".join(lines) + "\n"


@torch.no_grad()
def evaluate(run_dir: str | Path, checkpoint_name: str = "best.pt") -> dict[str, Any]:
    run_dir = Path(run_dir)
    cfg = load_config(run_dir / "config.resolved.yaml")
    set_seed(cfg.data.seed)
    stats = NormalizationStats.load(run_dir / "normalization.json")
    train_records, val_records, external_records, split_info = load_study_splits(cfg.data)
    val_dataset = CPETTensorDataset(val_records, stats)
    external_dataset = CPETTensorDataset(external_records, stats)
    train_dataset = CPETTensorDataset(train_records, stats)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VirtualStandardCPET(cfg.model, len(cfg.data.channels), len(cfg.data.static_columns)).to(device)
    checkpoint = torch.load(run_dir / "checkpoints" / checkpoint_name, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    val_reference = val_records.reference_indices(cfg.data.standard_device)
    val_source = val_records.source_indices(cfg.data.standard_device)
    external_source = external_records.source_indices(cfg.data.standard_device)
    rng = np.random.default_rng(cfg.data.seed)
    if cfg.evaluation.max_internal_records is not None and len(val_source) > cfg.evaluation.max_internal_records:
        val_source = np.sort(rng.choice(val_source, cfg.evaluation.max_internal_records, replace=False))
    if cfg.evaluation.max_external_records is not None and len(external_source) > cfg.evaluation.max_external_records:
        external_source = np.sort(rng.choice(external_source, cfg.evaluation.max_external_records, replace=False))

    cosmed, cosmed_states, cosmed_uncertainty = _target_reconstruction(
        model, val_dataset, val_reference, stats, device, cfg.evaluation.batch_size,
        cfg.evaluation.ode_steps, cfg.evaluation.noise_samples,
    )
    internal, internal_states, internal_uncertainty, internal_summary, internal_example = _standardize_and_cycle(
        model, val_dataset, val_source, stats, device, cfg.evaluation.batch_size,
        cfg.evaluation.ode_steps, cfg.evaluation.noise_samples,
    )
    external, external_states, external_uncertainty, external_summary, external_example = _standardize_and_cycle(
        model, external_dataset, external_source, stats, device, cfg.evaluation.batch_size,
        cfg.evaluation.ode_steps, cfg.evaluation.noise_samples,
    )

    # Reference state centroid and summary distribution are estimated only from training COSMED.
    train_reference = train_records.reference_indices(cfg.data.standard_device)
    if len(train_reference) > 1024:
        train_reference = np.sort(rng.choice(train_reference, 1024, replace=False))
    reference_states = []
    for start in range(0, len(train_reference), cfg.evaluation.batch_size):
        batch = _batch(train_dataset, train_reference[start : start + cfg.evaluation.batch_size], device)
        reference_states.append(model.encode(batch, adversarial_alpha=0.0)["state"].cpu().numpy())
    reference_states_np = np.concatenate(reference_states)
    centroid = reference_states_np.mean(axis=0)
    reference_distance = np.linalg.norm(reference_states_np - centroid, axis=1)
    ood_threshold = float(np.quantile(reference_distance, cfg.evaluation.state_ood_quantile))
    uncertainty_threshold = float(np.quantile(cosmed_uncertainty, cfg.evaluation.uncertainty_quantile))

    for section, states, uncertainty, records, indices in [
        (internal, internal_states, internal_uncertainty, val_records, val_source),
        (external, external_states, external_uncertainty, external_records, external_source),
    ]:
        state_distance = np.linalg.norm(states - centroid, axis=1)
        peak_load = np.asarray([
            np.max(records.load[i, :, 0][records.seq_mask[i]]) for i in indices
        ])
        support = peak_load <= 1.10 * stats.target_load_p95
        diagnostic_gate = (state_distance <= ood_threshold) & (uncertainty <= uncertainty_threshold) & support
        gate = diagnostic_gate if cfg.evaluation.enable_gate else np.ones_like(diagnostic_gate, dtype=bool)
        section["gate_pass_rate"] = float(np.mean(gate))
        section["gate_enabled"] = cfg.evaluation.enable_gate
        section["diagnostic_gate_pass_rate"] = float(np.mean(diagnostic_gate))
        section["gate_components"] = {
            "state_ood_pass_rate": float(np.mean(state_distance <= ood_threshold)),
            "uncertainty_pass_rate": float(np.mean(uncertainty <= uncertainty_threshold)),
            "load_support_pass_rate": float(np.mean(support)),
        }

    target_summary = []
    for start in range(0, len(val_reference), cfg.evaluation.batch_size):
        batch = _batch(val_dataset, val_reference[start : start + cfg.evaluation.batch_size], device)
        physical = _denormalize(batch["y"], stats)
        valid = batch["y_mask"].float()
        target_summary.append(((physical * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)).cpu().numpy())
    target_summary_np = np.concatenate(target_summary)
    distribution = {
        "internal": _summary_distance(internal_summary, target_summary_np),
        "external": _summary_distance(external_summary, target_summary_np),
    }
    metrics: dict[str, Any] = {
        "contract_version": "virtual-standard-cpet-v1",
        "run_id": run_dir.name,
        "created_at": utc_now(),
        "checkpoint": checkpoint_name,
        "time_grid_seconds": 10,
        "standard_device": "COSMED",
        "subject_split": split_info,
        "cosmed_validation": cosmed,
        "internal_non_cosmed": internal,
        "external_shanghai_feike": external,
        "gate_thresholds": {
            "state_distance": ood_threshold,
            "uncertainty": uncertainty_threshold,
            "target_load_p95": stats.target_load_p95,
        },
        "distribution": {
            "internal_mean_distance": distribution["internal"]["standardized_mean_distance"],
            "internal_mmd": distribution["internal"]["standardized_mmd"],
            "external_mean_distance": distribution["external"]["standardized_mean_distance"],
            "external_mmd": distribution["external"]["standardized_mmd"],
        },
        "evidence_boundary": (
            "COSMED reconstruction is held-out supervised evidence. Internal/external source standardization "
            "is cycle, physiology, uncertainty, support, and distributional evidence because paired COSMED truth is absent."
        ),
    }
    atomic_json(run_dir / "metrics.json", metrics)
    (run_dir / "metrics.md").write_text(_metrics_markdown(metrics), encoding="utf-8")
    np.savez_compressed(
        run_dir / "generated_examples.npz",
        **{f"internal_{key}": value for key, value in internal_example.items()},
        **{f"external_{key}": value for key, value in external_example.items()},
    )
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["status"] = "validation_complete"
    manifest["validated_at"] = utc_now()
    manifest["artifacts"]["metrics_json"] = "metrics.json"
    manifest["artifacts"]["metrics_markdown"] = "metrics.md"
    manifest["artifacts"]["generated_examples"] = "generated_examples.npz"
    atomic_json(manifest_path, manifest)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a standalone virtual-standard CPET run.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", default="best.pt")
    args = parser.parse_args()
    metrics = evaluate(args.run_dir, args.checkpoint)
    print(json.dumps({"run_id": metrics["run_id"], "status": "validation_complete"}), flush=True)


if __name__ == "__main__":
    main()
