"""Run aggregate-only external reference-center evaluation on Xuhui."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data._utils.collate import default_collate


CPET_ROOT = Path(os.environ.get("VIRTUAL_CPET_ROOT", Path.cwd()))
PRIMARY_SUITE = CPET_ROOT / "virtual_standard_cpet/runs/suites/fullcurve_virtual_v3_20260923"
DIRECT_CPET_SUITE = CPET_ROOT / "virtual_standard_cpet/runs/suites/direct_cpet_v3_20260923"
DIRECT_EUCLIDEAN_SUITE = CPET_ROOT / "virtual_standard_cpet/runs/suites/direct_euclidean_v3_20260923"
EXTERNAL_REFERENCE = Path(os.environ.get(
    "VIRTUAL_CPET_EXTERNAL_REFERENCE", CPET_ROOT / "inputs/external_reference.h5"
))
ANALYSIS_MANIFEST = Path(__file__).resolve().parents[1] / "protocols/external_center_evaluation_v3.json"
CHANNELS = ("VO2", "VCO2", "VE", "HR", "SpO2")
ENDPOINTS = ("VO2peak", "VE_VCO2_slope", "HR_recovery_1min", "peak_O2_pulse", "peak_RER")
QUANTILES = (0.80, 0.90, 0.95, 0.975)

sys.path.insert(0, os.environ.get("VIRTUAL_CPET_CODE_ROOT", str(CPET_ROOT)))
from virtual_standard_cpet.config import load_config  # noqa: E402
from virtual_standard_cpet.data import (  # noqa: E402
    CPETTensorDataset,
    NormalizationStats,
    load_h5_split,
    load_study_splits,
)
from virtual_standard_cpet.model import VirtualStandardCPET  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collate(dataset: CPETTensorDataset, indices: np.ndarray, device: torch.device) -> dict[str, Any]:
    batch = default_collate([dataset[int(index)] for index in indices])
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def moving_mean_peak(values: np.ndarray, valid: np.ndarray, eligible: np.ndarray, width: int = 3) -> float:
    candidates: list[float] = []
    for start in range(0, len(values) - width + 1):
        window = slice(start, start + width)
        if np.all(valid[window] & eligible[window]):
            candidates.append(float(np.mean(values[window])))
    return max(candidates) if candidates else math.nan


def endpoint_values(y: np.ndarray, mask: np.ndarray, phase: np.ndarray, seq: np.ndarray) -> dict[str, float]:
    exercise = phase == 1
    exercise_or_recovery = (phase == 1) | (phase == 2)
    result = {name: math.nan for name in ENDPOINTS}
    result["VO2peak"] = moving_mean_peak(y[:, 0], mask[:, 0] & seq, exercise_or_recovery)

    slope_valid = seq & exercise & mask[:, 1] & mask[:, 2]
    if slope_valid.sum() >= 3 and np.ptp(y[slope_valid, 1]) > 1.0e-8:
        # The exported gas exchange channels are mL/min while VE is L/min.
        # Convert VCO2 to L/min so the reported slope has the conventional scale.
        result["VE_VCO2_slope"] = float(np.polyfit(y[slope_valid, 1] / 1000.0, y[slope_valid, 2], 1)[0])

    hr_exercise = seq & exercise & mask[:, 3]
    recovery_idx = np.flatnonzero(seq & (phase == 2) & mask[:, 3])
    if hr_exercise.any() and len(recovery_idx):
        target_idx = int(recovery_idx[0] + 6)
        closest = int(recovery_idx[np.argmin(np.abs(recovery_idx - target_idx))])
        if abs(closest - target_idx) <= 1:
            result["HR_recovery_1min"] = float(np.max(y[hr_exercise, 3]) - y[closest, 3])

    pulse_valid = seq & exercise_or_recovery & mask[:, 0] & mask[:, 3] & (y[:, 3] > 1.0e-8)
    pulse = np.divide(y[:, 0], y[:, 3], out=np.zeros(len(y)), where=y[:, 3] > 1.0e-8)
    result["peak_O2_pulse"] = moving_mean_peak(pulse, pulse_valid, exercise_or_recovery)

    rer_valid = seq & exercise & mask[:, 0] & mask[:, 1] & (y[:, 0] > 1.0e-8)
    rer = np.divide(y[:, 1], y[:, 0], out=np.zeros(len(y)), where=y[:, 0] > 1.0e-8)
    result["peak_RER"] = moving_mean_peak(rer, rer_valid, exercise)
    return result


def endpoint_matrix(y: np.ndarray, mask: np.ndarray, phase: np.ndarray, seq: np.ndarray) -> np.ndarray:
    rows = [endpoint_values(a, b, c, d) for a, b, c, d in zip(y, mask, phase, seq, strict=True)]
    return np.asarray([[row[name] for name in ENDPOINTS] for row in rows], dtype=np.float64)


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return math.nan
    return float(spearmanr(a, b).statistic)


def cluster_bootstrap(
    target: np.ndarray,
    prediction: np.ndarray,
    subjects: np.ndarray,
    seed: int,
    replicates: int = 1000,
) -> dict[str, list[float]]:
    valid = np.isfinite(target) & np.isfinite(prediction)
    target, prediction, subjects = target[valid], prediction[valid], subjects[valid]
    unique = np.unique(subjects)
    if len(unique) < 2:
        return {"mae": [math.nan, math.nan], "bias": [math.nan, math.nan], "spearman": [math.nan, math.nan]}
    clusters = {item: np.flatnonzero(subjects == item) for item in unique}
    rng = np.random.default_rng(seed)
    values = {"mae": [], "bias": [], "spearman": []}
    for _ in range(replicates):
        drawn = rng.choice(unique, len(unique), replace=True)
        idx = np.concatenate([clusters[item] for item in drawn])
        delta = prediction[idx] - target[idx]
        values["mae"].append(float(np.mean(np.abs(delta))))
        values["bias"].append(float(np.mean(delta)))
        values["spearman"].append(safe_spearman(target[idx], prediction[idx]))
    return {
        key: [float(np.nanpercentile(item, 2.5)), float(np.nanpercentile(item, 97.5))]
        for key, item in values.items()
    }


def endpoint_statistics(target: np.ndarray, prediction: np.ndarray, subjects: np.ndarray, seed: int) -> list[dict[str, Any]]:
    rows = []
    for column, name in enumerate(ENDPOINTS):
        valid = np.isfinite(target[:, column]) & np.isfinite(prediction[:, column])
        a, b = target[valid, column], prediction[valid, column]
        delta = b - a
        bias = float(np.mean(delta)) if len(delta) else math.nan
        sd = float(np.std(delta, ddof=1)) if len(delta) > 1 else math.nan
        ci = cluster_bootstrap(a, b, subjects[valid], seed + column)
        rows.append({
            "endpoint": name,
            "n": int(valid.sum()),
            "mae": float(np.mean(np.abs(delta))) if len(delta) else math.nan,
            "bias": bias,
            "difference_sd": sd,
            "loa_lower": bias - 1.96 * sd,
            "loa_upper": bias + 1.96 * sd,
            "spearman": safe_spearman(a, b),
            "mae_ci_lower": ci["mae"][0],
            "mae_ci_upper": ci["mae"][1],
            "bias_ci_lower": ci["bias"][0],
            "bias_ci_upper": ci["bias"][1],
            "spearman_ci_lower": ci["spearman"][0],
            "spearman_ci_upper": ci["spearman"][1],
        })
    return rows


def nearest_distance(query: np.ndarray, reference: np.ndarray, block: int = 128) -> np.ndarray:
    result = []
    for start in range(0, len(query), block):
        distance = 1.0 - query[start : start + block] @ reference.T
        result.append(np.min(distance, axis=1))
    return np.concatenate(result)


def percentile_score(values: np.ndarray, calibration: np.ndarray) -> np.ndarray:
    ordered = np.sort(calibration[np.isfinite(calibration)])
    return np.searchsorted(ordered, values, side="right") / max(len(ordered), 1)


def aurc(error: np.ndarray, score: np.ndarray) -> float:
    valid = np.isfinite(error) & np.isfinite(score)
    if valid.sum() < 2:
        return math.nan
    order = np.argsort(score[valid])
    risk = np.cumsum(error[valid][order]) / np.arange(1, len(order) + 1)
    coverage = np.arange(1, len(order) + 1) / len(order)
    return float(np.trapezoid(risk, coverage))


@torch.no_grad()
def predict_dataset(
    model: VirtualStandardCPET,
    dataset: CPETTensorDataset,
    indices: np.ndarray,
    stats: NormalizationStats,
    device: torch.device,
    seed: int,
    steps: int,
    train_states: np.ndarray,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    predictions, targets, masks, phases, seqs, states, spreads = [], [], [], [], [], [], []
    generator = torch.Generator(device=device).manual_seed(seed)
    y_mean = torch.as_tensor(stats.y_mean, device=device)
    y_std = torch.as_tensor(stats.y_std, device=device)
    for start in range(0, len(indices), batch_size):
        idx = indices[start : start + batch_size]
        batch = collate(dataset, idx, device)
        encoded = model.encode(batch, adversarial_alpha=0.0)
        state = encoded["state"]
        condition = {
            key: batch[key]
            for key in ("load", "phase", "seq_mask", "y_mask", "static", "device")
        }
        condition["anchor"] = model.source_anchor(batch, batch)
        if model.cfg.condition_on_device_state:
            condition["source_device_state"] = encoded["device_state"]
        samples = []
        for _ in range(4):
            noise = torch.randn(batch["y"].shape, device=device, generator=generator)
            samples.append(model.generate(state, condition, steps=steps, noise=noise))
        stack = torch.stack(samples)
        mean = stack.mean(dim=0)
        prediction = mean * y_std + y_mean
        target = batch["y"] * y_std + y_mean
        gas_mask = batch["y_mask"][:, :, :3] & batch["seq_mask"][:, :, None]
        spread = stack[:, :, :, :3].std(dim=0, unbiased=True)
        spread = (spread * gas_mask).sum(dim=(1, 2)) / gas_mask.sum(dim=(1, 2)).clamp_min(1)
        predictions.append(prediction.cpu().numpy())
        targets.append(target.cpu().numpy())
        masks.append(batch["y_mask"].cpu().numpy())
        phases.append(batch["phase"].cpu().numpy())
        seqs.append(batch["seq_mask"].cpu().numpy())
        states.append(state.cpu().numpy())
        spreads.append(spread.cpu().numpy())
    state_array = np.concatenate(states)
    return {
        "prediction": np.concatenate(predictions),
        "target": np.concatenate(targets),
        "mask": np.concatenate(masks),
        "phase": np.concatenate(phases),
        "seq": np.concatenate(seqs),
        "state_distance": nearest_distance(state_array, train_states),
        "dispersion": np.concatenate(spreads),
    }


def gas_error(data: dict[str, np.ndarray], y_std: np.ndarray) -> tuple[np.ndarray, list[float | None], list[float | None]]:
    normalized = np.abs(data["prediction"] - data["target"]) / y_std[None, None, :]
    per_record = []
    channel_norm, channel_physical = [], []
    for channel in range(normalized.shape[-1]):
        valid = data["mask"][:, :, channel] & data["seq"]
        channel_norm.append(float(np.mean(normalized[:, :, channel][valid])) if valid.any() else None)
        channel_physical.append(float(np.mean(np.abs(data["prediction"][:, :, channel] - data["target"][:, :, channel])[valid])) if valid.any() else None)
    for index in range(len(normalized)):
        valid = data["mask"][index, :, :3] & data["seq"][index, :, None]
        per_record.append(float(np.mean(normalized[index, :, :3][valid])) if valid.any() else math.nan)
    return np.asarray(per_record), channel_norm, channel_physical


def support_rows(
    model_name: str,
    seed: int,
    calibration: dict[str, np.ndarray],
    external: dict[str, np.ndarray],
    curve_error: np.ndarray,
    endpoint_target: np.ndarray,
    endpoint_prediction: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    rows = []
    for quantile in QUANTILES:
        state_threshold = float(np.quantile(calibration["state_distance"], quantile))
        dispersion_threshold = float(np.quantile(calibration["dispersion"], quantile))
        accepted = (external["state_distance"] <= state_threshold) & (external["dispersion"] <= dispersion_threshold)
        row: dict[str, Any] = {
            "model": model_name, "seed": seed, "quantile": quantile,
            "state_threshold": state_threshold, "dispersion_threshold": dispersion_threshold,
            "accepted": int(accepted.sum()), "total": int(len(accepted)),
            "coverage": float(np.mean(accepted)),
            "gas_mae": float(np.nanmean(curve_error[accepted])) if accepted.any() else math.nan,
        }
        for column, endpoint in enumerate(ENDPOINTS):
            valid = accepted & np.isfinite(endpoint_target[:, column]) & np.isfinite(endpoint_prediction[:, column])
            row[f"{endpoint}_n"] = int(valid.sum())
            row[f"{endpoint}_mae"] = float(np.mean(np.abs(endpoint_prediction[valid, column] - endpoint_target[valid, column]))) if valid.any() else math.nan
        rows.append(row)
    score = np.maximum(
        percentile_score(external["state_distance"], calibration["state_distance"]),
        percentile_score(external["dispersion"], calibration["dispersion"]),
    )
    aucs = {"gas_mae_aurc": aurc(curve_error, score)}
    for column, endpoint in enumerate(ENDPOINTS):
        aucs[f"{endpoint}_aurc"] = aurc(np.abs(endpoint_prediction[:, column] - endpoint_target[:, column]), score)
    return rows, aucs


def suite_groups(path: Path, labels: dict[str, str]) -> list[dict[str, Any]]:
    manifest = json.loads((path / "suite.json").read_text())
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Suite is not complete: {path}")
    return [dict(group, model=labels[group["variant"]]) for group in manifest["groups"]]


@torch.no_grad()
def evaluate_run(group: dict[str, Any], max_records: int | None = None, external_reference: Path = EXTERNAL_REFERENCE) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    run_dir = Path(group["run_dir"])
    cfg = load_config(run_dir / "config.resolved.yaml")
    stats = NormalizationStats.load(run_dir / "normalization.json")
    canonical_metrics = json.loads((run_dir / "metrics.json").read_text())
    train_records, val_records, _, _ = load_study_splits(cfg.data)
    external_records = load_h5_split(external_reference, "test", cfg.data, max_records=max_records)
    train_dataset, val_dataset = CPETTensorDataset(train_records, stats), CPETTensorDataset(val_records, stats)
    external_dataset = CPETTensorDataset(external_records, stats)
    train_reference = train_records.reference_indices(cfg.data.standard_device)
    calibration_indices = val_records.reference_indices(cfg.data.standard_device)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VirtualStandardCPET(cfg.model, len(cfg.data.channels), len(cfg.data.static_columns)).to(device)
    checkpoint = torch.load(run_dir / "checkpoints/best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    train_states = []
    for start in range(0, len(train_reference), 64):
        batch = collate(train_dataset, train_reference[start : start + 64], device)
        train_states.append(model.encode(batch, adversarial_alpha=0.0)["state"].detach().cpu().numpy())
    train_states_array = np.concatenate(train_states)

    steps = int(cfg.training.ode_steps)
    calibration = predict_dataset(model, val_dataset, calibration_indices, stats, device, group["seed"] + 1000, steps, train_states_array)
    external = predict_dataset(model, external_dataset, np.arange(len(external_records)), stats, device, group["seed"] + 2000, steps, train_states_array)
    curve_error, channel_normalized, channel_physical = gas_error(external, np.asarray(stats.y_std))
    target_endpoints = endpoint_matrix(external["target"], external["mask"], external["phase"], external["seq"])
    prediction_endpoints = endpoint_matrix(external["prediction"], external["mask"], external["phase"], external["seq"])
    # The fixed study contract identifies examinations, not patients.
    endpoint_rows = endpoint_statistics(target_endpoints, prediction_endpoints, external_records.exam_ids, 20260916 + int(group["seed"]))
    for row in endpoint_rows:
        row.update(model=group["model"], seed=int(group["seed"]), run_id=group["run_id"])
    risk_rows, aucs = support_rows(group["model"], int(group["seed"]), calibration, external, curve_error, target_endpoints, prediction_endpoints)
    def canonical_gas(section: str, key: str) -> float:
        return float(np.mean([
            canonical_metrics[section][key][channel]["mae"] / stats.y_std[index]
            for index, channel in enumerate(CHANNELS[:3])
        ]))
    result = {
        "model": group["model"], "variant": group["variant"], "seed": int(group["seed"]), "run_id": group["run_id"],
        "generator_mode": cfg.model.generator_mode,
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "checkpoint_sha256": sha256(run_dir / "checkpoints/best.pt"),
        "external_reference_records": len(external_records),
        "bootstrap_unit": "examination; no patient identity guarantee",
        "normalized_gas_mae": float(np.nanmean(curve_error)),
        "normalized_channel_mae": dict(zip(cfg.data.channels, channel_normalized, strict=True)),
        "physical_channel_mae": dict(zip(cfg.data.channels, channel_physical, strict=True)),
        "canonical": {
            "cosmed_validation_reconstruction": canonical_gas("cosmed_validation", "channels"),
            "internal_source_cycle": canonical_gas("internal_non_cosmed", "cycle_channels"),
            "external_source_cycle": canonical_gas("external_shanghai_feike", "cycle_channels"),
        },
        "support": {
            "state_distance_mean": float(np.mean(external["state_distance"])),
            "dispersion_mean": float(np.mean(external["dispersion"])),
            **aucs,
        },
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result, endpoint_rows, risk_rows


def summarize(results: list[dict[str, Any]], endpoints: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for model in sorted({row["model"] for row in results}):
        selected = [row for row in results if row["model"] == model]
        values = np.asarray([row["normalized_gas_mae"] for row in selected])
        summary[model] = {
            "seeds": [row["seed"] for row in selected],
            "normalized_gas_mae_mean": float(values.mean()),
            "normalized_gas_mae_seed_sd": float(values.std(ddof=1)),
            "clinical_endpoints": {},
            "canonical_complete_curve": {},
        }
        for metric in ("cosmed_validation_reconstruction", "internal_source_cycle", "external_source_cycle"):
            metric_values = np.asarray([row["canonical"][metric] for row in selected], dtype=float)
            summary[model]["canonical_complete_curve"][metric] = {
                "mean": float(metric_values.mean()),
                "seed_sd": float(metric_values.std(ddof=1)),
            }
        for endpoint in ENDPOINTS:
            rows = [row for row in endpoints if row["model"] == model and row["endpoint"] == endpoint]
            for metric in ("mae", "bias", "spearman"):
                metric_values = np.asarray([row[metric] for row in rows], dtype=float)
                summary[model]["clinical_endpoints"].setdefault(endpoint, {})[metric] = {
                    "mean": float(np.nanmean(metric_values)),
                    "seed_sd": float(np.nanstd(metric_values, ddof=1)),
                }
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results/generalization_extension")
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--no-reuse", action="store_true", help="Recompute runs even when checkpoint-matched aggregate outputs exist")
    parser.add_argument("--analysis-manifest", type=Path, default=ANALYSIS_MANIFEST)
    args = parser.parse_args()
    analysis_manifest = json.loads(args.analysis_manifest.read_text())
    external_reference = Path(analysis_manifest["datasets"]["xuhui"]["path"])
    if sha256(external_reference) != analysis_manifest["datasets"]["xuhui"]["sha256"]:
        raise RuntimeError("Xuhui external reference dataset digest mismatch")
    paths = analysis_manifest["suite_paths"]
    groups = suite_groups(Path(paths["ode"]), {"cpet": "CPET-informed ODE", "euclidean": "Euclidean-coupling ODE"})
    groups += suite_groups(Path(paths["direct_cpet"]), {"direct_cpet": "Direct CPET temporal"})
    groups += suite_groups(Path(paths["direct_euclidean"]), {"direct_euclidean": "Direct Euclidean temporal"})
    output = args.output_dir.resolve()
    results: list[dict[str, Any]] = []
    endpoints: list[dict[str, Any]] = []
    risks: list[dict[str, Any]] = []
    if not args.no_reuse and args.max_records is None and (output / "summary.json").is_file():
        cached_summary = json.loads((output / "summary.json").read_text())
        current = {
            group["run_id"]: sha256(Path(group["run_dir"]) / "checkpoints/best.pt")
            for group in groups
        }
        for row in cached_summary.get("runs", []):
            if current.get(row.get("run_id")) == row.get("checkpoint_sha256"):
                row = dict(row)
                if row.get("model") == "Direct temporal network":
                    row["model"] = "Direct CPET temporal"
                if "external_reference_records" not in row and "lockbox_records" in row:
                    row["external_reference_records"] = row.pop("lockbox_records")
                results.append(row)
        cached_ids = {row["run_id"] for row in results}
        endpoint_path = output / "clinical_endpoint_metrics.csv"
        if endpoint_path.is_file():
            endpoints = [row for row in read_csv(endpoint_path) if row["run_id"] in cached_ids]
            for row in endpoints:
                if row["model"] == "Direct temporal network":
                    row["model"] = "Direct CPET temporal"
        risk_path = output / "risk_coverage.csv"
        cached_keys = {(row["model"], str(row["seed"])) for row in results}
        if risk_path.is_file():
            cached_risks = read_csv(risk_path)
            for row in cached_risks:
                if row["model"] == "Direct temporal network":
                    row["model"] = "Direct CPET temporal"
            risks = [row for row in cached_risks if (row["model"], row["seed"]) in cached_keys]
    completed = {row["run_id"] for row in results}
    for group in groups:
        if group["run_id"] in completed:
            print(json.dumps({"reused": group["run_id"]}), flush=True)
            continue
        result, endpoint_rows, risk_rows = evaluate_run(group, args.max_records, external_reference)
        results.append(result)
        endpoints.extend(endpoint_rows)
        risks.extend(risk_rows)
        print(json.dumps({"completed": group["run_id"], "normalized_gas_mae": result["normalized_gas_mae"]}), flush=True)
    write_csv(output / "clinical_endpoint_metrics.csv", endpoints)
    write_csv(output / "risk_coverage.csv", risks)
    flat_runs = []
    for row in results:
        flat = {key: value for key, value in row.items() if not isinstance(value, dict)}
        flat.update({f"normalized_mae_{key}": value for key, value in row["normalized_channel_mae"].items()})
        flat.update({f"physical_mae_{key}": value for key, value in row["physical_channel_mae"].items()})
        flat.update(row["canonical"])
        flat.update(row["support"])
        flat_runs.append(flat)
    write_csv(output / "run_metrics.csv", flat_runs)
    summary = {
        "analysis_manifest_sha256": sha256(args.analysis_manifest),
        "evaluation_script_sha256": sha256(Path(__file__)),
        "external_reference_sha256": sha256(external_reference),
        "external_reference_records": results[0]["external_reference_records"],
        "runs": results,
        "summary": summarize(results, endpoints),
        "privacy": "Aggregate metrics only; no examination identifiers or individual curves exported.",
        "evidence_boundary": (
            "Independent external reference-center reconstruction, not same-patient "
            "cross-device accuracy or a prospective confirmatory test."
        ),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "runs": len(results), "records": results[0]["external_reference_records"]}))


if __name__ == "__main__":
    main()
