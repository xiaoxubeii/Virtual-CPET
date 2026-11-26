"""Paired-noise reference validation around exercise and recovery transitions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .config import load_config
from .data import CPETTensorDataset, NormalizationStats, load_study_splits, examination_keys
from .evaluate import _batch
from .model import VirtualStandardCPET
from .utils import atomic_json


@torch.no_grad()
def evaluate(
    run_dir: Path, window_steps: int = 12, output_path: Path | None = None,
    disable: tuple[str, ...] = (),
) -> dict:
    cfg = load_config(run_dir / "config.resolved.yaml")
    stats = NormalizationStats.load(run_dir / "normalization.json")
    _, validation, _, _ = load_study_splits(cfg.data)
    indices = validation.reference_indices(cfg.data.standard_device)
    keys = examination_keys(validation)[indices].tolist()
    examination_groups: dict[str, int] = {}
    group_ids = [examination_groups.setdefault(str(key), len(examination_groups)) for key in keys]
    dataset = CPETTensorDataset(validation, stats)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VirtualStandardCPET(cfg.model, len(cfg.data.channels), len(cfg.data.static_columns)).to(device)
    checkpoint = torch.load(run_dir / "checkpoints/best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    if disable:
        response_module = model.flow.load_response_attention
        if response_module is None:
            raise ValueError("Cannot ablate workload-response attention in a baseline run")
        for name in disable:
            setattr(response_module, f"use_{name}", False)
    model.eval()
    generator = torch.Generator(device=device).manual_seed(20260909)
    error_sums = torch.zeros(3, len(cfg.data.channels), dtype=torch.float64)
    counts = torch.zeros_like(error_sums)
    windows = ("all", "exercise_onset_120s", "recovery_onset_120s")
    scale = torch.tensor(stats.y_std, device=device)
    patient_states = []
    record_error_sums = []
    record_counts = []
    for start in range(0, len(indices), cfg.evaluation.batch_size):
        batch = _batch(dataset, indices[start:start + cfg.evaluation.batch_size], device)
        encoded = model.encode(batch, adversarial_alpha=0.0)
        state = encoded["state"]
        patient_states.append(state.cpu())
        condition = dict(batch)
        if model.cfg.condition_on_device_state:
            condition["source_device_state"] = encoded["device_state"]
        if cfg.model.source_anchor:
            condition["anchor"] = batch["y"]
        samples = []
        for _ in range(cfg.evaluation.noise_samples):
            noise = torch.randn(batch["y"].shape, device=device, generator=generator)
            samples.append(model.generate(state, condition, noise=noise))
        prediction = torch.stack(samples).mean(dim=0)
        absolute_error = ((prediction - batch["y"]) * scale).abs().double()
        valid = batch["y_mask"] & batch["seq_mask"][:, :, None]
        local_sums = torch.zeros(len(batch["y"]), 3, len(cfg.data.channels), dtype=torch.float64)
        local_counts = torch.zeros_like(local_sums)
        phase = batch["phase"]
        for group, prior, current in ((1, 0, 1), (2, 1, 2)):
            onset = (phase[:, 1:] == current) & (phase[:, :-1] == prior)
            onset = torch.nn.functional.pad(onset, (1, 0)) & batch["seq_mask"]
            # Each record contributes its first transition of this type.
            first = torch.where(onset.any(dim=1), onset.float().argmax(dim=1), -1)
            t = torch.arange(phase.shape[1], device=device)[None, :]
            in_window = (t >= first[:, None]) & (t < first[:, None] + window_steps)
            mask = valid & in_window[:, :, None] & (first[:, None, None] >= 0)
            error_sums[group] += (absolute_error * mask).sum(dim=(0, 1)).cpu()
            counts[group] += mask.sum(dim=(0, 1)).cpu()
            local_sums[:, group] = (absolute_error * mask).sum(dim=1).cpu()
            local_counts[:, group] = mask.sum(dim=1).cpu()
        error_sums[0] += (absolute_error * valid).sum(dim=(0, 1)).cpu()
        counts[0] += valid.sum(dim=(0, 1)).cpu()
        local_sums[:, 0] = (absolute_error * valid).sum(dim=1).cpu()
        local_counts[:, 0] = valid.sum(dim=1).cpu()
        record_error_sums.append(local_sums)
        record_counts.append(local_counts)
    result = {
        "run_id": run_dir.name,
        "inference_only_disabled_terms": list(disable),
        "reference_records": len(indices),
        "window_steps": window_steps,
        "noise_seed": 20260909,
        "noise_samples": cfg.evaluation.noise_samples,
        "record_indices": indices.tolist(),
        "examination_group_indices": group_ids,
        "isolation_scope": "examination; no patient identity guarantee",
        "per_record_absolute_error_sum": torch.cat(record_error_sums).tolist(),
        "per_record_valid_points": torch.cat(record_counts).int().tolist(),
        "mae": {
            window: {
                channel: {
                    "mae": float(error_sums[g, c] / counts[g, c]) if counts[g, c] else None,
                    "n": int(counts[g, c]),
                }
                for c, channel in enumerate(cfg.data.channels)
            }
            for g, window in enumerate(windows)
        },
    }
    response_module = model.flow.load_response_attention
    if response_module is not None and not disable:
        states = torch.cat(patient_states).to(device)
        raw_lag = response_module.lag_parameters(states).view(
            len(indices), len(cfg.data.channels), cfg.model.num_phases, 2
        )
        center_seconds = torch.sigmoid(raw_lag[..., 0]) * response_module.max_lag * cfg.data.time_grid_seconds
        gains = torch.tanh(response_module.patient_gain(states))
        result["learned_response"] = {
            "center_seconds_mean": center_seconds.mean(dim=0).cpu().tolist(),
            "center_seconds_std_across_patients": center_seconds.std(dim=0).cpu().tolist(),
            "gain_mean": gains.mean(dim=0).cpu().tolist(),
            "gain_std_across_patients": gains.std(dim=0).cpu().tolist(),
            "phase_bias_max_abs": float(response_module.phase_bias.abs().max().cpu()),
        }
    if output_path is not None:
        atomic_json(output_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--disable", nargs="*", choices=("stage", "lag", "patient"), default=[])
    arguments = parser.parse_args()
    print(json.dumps(evaluate(
        arguments.run_dir.resolve(), output_path=arguments.output,
        disable=tuple(arguments.disable),
    )))


if __name__ == "__main__":
    main()
