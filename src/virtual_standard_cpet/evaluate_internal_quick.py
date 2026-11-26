"""Fixed-cohort internal-only diagnostics for exploratory UOT experiments.

No external records are loaded and no existing run artifacts are overwritten.
The same evaluator, seed, record order, batch size, and masks apply to baselines
and variants. Metrics remain computational diagnostics, not paired-device truth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .config import load_config
from .data import CPETTensorDataset, NormalizationStats, load_h5_split, examination_keys
from .evaluate import _standardize_and_cycle, _target_reconstruction
from .model import VirtualStandardCPET
from .utils import atomic_json, file_sha256, set_seed, utc_now


def cohort_identity(records, indices: np.ndarray) -> dict:
    keys = examination_keys(records)
    entries = [[str(records.exam_ids[int(i)]), str(keys[int(i)])]
               for i in indices]
    return {"records": len(entries), "sha256": hashlib.sha256(
        json.dumps(entries, ensure_ascii=False).encode("utf-8")).hexdigest(),
        "exam_ids": [entry[0] for entry in entries]}


def normalized_metrics(channels: dict, stats: NormalizationStats, names: list[str]) -> dict:
    values = {name: float(channels[name]["mae"]) / float(stats.y_std[names.index(name)])
              for name in names if channels[name]["n"] > 0}
    gas = [values[name] for name in ("VO2", "VCO2", "VE")]
    if not np.isfinite(gas).all():
        raise ValueError("Nonfinite normalized gas error")
    return {"normalized_gas_mae": float(np.mean(gas)), "normalized_channel_mae": values,
            "physical_channels": channels}


def evaluate_internal(run_dir: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite internal evaluation: {output_dir}")
    cfg = load_config(run_dir / "config.resolved.yaml")
    if cfg.data.patent_contract or cfg.evaluation.max_internal_records is not None:
        raise ValueError("Quick diagnostics require full paper-cohort validation")
    stats = NormalizationStats.load(run_dir / "normalization.json")
    train = load_h5_split(cfg.data.internal_h5, "train", cfg.data)
    validation = load_h5_split(cfg.data.internal_h5, "val", cfg.data)
    if set(examination_keys(train)) & set(examination_keys(validation)):
        raise ValueError("Upstream examination overlap: do not silently resplit fixed evaluation")
    del train
    dataset = CPETTensorDataset(validation, stats)
    reference = validation.reference_indices(cfg.data.standard_device)
    source = validation.source_indices(cfg.data.standard_device)
    identities = {"cosmed_self": cohort_identity(validation, reference),
                  "source_round_trip": cohort_identity(validation, source)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Reset before construction, matching the existing evaluator's RNG ordering.
    set_seed(cfg.data.seed)
    model = VirtualStandardCPET(cfg.model, len(cfg.data.channels), len(cfg.data.static_columns)).to(device)
    checkpoint_path = run_dir / "checkpoints" / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    arguments = (stats, device, cfg.evaluation.batch_size,
                 cfg.evaluation.ode_steps, cfg.evaluation.noise_samples)
    reconstruction, _, _ = _target_reconstruction(model, dataset, reference, *arguments)
    cycle, _, _, _, examples = _standardize_and_cycle(model, dataset, source, *arguments)
    if reconstruction["records"] != len(reference) or cycle["records"] != len(source):
        raise ValueError("Evaluation rejected records from the fixed cohort")
    metrics = {
        "run_id": run_dir.name, "created_at": utc_now(), "scope": "fixed_internal_only",
        "seed": cfg.data.seed, "checkpoint_sha256": file_sha256(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "normalization_sha256": file_sha256(run_dir / "normalization.json"),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "protocol": {"batch_size": cfg.evaluation.batch_size, "steps": cfg.evaluation.ode_steps,
                     "forward_draws": cfg.evaluation.noise_samples, "reverse_draws": 1,
                     "gas_aggregation": "mean of channel MAEs divided by training-channel SD",
                     "evaluation_masks": "fixed observed y_mask; no model-specific UOT filtering",
                     "external_evaluated": False},
        "cohorts": identities,
        "cosmed_self": normalized_metrics(reconstruction["channels"], stats, cfg.data.channels),
        "source_round_trip": normalized_metrics(cycle["cycle_channels"], stats, cfg.data.channels),
    }
    output_dir.mkdir(parents=True)
    atomic_json(output_dir / "metrics.json", metrics)
    np.savez_compressed(output_dir / "generated_examples.npz", **examples)
    lines = ["# Fixed internal evaluation", "", "| Diagnostic | Records | Normalized gas MAE |",
             "|---|---:|---:|"]
    for key in ("cosmed_self", "source_round_trip"):
        lines.append(f"| {key} | {identities[key]['records']} | {metrics[key]['normalized_gas_mae']:.6f} |")
    lines += ["", "Exploratory single-seed diagnostics; no external evaluation or paired-device accuracy claim."]
    (output_dir / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    metrics = evaluate_internal(args.run_dir, args.output_dir)
    print(json.dumps({key: metrics[key]["normalized_gas_mae"]
                      for key in ("cosmed_self", "source_round_trip")}))


if __name__ == "__main__":
    main()
