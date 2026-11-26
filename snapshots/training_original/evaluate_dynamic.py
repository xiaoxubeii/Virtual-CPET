"""Observed-point masking challenge, distinct from nonpaired device conversion."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from .config import load_config
from .data import CPETTensorDataset, NormalizationStats, load_study_splits
from .evaluate import _batch
from .model import VirtualStandardCPET
from .utils import atomic_json, set_seed


@torch.no_grad()
def evaluate(run_dir: Path, maximum: int = 128):
    cfg = load_config(run_dir / "config.resolved.yaml")
    stats = NormalizationStats.load(run_dir / "normalization.json")
    _, internal, external, _ = load_study_splits(cfg.data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VirtualStandardCPET(cfg.model).to(device)
    checkpoint = torch.load(run_dir / "checkpoints/best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    results = {}
    outputs = {}
    for name, records, indices in (
        ("cosmed", internal, internal.reference_indices()),
        ("internal", internal, internal.source_indices()),
        ("external", external, external.source_indices()),
    ):
        indices = np.asarray(sorted(indices, key=lambda i: hashlib.sha256(str(records.exam_ids[i]).encode()).hexdigest())[:maximum])
        dataset = CPETTensorDataset(records, stats)
        ids = np.asarray([hashlib.sha256(str(records.exam_ids[i]).encode()).hexdigest() for i in indices])
        for challenge in ("exercise_60s", "recovery_all"):
            set_seed(20260908)  # identical randomness and records for every model
            errors, counts = [], []
            for start in range(0, len(indices), 16):
                idx = indices[start:start + 16]
                batch = _batch(dataset, idx, device)
                hidden = torch.zeros_like(batch["y_mask"])
                for row in range(len(idx)):
                    p = 1 if challenge == "exercise_60s" else 2
                    positions = torch.nonzero((batch["phase"][row] == p) & batch["seq_mask"][row]).flatten()
                    if challenge == "exercise_60s":
                        if len(positions) < 12:
                            continue
                        begin = int(positions[len(positions)//2])
                        positions = positions[(positions >= begin) & (positions < begin + 6)]
                        if len(positions) != 6:
                            continue
                    hidden[row, positions] = batch["y_mask"][row, positions]
                corrupted = dict(batch, y=batch["y"].masked_fill(hidden, 0.), y_mask=batch["y_mask"] & ~hidden)
                encoded = model.encode(corrupted, adversarial_alpha=0.)
                state = encoded["state"]
                # Decoder receives conditions and observation locations, never truth values.
                query = dict(batch, y=torch.zeros_like(batch["y"]))
                if model.cfg.condition_on_device_state:
                    query["source_device_state"] = encoded["device_state"]
                generated = torch.stack([model.generate(state, query, steps=16) for _ in range(4)]).median(dim=0).values
                count = hidden.sum(dim=1)
                error = ((generated - batch["y"]).abs() * hidden).sum(dim=1) / count.clamp_min(1)
                error[count == 0] = float("nan")
                errors.append(error.cpu().numpy())
                counts.append(count.cpu().numpy())
            key = name + "_" + challenge
            values, valid_counts = np.concatenate(errors), np.concatenate(counts)
            outputs[key + "_errors"] = values
            outputs[key + "_counts"] = valid_counts
            outputs[key + "_ids"] = ids
            results[key] = {"records": len(indices), "valid_records_per_channel": (valid_counts > 0).sum(axis=0),
                            "mean_record_normalized_mae": [float(values[np.isfinite(values[:, k]), k].mean())
                                if np.isfinite(values[:, k]).any() else None for k in range(values.shape[1])],
                            "channels": cfg.data.channels}
    np.savez_compressed(run_dir / "masked_challenge.npz", **outputs)
    atomic_json(run_dir / "masked_challenge.json", {
        "scope": "Source-device masked observed-point reconstruction; not paired COSMED conversion truth. No masked value enters encoder or decoder.",
        "selection": "first 128 records by SHA256 examination ID in each cohort; no outcome sorting",
        "results": results,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    evaluate(args.run_dir)
