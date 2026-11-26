"""Bounded real-data optimization check; not a performance experiment."""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from .config import load_config
from .data import CPETTensorDataset, compute_normalization, load_study_splits, physiology_summaries
from .model import VirtualStandardCPET
from .train import _build_plan, _joint_epoch
from .utils import atomic_json, save_yaml, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="virtual_standard_cpet/config.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--batches", type=int, default=1)
    parser.add_argument("--max-records", type=int, default=128)
    args = parser.parse_args()
    if min(args.batch_size, args.updates, args.batches, args.max_records) < 1:
        parser.error("batch-size, updates, batches and max-records must be positive")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    cfg = load_config(args.config)
    if cfg.training.cycle_objective != "ode_reconstruction":
        raise ValueError("This validator requires ODE reconstruction training")
    cfg.data.max_train_records = args.max_records
    cfg.data.max_val_records = 64
    cfg.data.max_external_records = 32
    cfg.training.batch_size = args.batch_size
    set_seed(cfg.training.seed)
    print("Loading bounded, subject-independent real-data splits", flush=True)
    records, _, _, split = load_study_splits(cfg.data)
    stats = compute_normalization(records)
    dataset = CPETTensorDataset(records, stats)
    requested_rows = args.batch_size * args.batches
    sources = records.source_indices()[:4 * requested_rows]
    targets = records.reference_indices()
    if not len(sources) or len(targets) < 4:
        raise ValueError("Insufficient real source/reference records in bounded subset")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VirtualStandardCPET(cfg.model).to(device)
    ema = model.ema_encoder()
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": cfg.training.encoder_lr},
        {"params": model.flow.parameters(), "lr": cfg.training.flow_lr},
    ], weight_decay=cfg.training.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.training.amp and device.type == "cuda",
                                init_scale=cfg.training.amp_init_scale)
    plan = _build_plan(ema, dataset, sources, targets, physiology_summaries(dataset), device, cfg)
    if not plan.supported.any():
        raise RuntimeError("No supported real-data source rows; do not relax UOT for this check")
    selected = np.flatnonzero(plan.supported)[:requested_rows]
    if len(selected) < requested_rows:
        raise RuntimeError("Insufficient supported rows for requested batch; increase --max-records")
    # Restrict this bounded check to full supported batches without changing
    # any transport probabilities, candidate rules, or support thresholds.
    plan.supported = np.isin(np.arange(len(sources)), selected)
    print(f"Checking full architecture on {device}, supported sources={plan.supported.sum()}, references={len(targets)}", flush=True)
    updates = []
    rng = np.random.default_rng(cfg.training.seed)
    for step in range(args.updates):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        before = [parameter.detach().clone() for parameter in model.flow.parameters()]
        started = time.perf_counter()
        metrics = _joint_epoch(
            model, ema, dataset, sources, targets, plan, plan,
            optimizer, scaler, device, cfg, stats, rng,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        changed = any(not torch.equal(old, new) for old, new in zip(before, model.flow.parameters()))
        finite_gradients = all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
        record = {
            "update": step + 1, "seconds": time.perf_counter() - started,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else None,
            "parameters_updated": changed, "gradients_finite": finite_gradients,
            "amp_scale": scaler.get_scale(), **metrics,
        }
        updates.append(record)
        print(record, flush=True)
    passed = all(
        item["parameters_updated"] and item["gradients_finite"]
        and item["optimizer_skipped_batches"] == 0
        and item["cycle_supervised_batches"] > 0
        and all(np.isfinite(item[name]) for name in ("loss", "flow", "state", "cycle"))
        for item in updates
    )
    output.mkdir(parents=True)
    save_yaml(output / "config.resolved.yaml", cfg.to_dict())
    stats.save(output / "normalization.json")
    atomic_json(output / "verification.json", {
        "passed": passed, "scope": "bounded real-data optimization only; no efficacy/performance validation",
        "device": str(device), "subject_split": split,
        "source_records": len(sources), "supported_source_records": int(plan.supported.sum()),
        "reference_records": len(targets), "batches_per_pass": args.batches, "updates": updates,
        "code_sha256": {
            name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in ("model.py", "objectives.py", "train.py", "losses.py", "data.py", "config.py")
        },
    })
    if not passed:
        raise RuntimeError(f"ODE training check failed; inspect {output / 'verification.json'}")


if __name__ == "__main__":
    main()
