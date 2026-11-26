"""Real HDF5 full-shape forward/backward and GPU resource probe, not study fits."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import load_config
from .data import CPETTensorDataset, NormalizationStats, compute_normalization, load_h5_split
from .evaluate import _batch
from .independent_generator import ConditionalCycleGAN, ConditionalDiscriminator, generator_losses
from .utils import atomic_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    cfg = load_config(plan["native_config"])
    records = load_h5_split(plan["data"]["internal_h5"]["path"], "train", cfg.data)
    stats = compute_normalization(records)
    if stats != NormalizationStats.load(plan["normalization"]):
        raise ValueError("Actual HDF5 training scaler differs from comparators")
    dataset = CPETTensorDataset(records, stats)
    source = _batch(dataset, records.source_indices()[:64], torch.device("cuda"))
    reference = _batch(dataset, records.reference_indices()[:64], torch.device("cuda"))
    model = ConditionalCycleGAN().cuda()
    discriminators = [ConditionalDiscriminator().cuda() for _ in range(2)]
    t0 = time.perf_counter()
    loss, terms, generated = generator_losses(model, discriminators, source, reference, 10., 5.)
    loss.backward()
    if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
        raise ValueError("Nonfinite real batch interface")
    torch.cuda.synchronize()
    result = {"passed": True, "records": len(records), "batch": 64, "steps": source["y"].shape[1],
        "loss": float(loss), "terms": {k: float(v) for k, v in terms.items()},
        "generator_parameters": sum(p.numel() for p in model.parameters()),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "seconds": time.perf_counter() - t0,
        "torch": torch.__version__, "real_zeros": int(((source["y"] == 0) & source["y_mask"]).sum()),
        "missing_cells": int((~source["y_mask"]).sum())}
    atomic_json(args.output, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
