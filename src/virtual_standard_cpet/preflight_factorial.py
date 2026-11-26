"""Full training-support solver audit; no model updates or test-outcome selection."""
import argparse
import copy
import hashlib
import time
from pathlib import Path

import torch

from .config import load_config
from .data import load_study_splits, compute_normalization, CPETTensorDataset, physiology_summaries
from .model import VirtualStandardCPET
from .run_dynamic_suite import factorial_configuration
from .train import _encode_indices
from .uot import solve_uot, build_transport_cost
from .utils import atomic_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    root = Path(__file__).resolve().parent
    previous = root / "runs/cpet_vs_euclidean_3seeds_20260909_CPET_20260909"
    cfg = load_config(previous / "config.resolved.yaml")
    records, _, _, _ = load_study_splits(cfg.data)
    dataset = CPETTensorDataset(records, compute_normalization(records, cfg.data.standard_device))
    s, t = records.source_indices(), records.reference_indices()
    q = physiology_summaries(dataset).cuda()
    device = torch.device("cuda")
    model = VirtualStandardCPET(cfg.model).to(device)
    checkpoint = torch.load(previous / "checkpoints/self_flow.pt", map_location=device, weights_only=False)
    model.encoder.load_state_dict(checkpoint["ema_encoder"])
    z = _encode_indices(model.encoder, dataset, range(len(records)), device, cfg.training.batch_size).to(device)
    raw = torch.as_tensor(records.static, device=device)
    inputs = (z[s], z[t], q[s], q[t], raw[s], raw[t])
    _, mask = build_transport_cost(*inputs, cfg.uot)
    degree = mask.sum(0)
    reports = {}
    for letter in "ABCD":
        config = factorial_configuration(copy.deepcopy(cfg), f"{letter}_20260909")
        began = time.monotonic()
        plan = solve_uot(*inputs, config.uot)
        reports[letter] = {"seconds": time.monotonic() - began, "iterations": plan.iterations,
                           "candidates": plan.candidate_hash, "marginals": plan.marginal_audit,
                           "supported": int(plan.supported.sum())}
        print(letter, reports[letter], flush=True)
    assert len({r["candidates"] for r in reports.values()}) == 1
    assert len({r["marginals"]["prior_sha256"] for r in reports.values()}) == 1
    atomic_json(args.output, {"passed": True, "sources": len(s), "targets": len(t),
        "uniform_prior_impossible_target_count": int((degree / len(s) < 1 / len(t)).sum()),
        "configuration_note": "Same fixed candidates; candidate-induced feasible priors for every group",
        "runs": reports})


if __name__ == "__main__":
    main()
