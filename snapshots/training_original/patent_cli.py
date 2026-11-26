"""Inspect training templates or generate with a frozen, retrained model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from .config import load_config
from .data import CPETTensorDataset, NormalizationStats, compute_normalization, load_study_splits
from .model import VirtualStandardCPET
from .patent import file_hash, freeze_template, generate_standardized, standard_condition
from .utils import move_batch


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--list-templates", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config or (args.run_dir / "config.resolved.yaml" if args.run_dir else None)
    if config_path is None:
        parser.error("Supply --config for inspection or --run-dir for generation")
    cfg = load_config(config_path)
    if not cfg.data.patent_contract:
        parser.error("This entrypoint requires patent_contract: true")
    train, val, test, info = load_study_splits(cfg.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.list_templates:
        stats = compute_normalization(train, cfg.data.standard_device)
        candidates = []
        for index in train.reference_indices():
            exam = str(train.exam_ids[index])
            try:
                query = freeze_template(train, stats, exam)
            except ValueError:
                continue
            candidates.append(dict(exam_id=exam, usable_positions=int(sum(query["net_mask"])),
                                   max_load_w=max(query["load_w"])))
        args.output.write_text(json.dumps(dict(split=info, candidates=candidates,
                                              selection="manual; no template published by this command"), indent=2))
        print(f"{len(candidates)} training candidates written to {args.output}")
        return
    if args.run_dir is None:
        parser.error("Generation requires --run-dir with a new trained checkpoint")
    stats = NormalizationStats.load(args.run_dir / "normalization.json")
    if stats.standard_query is None:
        raise ValueError("No frozen query in this run; archived checkpoints are not patent deployment models")
    records = {"train": train, "val": val, "test": test}[args.split]
    dataset = CPETTensorDataset(records, stats)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VirtualStandardCPET(cfg.model, 5, 4).to(device).eval()
    checkpoint_path = args.run_dir / "checkpoints/best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    curves, masks, supports, acceptances = [], [], [], []
    for start in range(0, len(dataset), cfg.evaluation.batch_size):
        indices = np.arange(start, min(start + cfg.evaluation.batch_size, len(dataset)))
        source = move_batch(default_collate([dataset[int(i)] for i in indices]), device)
        condition = standard_condition(source, records, stats, indices)
        result = generate_standardized(model, source, condition)
        mean = torch.tensor(stats.y_mean, device=device)
        scale = torch.tensor(stats.y_std, device=device)
        physical = result["curve"] * scale + mean
        output_mask = result["support_mask"] & torch.isfinite(physical) & result["accepted"][:, None, None]
        curves.append(physical.cpu().numpy())
        masks.append(output_mask.cpu().numpy())
        supports.append(result["support_mask"].cpu().numpy())
        acceptances.append(result["accepted"].cpu().numpy())
    if not curves:
        raise ValueError("No records passed the patent input rules")
    np.savez_compressed(args.output, curve=np.concatenate(curves), output_mask=np.concatenate(masks),
                        support_mask=np.concatenate(supports), accepted=np.concatenate(acceptances),
                        exam_ids=records.exam_ids,
                        normalization_sha256=file_hash(args.run_dir / "normalization.json"),
                        template_sha256=stats.standard_query["sha256"],
                        model_sha256=file_hash(checkpoint_path), preprocessing_version=stats.preprocessing_version,
                        units=np.asarray(["mL/min", "mL/min", "L/min", "bpm", "%"]),
                        time_seconds=np.asarray(stats.standard_query["time_seconds"]))
    print(f"Results and masks written to {args.output}")


if __name__ == "__main__":
    main()
