"""One-epoch functional check of nine-channel paper architecture, not efficacy evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .channels import NINE_CHANNELS
from .config import load_config
from .evaluate import evaluate
from .model import VirtualStandardCPET
from .train import train
from .utils import atomic_json, save_yaml, utc_now


def run(bundle: str, prefix: str):
    package = Path(__file__).resolve().parent
    output = package / "runs/suites" / prefix
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    report = {"status": "running", "started_at": utc_now(), "formal_result": False,
              "purpose": "Functional one-epoch check only; no model-quality comparison", "runs": []}
    atomic_json(output / "preflight.json", report)
    try:
        for generator in ("direct", "ode"):
            cfg = load_config(package / "configs" / f"{generator}_{bundle}/cpet.yaml")
            assert cfg.data.channels == NINE_CHANNELS and not cfg.data.internal_only
            cfg.data.max_train_records = 128
            cfg.data.max_val_records = cfg.data.max_external_records = 64
            cfg.training.pretrain_epochs = cfg.training.self_flow_epochs = cfg.training.joint_epochs = 1
            cfg.training.batch_size = 16
            cfg.training.fullcurve_selection_records = 16
            cfg.evaluation.max_internal_records = cfg.evaluation.max_external_records = 16
            cfg.evaluation.noise_samples = 2
            # Model dimensions, time grid, masks and all loss mechanisms stay formal.
            config_path = output / f"{generator}.yaml"
            save_yaml(config_path, cfg.to_dict())
            run_dir = train(str(config_path), f"{prefix}_{generator}")
            metrics = evaluate(run_dir)
            count = sum(p.numel() for p in VirtualStandardCPET(cfg.model, 9, 4).parameters() if p.requires_grad)
            if count != 2933123:
                raise ValueError("Unexpected nine-channel capacity")
            checks = []
            for section, key in (("cosmed_validation", "channels"),
                                 ("internal_non_cosmed", "cycle_channels"),
                                 ("external_shanghai_feike", "cycle_channels")):
                channels = metrics[section][key]
                checks.append(set(channels) == set(NINE_CHANNELS))
                checks += [channels[c]["n"] > 0 and np.isfinite(channels[c]["mae"])
                           for c in NINE_CHANNELS[:4]]
            if not all(checks):
                raise ValueError("Core metrics or channel dimensions failed")
            report["runs"].append({"run_id": run_dir.name, "parameters": count, "checks_passed": True})
            atomic_json(output / "preflight.json", report)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        report.update(status="passed", completed_at=utc_now())
    except BaseException as error:
        report.update(status="failed", error=repr(error), completed_at=utc_now())
        raise
    finally:
        atomic_json(output / "preflight.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--prefix", required=True)
    args = parser.parse_args()
    run(args.bundle, args.prefix)
