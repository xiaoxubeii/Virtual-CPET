"""Exercise paper post-analysis paths on small preflight subsets before freezing."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

from .config import load_config
from .utils import atomic_json, file_sha256, utc_now


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check(prefix: str, paper: Path, bundle: Path):
    package = Path(__file__).resolve().parent
    export = json.loads((bundle / "TRAINING_EXPORT_MANIFEST.json").read_text())
    reference_h5 = bundle / export["exports"]["external_xuhui"]["path"]
    source_h5 = bundle / export["exports"]["external_liuyuan"]["path"]
    general = load_module(paper / "code/evaluate_generalization_extension.py", "nine_general")
    sys.modules["evaluate_generalization_extension"] = general
    source = load_module(paper / "code/evaluate_liuyuan_roundtrip.py", "nine_source")
    audit = load_module(paper / "code/evaluate_fullcurve_suite.py", "nine_audit")
    from .data import CPETTensorDataset, NormalizationStats, load_study_splits, make_standard_query
    from .model import VirtualStandardCPET
    api = dict(load_config=load_config, CPETTensorDataset=CPETTensorDataset,
               NormalizationStats=NormalizationStats, load_study_splits=load_study_splits,
               make_standard_query=make_standard_query, VirtualStandardCPET=VirtualStandardCPET)
    results = []
    for generator in ("direct", "ode"):
        run_dir = package / "runs" / f"{prefix}_{generator}"
        manifest = json.loads((run_dir / "manifest.json").read_text())
        group = {"run_dir": str(run_dir), "run_id": run_dir.name, "seed": 20260909,
                 "model": f"{generator} CPET preflight", "label": f"{generator} CPET preflight", "variant": "cpet",
                 "checkpoint_sha256": file_sha256(run_dir / "checkpoints/best.pt"),
                 "best_validation_score": manifest["best_validation_score"]}
        reference, _, _ = general.evaluate_run(group, max_records=16, external_reference=reference_h5)
        sixth, _, _, _ = source.evaluate_run(group, max_records=16, external_source=source_h5)
        if len(reference["normalized_channel_mae"]) != 9 or len(sixth["normalized_channel_mae"]) != 9:
            raise ValueError("External metric dimensions failed")
        if sixth["normalized_channel_mae"]["Bf"] is not None or sixth["normalized_channel_mae"]["VT"] is not None:
            raise ValueError("Missing external Bf/VT incorrectly scored")
        distribution = audit.evaluate_run(group, api, max_records=8)
        results.append({"generator": generator, "external_reference": reference,
                        "external_source": sixth, "distribution": distribution})
        print(json.dumps({"generator": generator, "external_checks": "passed"}), flush=True)
    atomic_json(package / "runs/suites" / prefix / "external_check.json", {
        "status": "passed", "completed_at": utc_now(), "formal_result": False, "results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--paper", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    check(args.prefix, args.paper, args.bundle)
