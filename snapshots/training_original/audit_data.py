from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import load_config
from .data import compute_normalization, load_study_splits, summarize_records
from .utils import atomic_json, file_sha256, utc_now


def build_audit(config_path: str | Path, output: str | Path | None = None) -> dict[str, object]:
    cfg = load_config(config_path)
    train, val, external, split_info = load_study_splits(cfg.data)
    stats = compute_normalization(train, cfg.data.standard_device)
    overlap = {
        "train_val_exam_ids": len(set(train.exam_ids.tolist()) & set(val.exam_ids.tolist())),
        "train_external_exam_ids": len(set(train.exam_ids.tolist()) & set(external.exam_ids.tolist())),
        "val_external_exam_ids": len(set(val.exam_ids.tolist()) & set(external.exam_ids.tolist())),
    }
    report: dict[str, object] = {
        "created_at": utc_now(),
        "patent_contract": cfg.data.patent_contract,
        "preprocessing_version": train.preprocessing_version,
        "input_rejections": {
            "train": getattr(train, "rejections", []),
            "validation": getattr(val, "rejections", []),
            "test": getattr(external, "rejections", []),
        },
        "contract": "virtual-standard-cpet-data-v1",
        "time_grid_seconds": cfg.data.time_grid_seconds,
        "standard_device": cfg.data.standard_device,
        "channels": cfg.data.channels,
        "input_artifacts": {
            "internal_h5": str(Path(cfg.data.internal_h5).resolve()),
            "internal_sha256": file_sha256(cfg.data.internal_h5),
            "external_h5": str(Path(cfg.data.external_h5).resolve()),
            "external_sha256": None if cfg.data.internal_only else file_sha256(cfg.data.external_h5),
            "external_loaded": not cfg.data.internal_only,
        },
        "train": summarize_records(train),
        "validation": summarize_records(val),
        "external_test": summarize_records(external),
        "reference_counts": {
            "train": int(len(train.reference_indices(cfg.data.standard_device))),
            "validation": int(len(val.reference_indices(cfg.data.standard_device))),
            "external_test": int(len(external.reference_indices(cfg.data.standard_device))),
        },
        "split_overlap": overlap,
        "derived_split": split_info,
        "isolation_scope": "examination; no patient identity guarantee",
        "normalization": stats.__dict__,
        "quality_rules": {
            "SpO2": "values <=50 are masked because 50 is a missing-value floor in the current H5",
            "VO2_VCO2_VE": "non-finite, non-positive, and implausibly high values are masked",
            "HR": "values outside 20-250 bpm are masked",
        },
        "limitations": [
            "Device and center are partially confounded in the available cohort.",
            "Protocol/software/calibration/environment fields are not present in this split H5.",
            "External testing is distributional/cycle validation because paired COSMED truth is unavailable.",
            "The producer examination-level split is preserved; patient identity and repeat examinations cannot be inferred.",
        ],
    }
    if any(overlap.values()):
        raise ValueError(f"Examination leakage detected: {overlap}")
    if report["reference_counts"]["train"] == 0:  # type: ignore[index]
        raise ValueError("No COSMED reference records in the training split")
    if train.raw_seq_mask is not None and not cfg.data.patent_contract:
        report["quality_rules"] = {
            "channels": "producer validity masks and finite source-supported exports; observed zeros retained",
            "protocol": "known observed load and phase required at each usable position; empty windows excluded",
            "transitions": "producer transition flags retained; not automatically excluded",
            "SpO2": "optional; finite exported support, producer raw-origin mask unavailable",
        }
    report["limitations"][-1] = (
        "Center-scoped identities are not independently linked across centers. "
        f"Internal partition policy: {split_info['split_strategy']}."
    )
    if output is not None:
        atomic_json(output, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the H5 inputs for the standalone virtual-standard CPET model.")
    parser.add_argument("--config", default="virtual_standard_cpet/config.yaml")
    parser.add_argument("--output", default="virtual_standard_cpet/data_audit.json")
    args = parser.parse_args()
    report = build_audit(args.config, args.output)
    print(json.dumps({
        "output": str(Path(args.output).resolve()),
        "train_records": report["train"]["records"],  # type: ignore[index]
        "reference_train_records": report["reference_counts"]["train"],  # type: ignore[index]
        "status": "ok",
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
