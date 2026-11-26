"""Paired four/nine-channel Direct CPET screen, with internal-only diagnostics."""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np

from .build_channel_extension import build
from .channels import CORE_CHANNELS, NINE_CHANNELS
from .config import load_config
from .data import load_h5_split, compute_normalization, examination_keys
from .model import VirtualStandardCPET
from .utils import atomic_json, file_sha256, save_yaml, utc_now

SEED = 20260909
BASE_RUN = "paper_v5_3_complete_20261010_direct_cpet_cpet_20260909"


def prepare(suite_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", suite_id):
        raise ValueError("Invalid suite ID")
    package = Path(__file__).resolve().parent
    root = package.parent
    suite = package / "runs/suites" / suite_id
    if suite.exists():
        raise FileExistsError(suite)
    suite.mkdir(parents=True)
    atomic_json(suite / "status.json", {"status": "preparing", "updated_at": utc_now()})
    baseline = load_config(package / "runs" / BASE_RUN / "config.resolved.yaml")
    base = baseline.to_dict()
    if base["model"]["generator_mode"] != "direct_tcn" or base["uot"]["cost_mode"] != "cpet":
        raise ValueError("Unexpected baseline configuration")
    release = root / "artifacts/dataset/cpetx_standard_v5_3_0_20261010"
    (suite / "dataset").mkdir()
    extension = build(Path(base["data"]["internal_h5"]), release,
                      suite / "dataset/internal_nine_channels.h5", root / "scripts")
    frozen = suite / "code/virtual_standard_cpet"
    frozen.mkdir(parents=True)
    hashes = {}
    for source in sorted(package.glob("*.py")):
        shutil.copy2(source, frozen / source.name)
        hashes[source.name] = file_sha256(frozen / source.name)
    (frozen / "runs").symlink_to(package / "runs", target_is_directory=True)
    (suite / "configs").mkdir()
    groups = []
    identities = []
    normalizations = []
    for variant, channels in (("four_channels", CORE_CHANNELS), ("nine_channels", NINE_CHANNELS)):
        cfg = copy.deepcopy(base)
        cfg["data"].update(internal_h5=extension["output"], internal_only=True, channels=channels,
                           seed=SEED, max_train_records=None, max_val_records=None,
                           external_h5="NOT_LOADED_INTERNAL_ONLY")
        cfg["training"].update(seed=SEED, cycle_channel_weights=[1.] * len(channels),
                              summary_preserve_missing=True)
        cfg["evaluation"].update(max_internal_records=None)
        path = suite / "configs" / f"{variant}.yaml"
        save_yaml(path, cfg)
        resolved = load_config(path)
        runs = {}
        norms = None
        for part, expected in (("train", 8247), ("val", 906)):
            records = load_h5_split(extension["output"], part, resolved.data)
            if len(records) != expected:
                raise ValueError(f"Changed {part} cohort: {len(records)} != {expected}")
            rows = [[str(e), str(key)] for e, key in zip(records.exam_ids, examination_keys(records))]
            import hashlib
            runs[part] = {"records": len(records), "identity_sha256": hashlib.sha256(
                json.dumps(rows).encode()).hexdigest(),
                "core_mask_sha256": hashlib.sha256(records.y_mask[:, :, :4].tobytes()).hexdigest(),
                "core_value_sha256": hashlib.sha256(records.y[:, :, :4].tobytes()).hexdigest(),
                "per_center": {centre: {"records": int((records.center == i).sum()),
                    "valid_cells": dict(zip(channels, records.y_mask[records.center == i].sum(axis=(0, 1)).astype(int).tolist()))}
                    for i, centre in enumerate(records.centers)}}
            if part == "train":
                norms = compute_normalization(records)
            del records
        model = VirtualStandardCPET(resolved.model, len(channels), len(resolved.data.static_columns))
        parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        del model
        run_id = f"{suite_id}_{variant}_{SEED}"
        run_dir = package / "runs" / run_id
        if run_dir.exists():
            raise FileExistsError(run_dir)
        groups.append({"variant": variant, "channels": channels, "run_id": run_id,
                       "run_dir": str(run_dir), "config": str(path),
                       "config_sha256": file_sha256(path), "status": "queued",
                       "expected_parameters": parameter_count, "input_audit": runs})
        identities.append(runs)
        normalizations.append({"mean": norms.y_mean[:4], "std": norms.y_std[:4],
                               "scale": norms.cycle_y_scale[:4]})
    for part in ("train", "val"):
        for key in ("identity_sha256", "core_mask_sha256", "core_value_sha256"):
            if identities[0][part][key] != identities[1][part][key]:
                raise ValueError(f"Paired cohort/core mismatch: {part}/{key}")
    if normalizations[0] != normalizations[1]:
        raise ValueError("Common-channel training normalization differs")
    manifest = {"suite_id": suite_id, "status": "prepared", "created_at": utc_now(),
                "python": sys.executable, "seed": SEED, "groups": groups,
                "source_sha256": hashes, "dataset": extension, "common_normalization": normalizations[0],
                "protocol": {"generator": "Direct CPET", "uot": "original CPET-informed UOT epsilon 0.05",
                    "budget": "5 pretrain / 3 self-flow / 20 joint; same early-stopping rule",
                    "missing_descriptors": "NaN plus comparable-support cost, not zero observations",
                    "extension_bounds": "nonnegative guard only; no clinically calibrated upper limits",
                    "loss_weighting": "existing valid-point pooling; no new channel-balancing intervention",
                    "external_loaded": False, "external_evaluated": False, "paper_update": False},
                "evidence_boundary": "Exploratory single paired seed on reused internal validation. Input/output capacity, losses, descriptors and selection score expand with channels; not an isolated mechanism test or clinical validation."}
    atomic_json(suite / "suite.json", manifest)
    atomic_json(suite / "status.json", {"status": "prepared", "updated_at": utc_now()})
    return suite


def verify_result(group, result: Path) -> dict:
    run = Path(group["run_dir"])
    required = ["manifest.json", "normalization.json", "data_audit.json", "history.jsonl",
                "checkpoints/pretrain.pt", "checkpoints/self_flow.pt", "checkpoints/best.pt", "checkpoints/last.pt"]
    missing = [n for n in required if not (run / n).is_file()]
    if missing:
        raise RuntimeError(f"Missing artifacts: {missing}")
    metric = json.loads((result / "metrics.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    audit = json.loads((run / "data_audit.json").read_text())
    history = [json.loads(l) for l in (run / "history.jsonl").read_text().splitlines()]
    joint = [r for r in history if r["stage"] == "uot_flow_joint"]
    checks = {"training_complete": manifest["status"] == "training_complete",
              "examination_disjoint": all(v == 0 for v in audit["split_overlap"].values()),
              "external_not_loaded": not audit["input_artifacts"]["external_loaded"],
              "joint_completed": bool(joint),
              "parameter_count": metric["trainable_parameters"] == group["expected_parameters"],
              "fixed_internal_cohort": metric["cohorts"]["cosmed_self"]["records"] == 185
                  and metric["cohorts"]["source_round_trip"]["records"] == 721,
              "all_channel_metrics_finite": all(
                  c["n"] > 0 and np.isfinite(c["mae"]) and np.isfinite(c["rmse"])
                  for key in ("cosmed_self", "source_round_trip")
                  for c in metric[key]["physical_channels"].values()),
              "correct_channels": set(metric["cosmed_self"]["physical_channels"]) == set(group["channels"])}
    warnings = []
    if joint and joint[-1]["loss"] >= joint[0]["loss"]:
        warnings.append("generic_final_vs_first_joint_loss_not_improved")
    if joint and joint[-1]["uot_supported_fraction"] < .8:
        warnings.append("uot_supported_fraction_below_80pct")
    report = {"passed": all(checks.values()), "checks": checks, "warnings": warnings,
              "last_uot_support": joint[-1]["uot_supported_fraction"] if joint else None}
    atomic_json(result / "verification.json", report)
    if not report["passed"]:
        raise RuntimeError(f"Channel quick contract failed: {report}")
    return report


def summarize(suite: Path, manifest: dict):
    rows = [json.loads((suite / "results" / g["variant"] / "metrics.json").read_text())
            for g in manifest["groups"]]
    for diagnostic in ("cosmed_self", "source_round_trip"):
        if rows[0]["cohorts"][diagnostic]["sha256"] != rows[1]["cohorts"][diagnostic]["sha256"]:
            raise ValueError("Evaluation cohort differs")
    lines = ["# Four/nine-channel quick screen", "", "Single paired seed; full internal cohort; lower is better.",
             "", "| Model | Parameters | COSMED self normalized gas MAE | Source round-trip normalized gas MAE |",
             "|---|---:|---:|---:|"]
    for g, row in zip(manifest["groups"], rows):
        lines.append(f"| {g['variant']} | {row['trainable_parameters']} | {row['cosmed_self']['normalized_gas_mae']:.6f} | {row['source_round_trip']['normalized_gas_mae']:.6f} |")
    deltas = {}
    for key in ("cosmed_self", "source_round_trip"):
        lines += ["", "## " + key, "", "| Channel | Four physical MAE | Nine physical MAE | Four normalized MAE | Nine normalized MAE | Observed points |",
                  "|---|---:|---:|---:|---:|---:|"]
        for channel in NINE_CHANNELS:
            nine = rows[1][key]["physical_channels"][channel]
            nine_norm = rows[1][key]["normalized_channel_mae"][channel]
            if channel in CORE_CHANNELS:
                four = rows[0][key]["physical_channels"][channel]
                if four["n"] != nine["n"]:
                    raise ValueError("Common channel masks differ at evaluation")
                four_norm = rows[0][key]["normalized_channel_mae"][channel]
                lines.append(f"| {channel} | {four['mae']:.6f} | {nine['mae']:.6f} | {four_norm:.6f} | {nine_norm:.6f} | {nine['n']} |")
            else:
                lines.append(f"| {channel} | — | {nine['mae']:.6f} | — | {nine_norm:.6f} | {nine['n']} |")
        original, extended = [r[key]["normalized_gas_mae"] for r in rows]
        deltas[key] = {"nine_minus_four": extended - original,
                       "relative_change_pct": 100 * (extended / original - 1)}
    lines += ["", "Gas metric always averages VO2/VCO2/VE only; compare HR separately. Do not compare a four-channel average against a nine-channel average.",
              "", "All missing values use masks; no VT formula fill, interpolation, clipping, external model selection, or manuscript update.",
              "", "Exploratory system comparison, not significance or patient-specific conversion accuracy. Added channels change capacity, supervision, transport descriptors and checkpoint score."]
    (suite / "results/results.md").write_text("\n".join(lines) + "\n")
    atomic_json(suite / "results/comparison.json", {"seed": SEED, "groups": manifest["groups"],
                "metrics": rows, "gas_deltas": deltas, "inference": "descriptive single-seed internal screen"})


def execute(suite: Path):
    manifest = json.loads((suite / "suite.json").read_text())
    if manifest["status"] != "prepared":
        raise RuntimeError("Refusing to rerun a started suite")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    def stage(label, module, args):
        atomic_json(suite / "status.json", {"status": "running", "stage": label, "updated_at": utc_now()})
        start = time.monotonic()
        with (suite / (label + ".log")).open("x") as log:
            subprocess.run([sys.executable, "-m", "virtual_standard_cpet." + module, *args],
                           cwd=suite / "code", env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f"{label} complete ({time.monotonic() - start:.1f}s)", flush=True)
    atomic_json(suite / "status.json", {"status": "waiting_gpu_lock", "updated_at": utc_now()})
    with Path("/tmp/virtual_standard_cpet_fullcurve_gpu.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, expected in manifest["source_sha256"].items():
            if file_sha256(suite / "code/virtual_standard_cpet" / name) != expected:
                raise RuntimeError(f"Frozen code changed: {name}")
        if file_sha256(manifest["dataset"]["output"]) != manifest["dataset"]["output_sha256"]:
            raise RuntimeError("Frozen dataset changed")
        manifest.update(status="running", started_at=utc_now())
        atomic_json(suite / "suite.json", manifest)
        try:
            for g in manifest["groups"]:
                if file_sha256(g["config"]) != g["config_sha256"]:
                    raise RuntimeError("Config checksum mismatch")
                if shutil.disk_usage(suite).free < 3 * 1024**3:
                    raise RuntimeError("Require at least 3 GiB free before training")
                g["status"] = "training"
                atomic_json(suite / "suite.json", manifest)
                stage(g["variant"] + "_train", "train", ["--config", g["config"], "--run-id", g["run_id"]])
                g["status"] = "evaluating"
                atomic_json(suite / "suite.json", manifest)
                result = suite / "results" / g["variant"]
                stage(g["variant"] + "_evaluate", "evaluate_internal_quick",
                      ["--run-dir", g["run_dir"], "--output-dir", str(result)])
                g["verification"] = verify_result(g, result)
                g["status"] = "complete"
                atomic_json(suite / "suite.json", manifest)
            summarize(suite, manifest)
            manifest.update(status="complete", completed_at=utc_now())
        except Exception as error:
            manifest.update(status="failed", error=repr(error))
            raise
        finally:
            atomic_json(suite / "suite.json", manifest)
            atomic_json(suite / "status.json", {"status": manifest["status"], "updated_at": utc_now()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare")
    action.add_argument("--execute", type=Path)
    action.add_argument("--launch", type=Path)
    a = p.parse_args()
    if a.prepare:
        print(prepare(a.prepare))
    elif a.launch:
        suite = a.launch.resolve()
        if json.loads((suite / "suite.json").read_text())["status"] != "prepared":
            raise RuntimeError("Only a prepared suite can be launched")
        with (suite / "launcher.log").open("x") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "virtual_standard_cpet.run_channel_quick_suite", "--execute", str(suite)],
                cwd=suite / "code", stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        atomic_json(suite / "launcher.json", {"pid": process.pid, "created_at": utc_now()})
        print(json.dumps({"pid": process.pid, "suite": str(suite)}))
    else:
        execute(a.execute)


if __name__ == "__main__":
    main()
