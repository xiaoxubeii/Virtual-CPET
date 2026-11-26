"""Freeze and run the five full-data ODE ablations sequentially on one GPU."""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from .config import load_config
from .utils import atomic_json, save_yaml, utc_now


CASES = [
    ("A", "proposed_cpet_uot_endpoint", "CPET-UOT endpoint"),
    ("B", "euclidean_unbalanced_ot", "Euclidean-UOT endpoint"),
    ("C", "cpet_balanced_ot", "CPET balanced-OT endpoint"),
    ("D", "ordinary_euclidean_balanced_ot", "Euclidean balanced-OT endpoint"),
    ("E", "uot_regularizer_only", "CPET-UOT regularizer only"),
]


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def comparable_config(config: dict) -> dict:
    result = copy.deepcopy(config)
    for key in ("cost_mode", "mass_mode", "flow_endpoint_mode"):
        result["uot"].pop(key)
    result["training"].pop("lambda_uot_alignment")
    return result


def prepare(suite_id: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", suite_id):
        raise ValueError("suite-id must contain only letters, digits, underscores or hyphens")
    package = Path(__file__).resolve().parent
    suite = package / "runs" / "suites" / suite_id
    if suite.exists():
        raise FileExistsError(f"Refusing to overwrite or duplicate suite: {suite}")
    configs = []
    for letter, stem, title in CASES:
        cfg = load_config(package / "configs" / "ablations" / f"{stem}.yaml")
        cfg.training.cycle_objective = "ode_reconstruction"
        for key in ("max_train_records", "max_val_records", "max_external_records"):
            setattr(cfg.data, key, None)
        cfg.evaluation.max_internal_records = None
        cfg.evaluation.max_external_records = None
        for key in ("internal_h5", "external_h5"):
            setattr(cfg.data, key, str((package.parent / getattr(cfg.data, key)).resolve(strict=True)))
        configs.append((letter, stem, title, cfg.to_dict()))
    common = comparable_config(configs[0][3])
    if any(comparable_config(config) != common for _, _, _, config in configs):
        raise ValueError("Non-ablation settings differ across groups")
    for letter, _, _, _ in configs:
        if (package / "runs" / f"{suite_id}_{letter}").exists():
            raise FileExistsError(f"Run {suite_id}_{letter} already exists")
    if shutil.disk_usage(package).free < 10 * 1024**3:
        raise RuntimeError("Less than 10 GiB disk space available")
    suite.mkdir(parents=True)
    frozen_package = suite / "code" / "virtual_standard_cpet"
    frozen_package.mkdir(parents=True)
    source_hashes = {}
    for source in sorted(package.glob("*.py")):
        destination = frozen_package / source.name
        shutil.copy2(source, destination)
        source_hashes[source.name] = sha256(destination)
    # train.py derives its run root from __file__; keep artifacts at the canonical
    # workspace run location while executing imports exclusively from frozen code.
    (frozen_package / "runs").symlink_to(package / "runs", target_is_directory=True)
    (suite / "configs").mkdir()
    groups = []
    for letter, stem, title, config in configs:
        path = suite / "configs" / f"{letter}.yaml"
        save_yaml(path, config)
        groups.append({
            "group": letter, "label": title, "source_config": stem,
            "config": str(path), "config_sha256": sha256(path),
            "run_id": f"{suite_id}_{letter}",
            "run_dir": str(package / "runs" / f"{suite_id}_{letter}"),
            "status": "queued", "stages": {},
        })
    datasets = {}
    for key in ("internal_h5", "external_h5"):
        path = Path(configs[0][3]["data"][key])
        datasets[str(path)] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    manifest = {
        "suite_id": suite_id, "created_at": utc_now(), "status": "prepared",
        "python": sys.executable, "code_root": str(suite / "code"),
        "source_sha256": source_hashes, "datasets": datasets, "groups": groups,
        "common_config": common,
        "evidence_boundary": "Single seed, non-paired cross-device evaluation; no clinical or patient-level counterfactual accuracy claim.",
    }
    atomic_json(suite / "suite.json", manifest)
    lines = ["# Full-data ODE five-group rerun", "", f"Suite: {suite_id}", "",
             "Source and resolved configs are frozen. Old runs remain untouched.",
             "All train/internal/external record caps are null. No smoke overrides.",
             "Pretraining 5 epochs + self-Flow 3 + joint up to 20; patience 6; seed 20260828.",
             "Joint: batch 64, RK4 16 steps, 2 shared forward/reverse noise samples.",
             f"ODE auxiliary schedule: every {common['training']['ode_every_batches']} batches, at most {common['training']['ode_aux_batch_size']} source rows per trigger; no frequency compensation.",
             "Evaluation: RK4 16 steps, 4 samples, all eligible held-out records.", "",
             "| Group | Variant | Run |", "|---|---|---|"]
    lines.extend(f"| {g['group']} | {g['label']} | {g['run_id']} |" for g in groups)
    lines += ["", "Progress: status.json and queue.log. Per-stage logs are in this suite directory.",
              "Completion requires train, evaluate, verification; a failed verification is not a PASS.",
              "Metrics and A-versus-control relative changes are aggregated into results.json/results.md.",
              "No automatic patent-text update or replacement of historical experiment results."]
    (suite / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return suite


def check_integrity(manifest: dict, group: dict) -> None:
    package = Path(manifest["code_root"]) / "virtual_standard_cpet"
    for name, expected in manifest["source_sha256"].items():
        if sha256(package / name) != expected:
            raise RuntimeError(f"Frozen code changed: {name}")
    if sha256(Path(group["config"])) != group["config_sha256"]:
        raise RuntimeError("Frozen group config changed")
    for name, metadata in manifest["datasets"].items():
        if sha256(Path(name)) != metadata["sha256"]:
            raise RuntimeError(f"Dataset changed: {name}")


def summarize(suite: Path, manifest: dict) -> None:
    results = {}
    lines = ["# ODE full-data ablation results", "", manifest["evidence_boundary"], "",
             "| Group | Status | Cohort | Records | VO2 MAE | VCO2 MAE | VE MAE | HR MAE | SpO2 MAE |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for group in manifest["groups"]:
        run = Path(group["run_dir"])
        path = run / "metrics.json"
        if not path.exists():
            lines.append(f"| {group['group']} | {group['status']} | pending | — | — | — | — | — | — |")
            continue
        metrics = json.loads(path.read_text())
        results[group["group"]] = {"status": group["status"], "metrics": metrics}
        if (run / "verification.json").exists():
            results[group["group"]]["verification"] = json.loads((run / "verification.json").read_text())
        for cohort, channel_key in (("cosmed_validation", "channels"), ("internal_non_cosmed", "cycle_channels"), ("external_shanghai_feike", "cycle_channels")):
            section = metrics[cohort]
            values = [section[channel_key][channel]["mae"] for channel in ("VO2", "VCO2", "VE", "HR", "SpO2")]
            formatted = " | ".join("—" if value is None else f"{value:.6g}" for value in values)
            lines.append(f"| {group['group']} | {group['status']} | {cohort} | {section['records']} | {formatted} |")
    changes = {}
    if "A" in results:
        for control in "BCDE":
            if control not in results:
                continue
            changes[control] = {}
            for cohort, channel_key in (("cosmed_validation", "channels"), ("internal_non_cosmed", "cycle_channels"), ("external_shanghai_feike", "cycle_channels")):
                changes[control][cohort] = {}
                for channel in ("VO2", "VCO2", "VE", "HR", "SpO2"):
                    a = results["A"]["metrics"][cohort][channel_key][channel]["mae"]
                    b = results[control]["metrics"][cohort][channel_key][channel]["mae"]
                    changes[control][cohort][channel] = 100 * (b - a) / b if a is not None and b is not None and b > 0 else None
    atomic_json(suite / "results.json", {"status": manifest["status"], "groups": results,
                                         "A_mae_reduction_percent_vs_control": changes})
    (suite / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def execute(suite: Path) -> None:
    manifest = json.loads((suite / "suite.json").read_text())
    with (suite / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest["status"] != "prepared":
            raise RuntimeError("Suite already started; refusing blind restart/overwrite")
        manifest.update(status="running", pid=os.getpid(), started_at=utc_now())
        environment = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1")
        environment.pop("PYTHONPATH", None)
        child = None
        try:
            for group in manifest["groups"]:
                for stage, arguments in (
                    ("train", ["--config", group["config"], "--run-id", group["run_id"]]),
                    ("evaluate", ["--run-dir", group["run_dir"]]),
                    ("verify_run", ["--run-dir", group["run_dir"]]),
                ):
                    check_integrity(manifest, group)
                    group["status"] = stage
                    manifest["updated_at"] = utc_now()
                    atomic_json(suite / "suite.json", manifest)
                    command = [manifest["python"], "-m", f"virtual_standard_cpet.{stage}", *arguments]
                    log_path = suite / f"{group['group']}_{stage}.log"
                    print(f"{utc_now()} START {group['group']} {stage}", flush=True)
                    started = time.monotonic()
                    with log_path.open("x") as log:
                        child = subprocess.Popen(command, cwd=manifest["code_root"], env=environment, stdout=log, stderr=subprocess.STDOUT)
                        while True:
                            progress = None
                            history = Path(group["run_dir"]) / "history.jsonl"
                            if history.exists():
                                history_lines = history.read_text().splitlines()
                                if history_lines:
                                    try:
                                        progress = json.loads(history_lines[-1])
                                    except json.JSONDecodeError:
                                        pass
                            atomic_json(suite / "status.json", {
                                "status": "running", "updated_at": utc_now(), "queue_pid": os.getpid(),
                                "child_pid": child.pid, "group": group["group"], "stage": stage,
                                "elapsed_stage_seconds": time.monotonic() - started, "latest_epoch": progress,
                                "groups": [{"group": g["group"], "status": g["status"]} for g in manifest["groups"]],
                            })
                            try:
                                code = child.wait(timeout=30)
                                break
                            except subprocess.TimeoutExpired:
                                continue
                    group["stages"][stage] = {"exit_code": code, "seconds": time.monotonic() - started, "log": str(log_path)}
                    print(f"{utc_now()} END {group['group']} {stage} exit={code}", flush=True)
                    if code:
                        group["status"] = f"{stage}_failed"
                        break
                else:
                    group["status"] = "complete"
                atomic_json(suite / "suite.json", manifest)
                summarize(suite, manifest)
            manifest["status"] = "complete" if all(g["status"] == "complete" for g in manifest["groups"]) else "finished_with_failures"
        except BaseException as error:
            if child is not None and child.poll() is None:
                child.terminate()
                child.wait()
            manifest.update(status="failed", error=repr(error))
            raise
        finally:
            manifest["updated_at"] = utc_now()
            atomic_json(suite / "suite.json", manifest)
            atomic_json(suite / "status.json", manifest)
            summarize(suite, manifest)
            print(f"{utc_now()} SUITE {manifest['status']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--launch", metavar="SUITE_ID")
    action.add_argument("--execute", type=Path)
    args = parser.parse_args()
    if args.execute:
        execute(args.execute.resolve())
        return
    suite = prepare(args.launch)
    # New session + file-backed stdout survives the interactive agent turn.
    with (suite / "queue.log").open("x") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "virtual_standard_cpet.run_ode_ablation_suite", "--execute", str(suite)],
            cwd=suite / "code", stdout=log, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True,
            env={key: value for key, value in os.environ.items() if key != "PYTHONPATH"},
        )
    atomic_json(suite / "launch.json", {"pid": process.pid, "created_at": utc_now()})
    print(json.dumps({"suite": str(suite), "queue_pid": process.pid}), flush=True)


if __name__ == "__main__":
    main()
