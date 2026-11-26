"""Freeze and run FullCurve-CPET and FullCurve-Euclidean with three paired seeds."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

from .config import load_config
from .utils import atomic_json, save_yaml, utc_now


SEEDS = (20260909, 20260910, 20260911)
VARIANTS = (("FullCurve-CPET", "cpet"), ("FullCurve-Euclidean", "euclidean"))


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare(suite_id: str, config_group: str = "fullcurve", variants=None,
            minimum_free_gib: float = 20) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", suite_id):
        raise ValueError("Invalid suite identifier")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", config_group):
        raise ValueError("Invalid config group")
    package = Path(__file__).resolve().parent
    suite = package / "runs" / "suites" / suite_id
    if suite.exists():
        raise FileExistsError(f"Refusing to overwrite suite: {suite}")
    if minimum_free_gib < 5 or shutil.disk_usage(package).free < minimum_free_gib * 1024**3:
        raise RuntimeError(f"Require at least {max(5, minimum_free_gib)} GiB free disk space")
    frozen = suite / "code" / "virtual_standard_cpet"
    frozen.mkdir(parents=True)
    hashes = {}
    for source in sorted(package.glob("*.py")):
        destination = frozen / source.name
        shutil.copy2(source, destination)
        hashes[source.name] = sha256(destination)
    (frozen / "runs").symlink_to(package / "runs", target_is_directory=True)
    (suite / "configs").mkdir()
    groups = []
    for label, stem in (VARIANTS if variants is None else variants):
        for seed in SEEDS:
            cfg = load_config(package / "configs" / config_group / f"{stem}.yaml")
            for key in ("internal_h5", "external_h5"):
                setattr(cfg.data, key, str((package.parent / getattr(cfg.data, key)).resolve(strict=True)))
            cfg.data.seed = cfg.training.seed = seed
            cfg.data.max_train_records = cfg.data.max_val_records = cfg.data.max_external_records = None
            cfg.evaluation.max_internal_records = cfg.evaluation.max_external_records = None
            run_id = f"{suite_id}_{stem}_{seed}"
            run_dir = package / "runs" / run_id
            if run_dir.exists():
                raise FileExistsError(f"Run already exists: {run_dir}")
            config_path = suite / "configs" / f"{stem}_{seed}.yaml"
            save_yaml(config_path, cfg.to_dict())
            groups.append({
                "label": label, "variant": stem, "seed": seed,
                "run_id": run_id, "run_dir": str(run_dir),
                "config": str(config_path), "config_sha256": sha256(config_path),
                "status": "queued", "stages": {},
            })
    datasets = {}
    for key in ("internal_h5", "external_h5"):
        path = Path(getattr(load_config(Path(groups[0]["config"])).data, key))
        datasets[key] = {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}
    manifest = {
        "suite_id": suite_id, "config_group": config_group,
        "created_at": utc_now(), "status": "prepared",
        "python": sys.executable, "source_sha256": hashes, "datasets": datasets,
        "groups": groups,
        "design": "Two coupling variants by three paired seeds; source anchor, device disentanglement, full ODE cycle, dependence, diversity, and dynamic physiology enabled in every run.",
        "evidence_boundary": "Unpaired reference-conditioned generation; no patient-level cross-device ground truth.",
    }
    atomic_json(suite / "suite.json", manifest)
    return suite


def verify_frozen(manifest: dict, group: dict, suite: Path) -> None:
    if sha256(Path(group["config"])) != group["config_sha256"]:
        raise RuntimeError("Resolved config changed after suite preparation")
    for name, expected in manifest["source_sha256"].items():
        actual = sha256(suite / "code" / "virtual_standard_cpet" / name)
        if actual != expected:
            raise RuntimeError(f"Frozen source changed: {name}")
    for item in manifest["datasets"].values():
        if sha256(Path(item["path"])) != item["sha256"]:
            raise RuntimeError(f"Dataset changed: {item['path']}")


def summarize(suite: Path, manifest: dict) -> None:
    if manifest.get("fixed_protocol"):
        accepted=[g["run_id"] for g in manifest["groups"]
                  if (Path(g["run_dir"])/"TRAINING_ACCEPTED.json").exists()]
        atomic_json(suite/"TRAINING_PROGRESS.json",{
            "accepted_training_tasks":accepted,"planned_training_tasks":len(manifest["groups"]),
            "admitted_stages":manifest["admitted_stages"],"evaluation_complete":False,
            "full_study_accepted":False})
        return
    results = []
    for group in manifest["groups"]:
        run = Path(group["run_dir"])
        metrics = json.loads((run / "metrics.json").read_text())
        checkpoint = run / "checkpoints" / "best.pt"
        results.append({
            "label": group["label"], "variant": group["variant"], "seed": group["seed"],
            "run_id": group["run_id"], "checkpoint_sha256": sha256(checkpoint),
            "best_validation_score": json.loads((run / "manifest.json").read_text())["best_validation_score"],
            "cosmed_validation": metrics["cosmed_validation"],
            "internal_non_cosmed": metrics["internal_non_cosmed"],
            "external_shanghai_feike": metrics["external_shanghai_feike"],
            "distribution": metrics["distribution"],
        })
    atomic_json(suite / "results.json", {
        "suite_id": manifest["suite_id"], "completed_at": utc_now(), "runs": results,
        "evidence_boundary": manifest["evidence_boundary"],
    })


def stage_completed(group: dict, stage: str) -> bool:
    return group.get("stages", {}).get(stage, {}).get("returncode") == 0


def run_dependency_groups(groups: list[dict], executor: ThreadPoolExecutor, run_group,
                          *, stage_order: list[str] | None = None) -> None:
    """Dispatch ready tasks; completion means all of a task's stages accepted."""
    pending = {group["run_id"]: group for group in groups}
    if len(pending) != len(groups):
        raise ValueError("Duplicate run identifiers in task plan")
    all_ids = set(pending)
    for group in groups:
        if set(group.get("dependencies", [])) - all_ids:
            raise ValueError(f"Unadmitted or unknown dependency: {group['run_id']}")
    barriers = {}
    if stage_order is not None:
        if len(set(stage_order)) != len(stage_order):
            raise ValueError("Duplicate study stages")
        if any(group.get("study_stage") not in stage_order for group in groups):
            raise ValueError("Unordered study stage")
        earlier = set()
        for stage in stage_order:
            current = [g for g in groups if g["study_stage"] == stage]
            for group in current:
                barriers[group["run_id"]] = earlier.copy()
            earlier.update(g["run_id"] for g in current)
    completed = set()
    active = {}
    while pending or active:
        ready = [name for name, group in pending.items()
                 if (set(group.get("dependencies", [])) | barriers.get(name, set())) <= completed]
        for name in ready:
            active[executor.submit(run_group, pending.pop(name))] = name
        if not active:
            raise ValueError("Cyclic dependencies in task plan")
        finished, _ = wait(active, return_when=FIRST_COMPLETED)
        for future in finished:
            future.result()
            completed.add(active.pop(future))


def execute(
    suite: Path,
    workers: int = 1,
    allowed_verification_failures: frozenset[str] = frozenset(),
) -> None:
    if workers < 1:
        raise ValueError("workers must be at least one")
    manifest_path = suite / "suite.json"
    manifest = json.loads(manifest_path.read_text())
    code_root = suite / "code"
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    manifest_lock = threading.Lock()
    active: dict[str, dict] = {}

    def write_manifest() -> None:
        atomic_json(manifest_path, manifest)

    def write_status() -> None:
        atomic_json(suite / "status.json", {
            "active_runs": list(active.values()),
            "updated_at": utc_now(),
        })

    def run_group(group: dict) -> None:
        if manifest.get("fixed_protocol") and group["study_stage"] not in manifest["admitted_stages"]:
            return
        verify_frozen(manifest, group, suite)
        minimum_free=manifest.get("minimum_free_before_fit_bytes",1024**3)
        if shutil.disk_usage(suite).free < minimum_free:
            raise RuntimeError("Less than 1 GiB free before run; refusing to risk partial artifacts")
        stages = (
            ("train", ["--config", group["config"], "--run-id", group["run_id"]]),
            ("evaluate", ["--run-dir", group["run_dir"]]),
            ("verify_run", ["--run-dir", group["run_dir"]]),
        )
        if manifest.get("fixed_protocol"):
            if allowed_verification_failures:
                raise ValueError("Fixed protocol acceptance cannot waive failing checks")
            stages=(("train",["--config",group["config"],"--run-id",group["run_id"]]),
                    ("fixed_acceptance",["--run-dir",group["run_dir"]]))
        for stage, arguments in stages:
            with manifest_lock:
                if stage_completed(group, stage):
                    continue
                group["status"] = stage
                write_manifest()
            log_path = suite / f"{group['variant']}_{group['seed']}_{stage}.log"
            if log_path.exists():
                log_path.unlink()
            began = time.monotonic()
            with log_path.open("x") as output:
                process = subprocess.Popen(
                    [sys.executable, "-m", f"virtual_standard_cpet.{stage}", *arguments],
                    cwd=code_root, env=environment, stdout=output, stderr=subprocess.STDOUT,
                )
                while process.poll() is None:
                    with manifest_lock:
                        active[group["run_id"]] = {
                            "run_id": group["run_id"], "stage": stage, "pid": process.pid,
                            "elapsed_seconds": time.monotonic() - began,
                        }
                        write_status()
                    time.sleep(10)
            with manifest_lock:
                active.pop(group["run_id"], None)
                group["stages"][stage] = {
                    "returncode": process.returncode,
                    "seconds": time.monotonic() - began,
                    "log": log_path.name,
                }
                write_manifest()
                write_status()
            if process.returncode != 0 and stage == "verify_run" and allowed_verification_failures:
                report_path = Path(group["run_dir"]) / "verification.json"
                if report_path.exists():
                    report = json.loads(report_path.read_text())
                    failed = {
                        check["name"] for check in report.get("checks", [])
                        if not check.get("passed", False)
                    }
                    if failed and failed <= allowed_verification_failures:
                        group["stages"][stage]["accepted_failures"] = sorted(failed)
                        group["stages"][stage]["returncode"] = 0
                        write_manifest()
                        process.returncode = 0
            if process.returncode != 0:
                raise RuntimeError(f"{group['run_id']} {stage} failed with {process.returncode}")
        with manifest_lock:
            group["status"] = "complete"
            write_manifest()

    lock_path = Path("/tmp/virtual_standard_cpet_fullcurve_gpu.lock")
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest.pop("error", None)
        manifest["status"] = "running"
        manifest["workers"] = workers
        write_manifest()
        try:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                if manifest.get("fixed_protocol"):
                    admitted = [group for group in manifest["groups"]
                                if group["study_stage"] in manifest["admitted_stages"]]
                    stage_order = list(dict.fromkeys(group["study_stage"] for group in admitted))
                    run_dependency_groups(admitted, executor, run_group, stage_order=stage_order)
                else:
                    list(executor.map(run_group, manifest["groups"]))
            summarize(suite, manifest)
            manifest["status"] = "admitted_training_complete_pending_evaluation" if manifest.get("fixed_protocol") else "complete"
        except Exception as error:
            manifest["status"] = "failed"
            manifest["error"] = repr(error)
            raise
        finally:
            write_manifest()
            atomic_json(suite / "status.json", {"status": manifest["status"], "updated_at": utc_now()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--launch")
    action.add_argument("--execute", type=Path)
    parser.add_argument("--config-group", default="fullcurve")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--allow-verification-failure", action="append", default=[],
        help="Generic per-run check that may be retained as failed while the suite remains valid",
    )
    args = parser.parse_args()
    if args.execute:
        execute(
            args.execute.resolve(), workers=args.workers,
            allowed_verification_failures=frozenset(args.allow_verification_failure),
        )
        return
    suite = prepare(args.launch, config_group=args.config_group)
    with (suite / "queue.log").open("x") as output:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "virtual_standard_cpet.run_fullcurve_suite",
                "--execute",
                str(suite),
                "--workers",
                str(args.workers),
                *[
                    item
                    for name in args.allow_verification_failure
                    for item in ("--allow-verification-failure", name)
                ],
            ],
            cwd=suite / "code", env={key: value for key, value in os.environ.items() if key != "PYTHONPATH"},
            stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
        )
    atomic_json(suite / "launch.json", {"pid": process.pid, "created_at": utc_now()})
    print(json.dumps({"suite": str(suite), "pid": process.pid}))


if __name__ == "__main__":
    main()
