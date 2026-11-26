"""Five-group fixed-candidate dynamic CPET-OT exploration. Independent frozen runs."""
from __future__ import annotations

import argparse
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
from .run_ode_ablation_suite import check_integrity, sha256
from .utils import atomic_json, save_yaml, utc_now

GROUPS = [("E", "euclidean", False), ("S", "cpet", False), ("D", "cpet_dynamic", False),
          ("SL", "cpet", True), ("DL", "cpet_dynamic", True)]


def core_configuration(cfg, letter):
    """Original 2x2 + regularizer control with dynamic cost and shared local support."""
    if letter not in "ABCDE" or len(letter) != 1:
        raise ValueError(letter)
    cfg.uot.cost_mode = "euclidean" if letter in "BD" else "cpet_dynamic"
    cfg.uot.mass_mode = "balanced" if letter in "CD" else "unbalanced"
    cfg.uot.flow_endpoint_mode = "euclidean" if letter == "E" else "transport"
    cfg.training.local_flow_support = True
    cfg.training.lambda_uot_alignment = 0.2 if letter == "E" else 0.
    return cfg


STABILITY_SEEDS = (20260909, 20260910, 20260911)


def factorial_configuration(cfg, label):
    """Fixed-candidate summary-cost 2x2 plus regularizer-only control."""
    letter, seed = label.split("_")
    if letter not in tuple("ABCDE") or int(seed) not in STABILITY_SEEDS:
        raise ValueError(label)
    cfg.uot.cost_mode = "euclidean" if letter in "BD" else "cpet"
    cfg.uot.mass_mode = "balanced" if letter in "CD" else "unbalanced"
    cfg.uot.flow_endpoint_mode = "euclidean" if letter == "E" else "transport"
    cfg.uot.candidate_mode = "fixed_cpet"
    cfg.uot.marginal_mode = "candidate_feasible"
    cfg.uot.max_iter = 2000
    cfg.training.source_support_plan = "endpoint"
    cfg.training.local_flow_support = False
    cfg.training.lambda_uot_alignment = 0.2 if letter == "E" else 0.
    cfg.training.seed = int(seed)
    cfg.data.seed = 20260828
    return cfg


def stability_configuration(cfg, label):
    method, seed = label.split("_")
    if method not in {"CPET", "EUCLID"} or int(seed) not in STABILITY_SEEDS:
        raise ValueError(label)
    cfg.uot.cost_mode = "cpet" if method == "CPET" else "euclidean"
    cfg.uot.mass_mode = "unbalanced"
    cfg.uot.flow_endpoint_mode = "transport"
    cfg.uot.candidate_mode = "fixed_cpet"
    cfg.training.local_flow_support = False
    cfg.training.lambda_uot_alignment = 0.
    cfg.training.seed = int(seed)
    cfg.data.seed = 20260828
    return cfg


def prepare(suite_id, core=False, stability=False, factorial=False):
    if sum((core, stability, factorial)) > 1:
        raise ValueError("Choose only one suite type")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", suite_id):
        raise ValueError("Invalid suite identifier")
    package = Path(__file__).resolve().parent
    preflight = None
    if factorial:
        preflight = package / "runs/fixed_factorial_preflight_20260909.json"
        if not preflight.exists() or not json.loads(preflight.read_text()).get("passed"):
            raise RuntimeError("Full candidate feasibility preflight required before factorial launch")
    suite = package / "runs/suites" / suite_id
    suite.mkdir(parents=True, exist_ok=False)
    frozen = suite / "code/virtual_standard_cpet"
    frozen.mkdir(parents=True)
    hashes = {}
    for source in package.glob("*.py"):
        shutil.copy2(source, frozen / source.name)
        hashes[source.name] = sha256(source)
    (frozen / "runs").symlink_to(package / "runs", target_is_directory=True)
    (suite / "configs").mkdir()
    protocol = "DYNAMIC_CORE_PROTOCOL_20260909.md" if core else "DYNAMIC_SUPPORT_PROTOCOL_20260908.md"
    if stability:
        protocol = "CPET_EUCLIDEAN_STABILITY_PROTOCOL_20260909.md"
    if factorial:
        protocol = "FIXED_FACTORIAL_PROTOCOL_20260909.md"
    shutil.copy2(package / protocol, suite / "PROTOCOL.md")
    if preflight is not None:
        shutil.copy2(preflight, suite / "preflight.json")
    groups = []
    common_configuration = None
    cases = [(letter, "cpet_dynamic", True) for letter in "ABCDE"] if core else GROUPS
    if stability:
        cases = [(f"{method}_{seed}", cost, False) for seed in STABILITY_SEEDS
                 for method, cost in (("CPET", "cpet"), ("EUCLID", "euclidean"))]
    if factorial:
        cases = [(f"{letter}_{seed}", "cpet", False)
                 for seed in STABILITY_SEEDS for letter in "ABCDE"]
    for letter, cost, support in cases:
        cfg = load_config(package / "config.yaml")
        for key in ("internal_h5", "external_h5"):
            setattr(cfg.data, key, str((package.parent / getattr(cfg.data, key)).resolve(strict=True)))
        cfg.uot.cost_mode = cost
        cfg.uot.candidate_mode = "fixed_cpet"
        cfg.uot.mass_mode = "unbalanced"
        cfg.uot.flow_endpoint_mode = "transport"
        cfg.training.seed = cfg.data.seed = 20260828
        cfg.training.cycle_objective = "legacy_flow_matching"
        cfg.training.local_flow_support = support
        cfg.training.early_stopping_patience = 21  # equal 20 epoch budget
        cfg.training.lambda_uot_alignment = 0.
        cfg.training.ode_every_batches = 1
        cfg.training.ode_aux_batch_size = None
        cfg.training.pretrain_epochs, cfg.training.self_flow_epochs, cfg.training.joint_epochs = 5, 3, 20
        cfg.evaluation.max_internal_records = cfg.evaluation.max_external_records = 512
        cfg.data.max_train_records = cfg.data.max_val_records = cfg.data.max_external_records = None
        if core:
            core_configuration(cfg, letter)
        if stability:
            stability_configuration(cfg, letter)
        if factorial:
            factorial_configuration(cfg, letter)
        comparable = cfg.to_dict()
        comparable["uot"].pop("cost_mode")
        comparable["training"].pop("local_flow_support")
        if stability or factorial:
            comparable["training"].pop("seed")
        if core or factorial:
            comparable["uot"].pop("mass_mode")
            comparable["uot"].pop("flow_endpoint_mode")
            comparable["training"].pop("lambda_uot_alignment")
        if common_configuration is None:
            common_configuration = comparable
        elif comparable != common_configuration:
            raise ValueError("Unexpected confound between configurations")
        path = suite / "configs" / (letter + ".yaml")
        save_yaml(path, cfg.to_dict())
        run_id = suite_id + "_" + letter
        if (package / "runs" / run_id).exists():
            raise FileExistsError(run_id)
        groups.append({"group": letter, "cost": cfg.uot.cost_mode, "local_support": cfg.training.local_flow_support, "config": str(path),
                       "config_sha256": sha256(path), "run_id": run_id,
                       "run_dir": str(package / "runs" / run_id), "status": "queued", "stages": {}})
    datasets = {str(path): {"sha256": sha256(path), "bytes": path.stat().st_size}
                for path in (Path(cfg.data.internal_h5), Path(cfg.data.external_h5))}
    manifest = {"suite_id": suite_id, "status": "prepared", "created_at": utc_now(),
                "python": sys.executable, "code_root": str(suite / "code"), "source_sha256": hashes,
                "datasets": datasets, "groups": groups,
                "protocol_sha256": sha256(suite / "PROTOCOL.md"),
                "summary_module": "summarize_factorial" if factorial else ("summarize_stability" if stability else ("summarize_dynamic_core" if core else "summarize_dynamic")),
                "scope": "Full training; fixed candidates; no paired conversion or clinical efficacy claim",
                "training_seeds": list(STABILITY_SEEDS) if stability or factorial else [20260828]}
    atomic_json(suite / "suite.json", manifest)
    return suite


def execute(suite):
    manifest = json.loads((suite / "suite.json").read_text())
    if manifest["status"] != "prepared":
        raise RuntimeError("Refusing overwrite/restart")
    environment = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1")
    environment.pop("PYTHONPATH", None)
    manifest.update(status="running", pid=os.getpid())
    atomic_json(suite / "suite.json", manifest)
    child = None
    try:
        for group in manifest["groups"]:
            for stage, args in [("train", ["--config", group["config"], "--run-id", group["run_id"]]),
                                ("evaluate", ["--run-dir", group["run_dir"]]),
                                ("evaluate_dynamic", ["--run-dir", group["run_dir"]]),
                                ("verify_run", ["--run-dir", group["run_dir"]])]:
                check_integrity(manifest, group)
                group["status"] = stage
                atomic_json(suite / "suite.json", manifest)
                began = time.monotonic()
                with (suite / f"{group['group']}_{stage}.log").open("x") as output:
                    child = subprocess.Popen([sys.executable, "-m", "virtual_standard_cpet." + stage, *args],
                                             cwd=manifest["code_root"], env=environment, stdout=output, stderr=subprocess.STDOUT)
                    while child.poll() is None:
                        atomic_json(suite / "status.json", {"group": group["group"], "stage": stage,
                            "child_pid": child.pid, "updated_at": utc_now(), "elapsed": time.monotonic() - began})
                        try:
                            child.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            pass
                group["stages"][stage] = {"exit_code": child.returncode, "seconds": time.monotonic() - began}
                if child.returncode:
                    if stage == "verify_run":
                        report = json.loads((Path(group["run_dir"]) / "verification.json").read_text())
                        failed = [item["name"] for item in report["checks"] if not item["passed"]]
                        if failed and set(failed) <= {"validation_improved", "uot_support_nontrivial", "physiology_and_gate_metrics"}:
                            group["performance_warnings"] = failed
                            continue  # Unfavorable scientific outcomes are not execution failures.
                    raise RuntimeError(f"{group['group']} {stage} failed: {child.returncode}")
            group["status"] = "complete"
            atomic_json(suite / "suite.json", manifest)
        subprocess.run([sys.executable, "-m", "virtual_standard_cpet." + manifest.get("summary_module", "summarize_dynamic"), "--suite", str(suite)],
                       cwd=manifest["code_root"], env=environment, check=True)
        manifest["status"] = "complete"
    except BaseException as error:
        if child and child.poll() is None:
            child.terminate()
            child.wait()
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["updated_at"] = utc_now()
        atomic_json(suite / "suite.json", manifest)
        atomic_json(suite / "status.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--launch")
    group.add_argument("--execute", type=Path)
    suite_type = parser.add_mutually_exclusive_group()
    suite_type.add_argument("--core", action="store_true", help="Run original five controls under dynamic/local mechanisms")
    suite_type.add_argument("--stability", action="store_true", help="Three fresh seeds: summary CPET-UOT vs Euclidean-UOT")
    suite_type.add_argument("--factorial", action="store_true", help="Fixed-candidate summary 2x2 + regularizer, three paired seeds")
    args = parser.parse_args()
    if args.execute:
        execute(args.execute)
    else:
        suite = prepare(args.launch, core=args.core, stability=args.stability, factorial=args.factorial)
        with (suite / "queue.log").open("x") as output:
            proc = subprocess.Popen([sys.executable, "-m", "virtual_standard_cpet.run_dynamic_suite", "--execute", str(suite)],
                                    cwd=suite / "code", stdout=output, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True,
                                    env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
        atomic_json(suite / "launch.json", {"pid": proc.pid, "at": utc_now()})
        print(json.dumps({"suite": str(suite), "pid": proc.pid}))


if __name__ == "__main__":
    main()
