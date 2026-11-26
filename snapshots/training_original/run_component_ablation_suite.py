"""Retrain direct CPET component ablations using the frozen v4.1 baseline configs."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from .config import load_config
from .run_fullcurve_suite import execute, sha256, SEEDS
from .utils import atomic_json, save_yaml, utc_now


def ablate(cfg, variant):
    if not cfg.model.source_anchor or not cfg.model.disentangle_device or cfg.model.generator_mode != "direct_tcn":
        raise ValueError("Requires the anchored, device-disentangled direct baseline")
    if variant == "no_anchor":
        cfg.model.anchor_input_enabled = False
    elif variant == "no_separation":
        cfg.training.lambda_adversarial = 0.0
        cfg.training.lambda_device = 0.0
        cfg.training.lambda_disentangle = 0.0
    elif variant == "no_zd":
        cfg.model.disentangle_device = False
        cfg.training.lambda_device = 0.0
        cfg.training.lambda_disentangle = 0.0
    elif variant == "zd_generator":
        cfg.model.condition_on_device_state = True
        cfg.training.lambda_disentangle = 0.0
    else:
        raise ValueError(variant)
    return cfg


def prepare(suite_id: str, baseline_suite: Path, paper: Path, with_separation: bool,
            device_state_addback: bool = False) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", suite_id):
        raise ValueError("Invalid suite identifier")
    package = Path(__file__).resolve().parent
    suite = package / "runs/suites" / suite_id
    if suite.exists():
        raise FileExistsError(suite)
    if shutil.disk_usage(package).free < 12 * 1024**3:
        raise RuntimeError("Less than 12 GiB free")
    baseline = json.loads((baseline_suite / "suite.json").read_text())
    if baseline["status"] != "complete":
        raise ValueError("Baseline suite must be complete")
    references = {int(g["seed"]): g for g in baseline["groups"]}
    if set(references) != set(SEEDS):
        raise ValueError("Baseline must contain exactly the three paired seeds")
    configs, groups, baselines = [], [], []
    if device_state_addback and with_separation:
        raise ValueError("Choose one component study")
    variants = (["no_zd", "zd_generator"] if device_state_addback else
                ["no_anchor"] + (["no_separation"] if with_separation else []))
    for seed in SEEDS:
        group = references[seed]
        baseline_run = Path(group["run_dir"])
        if sha256(Path(group["config"])) != group["config_sha256"]:
            raise ValueError("Baseline configuration changed")
        baselines.append(dict(group, checkpoint_sha256=sha256(baseline_run / "checkpoints/best.pt")))
    for variant in variants:
        for seed in SEEDS:
            cfg = load_config(references[seed]["config"])
            original = cfg.to_dict()
            cfg = ablate(cfg, variant)
            control = copy.deepcopy(cfg.to_dict())
            allowed = {
                "no_anchor": {"model": ("anchor_input_enabled",)},
                "no_separation": {"training": ("lambda_adversarial", "lambda_device", "lambda_disentangle")},
                "no_zd": {"model": ("disentangle_device",),
                          "training": ("lambda_device", "lambda_disentangle")},
                "zd_generator": {"model": ("condition_on_device_state",),
                                 "training": ("lambda_disentangle",)},
            }[variant]
            for section, keys in allowed.items():
                for key in keys:
                    control[section][key] = original[section][key]
            if control != original:
                raise ValueError("Unexpected non-ablation configuration difference")
            run_id = f"{suite_id}_{variant}_{seed}"
            if (package / "runs" / run_id).exists():
                raise FileExistsError(run_id)
            config = suite / "configs" / f"{variant}_{seed}.yaml"
            configs.append((config, cfg.to_dict()))
            groups.append(dict(label=variant, variant=variant, seed=seed, run_id=run_id,
                               run_dir=str(package / "runs" / run_id), config=str(config),
                               status="queued", stages={}))
    frozen = suite / "code/virtual_standard_cpet"
    frozen.mkdir(parents=True)
    (suite / "configs").mkdir()
    hashes = {}
    for source in sorted(package.glob("*.py")):
        shutil.copy2(source, frozen / source.name)
        hashes[source.name] = sha256(source)
    (frozen / "runs").symlink_to(package / "runs", target_is_directory=True)
    analysis = suite / "analysis"
    analysis.mkdir()
    analysis_hashes = {}
    for name in ("evaluate_component_ablations.py", "evaluate_generalization_extension.py", "evaluate_fullcurve_suite.py"):
        shutil.copy2(paper / "code" / name, analysis / name)
        analysis_hashes[name] = sha256(analysis / name)
    shutil.copy2(paper / "protocols/external_center_evaluation_v4_1.json", analysis / "external_protocol.json")
    for group, (path, cfg) in zip(groups, configs, strict=True):
        save_yaml(path, cfg)
        group["config_sha256"] = sha256(path)
    datasets = copy.deepcopy(baseline["datasets"])
    external = json.loads((analysis / "external_protocol.json").read_text())["datasets"]["xuhui"]
    datasets["xuhui"] = {"path": external["path"], "sha256": external["sha256"]}
    for entry in datasets.values():
        if sha256(Path(entry["path"])) != entry["sha256"]:
            raise ValueError("Dataset digest mismatch")
    atomic_json(suite / "suite.json", dict(
        suite_id=suite_id, created_at=utc_now(), status="prepared", python=sys.executable,
        source_sha256=hashes, analysis_sha256=analysis_hashes,
        external_protocol_sha256=sha256(analysis / "external_protocol.json"),
        datasets=datasets, groups=groups, baseline_groups=baselines,
        baseline_suite=str(baseline_suite),
        design=("Three paired seeds; no-zd then zd-generator, both without cross-covariance loss; "
                "fresh training; original complete baseline retained as context."
                if device_state_addback else
                "Three paired seeds; no-anchor first, optional no-separation second; fresh training; original complete baseline reused."),
        anchor_contract="Keep source_anchor=True and parameter count; zero anchor in all train/inference paths; retain noise scale and checkpoint score.",
        separation_contract=("Cross-covariance loss is zero in both new variants; z_s adversarial loss remains active."
                             if device_state_addback else
                             "Keep both state branches; zero adversarial/device/cross-covariance loss weights in every training stage."),
        device_state_contract=("No-zd retains z_s adversarial loss and removes the z_d branch/device loss; "
                               "zd-generator retains z_d device loss and passes source z_d to generation; "
                               "both set cross-covariance loss to zero."
                               if device_state_addback else None),
        evidence_boundary="Observable diagnostic component contributions only; no paired cross-device accuracy claim."))
    return suite


def run(suite: Path) -> None:
    execute(suite, workers=1, allowed_verification_failures=frozenset({"validation_improved"}))
    manifest = json.loads((suite / "suite.json").read_text())
    for name, digest in manifest["analysis_sha256"].items():
        if sha256(suite / "analysis" / name) != digest:
            raise ValueError("Frozen analysis changed")
    if sha256(suite / "analysis/external_protocol.json") != manifest["external_protocol_sha256"]:
        raise ValueError("Frozen external protocol changed")
    with (suite / "analysis.log").open("x") as log:
        subprocess.run([sys.executable, str(suite / "analysis/evaluate_component_ablations.py"),
                        "--suite", str(suite)], check=True, stdout=log, stderr=subprocess.STDOUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--launch")
    action.add_argument("--execute", type=Path)
    parser.add_argument("--baseline-suite", type=Path, required=False)
    parser.add_argument("--paper", type=Path)
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--with-separation", action="store_true")
    study.add_argument("--device-state-addback", action="store_true")
    args = parser.parse_args()
    if args.execute:
        run(args.execute.resolve())
        return
    if args.baseline_suite is None or args.paper is None:
        parser.error("--launch requires --baseline-suite and --paper")
    suite = prepare(args.launch, args.baseline_suite.resolve(), args.paper.resolve(),
                    args.with_separation, args.device_state_addback)
    with (suite / "queue.log").open("x") as output:
        process = subprocess.Popen([sys.executable, "-m", "virtual_standard_cpet.run_component_ablation_suite",
                                    "--execute", str(suite)], cwd=suite / "code", stdout=output,
                                   stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                                   env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    atomic_json(suite / "launch.json", {"pid": process.pid, "at": utc_now()})
    print(json.dumps({"suite": str(suite), "pid": process.pid}))


if __name__ == "__main__":
    main()
