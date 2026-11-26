"""Freeze paired UOT/anchor ablations for an accepted generator baseline."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import re
import shutil
import sys
import tarfile

from .config import load_config
from .run_fullcurve_suite import SEEDS, execute, sha256, verify_frozen
from .utils import atomic_json, save_yaml, utc_now


DATA_HASHES = {
    "internal_h5": "8019b7c6a9f0cbeee73ae0d139d8d1626567d7bb58062010e3569ba643387e3d",
    "external_h5": "f2b84ff78206f3b372f2fbff1ab7cf9a2627f3dbfe788f8625b1cd03ac82dfa7",
    "xuhui": "ec9e0d7fe8e6f24a18bd6c5bfa0b7d76c6e2e6ea4ce2ba12ffc6194198807ef0",
}


def prepare(suite_id: str, baselines: Path, data_root: Path,
            generator_mode: str = "ode") -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", suite_id):
        raise ValueError("Invalid suite identifier")
    if generator_mode not in {"ode", "direct_tcn"}:
        raise ValueError("Only accepted ODE or Direct baselines are supported")
    baseline_prefix = ("paper_v552_autodl_20261019_ode_cpet" if generator_mode == "ode"
                       else "paper_v552_autodl_20261019_direct_cpet_cpet")
    package = Path(__file__).resolve().parent
    suite = package / "runs/suites" / suite_id
    if suite.exists():
        raise FileExistsError(suite)
    if shutil.disk_usage(package).free < 10 * 1024**3:
        raise RuntimeError("Require at least 10 GiB for six fresh runs")
    datasets = {}
    for key, filename in (
        ("internal_h5", "cpet_dataset_internal_virtual_cpet_v5.h5"),
        ("external_h5", "cpet_dataset_external_liuyuan_virtual_cpet_v5.h5"),
        ("xuhui", "cpet_dataset_external_xuhui_virtual_cpet_v5.h5"),
    ):
        path = (data_root / filename).resolve(strict=True)
        digest = sha256(path)
        if digest != DATA_HASHES[key]:
            raise ValueError(f"Accepted v552 dataset mismatch: {key}")
        datasets[key] = dict(path=str(path), sha256=digest, bytes=path.stat().st_size)
    groups, prepared, baseline_bindings = [], [], []
    for variant in ("no_uot", "no_anchor"):
        for seed in SEEDS:
            original = (baselines / f"{baseline_prefix}_{seed}" /
                        "config.resolved.yaml").resolve(strict=True)
            cfg = load_config(original)
            if not (cfg.model.generator_mode == generator_mode and cfg.model.source_anchor
                    and cfg.model.anchor_input_enabled and cfg.uot.pairing_mode == "uot"
                    and cfg.uot.cost_mode == "cpet" and cfg.uot.candidate_mode == "fixed_cpet"
                    and cfg.uot.endpoint_objective == "expected"
                    and cfg.data.seed == cfg.training.seed == seed):
                raise ValueError(f"Expected the accepted full {generator_mode}+CPET baseline configuration")
            base = copy.deepcopy(cfg.to_dict())
            cfg.data.internal_h5 = datasets["internal_h5"]["path"]
            cfg.data.external_h5 = datasets["external_h5"]["path"]
            if variant == "no_uot":
                cfg.uot.pairing_mode = "uniform_candidates"
            else:
                cfg.model.anchor_input_enabled = False
            restored = copy.deepcopy(cfg.to_dict())
            for key in ("internal_h5", "external_h5"):
                restored["data"][key] = base["data"][key]
            restored["uot"]["pairing_mode"] = base["uot"]["pairing_mode"]
            restored["model"]["anchor_input_enabled"] = base["model"]["anchor_input_enabled"]
            if restored != base:
                raise ValueError("Non-ablation configuration drift")
            run_id = f"{suite_id}_{variant}_{seed}"
            run_dir = package / "runs" / run_id
            if run_dir.exists():
                raise FileExistsError(run_dir)
            config = suite / "configs" / f"{variant}_{seed}.yaml"
            groups.append(dict(label=variant, variant=variant, seed=seed, run_id=run_id,
                               run_dir=str(run_dir), config=str(config), status="queued", stages={}))
            prepared.append(cfg.to_dict())
            checkpoint = original.parent / "checkpoints/best.pt"
            normalization = original.parent / "normalization.json"
            baseline_bindings.append(dict(
                seed=seed, variant=variant, path=str(original), sha256=sha256(original),
                checkpoint_path=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                normalization_path=str(normalization), normalization_sha256=sha256(normalization),
            ))
    frozen = suite / "code/virtual_standard_cpet"
    frozen.mkdir(parents=True)
    (suite / "configs").mkdir()
    hashes = {}
    for source in sorted(package.glob("*.py")):
        shutil.copy2(source, frozen / source.name)
        hashes[source.name] = sha256(frozen / source.name)
    (frozen / "runs").symlink_to(package / "runs", target_is_directory=True)
    for group, cfg in zip(groups, prepared, strict=True):
        save_yaml(Path(group["config"]), cfg)
        group["config_sha256"] = sha256(Path(group["config"]))
    atomic_json(suite / "suite.json", dict(
        suite_id=suite_id, status="prepared", created_at=utc_now(), python=sys.executable,
        source_sha256=hashes, datasets=datasets, groups=groups,
        baseline_config_bindings=baseline_bindings,
        generator_mode=generator_mode,
        design=f"{generator_mode}+CPET; two one-factor ablations by three original paired seeds; fresh fits.",
        no_uot="Same full fixed_cpet graph; no Sinkhorn/marginal balancing/mass gate; uniform "
               "Monte Carlo endpoints with equal loss weights and unchanged endpoint draw budget; "
               "validation uses fixed-seed uniform draws, not file-order top-1.",
        no_anchor="Keep source_anchor=True, parameter capacity, noise scale and checkpoint score; "
                  "set anchor_input_enabled=False for training and inference.",
        allowed_native_advisories=["validation_improved"],
        evidence_boundary="Examination-isolated unpaired diagnostic evaluation, not paired "
                          "cross-device accuracy or patient-level independence.",
    ))
    return suite


def accept(suite: Path) -> dict:
    manifest = json.loads((suite / "suite.json").read_text())
    expected = {(variant, seed) for variant in ("no_uot", "no_anchor") for seed in SEEDS}
    actual = {(g["variant"], g["seed"]) for g in manifest["groups"]}
    if manifest["status"] != "complete" or actual != expected or len(manifest["groups"]) != 6:
        raise RuntimeError("The six-run ablation scope is incomplete")
    artifacts = []
    for group in manifest["groups"]:
        verify_frozen(manifest, group, suite)
        if group["status"] != "complete":
            raise RuntimeError("Incomplete native training/evaluation/verification")
        run = Path(group["run_dir"])
        report = json.loads((run / "verification.json").read_text())
        failed = {c["name"] for c in report["checks"] if not c["passed"]}
        if failed - {"validation_improved"}:
            raise RuntimeError(f"Non-advisory native verification failures: {failed}")
        cfg = load_config(run / "config.resolved.yaml")
        expected_mode = "uniform_candidates" if group["variant"] == "no_uot" else "uot"
        if (cfg.model.generator_mode != manifest.get("generator_mode", "ode")
                or cfg.uot.pairing_mode != expected_mode or not cfg.model.source_anchor
                or cfg.model.anchor_input_enabled != (group["variant"] == "no_uot")):
            raise RuntimeError("Executed ablation differs from the locked plan")
        artifacts.append(dict(run_id=group["run_id"], variant=group["variant"], seed=group["seed"],
                              checkpoint_sha256=sha256(run / "checkpoints/best.pt"),
                              metrics_sha256=sha256(run / "metrics.json"),
                              native_advisories=sorted(failed)))
    for binding in manifest["baseline_config_bindings"]:
        if sha256(Path(binding["path"])) != binding["sha256"]:
            raise RuntimeError("Baseline configuration changed")
        for artifact in ("checkpoint", "normalization"):
            if artifact + "_path" in binding:
                if sha256(Path(binding[artifact + "_path"])) != binding[artifact + "_sha256"]:
                    raise RuntimeError(f"Baseline {artifact} changed")
        if "normalization_sha256" in binding:
            group = next(g for g in manifest["groups"] if
                         g["seed"] == binding["seed"] and g["variant"] == binding["variant"])
            if sha256(Path(group["run_dir"]) / "normalization.json") != binding["normalization_sha256"]:
                raise RuntimeError("Ablation normalization differs from its accepted baseline")
    result = dict(passed=True, accepted_at=utc_now(), scope="six native ablation fits",
                  runs=artifacts, external_independent_comparison="separate evaluation required")
    atomic_json(suite / "ABLATION_ACCEPTANCE.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare")
    action.add_argument("--execute", type=Path)
    action.add_argument("--accept", type=Path)
    parser.add_argument("--baselines", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--generator-mode", choices=("ode", "direct_tcn"), default="ode")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--export-dir", type=Path)
    args = parser.parse_args()
    if args.prepare:
        if args.baselines is None or args.data_root is None:
            parser.error("--prepare requires --baselines and --data-root")
        print(json.dumps({"suite": str(prepare(args.prepare, args.baselines, args.data_root,
                                               args.generator_mode))}))
    elif args.execute:
        execute(args.execute.resolve(), workers=args.workers,
                allowed_verification_failures=frozenset({"validation_improved"}))
        accepted = accept(args.execute.resolve())
        if args.export_dir:
            output = args.export_dir.resolve()
            output.mkdir(parents=True, exist_ok=True)
            archive = output / "RESULTS.tar.gz"
            if archive.exists():
                raise FileExistsError(archive)
            manifest = json.loads((args.execute / "suite.json").read_text())
            with tarfile.open(archive, "w:gz", dereference=False) as bundle:
                bundle.add(args.execute, arcname="suite")
                for group in manifest["groups"]:
                    bundle.add(group["run_dir"], arcname="runs/" + group["run_id"])
            atomic_json(output / "ACCEPTANCE.json", accepted)
            atomic_json(output / "INVENTORY.json", {
                "RESULTS.tar.gz": {"sha256": sha256(archive), "bytes": archive.stat().st_size},
            })
        print(json.dumps(accepted))
    else:
        print(json.dumps(accept(args.accept.resolve())))


if __name__ == "__main__":
    main()
