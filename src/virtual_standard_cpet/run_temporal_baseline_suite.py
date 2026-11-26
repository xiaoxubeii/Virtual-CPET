"""Freeze and run a matched-capacity direct temporal variant at three seeds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import sys

from .config import load_config
from .run_fullcurve_suite import SEEDS, execute, sha256
from .utils import atomic_json, save_yaml, utc_now


TRANSPORTS = {
    "cpet": {
        "config": "direct_tcn.yaml",
        "label": "Direct-CPET",
        "variant": "direct_cpet",
    },
    "euclidean": {
        "config": "direct_tcn_euclidean.yaml",
        "label": "Direct-Euclidean",
        "variant": "direct_euclidean",
    },
}


def prepare(
    suite_id: str,
    transport: str = "cpet",
    config_group: str = "generalization_extension_v1",
) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", suite_id):
        raise ValueError("Invalid suite identifier")
    if transport not in TRANSPORTS:
        raise ValueError(f"Unsupported transport: {transport}")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", config_group):
        raise ValueError("Invalid config group")
    package = Path(__file__).resolve().parent
    suite = package / "runs" / "suites" / suite_id
    if suite.exists():
        raise FileExistsError(f"Refusing to overwrite suite: {suite}")
    if shutil.disk_usage(package).free < 12 * 1024**3:
        raise RuntimeError("Less than 12 GiB free disk space")

    frozen = suite / "code" / "virtual_standard_cpet"
    frozen.mkdir(parents=True)
    source_hashes: dict[str, str] = {}
    for source in sorted(package.glob("*.py")):
        destination = frozen / source.name
        shutil.copy2(source, destination)
        source_hashes[source.name] = sha256(destination)
    (frozen / "runs").symlink_to(package / "runs", target_is_directory=True)

    transport_spec = TRANSPORTS[transport]
    source_config = package / "configs" / config_group / transport_spec["config"]
    (suite / "configs").mkdir()
    groups = []
    for seed in SEEDS:
        cfg = load_config(source_config)
        for key in ("internal_h5", "external_h5"):
            setattr(cfg.data, key, str((package.parent / getattr(cfg.data, key)).resolve(strict=True)))
        cfg.data.seed = cfg.training.seed = seed
        cfg.data.max_train_records = cfg.data.max_val_records = cfg.data.max_external_records = None
        cfg.evaluation.max_internal_records = cfg.evaluation.max_external_records = None
        run_id = f"{suite_id}_{transport_spec['variant']}_{seed}"
        run_dir = package / "runs" / run_id
        if run_dir.exists():
            raise FileExistsError(f"Run already exists: {run_dir}")
        config_path = suite / "configs" / f"{transport_spec['variant']}_{seed}.yaml"
        save_yaml(config_path, cfg.to_dict())
        groups.append({
            "label": transport_spec["label"], "variant": transport_spec["variant"], "seed": seed,
            "run_id": run_id, "run_dir": str(run_dir),
            "config": str(config_path), "config_sha256": sha256(config_path),
            "status": "queued", "stages": {},
        })

    first = load_config(groups[0]["config"])
    datasets = {}
    for key in ("internal_h5", "external_h5"):
        path = Path(getattr(first.data, key))
        datasets[key] = {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}
    manifest = {
        "suite_id": suite_id,
        "created_at": utc_now(),
        "status": "prepared",
        "transport": transport,
        "config_group": config_group,
        "python": sys.executable,
        "source_sha256": source_hashes,
        "datasets": datasets,
        "groups": groups,
        "design": (
            "Three paired seeds of a parameter-identical single-pass temporal generator. "
            f"The encoder, conditional temporal network, {transport} UOT endpoints, losses, "
            "optimizer and epoch budget match the ODE comparator; only numerical flow "
            "integration differs."
        ),
        "evidence_boundary": (
            "Unpaired reference-conditioned generation; no patient-level cross-device ground truth."
        ),
    }
    atomic_json(suite / "suite.json", manifest)
    return suite


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--launch")
    action.add_argument("--execute", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--transport", choices=sorted(TRANSPORTS), default="cpet")
    parser.add_argument("--config-group", default="generalization_extension_v1")
    args = parser.parse_args()
    if args.execute:
        execute(
            args.execute.resolve(), workers=args.workers,
            allowed_verification_failures=frozenset({"validation_improved"}),
        )
    else:
        print(json.dumps({
            "suite": str(prepare(
                args.launch,
                transport=args.transport,
                config_group=args.config_group,
            ).resolve()),
            "status": "prepared",
            "transport": args.transport,
        }))


if __name__ == "__main__":
    main()
