"""Run one pending frozen direct-temporal seed after a generic-verifier warning."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .run_fullcurve_suite import verify_frozen
from .utils import atomic_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    suite = args.suite.resolve()
    manifest_path = suite / "suite.json"
    manifest = json.loads(manifest_path.read_text())
    group = next(item for item in manifest["groups"] if int(item["seed"]) == args.seed)
    verify_frozen(manifest, group, suite)
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    stages = (
        ("train", ["--config", group["config"], "--run-id", group["run_id"]]),
        ("evaluate", ["--run-dir", group["run_dir"]]),
        ("verify_run", ["--run-dir", group["run_dir"]]),
    )
    for stage, arguments in stages:
        if group.get("stages", {}).get(stage, {}).get("returncode") == 0:
            continue
        group["status"] = stage
        atomic_json(manifest_path, manifest)
        log = suite / f"{group['variant']}_{group['seed']}_{stage}.log"
        began = time.monotonic()
        with log.open("w") as output:
            result = subprocess.run(
                [sys.executable, "-m", f"virtual_standard_cpet.{stage}", *arguments],
                cwd=suite / "code", env=environment, stdout=output, stderr=subprocess.STDOUT,
                check=False,
            )
        group.setdefault("stages", {})[stage] = {
            "returncode": result.returncode, "seconds": time.monotonic() - began, "log": log.name,
        }
        atomic_json(manifest_path, manifest)
        if result.returncode != 0 and stage != "verify_run":
            raise SystemExit(result.returncode)
    group["status"] = "trained_and_evaluated"
    atomic_json(manifest_path, manifest)
    print(json.dumps({"run_id": group["run_id"], "stages": group["stages"]}))


if __name__ == "__main__":
    main()
