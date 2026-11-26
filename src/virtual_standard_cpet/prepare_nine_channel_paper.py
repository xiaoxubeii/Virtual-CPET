"""Build a nine-channel bundle by extending, never resplitting, the paper cohort."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import re
import shutil

from .build_channel_extension import build
from .channels import NINE_CHANNELS
from .config import load_config
from .utils import atomic_json, file_sha256, save_yaml, utc_now


def prepare(name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Invalid bundle name")
    package = Path(__file__).resolve().parent
    root = package.parent
    original = root / "artifacts/dataset/derivatives/virtual_cpet_paper_standard_v5_3_20261010_r2"
    destination = root / "artifacts/dataset/derivatives" / name
    if destination.exists():
        raise FileExistsError(destination)
    export = json.loads((original / "TRAINING_EXPORT_MANIFEST.json").read_text())
    if export["status"] != "passed":
        raise ValueError("Parent cohort verification failed")
    for item in export["exports"].values():
        if file_sha256(original / item["path"]) != item["sha256"]:
            raise ValueError("Parent export checksum mismatch")
    destination.mkdir()
    (destination / "training").mkdir()
    atomic_json(destination / "STATUS.json", {"status": "preparing", "created_at": utc_now()})
    quick = package / "runs/suites/channel_quick_v5_3_20261011_r4/dataset/internal_nine_channels.h5"
    quick_audit = json.loads(quick.with_suffix(".audit.json").read_text())
    if (quick_audit["status"] != "passed"
            or quick_audit["base_sha256"] != export["exports"]["internal"]["sha256"]
            or quick_audit["output_sha256"] != file_sha256(quick)):
        raise ValueError("Validated nine-channel internal extension mismatch")
    release = root / "artifacts/dataset/cpetx_standard_v5_3_0_20261010"
    audits = {}
    for key, entry in export["exports"].items():
        output = destination / entry["path"]
        if key == "internal":
            shutil.copy2(quick, output)
            report = dict(quick_audit, output=str(output), reused_verified_extension=True)
            atomic_json(output.with_suffix(".audit.json"), report)
        else:
            centre = {"external_liuyuan": "liuyuan", "external_xuhui": "xuhui"}[key]
            report = build(original / entry["path"], release, output, root / "scripts",
                           parts=("test",), centres=(centre,))
        audits[key] = report
    extended = copy.deepcopy(export)
    extended.update(created_at=utc_now(), parent_export_manifest=str(original / "TRAINING_EXPORT_MANIFEST.json"),
                    parent_export_manifest_sha256=file_sha256(original / "TRAINING_EXPORT_MANIFEST.json"),
                    channels=NINE_CHANNELS, cohort_unchanged=True,
                    validation_note="Inherited cohort/count validation; every original H5 dataset verified unchanged; extension coverage separately audited")
    for key, report in audits.items():
        extended["exports"][key]["sha256"] = report["output_sha256"]
    atomic_json(destination / "TRAINING_EXPORT_MANIFEST.json", extended)
    atomic_json(destination / "MODEL_INPUT_AUDIT.json", {
        "status": "passed", "created_at": utc_now(), "channels": NINE_CHANNELS,
        "export_manifest_sha256": file_sha256(destination / "TRAINING_EXPORT_MANIFEST.json"),
        "extensions": audits, "cohort_unchanged": True,
        "missingness_policy": "producer validity masks; no interpolation or formula filling",
        "human_compare": "unchanged parent inclusion; not excluded", "reference_device": "COSMED"})
    for generator, old_group in (("direct", "direct_paper_v5_3"), ("ode", "fullcurve_paper_v5_3")):
        folder = package / "configs" / f"{generator}_{name}"
        if folder.exists():
            raise FileExistsError(folder)
        folder.mkdir()
        for cost in ("cpet", "euclidean"):
            cfg = load_config(package / "configs" / old_group / f"{cost}.yaml")
            cfg.data.internal_h5 = str(destination / extended["exports"]["internal"]["path"])
            cfg.data.external_h5 = str(destination / extended["exports"]["external_liuyuan"]["path"])
            cfg.data.internal_only = False
            cfg.data.channels = list(NINE_CHANNELS)
            cfg.training.cycle_channel_weights = [1.] * len(NINE_CHANNELS)
            cfg.training.summary_preserve_missing = True
            save_yaml(folder / f"{cost}.yaml", cfg.to_dict())
            load_config(folder / f"{cost}.yaml")
    atomic_json(destination / "STATUS.json", {"status": "passed", "completed_at": utc_now()})
    print(json.dumps({"dataset": str(destination), "status": "passed", "channels": NINE_CHANNELS}), flush=True)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    prepare(parser.parse_args().name)
