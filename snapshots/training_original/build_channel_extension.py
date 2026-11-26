"""Append observed Standard channels to a frozen internal cohort, without resplitting."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import h5py
import numpy as np
import pandas as pd

from .utils import atomic_json, file_sha256, utc_now

ADDITIONS = ["Bf", "VT", "PetCO2", "PetO2"]
CENTRES = ["rizhao", "zhongshan", "qinghua_changgeng", "shanghai_feike"]


def aligned_values(frame: pd.DataFrame, ids, times, names) -> np.ndarray:
    index = pd.MultiIndex.from_arrays([frame.Examination_ID.astype(str), frame.Time])
    requested = pd.MultiIndex.from_arrays([ids.astype(str), times])
    if not index.is_unique or not requested.is_unique or not requested.isin(index).all():
        raise ValueError("Extension rows do not match frozen exam/time coordinates uniquely")
    selected = frame.set_index(index)[names].reindex(requested)
    return selected.to_numpy(dtype=float, na_value=np.nan)


def build(base: Path, release: Path, output: Path, scripts: Path,
          parts=("train", "val"), centres=None) -> dict:
    centres = CENTRES if centres is None else list(centres)
    parts = tuple(parts)
    if output.exists():
        raise FileExistsError(output)
    if shutil.disk_usage(output.parent).free < 4 * 1024**3:
        raise RuntimeError("Require at least 4 GiB free before extending internal H5")
    sys.path.insert(0, str(scripts))
    from derivative_formula_recompute import read_table
    from signal_standard_adapter import read_waveform_features
    from virtual_cpet_paper_cohort import project_observations
    version_path = release / "VERSION.json"
    version = json.loads(version_path.read_text())
    paths = ["processed/processed_institutes_qc_gated.h5",
             "processed/processed_institutes.h5", "processed/value_origin_masks.h5"]
    hashes = {name: file_sha256(release / name) for name in paths}
    if version["status"] != "released" or any(
            version["artifact_sha256"][name] != value for name, value in hashes.items()):
        raise ValueError("Standard release checksum gate failed")
    base_hash = file_sha256(base)
    print("Pinned release checksums verified", flush=True)
    shutil.copy2(base, output)
    audit = {}
    with h5py.File(output, "r+") as destination, \
            h5py.File(release / paths[0]) as gated, \
            h5py.File(release / paths[1]) as processed, \
            h5py.File(release / paths[2]) as origins:
        buffers = {}
        coordinates = {}
        for part in parts:
            group = destination["splits"][part]
            n = len(group["features/Time"])
            buffers[part] = np.full((n, len(ADDITIONS)), np.nan)
            coordinates[part] = (group["features/Examination_ID"].asstr()[:], group["features/Time"][:])
            for name in ADDITIONS:
                if name in group["features"]:
                    raise ValueError(f"Extension field already present: {name}")
        for centre in centres:
            group = gated["institutes"][centre]
            frame = read_waveform_features(group, {"missing_flag": True, "quality_flag": True})
            source = read_table(processed["institutes"][centre], "features")
            frame, _ = project_observations(frame, source, origins[centre], ADDITIONS)
            for part in parts:
                node = destination["splits"][part]
                meta = node["metadata_table"]
                exam_ids = meta["Examination_ID"].asstr()[:]
                selected_ids = exam_ids[meta["Institute_Name"].asstr()[:] == centre]
                row_ids, times = coordinates[part]
                # pandas uses a hash join; numpy object-array isin can be
                # quadratic for hundreds of thousands of H5 string rows.
                rows = np.flatnonzero(pd.Index(row_ids).isin(selected_ids))
                values = aligned_values(frame, row_ids[rows], times[rows], ADDITIONS)
                buffers[part][rows] = values
                counts = {}
                for i, name in enumerate(ADDITIONS):
                    valid = np.isfinite(values[:, i])
                    counts[name] = {"valid": int(valid.sum()), "rows": len(rows)}
                audit[f"{part}/{centre}"] = counts
            print(f"Extended channels aligned: {centre}", flush=True)
            del frame, source
        for part, values in buffers.items():
            node = destination["splits"][part]
            for i, name in enumerate(ADDITIONS):
                node["features"].create_dataset(name, data=values[:, i], compression="gzip")
                node["validity_masks/features"].create_dataset(name, data=np.isfinite(values[:, i]), compression="gzip")
        destination.attrs.update(channel_extension_created_at=utc_now(),
                                 frozen_cohort_source_sha256=base_hash,
                                 extension_policy="Standard missing/quality flags and producer source support; no interpolation or formula fill")
    # Independently verify every pre-existing dataset and all partition identities.
    preserved = []
    with h5py.File(base) as before, h5py.File(output) as after:
        def verify(name, node):
            if isinstance(node, h5py.Dataset):
                left, right = np.asarray(node[()]), np.asarray(after[name][()])
                equal = (np.array_equal(left, right, equal_nan=True) if
                         np.issubdtype(left.dtype, np.number) else np.array_equal(left, right))
                if not equal:
                    raise ValueError(f"Frozen dataset changed: {name}")
                preserved.append(name)
        before.visititems(verify)
    if file_sha256(base) != base_hash:
        raise ValueError("Original five-channel artifact changed")
    report = {"status": "passed", "created_at": utc_now(), "output": str(output),
              "output_sha256": file_sha256(output), "base": str(base), "base_sha256": base_hash,
              "release": str(release), "version_sha256": file_sha256(version_path),
              "producer_sha256": hashes, "appended_channels": ADDITIONS,
              "preexisting_datasets_preserved": len(preserved), "coverage": audit,
              "cohort_policy": "unchanged four-core eligibility; unchanged records, subjects, time grid and splits",
              "parts": list(parts), "centres": centres,
              "external_loaded": "test" in parts, "formula_fill": False}
    atomic_json(output.with_suffix(".audit.json"), report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "release", "output", "scripts"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    report = build(a.base, a.release, a.output, a.scripts)
    print(json.dumps({k: report[k] for k in ("status", "output", "preexisting_datasets_preserved")}))


if __name__ == "__main__":
    main()
