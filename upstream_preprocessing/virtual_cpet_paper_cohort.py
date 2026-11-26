"""Paper-specific observation projection and cohort QC for Standard v5.

No raw acquisition is reprocessed. Source-supported values on the producer's
10-second grid are retained unchanged; unsupported fills become NaN. SpO2 has
no producer origin column, so its support is finite-export support only.
"""
import hashlib
import json

import h5py
import numpy as np
import pandas as pd

from derivative_formula_recompute import read_table


def project_observations(features, source_frame, mask_group, names):
    digest = hashlib.sha256()
    for exam, time in zip(source_frame.Examination_ID, source_frame.Time):
        digest.update(f"{exam}\0{time}\n".encode())
    if digest.hexdigest() != mask_group.attrs["row_key_sha256"]:
        raise ValueError("Producer observation-mask row identity mismatch")
    columns = json.loads(mask_group.attrs["columns_json"])
    flags = pd.DataFrame(mask_group["source_supported"][:], columns=columns)
    flags["empty_source_window"] = mask_group["empty_source_window"][:]
    flags["phase_transition_in_window"] = mask_group["phase_transition_in_window"][:]
    flags.index = pd.MultiIndex.from_arrays([source_frame.Examination_ID.astype(str), source_frame.Time])
    if not flags.index.is_unique:
        raise ValueError("Duplicate producer grid endpoints")
    index = pd.MultiIndex.from_arrays([features.Examination_ID.astype(str), features.Time])
    selected = flags.reindex(index)
    if selected.isna().any().any() or index.duplicated().any():
        raise ValueError("QC rows cannot be mapped uniquely to producer masks")
    selected.index = features.index
    features = features.copy()
    for name in names:
        features[name] = pd.to_numeric(features[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if name in columns:
            features.loc[~selected[name].astype(bool), name] = np.nan
        if name != "Time":
            features.loc[selected.empty_source_window.astype(bool), name] = np.nan
    provenance = selected[["empty_source_window", "phase_transition_in_window"]].copy()
    provenance.index = index
    return features, provenance


def eligibility_reasons(features, policy):
    reasons = {}
    for exam, frame in features.groupby("Examination_ID", sort=False):
        rejected = []
        phase = frame.Load_Phase.to_numpy(float)
        phase_valid = np.isin(phase, [0, 1, 2])
        if any(not np.any(phase_valid & (phase == p)) for p in range(3)):
            rejected.append("missing_required_phase")
        if np.isfinite(frame.Power_Load.to_numpy(float)).mean() < policy["minimum_workload_coverage"]:
            rejected.append("insufficient_workload_coverage")
        for channel in policy["core_channels"]:
            observed = np.isfinite(frame[channel].to_numpy(float))
            if observed.sum() < policy["minimum_total_positions"]:
                rejected.append(f"{channel}:insufficient_total_positions")
            if observed.mean() < policy["minimum_channel_coverage"]:
                rejected.append(f"{channel}:insufficient_coverage")
            for p, minimum in enumerate(policy["minimum_phase_positions"]):
                if (observed & phase_valid & (phase == p)).sum() < minimum:
                    rejected.append(f"{channel}:insufficient_phase_{p}_positions")
        reasons[str(exam)] = rejected
    return reasons


def registered_grid_provenance(features, core_channels):
    """Describe accepted, non-interpolated registry rows without legacy masks.

    Features have already been masked by the aligned Standard missing/quality
    flags. Endpoint changes are not raw within-window transition evidence.
    """
    index = pd.MultiIndex.from_arrays([features.Examination_ID.astype(str), features.Time])
    time = features.Time.to_numpy(float)
    if (not index.is_unique or not np.isfinite(time).all()
            or not np.allclose(time / 10, np.rint(time / 10), atol=1e-6)):
        raise ValueError("Registered paper input requires unique finite 10-second endpoints")
    previous = features.groupby("Examination_ID", sort=False).Load_Phase.shift()
    phase = features.Load_Phase
    return pd.DataFrame({
        "no_supported_core_observation": ~np.isfinite(features[core_channels].to_numpy(float)).any(axis=1),
        "phase_transition_between_endpoints": (phase.notna() & previous.notna() & phase.ne(previous)).to_numpy(),
    }, index=index)


def filter_cohort(release, centre, features, metadata, policy, registered_source=False):
    if policy["eligibility_window"] != "full_exported_grid":
        raise ValueError("Only the paper's full-exported-grid eligibility is implemented")
    if registered_source:
        provenance = registered_grid_provenance(features, policy["core_channels"])
    else:
        with h5py.File(release / "processed/processed_institutes.h5") as source, \
                h5py.File(release / "processed/value_origin_masks.h5") as masks:
            features, provenance = project_observations(
                features, read_table(source["institutes"][centre], "features"), masks[centre],
                ["Time", "Load_Phase", "Power_Load", "VO2", "VCO2", "VE", "HR", "SpO2"],
            )
    reasons = eligibility_reasons(features, policy)
    eligible = {exam for exam, entries in reasons.items() if not entries}
    exclusions = [(centre, exam, reason) for exam, entries in reasons.items() for reason in entries]
    # Missing curve rows must not silently leave metadata eligible.
    for exam in set(metadata.Examination_ID.astype(str)) - set(reasons):
        exclusions.append((centre, exam, "missing_time_series"))
    return (features.loc[features.Examination_ID.astype(str).isin(eligible)].copy(),
            metadata.loc[metadata.Examination_ID.astype(str).isin(eligible)].copy(), provenance, exclusions)


def write_grid_masks(dataset, provenance):
    flags = pd.concat(provenance.values())
    if not flags.index.is_unique:
        raise ValueError("Duplicate provenance keys across centers")
    with h5py.File(dataset, "r+") as handle:
        for split in ("train", "val", "test"):
            node = handle[f"splits/{split}"]
            features = node["features"]
            selected = flags.reindex(pd.MultiIndex.from_arrays([
                features["Examination_ID"].asstr()[:], features["Time"][:],
            ]))
            if selected.isna().any().any():
                raise ValueError("Output provenance row mismatch")
            masks = node["validity_masks"].create_group("grid")
            for name in selected:
                masks.create_dataset(name, data=selected[name].to_numpy(bool), compression="gzip")
            usable = (np.isfinite(features["Power_Load"][:])
                       & np.isin(features["Load_Phase"][:], [0, 1, 2]))
            if "empty_source_window" in selected:
                usable &= ~selected.empty_source_window.to_numpy(bool)
            masks.create_dataset("model_condition_supported", data=usable, compression="gzip")
            node["validity_masks"].attrs["semantics"] = (
                "finite source-supported exported values; unsupported fills projected to NaN; "
                "SpO2 uses finite exported support because producer origin mask is unavailable"
            ) if "empty_source_window" in selected else (
                "accepted non-interpolated registry values after Standard missing/quality masks; "
                "finite workload and phase determine query support; endpoint transitions are not raw window transitions"
            )
