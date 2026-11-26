"""Uniform formula recomputation before derivative standardization."""

from pathlib import Path
import hashlib
import pickle
import shutil

import h5py
import numpy as np
import pandas as pd


FORMULAS = {
    "VO2_kg": ("VO2", "Weight_kg", 1., "mL/min", "kg", "mL/kg/min"),
    "VCO2_kg": ("VCO2", "Weight_kg", 1., "mL/min", "kg", "mL/kg/min"),
    "RER": ("VCO2", "VO2", 1., "mL/min", "mL/min", "dimensionless"),
    "VO2_HR": ("VO2", "HR", 1., "mL/min", "beats/min", "mL/beat"),
    "VE_VO2": ("VE", "VO2", 1000., "L/min", "mL/min", "dimensionless"),
    "VE_VCO2": ("VE", "VCO2", 1000., "L/min", "mL/min", "dimensionless"),
}


def preserve_origin(table, field, unit):
    """Keep the first pre-recomputation value, including its dtype and nulls."""
    origin = field + "_Origin"
    if origin not in table:
        if field not in table:
            return None
        table[origin] = table[field].copy()
    provenance = dict(table.attrs.get("recomputed_origins", {}))
    provenance.setdefault(origin, {
        "field": field, "unit": unit,
        "unit_source": "canonical_input_field_unit",
        "stage": "before_first_recomputation_before_standardization",
        "semantics": "pre-recomputation field value; not raw Excel text",
    })
    table.attrs["recomputed_origins"] = provenance
    return origin


def configured_fields(preprocessing):
    if "formula_fill" in preprocessing:
        raise ValueError("formula_fill was removed; use formula_recompute (overwrites selected fields)")
    if "formula_recompute" not in preprocessing:
        return []
    config = preprocessing["formula_recompute"]
    if not isinstance(config, dict) or "fields" not in config or set(config) - {"fields", "oues"}:
        raise ValueError("formula_recompute must be a mapping with fields; direct lists are not supported")
    fields = config["fields"]
    if not isinstance(fields, list) or any(not isinstance(x, str) for x in fields):
        raise ValueError("formula_recompute.fields must be a list of field names")
    if len(fields) != len(set(fields)) or set(fields) - (FORMULAS.keys() | {"OUES"}):
        raise ValueError(f"formula_recompute supports unique fields from {[*FORMULAS, 'OUES']}")
    from derivative_oues import configured_options
    configured_options(preprocessing)
    return fields


def recompute_features(features, metadata, fields, eligible_ids):
    if metadata["Examination_ID"].duplicated().any():
        raise ValueError("Duplicate examination weight metadata")
    weights = (pd.to_numeric(metadata.set_index("Examination_ID")["Weight_kg"], errors="coerce")
               if "Weight_kg" in metadata else pd.Series(dtype=float))
    weight = pd.to_numeric(features["Examination_ID"].map(weights), errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    eligible = features["Examination_ID"].isin(eligible_ids).to_numpy()
    result = features.copy()
    masks, audit = {}, {}
    for field in fields:
        if field == "OUES":
            continue  # Per-examination regression is stored in scalar targets.
        source, denominator, scale, input_unit, denominator_unit, output_unit = FORMULAS[field]
        origin = preserve_origin(result, field, output_unit) if eligible.any() else None
        existing = (pd.to_numeric(features[field], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
                    if field in features else np.full(len(features), np.nan))
        def channel(name):
            if name == "Weight_kg":
                return weight
            return (pd.to_numeric(features[name], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
                    if name in features else np.full(len(features), np.nan))
        numerator, divisor = channel(source), channel(denominator)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            values = scale * numerator / divisor
        valid = eligible & np.isfinite(numerator) & np.isfinite(divisor) & (divisor > 0) & np.isfinite(values)
        values[~valid] = np.nan
        result[field] = existing.copy()
        result.loc[eligible, field] = values[eligible]
        # Flag every recomputation attempt, including results that become NaN.
        masks[field] = eligible.copy()
        old_valid = np.isfinite(existing)
        audit[field] = {
            "formula": f"{scale:g} * {source} / {denominator}",
            "input_unit": input_unit, "denominator_unit": denominator_unit, "output_unit": output_unit,
            "origin_field": origin,
            "origin_unit": result.attrs["recomputed_origins"][origin]["unit"] if origin else None,
            "recomputed_cells": int(eligible.sum()),
            "recomputed_examinations": int(features.loc[eligible, "Examination_ID"].nunique()),
            "finite_results": int(valid.sum()),
            "missing_cells_before": int((eligible & ~old_valid).sum()),
            "missing_cells_after": int((eligible & ~valid).sum()),
            "missing_to_finite": int((valid & ~old_valid).sum()),
            "finite_to_missing": int((eligible & old_valid & ~valid).sum()),
            "changed_finite_values": int((valid & old_valid & (existing != values)).sum()),
            "invalid_denominator_cells": int((eligible & (~np.isfinite(divisor) | (divisor <= 0))).sum()),
            "invalid_numerator_cells": int((eligible & ~np.isfinite(numerator)).sum()),
        }
    return result, masks, audit


def update_peaks(targets, features, masks):
    """Refresh carried mass-normalized statistics for every recomputed examination."""
    if "VO2_kg" not in masks or not masks["VO2_kg"].any():
        return targets, []
    changed = set(features.loc[masks["VO2_kg"], "Examination_ID"])
    result = targets.copy()
    updated = []
    for name, phase in (("VO2_kg_peak_phase1", 1), ("VO2_kg_peak_all", None)):
        if name not in result:
            continue
        subset = features[features["Examination_ID"].isin(changed)].copy()
        if phase is not None:
            subset = subset[pd.to_numeric(subset["Load_Phase"], errors="coerce") == phase]
        subset["VO2_kg"] = pd.to_numeric(subset["VO2_kg"], errors="coerce")
        subset.loc[~np.isfinite(subset["VO2_kg"]), "VO2_kg"] = np.nan
        peaks = subset.groupby("Examination_ID")["VO2_kg"].max()
        selected = result["Examination_ID"].isin(changed)
        preserve_origin(result, name, "mL/kg/min")
        result.loc[selected, name] = result.loc[selected, "Examination_ID"].map(peaks).to_numpy()
        updated.append(name)
    return result, updated


def read_table(group, key):
    return pickle.loads(group[key][:].tobytes())


def write_table(group, key, table):
    del group[key]
    group.create_dataset(key, data=np.frombuffer(pickle.dumps(table), dtype=np.uint8), compression="gzip")


def build_origin_audit(records, output_dir):
    """Persist origins independently of the model's selected output columns."""
    destination = Path(output_dir) / "recompute_origins.h5"
    report = {"file": destination.name, "suffix": "_Origin",
              "stage": "before_standardization", "model_channel": False, "centres": {}}
    with h5py.File(destination, "x") as handle:
        for centre, record in records.items():
            group = handle.create_group(centre)
            counts = {}
            tables = {"features": record["features"]}
            tables.update({"targets/" + strategy: table for strategy, table in record["targets"].items()})
            for key, table in tables.items():
                origins = [field for field in table if field.endswith("_Origin")]
                diagnostics = [name for name in ["OUES", "OUES_Status", "OUES_N", "OUES_R2", "OUES_Log10_VE_Span"]
                               if name in table]
                if not origins and not diagnostics:
                    continue
                keys = [name for name in ["Examination_ID", "Time"] if name in table]
                selected = table[keys + origins + diagnostics].copy()
                if "/" in key:
                    group.require_group(key.split("/")[0])
                group.create_dataset(key, data=np.frombuffer(pickle.dumps(selected), dtype=np.uint8), compression="gzip")
                counts[key] = {"rows": len(selected), "fields": origins, "diagnostics": diagnostics}
            report["centres"][centre] = counts
    report["sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()
    report["implementation_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return report


def build_formula_input(input_path, output_dir, centres, fields, eligible_ids, oues_options=None, release_dir=None):
    """Create an auditable derivative input copy; never mutate Standard."""
    output_dir = Path(output_dir)
    destination = output_dir / "formula_recomputed_input.h5"
    masks_path = output_dir / "formula_recompute_masks.h5"
    if destination.exists() or masks_path.exists() or destination.resolve() == Path(input_path).resolve():
        raise FileExistsError("Formula outputs must be new files distinct from Standard")
    shutil.copy2(input_path, destination)
    report = {"fields": fields, "weight_source": "examination_metadata.Weight_kg",
              "overwrite_existing": True, "input_copy": destination.name,
              "input_stage": "processed_10_second_timeseries_before_standardization",
              "invalid_input_policy": "NaN; no fallback to existing values",
              "origin_suffix": "_Origin",
              "origin_policy": "retain first pre-recomputation value; absent input fields have no synthetic Origin",
              "origin_storage": "input_copy features/targets tables; masks feature_origins/scalar_recompute tables",
              "masks": masks_path.name, "mask_semantics": "1=formula recomputation attempted (result may be NaN); 0=not recomputed",
              "centres": {}}
    with h5py.File(destination, "r+") as handle, h5py.File(masks_path, "x") as sidecar:
        sidecar.attrs["mask_semantics"] = report["mask_semantics"]
        for centre in centres:
            group = handle["institutes"][centre]
            features = read_table(group, "features")
            metadata = read_table(group, "metadata")
            filled, masks, counts = recompute_features(features, metadata, fields, eligible_ids)
            targets = group["targets"]
            updated_names = set()
            scalar_counts = {}
            reported, source_audit = None, None
            if "OUES" in fields:
                from derivative_oues import load_reported, recompute_targets
                reported, source_audit = load_reported(release_dir, centre,
                    set(metadata.loc[metadata.Examination_ID.isin(eligible_ids), "Examination_ID"]))
            audit_group = sidecar.create_group(centre)
            for key in list(targets):
                updated, names = update_peaks(read_table(targets, key), filled, masks)
                if "OUES" in fields:
                    updated, scalar_counts[key] = recompute_targets(filled, updated, eligible_ids,
                                                                   oues_options, reported)
                    scalar_group = audit_group.require_group("scalar_recompute")
                    scalar_group.create_dataset(key, data=np.frombuffer(pickle.dumps(updated[
                        [name for name in ["Examination_ID", "OUES", "OUES_Origin", "OUES_Unit_Origin",
                                           "OUES_Status", "OUES_N", "OUES_R2", "OUES_Log10_VE_Span"] if name in updated]
                    ]), dtype=np.uint8), compression="gzip")
                    names = [*names, "OUES"]
                if names:
                    write_table(targets, key, updated)
                    updated_names.update(names)
            write_table(group, "features", filled)
            row_mask = features["Examination_ID"].isin(eligible_ids).to_numpy()
            audit_group.create_dataset("Examination_ID", data=features.loc[row_mask, "Examination_ID"].astype(str).to_numpy(dtype=object), dtype=h5py.string_dtype("utf-8"), compression="gzip")
            audit_group.create_dataset("Time", data=pd.to_numeric(features.loc[row_mask, "Time"], errors="raise").to_numpy(dtype=float), compression="gzip")
            for field, mask in masks.items():
                audit_group.create_dataset(field, data=mask[row_mask].astype(np.uint8), compression="gzip")
            origins = [field + "_Origin" for field in fields if field + "_Origin" in filled]
            if origins:
                origin_table = filled.loc[row_mask, ["Examination_ID", "Time", *origins]].copy()
                audit_group.create_dataset("feature_origins", data=np.frombuffer(
                    pickle.dumps(origin_table), dtype=np.uint8), compression="gzip")
            report["centres"][centre] = {"fields": counts, "recomputed_metrics": sorted(updated_names),
                                         "scalar_fields": scalar_counts, "OUES_source_summary": source_audit}
    return destination, report
