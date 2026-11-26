"""Paired-seed method contrasts on the predeclared original four channels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .channels import CORE_CHANNELS
from .utils import atomic_json, utc_now


def describe(values):
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()), "seed_sd": float(values.std(ddof=1)),
            "values": values.tolist()}


def paired_contrast(baseline, proposed):
    baseline, proposed = np.asarray(baseline, dtype=float), np.asarray(proposed, dtype=float)
    if baseline.shape != proposed.shape or np.any(baseline <= 0) or not np.isfinite([baseline, proposed]).all():
        raise ValueError("Invalid matched-seed errors")
    return {"baseline": describe(baseline), "proposed": describe(proposed),
            "relative_reduction_percent": describe(100. * (baseline - proposed) / baseline),
            "difference_proposed_minus_baseline": describe(proposed - baseline),
            "seeds_improved": int((proposed < baseline).sum()),
            "ratio_of_means_reduction_percent": float(100. * (baseline.mean() - proposed.mean()) / baseline.mean())}


def summarize(suite: Path):
    manifest = json.loads((suite / "experiment_manifest.json").read_text())
    reference = json.loads((suite / "results/external/summary.json").read_text())
    external = {row["run_id"]: row for row in reference["runs"]}
    rows = []
    for group in manifest["groups"]:
        run = Path(group["run_dir"])
        # Resolved YAML remains the authority for factorial cell labels.
        from .config import load_config
        config = load_config(run / "config.resolved.yaml")
        metrics = json.loads((run / "metrics.json").read_text())
        stats = json.loads((run / "normalization.json").read_text())
        errors = {}
        for diagnostic, section, key in (
                ("internal_reference_self", "cosmed_validation", "channels"),
                ("internal_source_round_trip", "internal_non_cosmed", "cycle_channels"),
                ("external_sixth_round_trip", "external_shanghai_feike", "cycle_channels")):
            channels = metrics[section][key]
            normalized = {name: channels[name]["mae"] / stats["y_std"][config.data.channels.index(name)]
                          for name in CORE_CHANNELS}
            errors[diagnostic] = {"gas_mae": float(np.mean([normalized[c] for c in CORE_CHANNELS[:3]])),
                                  "HR_mae": normalized["HR"], **normalized}
        xuhui = external[group["run_id"]]
        channels = xuhui["normalized_channel_mae"]
        errors["external_xuhui_self"] = {"gas_mae": xuhui["normalized_gas_mae"],
                                         "HR_mae": channels["HR"], **{c: channels[c] for c in CORE_CHANNELS}}
        rows.append({"run_id": group["run_id"], "seed": group["seed"],
                     "generator": config.model.generator_mode, "transport": config.uot.cost_mode,
                     "errors": errors, "secondary_external_reference_channels": {
                         c: v for c, v in channels.items() if c not in CORE_CHANNELS}})
    if len(rows) != 12:
        raise ValueError("Expected all twelve factorial runs")
    cells = {}
    for row in rows:
        key = (row["generator"], row["transport"])
        cells.setdefault(key, {})[row["seed"]] = row
    seeds = sorted(manifest["seeds"])
    if len(cells) != 4 or any(sorted(cell) != seeds for cell in cells.values()):
        raise ValueError("Incomplete or unpaired factorial cells")
    contrasts = {}
    comparisons = [(f"transport_within_{generator}", (generator, "euclidean"), (generator, "cpet"))
                   for generator in ("direct_tcn", "ode")]
    comparisons += [(f"generator_within_{cost}", ("ode", cost), ("direct_tcn", cost))
                    for cost in ("cpet", "euclidean")]
    for name, baseline, proposed in comparisons:
        contrasts[name] = {"baseline_cell": list(baseline), "proposed_cell": list(proposed), "diagnostics": {}}
        for diagnostic in rows[0]["errors"]:
            contrasts[name]["diagnostics"][diagnostic] = {
                metric: paired_contrast(
                    [cells[baseline][s]["errors"][diagnostic][metric] for s in seeds],
                    [cells[proposed][s]["errors"][diagnostic][metric] for s in seeds])
                for metric in rows[0]["errors"][diagnostic]}
    result = {"created_at": utc_now(), "suite": str(suite), "seeds": seeds,
              "primary_channels": CORE_CHANNELS, "runs": rows, "contrasts": contrasts,
              "interpretation": "Positive relative reduction means lower error; sample seed SD, not confidence interval or significance test; all signs retained.",
              "external_source_protocol": "canonical per-run single-draw source round trip, identical across all four cells; separate four-forward-draw support analysis is not mixed into factorial contrasts"}
    atomic_json(suite / "results/paired_factorial.json", result)
    lines = ["# Nine-channel matched-seed method comparison", "",
             "Primary: VO2/VCO2/VE gas MAE; HR and core channels separate. New channels secondary.",
             "Positive reduction is improvement. Descriptive paired seeds; no significance claim.", "",
             "| Comparison | Diagnostic | Gas reduction (%) mean ± seed SD | Seeds improved | HR reduction (%) |",
             "| --- | --- | --- | --- | --- |"]
    for name, contrast in contrasts.items():
        for diagnostic, values in contrast["diagnostics"].items():
            gas, hr = values["gas_mae"], values["HR_mae"]
            d = gas["relative_reduction_percent"]
            lines.append(f"| {name} | {diagnostic} | {d['mean']:.2f} ± {d['seed_sd']:.2f} | {gas['seeds_improved']}/3 | {hr['relative_reduction_percent']['mean']:.2f} |")
    (suite / "results/paired_factorial.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    summarize(parser.parse_args().suite)
