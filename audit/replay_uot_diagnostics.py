"""Recompute frozen training-only UOT plans, validate identity, then audit truncation.

Original code, checkpoints and plans are read only. No model fit is performed.
Only plan/center aggregate diagnostics are exported, never examination keys.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quantiles(values, prefix):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    out = {prefix + "_n": int(len(x))}
    if len(x):
        out.update({prefix + "_" + name: float(value) for name, value in zip(
            ["min", "p05", "median", "p95", "max"], np.quantile(x, [0, .05, .5, .95, 1]))})
        out[prefix + "_mean"] = float(x.mean())
    return out


def truncation_arrays(dense, target_summary, top16, top4, fixed_indices=None):
    """Fractions refer to dense row mass; descriptor means use observed features."""
    mass = dense.sum(1)
    probability = dense / mass[:, None].clamp_min(1e-20)
    if fixed_indices is None:
        values, indices = probability.topk(min(top16, dense.shape[1]), dim=1)
    else:
        indices = torch.as_tensor(fixed_indices, dtype=torch.long, device=dense.device)
        values = probability.gather(1, indices)
    first4 = min(top4, values.shape[1])
    result = {"top16_retained": values.sum(1).cpu().numpy(),
              "top4_retained": values[:, :first4].sum(1).cpu().numpy()}
    # The first three summary dimensions are training-normalized gas means.
    # Missing reference features are excluded separately in each weighted mean.
    summary = target_summary[:, :3]
    observed = torch.isfinite(summary)
    clean = torch.where(observed, summary, 0.)
    full = (probability @ clean) / (probability @ observed.float()).clamp_min(1e-20)
    full = full.masked_fill((probability @ observed.float()) == 0, float("nan"))
    for label, k in [("top16", values.shape[1]), ("top4", first4)]:
        weight = values[:, :k, None]
        chosen = indices[:, :k]
        denominator = (weight * observed[chosen]).sum(1)
        truncated = (weight * clean[chosen]).sum(1) / denominator.clamp_min(1e-20)
        truncated = truncated.masked_fill(denominator == 0, float("nan"))
        for index, channel in enumerate(["VO2", "VCO2", "VE"]):
            result[f"{label}_{channel}_mean_shift_abs_normalized"] = (
                truncated[:, index] - full[:, index]).abs().cpu().numpy()
    return result


def checkpoint_before(run, epoch):
    directory = run / "checkpoints"
    if epoch > 1:
        path = directory / f"joint_epoch_{epoch-1:03d}.pt"
    else:
        stages = list(directory.glob("target_self_flow_epoch_*.pt"))
        if not stages:
            stages = list(directory.glob("masked_pretraining_epoch_*.pt"))
        if not stages:
            raise ValueError("First refresh requires a saved pre-joint encoder state")
        path = sorted(stages)[-1]
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def endpoint_agreement(plan, saved, target_count):
    """Compare endpoint measures, not ordering or zero-mass top-k padding."""
    actual = np.zeros((len(plan.probabilities), target_count), dtype=np.float64)
    expected = np.zeros_like(actual)
    rows = np.arange(len(actual))[:, None]
    np.add.at(actual, (rows, plan.target_indices), plan.probabilities)
    np.add.at(expected, (rows, saved["target_indices"]), saved["probabilities"])
    differences = np.abs(actual - expected)
    maximum = float(differences.max())
    tv = float((differences.sum(1) / 2).max())
    return {"endpoint_probability_max_abs_difference": maximum,
            "endpoint_total_variation_max": tv,
            "positive_endpoint_sets_equal": bool(np.array_equal(actual > 0, expected > 0)),
            "endpoint_distribution_agreement": maximum <= .001 and tv <= .001}


def run(args):
    study = args.study.resolve()
    code = study / "code"
    sys.path.insert(0, str(code))
    from virtual_standard_cpet.config import load_config
    from virtual_standard_cpet.data import load_study_splits, NormalizationStats, CPETTensorDataset, physiology_summaries
    from virtual_standard_cpet.model import VirtualStandardCPET
    from virtual_standard_cpet.train import _build_plan
    from virtual_standard_cpet.utils import set_seed
    import virtual_standard_cpet.uot as uot

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    matrix = json.loads((study / "PREPARED_MATRIX.json").read_text())
    inputs = {str(study / "PREPARED_MATRIX.json"): sha(study / "PREPARED_MATRIX.json")}
    for item in matrix["data"].values():
        if item["path"] == matrix["data"]["internal_h5"]["path"]:
            assert sha(item["path"]) == item["sha256"], "Internal input changed"
            inputs[item["path"]] = item["sha256"]
    for file in (code / "virtual_standard_cpet").glob("*.py"):
        inputs[str(file)] = sha(file)
    tasks = [x for x in matrix["tasks"] if not x["dependencies"]]
    if args.run_id:
        tasks = [x for x in tasks if x["id"] in args.run_id]
        if {x["id"] for x in tasks} != set(args.run_id):
            raise ValueError("Unknown or replay-only run requested")
    baseline = study / "normalization.json"
    inputs[str(baseline)] = sha(baseline)
    stats = NormalizationStats.load(baseline)
    cfg = load_config(tasks[0]["config"])
    training, _, _, _ = load_study_splits(cfg.data)
    dataset = CPETTensorDataset(training, stats)
    source = training.source_indices(cfg.data.standard_device)
    reference = training.reference_indices(cfg.data.standard_device)
    assert (len(source), len(reference)) == (7153, 1748)
    keys = lambda indices: [f"{training.centers[int(training.center[i])]}::{training.exam_ids[i]}" for i in indices]
    source_keys, target_keys = keys(source), keys(reference)
    centers = np.asarray([training.centers[int(training.center[i])] for i in source])
    summaries = physiology_summaries(dataset, preserve_missing=True)
    all_rows = []
    completed = []
    failed = []
    for task in tasks:
        run_dir = study / "runs" / task["id"]
        config_path = run_dir / "config.resolved.yaml"
        cfg = load_config(config_path)
        inputs[str(config_path)] = sha(config_path)
        assert cfg.training.summary_preserve_missing
        set_seed(cfg.training.seed)
        model = VirtualStandardCPET(cfg.model, len(cfg.data.channels), len(cfg.data.static_columns))
        ema = model.ema_encoder().to(device)
        del model
        plans = sorted((run_dir / "uot").glob("plan_epoch_*.npz"))
        if args.pilot:
            plans = [plans[i] for i in sorted({0, len(plans)//2, len(plans)-1})]
        for file in plans:
            metadata_path = file.with_suffix(".json")
            metadata = json.loads(metadata_path.read_text())
            epoch = metadata["epoch"]
            stem = f"{task['id']}_epoch_{epoch:03d}"
            report_path = output / (stem + ".json")
            checkpoint = checkpoint_before(run_dir, epoch)
            bound = {str(f): sha(f) for f in [file, metadata_path, checkpoint]}
            inputs.update(bound)
            if args.resume and report_path.exists():
                old = json.loads(report_path.read_text())
                assert old["inputs"] == bound
                assert old["audit_code_sha256"] == sha(Path(__file__))
                all_rows.extend(old["aggregates"])
                if old["validation"]["passed"]:
                    completed.append(old["identity"])
                else:
                    failed.append(old["identity"])
                    if not args.continue_on_failure:
                        raise RuntimeError(f"Previously failed diagnostic agreement: {report_path}")
                continue
            start = time.monotonic()
            assert metadata["source_keys"] == source_keys and metadata["target_keys"] == target_keys
            assert sha(file) == metadata["artifact_sha256"]
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            assert state["normalization"] == stats.__dict__
            ema.load_state_dict(state["ema_encoder"], strict=True)
            del state
            captured = {}
            original = uot.sparse_plan_from_dense
            with np.load(file, allow_pickle=False) as saved:
                historical_indices = saved["target_indices"].copy()

            def capture(dense, uot_cfg, meta):
                # Covered targets follow the same fixed candidate graph as the saved run.
                # The dense target map is captured by the restriction wrapper below.
                selected = None
                if args.historical_selections:
                    inverse = np.full(len(reference), -1, dtype=np.int64)
                    inverse[captured["target_map"]] = np.arange(len(captured["target_map"]))
                    selected = inverse[historical_indices]
                    assert (selected >= 0).all(), "Historical endpoint outside covered graph"
                    probability = dense / dense.sum(1)[:, None].clamp_min(1e-20)
                    weights = probability.gather(1, torch.as_tensor(selected, device=device))
                    captured["historical_probabilities"] = (weights / weights.sum(1, keepdim=True).clamp_min(1e-20)).cpu().numpy()
                captured.update(truncation_arrays(dense, summaries[reference][captured["target_map"]].to(device),
                                                  uot_cfg.endpoint_topk, uot_cfg.endpoint_expectation_topk, selected))
                return original(dense, uot_cfg, meta)

            restrict = uot.restrict_to_covered_targets

            def capture_targets(cost, candidate):
                result = restrict(cost, candidate)
                captured["target_map"] = result[2].cpu().numpy()
                return result

            uot.sparse_plan_from_dense = capture
            uot.restrict_to_covered_targets = capture_targets
            solve = uot.generalized_sinkhorn

            def recorded_solve(cost, candidate, uot_cfg):
                assert uot_cfg.mass_mode == "unbalanced"
                recorded_cfg = deepcopy(uot_cfg)
                recorded_cfg.max_iter = metadata["iterations"]
                recorded_cfg.tolerance = 0.
                return solve(cost, candidate, recorded_cfg)

            if args.historical_selections:
                uot.generalized_sinkhorn = recorded_solve
            try:
                with torch.no_grad():
                    plan = _build_plan(ema, dataset, source, reference, summaries, device, cfg)
            finally:
                uot.sparse_plan_from_dense = original
                uot.restrict_to_covered_targets = restrict
                uot.generalized_sinkhorn = solve
            validation = {"candidate_hash_equal": plan.candidate_hash == metadata["candidate_hash"],
                          "iterations_equal": plan.iterations == metadata["iterations"],
                          "tolerance": {"probability_atol": 1e-6, "relative": 1e-4, "row_mass_atol": 1e-9}}
            with np.load(file, allow_pickle=False) as saved:
                for key in ["target_indices", "candidate_indices", "supported"]:
                    validation[key + "_equal"] = bool(np.array_equal(getattr(plan, key), saved[key]))
                for key, atol in [("probabilities", 1e-6), ("row_mass", 1e-9), ("effective_neighbors", 1e-5)]:
                    actual, expected = getattr(plan, key), saved[key]
                    validation[key + "_max_abs_difference"] = float(np.max(np.abs(actual - expected)))
                    validation[key + "_close"] = bool(np.allclose(actual, expected, rtol=1e-4, atol=atol))
                validation["probability_row_l1_max"] = float(np.abs(plan.probabilities - saved["probabilities"]).sum(1).max())
                aligned = endpoint_agreement(plan, saved, len(reference))
                if args.historical_selections:
                    from types import SimpleNamespace
                    historical = SimpleNamespace(target_indices=historical_indices,
                                                  probabilities=captured["historical_probabilities"])
                    historical_aligned = endpoint_agreement(historical, saved, len(reference))
            validation["passed"] = all(value for key, value in validation.items() if key.endswith(("_equal", "_close")))
            validation["strict_initial_check_passed"] = validation["passed"]
            validation.update(aligned)
            if args.historical_selections:
                validation["new_topk_endpoint_total_variation_max"] = aligned["endpoint_total_variation_max"]
                validation["new_topk_distribution_agreement"] = aligned["endpoint_distribution_agreement"]
                validation.update(historical_aligned)
                validation["recorded_iterations_replayed"] = metadata["iterations"]
                validation["retained_endpoints"] = "original saved indices and order, not newly selected top-k"
            validation["diagnostic_agreement_passed"] = all(validation[key] for key in [
                "candidate_hash_equal", "candidate_indices_equal", "supported_equal", "iterations_equal",
                "row_mass_close", "effective_neighbors_close", "endpoint_distribution_agreement"])
            validation["diagnostic_probability_limit"] = .001
            validation["passed"] = validation["diagnostic_agreement_passed"]
            identity = {"run_id": task["id"], "group": task["group"], "architecture": task["architecture"],
                        "seed": task["seed"], "epoch": epoch}
            aggregates = []
            if validation["passed"] or args.calibrate:
                for center in ["all"] + sorted(set(centers)):
                    for population in ["all_source", "accepted_source"]:
                        selected = np.ones(len(source), bool) if center == "all" else centers == center
                        if population == "accepted_source":
                            selected &= plan.supported
                        row = {**identity, "center": center, "population": population, "source_rows": int(selected.sum())}
                        for key, values in captured.items():
                            if key not in {"target_map", "historical_probabilities"}:
                                row.update(quantiles(values[selected], key))
                        aggregates.append(row)
                all_rows.extend(aggregates)
                completed.append(identity)
            report = {"identity": identity, "inputs": bound, "audit_code_sha256": sha(Path(__file__)),
                      "validation": validation, "aggregates": aggregates, "seconds": time.monotonic() - start,
                      "new_training": False, "new_model_prediction": False, "post_hoc_plan_replay": True}
            report["historical_selections"] = args.historical_selections
            write_json(report_path, report)
            print(json.dumps({"run_id": task["id"], "epoch": epoch, "passed": validation["passed"],
                              "seconds": round(report["seconds"], 2)}, ensure_ascii=False), flush=True)
            if not validation["passed"] and not args.calibrate:
                failed.append(identity)
                if not args.continue_on_failure:
                    raise RuntimeError(f"Replayed plan did not match frozen artifacts; see {report_path}")
        del ema
        if device.type == "cuda":
            torch.cuda.empty_cache()
    csv_path = output / "truncation_aggregates.csv"
    fields = list(dict.fromkeys(key for row in all_rows for key in row))
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    write_json(output / "MANIFEST.json", {"inputs": inputs, "audit_code_sha256": sha(Path(__file__)),
        "completed_plans": completed, "plans": len(completed), "pilot": args.pilot,
        "failed_plans": failed, "attempted_plans": len(completed) + len(failed),
        "device": str(device), "torch": torch.__version__, "new_training": False,
        "outputs": {csv_path.name: sha(csv_path)},
        "calibration_only": args.calibrate,
        "historical_selections": args.historical_selections,
        "scope": "Post-hoc dense-plan recomputation. Calibration outputs are exploratory, not validated historical dense plans or coverage-controlled training ablations."})
    print(json.dumps({"completed_plans": len(completed), "aggregates": len(all_rows), "output": str(output)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", action="append")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--calibrate", action="store_true", help="Collect pilot discrepancies without accepting failed strict checks")
    parser.add_argument("--continue-on-failure", action="store_true", help="Audit every plan; never include failed plans in validated summaries")
    parser.add_argument("--historical-selections", action="store_true", help="Replay recorded iteration count and use original retained endpoint indices/order")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    run(parser.parse_args())
