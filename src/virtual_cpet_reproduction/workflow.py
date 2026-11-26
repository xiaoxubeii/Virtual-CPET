"""Portable preparation, native training, inference, evaluation and reporting."""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

from virtual_standard_cpet.config import load_config, ExperimentConfig, ModelConfig
from virtual_standard_cpet.data import (CPETTensorDataset, NormalizationStats,
    compute_normalization, load_h5_split, load_study_splits)
from virtual_standard_cpet.fixed_selection import prepare_selection, _key
from virtual_standard_cpet.fixed_training import run_fixed_fit
from virtual_standard_cpet.model import VirtualStandardCPET
from virtual_standard_cpet.utils import atomic_json, save_yaml, file_sha256

RESOURCES = Path(__file__).resolve().parent / "resources"
CHANNELS = ["VO2", "VCO2", "VE", "HR", "Bf", "VT", "PetCO2", "PetO2", "SpO2"]


def read_json(path):
    return json.loads(Path(path).read_text())


def require_new(path):
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.mkdir(parents=True)
    return path


def bind_files(paths):
    return {str(Path(x).resolve()): file_sha256(x) for x in paths}


def compare_normalization(actual, expected):
    """Check recomputation, then retain canonical scalers for bound real inputs.

    NumPy percentile/reduction promotion can differ across supported versions.
    This tolerance is for arithmetic reproducibility, never for input hashes.
    """
    errors = {}
    if set(actual) != set(expected):
        raise ValueError("Normalization schema differs")
    for key, value in expected.items():
        current = actual[key]
        if value is None or isinstance(value, (str, dict)) or (
                isinstance(value, list) and value and isinstance(value[0], str)):
            if current != value:
                raise ValueError(f"Normalization metadata differs: {key}")
            continue
        a, b = np.asarray(current, dtype=float), np.asarray(value, dtype=float)
        if a.shape != b.shape or not np.allclose(a, b, rtol=1e-6, atol=1e-8, equal_nan=False):
            raise ValueError(f"Normalization recomputation exceeds arithmetic tolerance: {key}")
        errors[key] = {"max_absolute_difference": float(np.max(np.abs(a-b))),
                       "max_relative_difference": float(np.max(np.abs(a-b) / np.maximum(np.abs(b), 1e-8)))}
    return {"rtol": 1e-6, "atol": 1e-8, "fields": errors,
            "runtime_scalers": "canonical frozen training-only values"}


def verify_workspace(workspace):
    root = Path(workspace).resolve()
    manifest = read_json(root / "WORKSPACE.json")
    for name, expected in manifest["inputs"].items():
        if file_sha256(name) != expected:
            raise ValueError(f"Bound input changed: {name}")
    for name, expected in manifest["files"].items():
        if file_sha256(root / name) != expected:
            raise ValueError(f"Prepared workspace changed: {name}")
    return root, manifest


def prepare_workspace(output, internal, external_source, external_reference, *, demo=False):
    root = require_new(output)
    paths = {"internal_h5": str(Path(internal).resolve()),
             "external_h5": str(Path(external_source).resolve()),
             "external_reference": str(Path(external_reference).resolve())}
    inputs = bind_files(paths.values())
    templates = sorted((RESOURCES / "configs").glob("*.yaml"))
    if not templates:
        raise ValueError("No packaged frozen configurations")
    if not demo:
        expected = read_json(RESOURCES / "frozen_inputs.json")
        for role, path in paths.items():
            if inputs[path] != expected[role]["sha256"]:
                raise ValueError(f"Input differs from the frozen paper derivative: {role}")
    cfg = load_config(templates[0])
    cfg.data.internal_h5, cfg.data.external_h5 = paths["internal_h5"], paths["external_h5"]
    cfg.data.internal_only = True
    if demo:
        cfg = demo_config(cfg)
    training, validation, _, split_info = load_study_splits(cfg.data)
    stats = compute_normalization(training, cfg.data.standard_device)
    if not demo:
        expected_stats = read_json(RESOURCES / "normalization.json")
        normalization_check = compare_normalization(stats.__dict__, expected_stats)
        atomic_json(root / "normalization_recomputation.json", normalization_check)
        stats = NormalizationStats(**expected_stats)
    stats.save(root / "normalization.json")
    train_ds, val_ds = CPETTensorDataset(training, stats), CPETTensorDataset(validation, stats)
    selection = prepare_selection(val_ds, cfg, root / "private/selection")
    (root / "configs").mkdir()
    configurations = {}
    if demo:
        items = [(f"A0_{arch}_20260909", deepcopy(cfg)) for arch in ["direct", "ode"]]
        for name, item in items:
            item.model.generator_mode = "direct_tcn" if "direct" in name else "ode"
    else:
        items = [(f.stem, load_config(f)) for f in templates]
    for name, item in items:
        item.data.internal_h5, item.data.external_h5 = paths["internal_h5"], paths["external_h5"]
        item.data.internal_only = True
        item.training.fixed_selection_dir = str(root / "private/selection")
        if item.training.transport_replay_dir:
            teacher = "A0_" + name.split("_", 1)[1]
            item.training.transport_replay_dir = str(root / "runs" / teacher / "uot")
        save_yaml(root / "configs" / (name + ".yaml"), item.to_dict())
        configurations[name] = "configs/" + name + ".yaml"
    from virtual_standard_cpet.independent_evaluation import fit_distribution_scale
    atomic_json(root / "distribution_scaling.json", fit_distribution_scale(train_ds))
    files = [f for f in root.rglob("*") if f.is_file()]
    manifest = {"schema": 1, "demo": demo, "paths": paths, "inputs": inputs,
        "files": {str(f.relative_to(root)): file_sha256(f) for f in files},
        "configurations": configurations, "cohort_counts": {"train": len(training), "validation": len(validation)},
        "selection_sha256": selection["selection_sha256"], "split_info": split_info,
        "scope": "Frozen preprocessed HDF5 derivatives to normalized native tensors. No repartition or patient-identity audit.",
        "private_outputs": "Selection cache contains examination keys and clinical arrays; do not publish this workspace."}
    atomic_json(root / "WORKSPACE.json", manifest)
    return root


def demo_config(cfg):
    cfg = deepcopy(cfg)
    cfg.data.max_steps = 24
    cfg.model = ModelConfig(hidden_dim=16, state_dim=8, condition_dim=8,
        num_heads=2, encoder_layers=1, flow_layers=1, ff_dim=32, dropout=0., generator_mode="direct_tcn")
    cfg.training.pretrain_epochs = cfg.training.self_flow_epochs = 1
    cfg.training.joint_epochs = 2
    cfg.training.batch_size = 4
    cfg.training.amp = False
    cfg.training.fullcurve_selection_records = 4
    cfg.training.ode_aux_batch_size = 2
    cfg.training.ode_every_batches = 1
    cfg.training.early_stopping_patience = 10
    cfg.training.cycle_channel_weights = [1.] * 9
    cfg.uot.candidate_topk = cfg.uot.endpoint_topk = 8
    cfg.uot.plan_update_epochs = 1
    cfg.uot.min_effective_neighbors = 1.
    return cfg


def train(workspace, run_id, device):
    root, manifest = verify_workspace(workspace)
    cfg = load_config(root / manifest["configurations"][run_id])
    if cfg.training.transport_replay_dir and not Path(cfg.training.transport_replay_dir).is_dir():
        raise ValueError("Train the corresponding A0 teacher first")
    training, validation, _, _ = load_study_splits(cfg.data)
    recomputed = compute_normalization(training)
    expected_stats = read_json(root / "normalization.json")
    compare_normalization(recomputed.__dict__, expected_stats)
    stats = NormalizationStats(**expected_stats)
    return run_fixed_fit(cfg, CPETTensorDataset(training, stats), CPETTensorDataset(validation, stats),
                         root / "runs" / run_id, device=torch.device(device))


def _device_tree(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _device_tree(v, device) for k, v in value.items()}
    return value


def evaluate(workspace, run_id, output, device, *, checkpoint=None, routes=None):
    from virtual_standard_cpet.evaluate import _batch
    from virtual_standard_cpet.fixed_evaluation import (prepare_forward_queries, load_forward_queries,
        run_forward_queries, run_cycle_queries, run_frozen_route, noise_for_queries,
        evaluate_clinical_endpoints, evaluate_preservation_outputs)
    root, manifest = verify_workspace(workspace)
    cfg_path = root / manifest["configurations"][run_id]
    cfg = load_config(cfg_path)
    stats = NormalizationStats.load(root / "normalization.json")
    checkpoint = Path(checkpoint).resolve() if checkpoint else root / "runs" / run_id / "checkpoints/best.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state["normalization"] != stats.__dict__:
        raise ValueError("Checkpoint normalization differs from this workspace")
    device = torch.device(device)
    model = VirtualStandardCPET(cfg.model, len(cfg.data.channels), len(cfg.data.static_columns)).to(device).eval()
    model.load_state_dict(state["model"], strict=True)
    del state
    source = CPETTensorDataset(load_h5_split(manifest["paths"]["external_h5"], "test", cfg.data), stats)
    reference = CPETTensorDataset(load_h5_split(manifest["paths"]["external_reference"], "test", cfg.data), stats)
    destination = require_new(output)
    requested = set(routes or ["forward", "cycle", "self"])
    metrics_dir = RESOURCES / "metrics"
    # Native metric helper imports use the historical module name. Resolve it
    # only from the bundled, provenance-bound helper, never a workspace script.
    sys.path.insert(0, str(metrics_dir))
    os.environ["VIRTUAL_CPET_CODE_ROOT"] = str(Path(__file__).resolve().parents[1])
    scaling = read_json(root / "distribution_scaling.json")
    reports = {}
    if "forward" in requested or "cycle" in requested:
        query_dir = destination / "private/source_complete_queries"
        prepare_forward_queries(source, np.arange(len(source)), reference, np.arange(len(reference)),
            cfg, query_dir, route="liuyuan_source_complete", source_complete=True)
        cache = _device_tree(load_forward_queries(query_dir, source, reference), device)
        reports["forward"] = run_forward_queries(model, cache, stats, scaling, destination / "forward",
                                                route="liuyuan_source_complete")
        with np.load(destination / "forward/predictions.npz", allow_pickle=False) as saved:
            arrays = {k: saved[k].copy() for k in ["prediction", "target", "observed_mask", "phase", "sequence_mask"]}
        endpoint = evaluate_clinical_endpoints(arrays["prediction"], arrays["target"], arrays["observed_mask"],
            arrays["phase"], arrays["sequence_mask"], stats, endpoint_module=metrics_dir / "evaluate_generalization_extension.py")
        atomic_json(destination / "forward/clinical_endpoints.json", endpoint)
        physical_load = cache["query"]["load"].detach().cpu().numpy()[..., 0] * stats.load_std + stats.load_mean
        controls = cache["source"]["static"].detach().cpu().numpy()
        preservation = evaluate_preservation_outputs(arrays["prediction"], arrays["target"], arrays["observed_mask"],
            arrays["phase"], arrays["sequence_mask"], physical_load, stats, controls=controls,
            endpoint_module=metrics_dir / "evaluate_generalization_extension.py",
            preservation_module=metrics_dir / "analyze_forward_preservation.py")
        atomic_json(destination / "forward/preservation.json", preservation)
        if "cycle" in requested:
            reports["cycle"] = run_cycle_queries(model, cache, stats, destination / "forward", destination / "cycle",
                                                  route="liuyuan_source_complete_cycle")
    if "self" in requested:
        indices = sorted(range(len(reference)), key=lambda i: _key(reference.records, i))
        batch = _batch(reference, np.asarray(indices), device)
        # The paper's unified observed-self route supplies the own observed
        # array as anchor, not a newly kernel-smoothed self curve.
        anchor = batch["y"].clone()
        keys = [_key(reference.records, i) for i in indices]
        noise = noise_for_queries(keys, "external_reference", tuple(batch["y"].shape[1:]))
        reports["self"] = run_frozen_route(model, batch, batch, noise, stats, destination / "self", keys=keys,
            route="external_reference", target_kind="observed_self_reconstruction", anchor=anchor)
    receipt = {"run_id": run_id, "demo": manifest["demo"], "checkpoint_sha256": file_sha256(checkpoint),
        "config_sha256": file_sha256(cfg_path), "normalization_sha256": file_sha256(root / "normalization.json"),
        "routes": sorted(reports), "records": {"source": len(source), "reference": len(reference)},
        "paired_cross_device_ground_truth": False, "status": "native_pipeline_evaluated_not_full_paper_acceptance",
        "files": {str(f.relative_to(destination)): file_sha256(f) for f in destination.rglob("*") if f.is_file()},
        "private_outputs": "Full predictions, query caches and examination keys are private clinical derivatives."}
    atomic_json(destination / "EVALUATED.json", receipt)
    return receipt


def summarize(evaluations, output):
    rows = []
    for path in evaluations:
        root = Path(path)
        receipt = read_json(root / "EVALUATED.json")
        for name, expected in receipt["files"].items():
            if file_sha256(root / name) != expected:
                raise ValueError(f"Evaluation artifact changed: {name}")
        for route in receipt["routes"]:
            if route == "forward":
                report = read_json(root / "forward/FORWARD_EVALUATED.json")
                metrics = report["source_preservation"]
                mmd = report["distribution"]["mmd_squared_biased"]
            elif route == "cycle":
                report = read_json(root / "cycle/CYCLE_EVALUATED.json")
                metrics = report.get("metrics")
                mmd = None
            else:
                report = read_json(root / "self/metrics.json")
                metrics, mmd = report["metrics"], None
            if metrics is None:
                continue
            rows.append({"run_id": receipt["run_id"], "route": route,
                "demo": receipt["demo"], "records": metrics["records"],
                "VO2_mae": metrics["physical"]["channels"]["VO2"]["mae"],
                "normalized_gas_mae": metrics["normalized"]["gas_mae"], "mmd_squared_biased": mmd})
    target = require_new(output)
    with (target / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["run_id"])
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(target / "SUMMARY.json", {"rows": len(rows), "metrics_sha256": file_sha256(target / "metrics.csv"),
        "scope": "Per-fit route diagnostics. No patient-level truth or optimizer-seed inference is implied."})
    return rows


def make_demo_h5(path, splits, *, reference_only=False, source_only=False):
    """Write clearly artificial, non-patient data in the actual derivative schema."""
    rng = np.random.default_rng(47)
    text_type = h5py.string_dtype("utf-8")
    with h5py.File(path, "x") as handle:
        for split, n in splits.items():
            group = handle.create_group("splits/" + split)
            features, metadata = group.create_group("features"), group.create_group("metadata_table")
            masks = group.create_group("validity_masks/features")
            ids = [f"DEMO-{Path(path).stem}-{split}-{i:03d}" for i in range(n)]
            devices = ["COSMED" if reference_only or (not source_only and i >= n//2) else "Jaeger" for i in range(n)]
            for name, values in {"Examination_ID": ids, "Source_Device": devices,
                    "Institute_Name": ["DEMO_Reference" if d == "COSMED" else "DEMO_Source" for d in devices]}.items():
                metadata.create_dataset(name, data=np.asarray(values, dtype=object), dtype=text_type)
            for name, values in {"Gender": np.arange(n) % 2, "Age": 40 + np.arange(n) % 6,
                                 "Height_cm": 165 + np.arange(n), "Weight_kg": 60 + np.arange(n)}.items():
                metadata.create_dataset(name, data=values)
            features.create_dataset("Examination_ID", data=np.repeat(np.asarray(ids, object), 24), dtype=text_type)
            time = np.tile(np.arange(24) * 10., n)
            phase = np.tile(np.r_[np.zeros(4), np.ones(16), np.full(4, 2)], n)
            power = np.tile(np.r_[np.zeros(4), np.linspace(20, 120, 16), np.zeros(4)], n)
            values = {"Time": time, "Power_Load": power, "Load_Phase": phase}
            base = [350, 300, 12, 75, 18, .7, 35, 100, 97]
            slope = [12, 11, .4, .5, .1, .003, .02, .03, -.005]
            for k, name in enumerate(CHANNELS):
                offset = np.repeat(np.arange(n), 24)
                values[name] = base[k] + slope[k] * power + .03 * base[k] * rng.normal(size=n*24) + offset * .002 * base[k]
            for name, data in values.items():
                features.create_dataset(name, data=np.asarray(data, np.float32))
                valid = np.ones(len(data), bool)
                if name == "SpO2":
                    valid[::19] = False
                masks.create_dataset(name, data=valid)


def demo(output, device, architectures):
    root = require_new(output)
    inputs = root / "artificial_inputs"
    inputs.mkdir()
    make_demo_h5(inputs / "internal.h5", {"train": 16, "val": 8})
    make_demo_h5(inputs / "external_source.h5", {"test": 8}, source_only=True)
    make_demo_h5(inputs / "external_reference.h5", {"test": 8}, reference_only=True)
    workspace = prepare_workspace(root / "workspace", inputs / "internal.h5", inputs / "external_source.h5",
                                  inputs / "external_reference.h5", demo=True)
    outputs = []
    for architecture in architectures:
        run_id = f"A0_{architecture}_20260909"
        train(workspace, run_id, device)
        destination = root / "evaluation" / run_id
        evaluate(workspace, run_id, destination, device)
        outputs.append(destination)
    summarize(outputs, root / "report")
    result = {"status": "artificial_data_native_training_inference_evaluation_passed",
              "architectures": architectures, "scientific_result_reproduction": False,
              "description": "Artificial HDF5 inputs. Real native preprocessing, optimizer updates, checkpoints, queries, Direct/ODE generation, route metrics and table output."}
    atomic_json(root / "DEMO_VERIFICATION.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    subs = parser.add_subparsers(dest="command", required=True)
    command = subs.add_parser("prepare")
    for name in ["internal-h5", "external-source-h5", "external-reference-h5", "output"]:
        command.add_argument("--" + name, type=Path, required=True)
    command = subs.add_parser("train")
    command.add_argument("--workspace", type=Path, required=True)
    command.add_argument("--run-id", required=True)
    command.add_argument("--device", default="cpu")
    command = subs.add_parser("evaluate")
    command.add_argument("--workspace", type=Path, required=True)
    command.add_argument("--run-id", required=True)
    command.add_argument("--checkpoint", type=Path)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--device", default="cpu")
    command.add_argument("--routes", nargs="+", choices=["forward", "cycle", "self"], default=["forward", "cycle", "self"])
    command = subs.add_parser("summarize")
    command.add_argument("--evaluation", type=Path, action="append", required=True)
    command.add_argument("--output", type=Path, required=True)
    command = subs.add_parser("demo")
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--device", default="cpu")
    command.add_argument("--architectures", nargs="+", choices=["direct", "ode"], default=["direct", "ode"])
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.command == "prepare":
        result = str(prepare_workspace(args.output, args.internal_h5, args.external_source_h5, args.external_reference_h5))
    elif args.command == "train":
        result = train(args.workspace, args.run_id, args.device)
    elif args.command == "evaluate":
        result = evaluate(args.workspace, args.run_id, args.output, args.device, checkpoint=args.checkpoint, routes=args.routes)
        result = {k: v for k, v in result.items() if k != "files"}
    elif args.command == "summarize":
        result = {"rows": len(summarize(args.evaluation, args.output))}
    else:
        result = demo(args.output, args.device, args.architectures)
    print(json.dumps(result, ensure_ascii=False, default=str))
