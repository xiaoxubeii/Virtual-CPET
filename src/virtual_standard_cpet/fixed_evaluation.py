"""Fixed-protocol evaluation orchestration using the native metric/audit code.

Selection is performed elsewhere and must already be bound before evaluation.
Missing observations do not remove generated positions from the numerical audit.
"""
from __future__ import annotations

import json
import importlib.util
import sys
from pathlib import Path
from copy import deepcopy

import numpy as np
import torch

from .evaluate import _channel_metrics, _batch
from .numerical_audit import audit_generated, require_finite
from .fixed_selection import _noise, _fingerprint, _key
from .independent_evaluation import conditional_source_map, distribution_metrics
from .model import VirtualStandardCPET
from .utils import file_sha256, atomic_json


def evaluate_preservation_outputs(prediction, anchor, observed_mask, phase, sequence_mask,
                                  physical_load, stats, *, controls, endpoint_module,
                                  preservation_module):
    """Describe variation/agreement with a source anchor, not conversion accuracy.

    Reuse the frozen paper feature/association code. Missing support and missing
    covariates retain distinct denominators; no imputation or selection occurs.
    A collapsed curve can have zero mean shift but zero between-case SD ratio.
    """
    prediction, anchor = np.asarray(prediction), np.asarray(anchor)
    support, sequence = np.asarray(observed_mask, bool), np.asarray(sequence_mask, bool)
    phase, load, controls = map(np.asarray, (phase, physical_load, controls))
    if (prediction.ndim != 3 or prediction.shape != anchor.shape
            or support.shape != anchor.shape or sequence.shape != anchor.shape[:2]
            or phase.shape != sequence.shape or load.shape != sequence.shape
            or controls.ndim != 2 or len(controls) != len(anchor)):
        raise ValueError('Preservation inputs are not aligned')
    if stats.channel_names[:4] != ['VO2', 'VCO2', 'VE', 'HR']:
        raise ValueError('Native preservation endpoint channel ordering differs')
    support = support & sequence[..., None]
    require_finite(torch.as_tensor(prediction[sequence]), 'preservation generated output')
    if not np.isfinite(anchor[support]).all():
        raise ValueError('Nonfinite supported preservation anchor')
    paths = [Path(endpoint_module).resolve(), Path(preservation_module).resolve()]
    names = ['evaluate_generalization_extension', '_fixed_preservation_helper']
    previous = {name: sys.modules.get(name) for name in names}
    previous_path = list(sys.path)
    try:
        modules = []
        for name, path in zip(names, paths, strict=True):
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            modules.append(module)
        endpoints, native = modules
        mean, std = np.asarray(stats.y_mean), np.asarray(stats.y_std)
        arguments = (support, phase, sequence, load, stats.channel_names,
                     endpoints.endpoint_matrix, endpoints.ENDPOINTS)
        baseline = native.curve_features(anchor * std + mean, *arguments)
        generated = native.curve_features(prediction * std + mean, *arguments)
        features = {name: native.association(values, generated[name], controls)
                    for name, values in baseline.items()}
    finally:
        sys.path[:] = previous_path
        for name, old in previous.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
    return {'records': len(anchor), 'features': features,
        'endpoint_implementation_sha256': file_sha256(paths[0]),
        'preservation_implementation_sha256': file_sha256(paths[1]),
        'support': 'same frozen observed anchor support; not full observed curves',
        'controls': 'caller-declared input covariates; complete-case adjusted correlations only',
        'target_kind': 'source_aligned_anchor_diagnostic',
        'paired_cross_device_ground_truth': False}


def evaluate_clinical_endpoints(prediction, target, observed_mask, phase, sequence_mask,
                                stats, *, endpoint_module):
    """Reuse the paper's fixed endpoint implementation; no unvalidated AT detector.

    All formulas and paired error reduction are native functions. The supplied
    module is a separately frozen, hash-recorded paper-code snapshot, not a new
    peak/slope implementation or a source of cross-device paired ground truth.
    """
    from .independent_evaluation import endpoint_metrics
    if stats.channel_names[:4] != ["VO2", "VCO2", "VE", "HR"]:
        raise ValueError("Native clinical endpoint channel ordering differs")
    prediction, target = [np.asarray(v) for v in (prediction, target)]
    observed, sequence = np.asarray(observed_mask, bool), np.asarray(sequence_mask, bool)
    phase = np.asarray(phase)
    if (target.shape != prediction.shape or observed.shape != prediction.shape
            or sequence.shape != prediction.shape[:2] or phase.shape != sequence.shape):
        raise ValueError("Clinical endpoint inputs are not aligned")
    support = observed & sequence[..., None]
    require_finite(torch.as_tensor(prediction[sequence]), "clinical endpoint generated output")
    if not np.isfinite(target[support]).all():
        raise ValueError("Nonfinite observed clinical endpoint target")
    path = Path(endpoint_module).resolve()
    spec = importlib.util.spec_from_file_location("evaluate_generalization_extension", path)
    module = importlib.util.module_from_spec(spec)
    previous_module = sys.modules.get(spec.name)
    previous_path = list(sys.path)
    try:
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        endpoints = endpoint_metrics(prediction, target, support, phase, sequence, stats)
        raw_target = target * np.asarray(stats.y_std) + np.asarray(stats.y_mean)
        target_endpoints = module.endpoint_matrix(raw_target, support, phase, sequence)
    finally:
        sys.path[:] = previous_path
        if previous_module is None:
            sys.modules.pop(spec.name, None)
        else:
            sys.modules[spec.name] = previous_module
    n = len(prediction)
    for i, row in enumerate(endpoints):
        calculable = int(np.isfinite(target_endpoints[:, i]).sum())
        row["target_calculable"] = calculable
        row["target_unavailable"] = n - calculable
        row["prediction_unavailable_given_target"] = calculable - row["n"]
        row["original_records"] = n
    return {"records": n, "endpoints": endpoints,
        "endpoint_implementation_sha256": file_sha256(path),
        "definitions": {
            "VO2peak": "maximum three-consecutive-row mean in exercise or recovery; mL/min",
            "VE_VCO2_slope": "exercise VE on VCO2 in L/min; ordinary least squares with intercept",
            "HR_recovery_1min": "maximum exercise HR minus HR six rows after first observed recovery HR (one-row tolerance)",
            "peak_O2_pulse": "maximum three-row mean of VO2/HR in exercise or recovery; mL/beat",
            "peak_RER": "maximum three-row mean VCO2/VO2 in exercise"},
        "target_support": "same frozen observed support for both endpoint calculations",
        "AT": {"status": "not_applicable_unvalidated_common_detector"},
        "paired_cross_device_ground_truth": False}


def prepare_forward_queries(source_dataset, source_indices, query_dataset, query_indices,
                            cfg, output, *, route, source_complete=False):
    """Freeze actual reference protocols and input-condition-only source mapping.

    Reuses the existing nearest-condition mapping and kernel anchor. It does
    not scale the reference workload by the source physiological/workload peak.
    Repeated mapped sources remain explicit, not called independent patients.
    The source-complete counterpart keeps every source once and selects an
    actual reference protocol using the same input-condition distance. Its
    repeated reference assignments are not an independent target-domain quota.
    """
    if source_dataset.stats.__dict__ != query_dataset.stats.__dict__:
        raise ValueError("Source and query training normalization differ")
    source_indices, query_indices = [np.asarray(x, dtype=np.int64)
                                     for x in (source_indices, query_indices)]
    for indices, dataset in ((source_indices, source_dataset), (query_indices, query_dataset)):
        if (not len(indices) or len(np.unique(indices)) != len(indices)
                or np.any(indices < 0) or np.any(indices >= len(dataset))):
            raise ValueError("Invalid or duplicate query/source pool indices")
    source_indices = np.asarray(sorted(source_indices, key=lambda i: _key(source_dataset.records, i)))
    query_indices = np.asarray(sorted(query_indices, key=lambda i: _key(query_dataset.records, i)))
    if source_complete:
        mapping, distances = conditional_source_map(query_dataset.records.subset(query_indices),
            source_dataset.records.subset(source_indices), source_dataset.stats)
        mapped = source_indices
        query_indices = query_indices[mapping]
    else:
        mapping, distances = conditional_source_map(source_dataset.records.subset(source_indices),
            query_dataset.records.subset(query_indices), source_dataset.stats)
        mapped = source_indices[mapping]
    source = _batch(source_dataset, mapped, torch.device("cpu"))
    query = _batch(query_dataset, query_indices, torch.device("cpu"))
    observed_target, target_mask = query["y"].clone(), query["y_mask"].clone()
    query["static"] = source["static"].clone()
    model_cfg = deepcopy(cfg.model)
    model_cfg.query_only = False
    model_cfg.source_anchor = model_cfg.anchor_input_enabled = True
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        aligner = VirtualStandardCPET(model_cfg, len(source_dataset.records.channels),
                                    len(cfg.data.static_columns)).eval()
        anchors, masks = [], []
        for start in range(0, len(mapped), 16):
            source_slice = {k: v[start:start+16] for k, v in source.items()}
            query_slice = {k: v[start:start+16] for k, v in query.items()}
            value, mask = aligner.source_anchor(source_slice, query_slice, return_mask=True)
            anchors.append(value)
            masks.append(mask)
        anchors, masks = torch.cat(anchors), torch.cat(masks)
    query_record_keys = [_key(query_dataset.records, i) for i in query_indices]
    source_keys = [_key(source_dataset.records, i) for i in mapped]
    keys = source_keys if source_complete else query_record_keys
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate centre-scoped evaluation case key")
    cache = {"source": source, "query": query, "anchors": anchors, "anchor_mask": masks,
             "target_reference_y": observed_target, "target_observed_mask": target_mask,
             "source_keys": source_keys, "query_keys": keys,
             "query_record_keys": query_record_keys,
             "case_key_role": "source_examination" if source_complete else "reference_examination",
             "source_indices": mapped.tolist(), "query_indices": query_indices.tolist(),
             "noise": noise_for_queries(keys, route, tuple(query["y"].shape[1:]))}
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    torch.save(cache, root / "queries.pt")
    report = {"route": route, "queries": len(keys),
              "unique_source_examinations": len(set(source_keys)),
              "repeated_source_assignments": len(keys) - len(set(source_keys)),
              "unique_reference_examinations": len(set(query_record_keys)),
              "repeated_reference_assignments": len(keys) - len(set(query_record_keys)),
              "case_key_role": cache["case_key_role"],
              "mapping_distances": distances.tolist(),
              "query_policy": "actual_reference_time_phase_load; mapped_source_static",
              "source_mapping": ("all sources retained once; native condition-matched reference protocol"
                                 if source_complete else "native_conditional_source_map; input conditions only"),
              "source_peak_used_to_scale_query": False,
              "physiological_outcomes_used_for_mapping": False,
              "paired_cross_device_ground_truth": False,
              "source_dataset_sha256": _fingerprint(source_dataset),
              "query_dataset_sha256": _fingerprint(query_dataset),
              "anchor_algorithm_sha256": file_sha256(Path(__file__).with_name("model.py")),
              "mapping_algorithm_sha256": file_sha256(Path(__file__).with_name("independent_evaluation.py")),
              "artifact_sha256": file_sha256(root / "queries.pt")}
    atomic_json(root / "queries.json", report)
    return report


def load_forward_queries(output, source_dataset, query_dataset):
    root = Path(output)
    report = json.loads((root / "queries.json").read_text())
    if (file_sha256(root / "queries.pt") != report["artifact_sha256"]
            or _fingerprint(source_dataset) != report["source_dataset_sha256"]
            or _fingerprint(query_dataset) != report["query_dataset_sha256"]
            or file_sha256(Path(__file__).with_name("model.py")) != report["anchor_algorithm_sha256"]
            or file_sha256(Path(__file__).with_name("independent_evaluation.py")) != report["mapping_algorithm_sha256"]):
        raise ValueError("Frozen forward query, input data or algorithm changed")
    return torch.load(root / "queries.pt", map_location="cpu", weights_only=True)


def evaluation_checkpoint_bindings(run_directory):
    """Lock the two internally selected, accepted checkpoints before external I/O.

    This verifies the native training acceptance evidence, not a new selection
    rule. No external data or metric is accepted as an argument.
    """
    root = Path(run_directory).resolve()
    accepted_path = root / "TRAINING_ACCEPTED.json"
    accepted = json.loads(accepted_path.read_text())
    if (root / "FAILURE.json").exists() or accepted.get("status") != "training_accepted_pending_evaluation":
        raise ValueError("Training acceptance binding is not valid")
    files = accepted.get("files", {})
    required = {"TRAINING_COMPLETE.json", "config.resolved.yaml", "training_objectives.json",
                "history.jsonl", "normalization.json", "checkpoints/best.pt",
                "checkpoints/best_reference_only.pt"}
    if not required <= set(files):
        raise ValueError("Incomplete training acceptance binding")
    for relative, expected in files.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or file_sha256(path) != expected:
            raise ValueError(f"Training acceptance binding changed: {relative}")
    selected = accepted.get("selected", {})
    if set(selected) != {"primary", "reference_only"}:
        raise ValueError("Selected checkpoint binding requires both internal rules")
    for rule, alias in (("primary", "best.pt"), ("reference_only", "best_reference_only.pt")):
        item = selected[rule]
        if (not isinstance(item.get("epoch"), int) or item["epoch"] < 1
                or not np.isfinite(item.get("score", np.nan))
                or item.get("checkpoint_sha256") != files[f"checkpoints/{alias}"]):
            raise ValueError(f"Selected checkpoint binding is invalid: {rule}")
    return {"selected": selected, "files": files,
            "training_acceptance_sha256": file_sha256(accepted_path),
            "selection_sha256": accepted["selection_sha256"],
            "external_data_used_for_selection": False}


def noise_for_queries(keys, route, shape):
    """Reuse the frozen per-key four-draw RNG; no optimization/global RNG state."""
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate evaluation query keys")
    return _noise(list(keys), "evaluation::" + route, shape)


def _bounded_anchor(model, source, query):
    """Native per-case alignment in bounded batches, never across cases."""
    values = []
    for start in range(0, len(query["seq_mask"]), 16):
        source_part = {k: v[start:start+16] for k, v in source.items()}
        query_part = {k: v[start:start+16] for k, v in query.items()}
        values.append(model.source_anchor(source_part, query_part))
    return torch.cat(values)


@torch.no_grad()
def source_physiology_sensitivity(model, source, query, noise, *, permutation):
    """Permute physiology/matching masks only, keeping all input conditions fixed.

    The explicit global permutation is frozen by the caller, not recomputed per
    runtime minibatch. Kernel anchors are rebuilt from the permuted physiology.
    This diagnostic measures dependence, not conversion accuracy.
    """
    indices = torch.as_tensor(permutation, dtype=torch.long, device=source["y"].device)
    n = len(source["y"])
    if tuple(indices.shape) != (n,) or sorted(indices.cpu().tolist()) != list(range(n)):
        raise ValueError("Source physiology permutation must cover every frozen row exactly once")
    changed = dict(source, y=source["y"][indices], y_mask=source["y_mask"][indices])
    if "input_y_mask" in source:
        changed["input_y_mask"] = source["input_y_mask"][indices]
    anchored = not model.cfg.query_only and model.cfg.source_anchor and model.cfg.anchor_input_enabled
    anchor = _bounded_anchor(model, source, query) if anchored else None
    changed_anchor = _bounded_anchor(model, changed, query) if anchored else None
    original = generate_frozen_query(model, source, query, noise, anchor=anchor)
    altered = generate_frozen_query(model, changed, query, noise, anchor=changed_anchor)
    valid = query["seq_mask"][None, ..., None].expand_as(original)
    if not bool(valid.any()):
        raise ValueError("No nonpadding query support for the sensitivity diagnostic")
    return {"permutation": indices.cpu().tolist(),
            "mean_absolute_change": float((original.double() - altered.double()).abs()[valid].mean()),
            "generated_cells_across_draws": int(valid.sum()),
            "query_and_static_fixed": True, "draws": 4,
            "interpretation": "source physiology dependence; not accuracy"}


@torch.no_grad()
def generate_frozen_query(model, source, query, noise, *, anchor=None, draw_index=None,
                          batch_size=32):
    """Generate four common-noise draws without reading query physiology/masks.

    Query support is its nonpadding length, not its target observation pattern.
    Source-conditioned methods still receive genuine source values/masks through
    their native encoder and their separately frozen source anchor.
    """
    condition = {name: query[name] for name in ("load", "phase", "seq_mask", "static", "device")}
    shape = (*condition["seq_mask"].shape, model.channels)
    if tuple(noise.shape) != (4, *shape):
        raise ValueError("Expected four fixed noise draws aligned with the query")
    if draw_index is not None and draw_index not in range(4):
        raise ValueError("A paired draw index must be between zero and three")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("Evaluation batch size must be positive")
    if len(query["seq_mask"]) > batch_size:
        parts = []
        for start in range(0, len(query["seq_mask"]), batch_size):
            stop = start + batch_size
            query_part = {k: v[start:stop] for k, v in query.items()}
            source_part = None if source is None else {k: v[start:stop] for k, v in source.items()}
            parts.append(generate_frozen_query(model, source_part, query_part, noise[:, start:stop],
                anchor=None if anchor is None else anchor[start:stop], draw_index=draw_index,
                batch_size=batch_size))
        return torch.cat(parts, dim=1)
    condition["y_mask"] = condition["seq_mask"][..., None].expand(shape)
    condition["input_y_mask"] = condition["y_mask"]
    if model.cfg.query_only:
        encoded = model.encode(condition, adversarial_alpha=0.)
    else:
        if source is None:
            raise ValueError("Source-conditioned generation needs a source record")
        encoded = model.encode(source, adversarial_alpha=0.)
        if model.cfg.condition_on_device_state:
            condition["source_device_state"] = encoded["device_state"]
        if model.cfg.source_anchor and model.cfg.anchor_input_enabled:
            if anchor is None or tuple(anchor.shape) != shape:
                raise ValueError("Source anchor must be frozen and query-aligned")
            condition["anchor"] = anchor
    samples = []
    selected_noise = noise if draw_index is None else noise[draw_index:draw_index+1]
    for draw in selected_noise:
        prediction = model.generate(encoded["state"], condition, steps=16,
                                    noise=draw.to(condition["load"].device))
        require_finite(prediction[condition["seq_mask"]], "fixed-query generated output")
        samples.append(prediction)
    return torch.stack(samples)


def evaluate_generated_outputs(prediction, target, observed_mask, sequence_mask, stats):
    prediction = torch.as_tensor(prediction).detach().cpu()
    target = torch.as_tensor(target).detach().cpu()
    observed = torch.as_tensor(observed_mask, dtype=torch.bool).cpu()
    sequence = torch.as_tensor(sequence_mask, dtype=torch.bool).cpu()
    if target.shape != prediction.shape or observed.shape != prediction.shape:
        raise ValueError("Prediction/target/observed-mask alignment differs")
    if sequence.shape != prediction.shape[:2]:
        raise ValueError("Sequence mask is not aligned")
    mask = observed & sequence[..., None]
    audit = audit_generated(prediction, sequence, stats, mask, provenance="evaluation_output")
    if not torch.isfinite(target[mask]).all():
        raise ValueError("Nonfinite observed target; cannot shrink the evaluation denominator")
    names = stats.channel_names
    scale = prediction.new_tensor(stats.y_std)
    mean = prediction.new_tensor(stats.y_mean)
    normalized = _channel_metrics(prediction, target, mask, names)
    physical = _channel_metrics(prediction * scale + mean, target * scale + mean, mask, names)
    for result in (normalized, physical):
        for item in result.values():
            if item["n"] == 0:
                item["mae"] = item["rmse"] = None
            elif not np.isfinite([item["mae"], item["rmse"]]).all():
                raise FloatingPointError("Nonfinite supported evaluation metric")
    gas = [normalized[name]["mae"] for name in ("VO2", "VCO2", "VE")]
    return {"normalized": {"channels": normalized,
                           "gas_mae": float(np.mean(gas)) if all(x is not None for x in gas) else None},
            "physical": {"channels": physical}, "numerical_audit": audit,
            "records": int(len(prediction)), "sequence_rows": int(sequence.sum()),
            "observed_cells": mask.sum((0, 1)).tolist()}


@torch.no_grad()
def run_frozen_route(model, source, query, noise, stats, output, *, keys, route,
                     target_kind, anchor=None):
    """Persist common-draw predictions and metrics for one already frozen query.

    This is a route artifact, not full task/study acceptance. In forward routes
    the target may be a source-aligned anchor, never a purported paired patient
    cross-device truth; callers must name that interpretation explicitly.
    """
    if target_kind not in {"observed_self_reconstruction", "observed_source_cycle",
                           "source_aligned_anchor_diagnostic"}:
        raise ValueError("Unregistered route target interpretation")
    if len(keys) != len(query["y"]) or len(set(keys)) != len(keys):
        raise ValueError("Route query keys do not match its frozen members")
    if model.training:
        raise ValueError("Fixed evaluation requires eval mode")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    # Save the actual query/noise/anchor before evaluating outputs. Inference
    # cannot revise membership or target support after inspecting predictions.
    frozen = {"query": {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v
                        for k, v in query.items()},
              "noise": noise.detach().cpu(), "keys": list(keys),
              "anchor": anchor.detach().cpu() if anchor is not None else None}
    torch.save(frozen, root / "frozen_query.pt")
    samples = generate_frozen_query(model, source, query, noise, anchor=anchor).cpu()
    target, observed, sequence = [query[k].detach().cpu() for k in ("y", "y_mask", "seq_mask")]
    draw_audits = [audit_generated(draw, sequence, stats, observed,
                                  provenance=f"{route}_draw_{i}")
                   for i, draw in enumerate(samples)]
    prediction = samples.double().mean(0)
    metrics = evaluate_generated_outputs(prediction, target, observed, sequence, stats)
    np.savez_compressed(root / "predictions.npz", samples=samples.numpy(),
        prediction=prediction.numpy(), target=target.numpy(), observed_mask=observed.numpy(),
        sequence_mask=sequence.numpy(), phase=query["phase"].detach().cpu().numpy(),
        query_keys=np.asarray(keys, dtype=str))
    report = {"status": "route_evaluated_pending_task_acceptance", "route": route,
              "target_kind": target_kind, "draws": 4, "ode_steps": 16,
              "generator_noise_policy": getattr(model, "fixed_noise_policy", "four fixed common-noise draws"),
              "effective_stochastic_draws": getattr(model, "effective_stochastic_draws", 4),
              "metrics": metrics, "draw_audits": draw_audits,
              "files": {name: file_sha256(root / name)
                        for name in ("frozen_query.pt", "predictions.npz")},
              "paired_cross_device_ground_truth": False}
    atomic_json(root / "metrics.json", report)
    return report


@torch.no_grad()
def run_forward_queries(model, cache, stats, distribution_scaling, output, *, route):
    """One prediction set supports both anchor-preservation and reference MMD.

    An anchor difference is not paired conversion accuracy. Reference physiology
    enters only the native unpaired distribution metric, never generation.
    """
    query = dict(cache["query"], y=cache["anchors"], y_mask=cache["anchor_mask"])
    root = Path(output)
    evaluated = run_frozen_route(model, cache["source"], query, cache["noise"], stats,
        root, keys=cache["query_keys"], route=route,
        target_kind="source_aligned_anchor_diagnostic", anchor=cache["anchors"])
    with np.load(root / "predictions.npz", allow_pickle=False) as saved:
        prediction = saved["prediction"].copy()
        phase, sequence = saved["phase"].copy(), saved["sequence_mask"].copy()
    reference = cache["target_reference_y"].cpu().numpy()
    reference_mask = cache["target_observed_mask"].cpu().numpy()
    distribution = distribution_metrics(prediction, reference, reference_mask,
                                        phase, sequence, distribution_scaling)
    # Both metrics above consumed this very prediction file, not two routes
    # with different queries or a source-dependent load rescaling.
    sha = file_sha256(root / "predictions.npz")
    np.savez_compressed(root / "reference_distribution_target.npz", values=reference,
        observed_mask=reference_mask, query_keys=np.asarray(cache["query_keys"], dtype=str),
        reference_record_keys=np.asarray(cache.get("query_record_keys", cache["query_keys"]), dtype=str),
        source_keys=np.asarray(cache["source_keys"], dtype=str), phase=phase, sequence_mask=sequence)
    reference_keys = cache.get("query_record_keys", cache["query_keys"])
    result = {"status": "forward_evaluated_pending_task_acceptance", "route": route,
              "queries": len(prediction), "unique_source_examinations": len(set(cache["source_keys"])),
              "unique_reference_examinations": len(set(reference_keys)),
              "repeated_reference_assignments": len(prediction) - len(set(reference_keys)),
              "case_key_role": cache.get("case_key_role", "reference_examination"),
              "distribution_quota": ("source-weighted assigned reference protocols; secondary diagnostic"
                  if cache.get("case_key_role") == "source_examination"
                  else "one actual reference examination per query; primary reference quota"),
              "source_preservation": evaluated["metrics"],
              "source_preservation_target": "source_aligned_anchor_diagnostic",
              "distribution": distribution, "distribution_scaling": distribution_scaling,
              "shared_prediction_sha256": sha, "distribution_prediction_sha256": sha,
              "reference_target_sha256": file_sha256(root / "reference_distribution_target.npz"),
              "paired_cross_device_ground_truth": False}
    atomic_json(root / "FORWARD_EVALUATED.json", result)
    return result


@torch.no_grad()
def run_cycle_queries(model, cache, stats, forward_directory, output, *, route):
    """Return each saved forward draw to its original observed source query.

    Four paired forward/reverse noise draws are used, not a freshly generated
    forward route. All finite generated cells are available to the reverse
    encoder; the error denominator is only original source observation support.
    """
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    if model.cfg.query_only:
        report = {"status": "not_applicable", "route": route, "metrics": None,
                  "reason": "query-only has no source recovery interpretation"}
        atomic_json(root / "CYCLE_EVALUATED.json", report)
        return report
    forward = Path(forward_directory)
    metadata = json.loads((forward / "FORWARD_EVALUATED.json").read_text())
    sha = file_sha256(forward / "predictions.npz")
    if sha != metadata["shared_prediction_sha256"]:
        raise ValueError("Saved forward prediction binding changed")
    with np.load(forward / "predictions.npz", allow_pickle=False) as saved:
        samples = torch.from_numpy(saved["samples"].copy())
        if saved["query_keys"].tolist() != cache["query_keys"]:
            raise ValueError("Cycle forward members differ from frozen query members")
    source, query = cache["source"], cache["query"]
    noise = noise_for_queries(cache["query_keys"], route, tuple(source["y"].shape[1:]))
    cycle_samples = []
    for i, values in enumerate(samples):
        values = values.to(query["load"].device)
        generated = dict(query, y=values,
            y_mask=query["seq_mask"][..., None].expand_as(values))
        generated["input_y_mask"] = generated["y_mask"]
        anchor = _bounded_anchor(model, generated, source) if (
            model.cfg.source_anchor and model.cfg.anchor_input_enabled) else None
        # Pair draw i with reverse draw i; do not perform a 4x4 resampling.
        cycle_samples.append(generate_frozen_query(model, generated, source, noise,
                                                   anchor=anchor, draw_index=i)[0])
    samples = torch.stack(cycle_samples).cpu()
    sequence, observed = source["seq_mask"].cpu(), source["y_mask"].cpu()
    audits = [audit_generated(draw, sequence, stats, observed, provenance=f"{route}_draw_{i}")
              for i, draw in enumerate(samples)]
    prediction = samples.double().mean(0)
    metrics = evaluate_generated_outputs(prediction, source["y"], observed, sequence, stats)
    np.savez_compressed(root / "predictions.npz", samples=samples.numpy(), prediction=prediction.numpy(),
        target=source["y"].cpu().numpy(), observed_mask=observed.numpy(), sequence_mask=sequence.numpy(),
        phase=source["phase"].cpu().numpy(), query_keys=np.asarray(cache["query_keys"], dtype=str),
        source_keys=np.asarray(cache["source_keys"], dtype=str))
    torch.save(noise, root / "reverse_noise.pt")
    report = {"status": "cycle_evaluated_pending_task_acceptance", "route": route,
              "metrics": metrics, "draw_audits": audits, "draws": 4, "ode_steps": 16,
              "forward_prediction_sha256": sha,
              "prediction_sha256": file_sha256(root / "predictions.npz"),
              "reverse_noise_sha256": file_sha256(root / "reverse_noise.pt"),
              "paired_cross_device_ground_truth": False}
    atomic_json(root / "CYCLE_EVALUATED.json", report)
    return report
