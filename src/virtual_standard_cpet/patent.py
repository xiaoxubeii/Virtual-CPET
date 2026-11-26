"""Patent deployment contract. Historical experiment paths remain explicit."""
from __future__ import annotations

import hashlib
import json
import pickle
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from .data import CPETRecords, DEVICE_TO_INDEX, _as_float, _h5_take, _select_metadata_rows


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=4)
def derivative_contract(path):
    path = Path(path).resolve()
    manifest = json.loads((path.parent / "DERIVATIVE_MANIFEST.json").read_text())
    if manifest.get("status") != "verified_internal_derivative":
        raise ValueError("Input is not a verified Standard derivative")
    if file_hash(path) != manifest["artifacts"]["dataset.h5"]:
        raise ValueError("Dataset checksum differs from its derivative manifest")
    release = Path(manifest["recipe"]["source"]["release_dir"])
    if not release.is_absolute():
        candidates = [parent / release for parent in path.parents if (parent / release / "VERSION.json").exists()]
        if len(candidates) != 1:
            raise ValueError("Cannot locate the pinned source release relative to the derivative")
        release = candidates[0]
    if file_hash(release / "VERSION.json") != manifest["recipe"]["source"]["version_manifest_sha256"]:
        raise ValueError("Source release manifest checksum mismatch")
    version = json.loads((release / "VERSION.json").read_text())["dataset_version"]
    version = manifest.get("preprocessing_version", version)
    return release, version


@lru_cache(maxsize=8)
def source_flags(release, centre):
    # These are trusted, frozen local producer artifacts, never uploaded pickles.
    with h5py.File(Path(release) / "processed/processed_institutes.h5") as source:
        frame = pickle.loads(source[f"institutes/{centre}/features"][:].tobytes())
    with h5py.File(Path(release) / "processed/value_origin_masks.h5") as masks:
        group = masks[centre]
        digest = hashlib.sha256()
        for exam, time in zip(frame.Examination_ID, frame.Time):
            digest.update(f"{exam}\0{time}\n".encode())
        if digest.hexdigest() != group.attrs["row_key_sha256"]:
            raise ValueError("Producer mask row identity mismatch")
        columns = json.loads(group.attrs["columns_json"])
        flags = pd.DataFrame(group["source_supported"][:], columns=columns)
        flags["transition"] = group["phase_transition_in_window"][:]
        flags["empty"] = group["empty_source_window"][:]
    flags.index = pd.MultiIndex.from_arrays([frame.Examination_ID.astype(str), pd.to_numeric(frame.Time)])
    if not flags.index.is_unique:
        raise ValueError("Source grid endpoints must be unique")
    return flags


def filter_patent_records(records):
    if records.admission_stats is None:
        raise ValueError("Patent admission requires pre-truncation observation counts")
    accepted, rejected = [], []
    for i in range(len(records)):
        static = records.static[i]
        reason = None
        if records.device[i] not in DEVICE_TO_INDEX.values():
            reason = "unknown_device"
        elif not np.isfinite(static).all() or static[0] not in (0, 1) or np.any(static[1:] <= 0):
            reason = "missing_or_invalid_static"
        else:
            mask = records.y_mask[i]
            counts = records.admission_stats
            length = counts["grid_positions"][i]
            observed = counts["channel_observations"][i, :4]
            stages = counts["phase_observations"][i, :4]
            if length <= 0 or np.any(observed < 20) or np.any(observed < 0.5 * length):
                reason = "insufficient_channel_coverage"
            elif counts["load_observations"][i] < 0.5 * length:
                reason = "insufficient_load_coverage"
            elif np.any(stages < np.array([3, 12, 3])):
                reason = "insufficient_stage_coverage"
            elif np.any(mask[:, :4].sum(axis=0) < 20):
                reason = "insufficient_retained_observations"
            elif any(np.any(mask[records.phase[i] == phase, :4].sum(axis=0) < minimum)
                     for phase, minimum in enumerate((3, 12, 3))):
                reason = "insufficient_retained_stage_coverage"
        if reason:
            rejected.append({"exam_id": str(records.exam_ids[i]), "reason": reason})
        else:
            accepted.append(i)
    return records.subset(accepted), rejected


def load_patent_split(path, split, cfg, max_records=None):
    path = Path(path).resolve()
    release, version = derivative_contract(str(path))
    with h5py.File(path) as handle:
        group = handle[f"splits/{split}"]
        features, metadata = group["features"], group["metadata_table"]
        validity = group["validity_masks/features"]
        provenance = group.get("provenance_masks/features")
        meta_idx, meta = _select_metadata_rows(metadata, max_records, cfg.seed)
        if cfg.template_exam_id:
            selected_template = np.flatnonzero(meta["Examination_ID"].astype(str) == cfg.template_exam_id)
            meta_idx = np.unique(np.r_[meta_idx, selected_template])
        ids = meta["Examination_ID"][meta_idx].astype(str)
        if len(np.unique(ids)) != len(ids):
            raise ValueError("Duplicate examination metadata would duplicate training statistics")
        centre_names = meta["Institute_Name"][meta_idx].astype(str)
        names = meta["Source_Device"][meta_idx].astype(str)
        device = np.asarray([DEVICE_TO_INDEX.get(cfg.device_aliases.get(v, v), -1) for v in names])
        static = np.column_stack([_as_float(meta[name][meta_idx]) for name in cfg.static_columns])
        # The released dictionary explicitly defines Gender: male=1, female=0.
        centres = sorted(set(centre_names))
        row_ids = features["Examination_ID"].asstr()[:].astype(str)
        rows = np.flatnonzero(np.isin(row_ids, ids))
        times = _as_float(_h5_take(features["Time"], rows))
        row_ids = row_ids[rows]
        order = np.lexsort((times, row_ids))
        rows, times, row_ids = rows[order], times[order], row_ids[order]
        values = {name: _as_float(_h5_take(features[name], rows)) for name in [*cfg.channels, cfg.load_column, cfg.phase_column]}
        valid = {name: _h5_take(validity[name], rows).astype(bool) & np.isfinite(values[name]) for name in values}
        time_valid = _h5_take(validity["Time"], rows).astype(bool) & np.isfinite(times)
        inline_flags = None if provenance is None else {
            name: _h5_take(provenance[name], rows).astype(bool) for name in provenance
        }
        n, length, channels = len(ids), cfg.max_steps, len(cfg.channels)
        y = np.zeros((n, length, channels), np.float32)
        raw_y = np.zeros_like(y, bool)
        raw_seq = np.zeros((n, length), bool)
        net = np.zeros_like(raw_seq)
        raw_load_mask = np.zeros_like(raw_seq)
        raw_phase_mask = np.zeros_like(raw_seq)
        transition = np.zeros_like(raw_seq)
        load = np.zeros((n, length, 1), np.float32)
        phase = np.zeros((n, length), np.int64)
        actual = np.zeros((n, length), np.float32)
        origins = np.zeros(n, np.float32)
        admission = dict(grid_positions=np.zeros(n, np.int64),
                         channel_observations=np.zeros((n, channels), np.int64),
                         load_observations=np.zeros(n, np.int64),
                         phase_observations=np.zeros((n, channels, 3), np.int64))
        unique, starts = np.unique(row_ids, return_index=True)
        ranges = dict(zip(unique, zip(starts, np.r_[starts[1:], len(row_ids)])))
        for i, exam in enumerate(ids):
            if exam not in ranges:
                continue
            a, b = ranges[exam]
            selected = np.arange(a, b)[time_valid[a:b]]
            if not len(selected):
                continue
            ts = times[selected]
            if np.any(ts < 0) or np.any(np.abs(ts / 10 - np.rint(ts / 10)) > 1e-6):
                raise ValueError("Derivative contains off-grid timestamps")
            origin = ts.min()
            slots = np.rint((ts - origin) / 10).astype(int)
            if len(np.unique(slots)) != len(slots):
                raise ValueError("Duplicate grid endpoints cannot be overwritten")
            full_flags = (pd.DataFrame({name: values_[selected] for name, values_ in inline_flags.items()})
                          if inline_flags is not None else source_flags(str(release), centre_names[i]).reindex(
                              pd.MultiIndex.from_arrays([np.repeat(exam, len(ts)), ts])))
            if full_flags.isna().any().any():
                raise ValueError("Derivative rows cannot be mapped to producer masks")
            full_phase = values[cfg.phase_column][selected]
            phase_observed = (valid[cfg.phase_column][selected] & np.isin(full_phase, [0, 1, 2])
                              & full_flags["Load_Phase"].to_numpy(bool))
            admission["grid_positions"][i] = int(slots.max()) + 1
            admission["load_observations"][i] = np.sum(
                valid[cfg.load_column][selected] & full_flags["Power_Load"].to_numpy(bool))
            for k, name in enumerate(cfg.channels):
                observed = valid[name][selected].copy()
                if name in full_flags:
                    observed &= full_flags[name].to_numpy(bool)
                admission["channel_observations"][i, k] = observed.sum()
                for stage in range(3):
                    admission["phase_observations"][i, k, stage] = np.sum(
                        observed & phase_observed & (full_phase == stage))
            keep = slots < length
            selected, ts, slots = selected[keep], ts[keep], slots[keep]
            if len(np.unique(slots)) != len(slots):
                raise ValueError("Duplicate grid endpoints cannot be overwritten")
            origins[i] = origin
            actual[i] = origin + np.arange(length) * 10
            flags = full_flags.iloc[np.flatnonzero(keep)]
            if flags.isna().any().any():
                raise ValueError("Derivative rows cannot be mapped to producer masks")
            raw_seq[i, slots] = ~flags["empty"].to_numpy(bool)
            transition[i, slots] = flags["transition"].to_numpy(bool)
            p = values[cfg.phase_column][selected]
            phase_ok = valid[cfg.phase_column][selected] & np.isin(p, [0, 1, 2]) & flags["Load_Phase"].to_numpy(bool)
            phase[i, slots] = np.where(phase_ok, p, 0).astype(int)
            raw_phase_mask[i, slots] = phase_ok
            load_ok = valid[cfg.load_column][selected] & flags["Power_Load"].to_numpy(bool)
            load[i, slots, 0] = np.where(load_ok, values[cfg.load_column][selected], 0)
            raw_load_mask[i, slots] = load_ok
            net[i, slots] = raw_seq[i, slots] & phase_ok & load_ok & ~transition[i, slots]
            for k, name in enumerate(cfg.channels):
                observed = valid[name][selected]
                if name in flags:
                    observed &= flags[name].to_numpy(bool)
                raw_y[i, slots, k] = observed
                y[i, slots, k] = np.where(observed, values[name][selected], 0)
    records = CPETRecords(ids, y, raw_y & net[:, :, None], load, phase, net, static, device,
                          np.asarray([centres.index(v) for v in centre_names]), origins, list(cfg.channels), centres,
                          actual, raw_seq, raw_y, transition, version, raw_load_mask, raw_phase_mask,
                          admission_stats=admission)
    records, rejected = filter_patent_records(records)
    # No changes to the producer artifact. Audit details travel separately.
    records.rejections = rejected
    return records


def template_hash(query):
    return hashlib.sha256(json.dumps({k: v for k, v in query.items() if k != "sha256"}, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate_template(query, stats):
    if template_hash(query) != query.get("sha256") or query["preprocessing_version"] != stats.preprocessing_version:
        raise ValueError("Frozen template checksum or preprocessing version mismatch")
    if query["normalization"] != {k: getattr(stats, k) for k in ("y_mean", "y_std", "load_mean", "load_std", "static_mean", "static_std")}:
        raise ValueError("Template normalization binding mismatch")


def freeze_template(records, stats, exam_id):
    if not exam_id:
        raise ValueError("Select template_exam_id manually from the admitted training reference pool")
    candidates = np.flatnonzero((records.exam_ids == exam_id) & (records.device == 0))
    if len(candidates) != 1 or records.time_seconds is None:
        raise ValueError("Template must be one unique admitted training COSMED examination")
    i = int(candidates[0])
    raw = records.raw_seq_mask[i]
    net = records.seq_mask[i]
    # Complete original protocol states except declared transition windows.
    if np.any(raw & ~net & ~records.phase_transition[i]):
        raise ValueError("Template has unknown phase or unsupported load")
    if records.raw_load_mask is not None and np.any(raw & ~(records.raw_load_mask[i] & records.raw_phase_mask[i])):
        raise ValueError("Template protocol states must be complete even at transition windows")
    phase = records.phase[i]
    if any(not np.any(net & (phase == p)) for p in range(3)):
        raise ValueError("Template must contain all three usable stages")
    exercise = records.load[i, net & (phase == 1), 0]
    if np.any(np.diff(exercise) < 0) or not np.any(np.diff(exercise) > 0):
        raise ValueError("Template is not a progressive cycle workload protocol")
    query = dict(schema="virtual_cpet_frozen_query_v1", source_exam_id=exam_id,
                 preprocessing_version=records.preprocessing_version, device=0, load_unit="W", time_unit="s",
                 load_w=records.load[i, :, 0].tolist(), phase=phase.tolist(), raw_mask=raw.tolist(),
                 net_mask=net.tolist(), transition=records.phase_transition[i].tolist(),
                 time_seconds=records.time_seconds[i].tolist(),
                 normalization={k: getattr(stats, k) for k in ("y_mean", "y_std", "load_mean", "load_std", "static_mean", "static_std")})
    query["sha256"] = template_hash(query)
    stats.standard_query = query
    return query


def query_support_mask(source, target):
    """Same-phase, per-channel closed workload range; no gap interpolation."""
    output = torch.zeros_like(target["y_mask"], dtype=torch.bool)
    for phase in range(3):
        source_stage = source["seq_mask"] & source["phase"].eq(phase)
        observed = source["y_mask"] & source_stage[:, :, None] & torch.isfinite(source["y"])
        loads = source["load"].expand_as(source["y"])
        observed &= torch.isfinite(loads)
        low = loads.masked_fill(~observed, float("inf")).amin(dim=1)
        high = loads.masked_fill(~observed, -float("inf")).amax(dim=1)
        requested = target["load"].expand_as(output)
        output |= (target["seq_mask"] & target["phase"].eq(phase))[:, :, None] & observed.any(dim=1)[:, None, :] & (requested >= low[:, None, :]) & (requested <= high[:, None, :]) & torch.isfinite(requested)
    return output


def generator_condition(source, target):
    """Keep endpoint observation masks for supervision; derive input support."""
    condition = dict(target)
    condition["input_y_mask"] = query_support_mask(source, target)
    return condition


def standard_condition(source, records, stats, indices):
    from .data import make_standard_query
    load, phase, mask = make_standard_query(records, stats, indices, source["y"].shape[1])
    device = source["y"].device
    condition = dict(load=load.to(device), phase=phase.to(device), seq_mask=mask.to(device),
                     y_mask=mask[:, :, None].expand(-1, -1, source["y"].shape[2]).to(device),
                     static=source["static"], device=torch.zeros_like(source["device"]))
    if stats.standard_query:
        times = torch.tensor(stats.standard_query["time_seconds"], device=device, dtype=source["y"].dtype)
        condition["time_seconds"] = times[None].expand(len(load), -1)
        condition = generator_condition(source, condition)
        condition["y_mask"] = condition["input_y_mask"]
    return condition


@torch.no_grad()
def generate_standardized(model, source, condition, seeds=(20260909, 20260910, 20260911, 20260912)):
    """Reject unsupported requests; generate extrapolation but exclude it from use."""
    if model.training or model.cfg.generator_mode != "direct_tcn" or not seeds:
        raise ValueError("Deployment requires eval mode, single-pass generation, and at least one registered seed")
    support = query_support_mask(source, condition)
    accepted = support[:, :, :4].any(dim=1).all(dim=1)
    indices = torch.nonzero(accepted, as_tuple=False).flatten()
    result = torch.full_like(condition["y_mask"], float("nan"), dtype=source["y"].dtype)
    paths = []
    if len(indices):
        subset = lambda batch: {k: v[indices] for k, v in batch.items() if isinstance(v, torch.Tensor)}
        src, query = subset(source), subset(condition)
        query["y_mask"] = support[indices]
        query["input_y_mask"] = support[indices]
        query["anchor"] = model.source_anchor(src, query)
        state = model.encode(src, adversarial_alpha=0)["state"]
        for seed in seeds:
            rng = torch.Generator(device=state.device).manual_seed(seed)
            noise = torch.randn(query["anchor"].shape, generator=rng, device=state.device)
            sample = model.generate(state, query, noise=noise)
            paths.append(sample)
        result[indices] = torch.stack(paths).mean(dim=0)
    output_mask = support & torch.isfinite(result) & accepted[:, None, None]
    return dict(curve=result, support_mask=support, output_mask=output_mask, accepted=accepted,
                extrapolation_mask=condition["seq_mask"][:, :, None] & ~support & torch.isfinite(result),
                accepted_indices=indices, paths=paths)
