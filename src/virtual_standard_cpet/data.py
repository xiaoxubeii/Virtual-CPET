from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .config import DataConfig


DEVICE_TO_INDEX = {"COSMED": 0, "Ganshorn": 1, "Jaeger": 2}
INDEX_TO_DEVICE = {value: key for key, value in DEVICE_TO_INDEX.items()}


@dataclass
class NormalizationStats:
    y_mean: list[float]
    y_std: list[float]
    load_mean: float
    load_std: float
    static_mean: list[float]
    static_std: list[float]
    target_load_p95: float
    # Frozen training-only robust scale for the ODE curve loss; absent in legacy runs.
    cycle_y_scale: list[float] | None = None
    standard_query: dict | None = None
    trained_device_ids: list[int] | None = None
    preprocessing_version: str | None = None
    channel_names: list[str] | None = None

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "NormalizationStats":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class CPETRecords:
    exam_ids: np.ndarray
    y: np.ndarray
    y_mask: np.ndarray
    load: np.ndarray
    phase: np.ndarray
    seq_mask: np.ndarray
    static: np.ndarray
    device: np.ndarray
    center: np.ndarray
    time_origin: np.ndarray
    channels: list[str]
    centers: list[str]
    time_seconds: np.ndarray | None = None
    raw_seq_mask: np.ndarray | None = None
    raw_y_mask: np.ndarray | None = None
    phase_transition: np.ndarray | None = None
    preprocessing_version: str | None = None
    raw_load_mask: np.ndarray | None = None
    raw_phase_mask: np.ndarray | None = None
    rejections: list[dict] | None = None
    admission_stats: dict[str, np.ndarray] | None = None

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def subset(self, indices: np.ndarray | list[int]) -> "CPETRecords":
        idx = np.asarray(indices, dtype=np.int64)
        return CPETRecords(
            exam_ids=self.exam_ids[idx],
            y=self.y[idx],
            y_mask=self.y_mask[idx],
            load=self.load[idx],
            phase=self.phase[idx],
            seq_mask=self.seq_mask[idx],
            static=self.static[idx],
            device=self.device[idx],
            center=self.center[idx],
            time_origin=self.time_origin[idx],
            channels=self.channels,
            centers=self.centers,
            time_seconds=None if self.time_seconds is None else self.time_seconds[idx],
            raw_seq_mask=None if self.raw_seq_mask is None else self.raw_seq_mask[idx],
            raw_y_mask=None if self.raw_y_mask is None else self.raw_y_mask[idx],
            phase_transition=None if self.phase_transition is None else self.phase_transition[idx],
            preprocessing_version=self.preprocessing_version,
            raw_load_mask=None if self.raw_load_mask is None else self.raw_load_mask[idx],
            raw_phase_mask=None if self.raw_phase_mask is None else self.raw_phase_mask[idx],
            admission_stats=None if self.admission_stats is None else {
                key: value[idx] for key, value in self.admission_stats.items()
            },
            rejections=self.rejections,
        )

    def reference_indices(self, standard_device: str = "COSMED") -> np.ndarray:
        return np.flatnonzero(self.device == DEVICE_TO_INDEX[standard_device])

    def source_indices(self, standard_device: str = "COSMED") -> np.ndarray:
        return np.flatnonzero(self.device != DEVICE_TO_INDEX[standard_device])


def _as_float(values: np.ndarray) -> np.ndarray:
    if values.dtype.kind in "OUS":
        result = np.full(values.shape, np.nan, dtype=np.float32)
        for i, value in enumerate(values.astype(str)):
            try:
                result[i] = float(value.strip())
            except (ValueError, TypeError):
                pass
        return result
    return values.astype(np.float32, copy=False)


def _valid_channel_mask(name: str, values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    if name in {"VO2", "VCO2", "VE"}:
        upper = {"VO2": 7000.0, "VCO2": 7000.0, "VE": 350.0}[name]
        return finite & (values > 0.0) & (values <= upper)
    if name == "HR":
        return finite & (values >= 20.0) & (values <= 250.0)
    if name == "SpO2":
        # The current H5 uses 50 as a missing-value floor for many records.
        return finite & (values > 50.0) & (values <= 100.0)
    return finite


def _h5_take(dataset: h5py.Dataset, indices: np.ndarray) -> np.ndarray:
    """Read arbitrary unique rows while satisfying h5py's sorted-index contract."""
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size == 0:
        return dataset[indices]
    # Sparse full-record sampling can turn h5py fancy reads into quadratic
    # selection work. A bounded contiguous read is exact and much cheaper.
    lo, hi = int(indices.min()), int(indices.max()) + 1
    span = hi - lo
    if dataset.ndim == 1 and (span <= 4 * len(indices)
                             or span * max(64, dataset.dtype.itemsize) <= 64 * 1024**2):
        return dataset[lo:hi][indices - lo]
    order = np.argsort(indices)
    sorted_values = dataset[indices[order]]
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    return sorted_values[inverse]


def _select_metadata_rows(
    metadata_group: h5py.Group,
    max_records: int | None,
    seed: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    exam_ids = metadata_group["Examination_ID"].asstr()[...]
    fields: dict[str, np.ndarray] = {}
    for name, dataset in metadata_group.items():
        if dataset.dtype.kind in "OUS":
            fields[name] = dataset.asstr()[...]
        else:
            fields[name] = dataset[...]
    indices = np.arange(len(exam_ids), dtype=np.int64)
    if max_records is not None and max_records < len(indices):
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(indices, size=max_records, replace=False))
    return indices, fields


def load_h5_split(
    path: str | Path,
    split: str,
    cfg: DataConfig,
    max_records: int | None = None,
) -> CPETRecords:
    if cfg.patent_contract:
        from .patent import load_patent_split
        return load_patent_split(path, split, cfg, max_records)
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with h5py.File(path, "r") as handle:
        if "splits" not in handle or split not in handle["splits"]:
            raise KeyError(f"{path} does not contain split {split!r}")
        group = handle["splits"][split]
        features = group["features"]
        metadata = group["metadata_table"]
        published_masks = group.get("validity_masks/features")
        grid_masks = group.get("validity_masks/grid")
        missing = [
            name
            for name in ["Time", cfg.load_column, cfg.phase_column, *cfg.channels]
            if name not in features
        ]
        if missing:
            raise ValueError(f"{path}:{split} missing features: {missing}")
        meta_idx, meta = _select_metadata_rows(metadata, max_records, cfg.seed)
        selected_ids = meta["Examination_ID"][meta_idx].astype(str)
        selected_set = set(selected_ids.tolist())

        row_ids = features["Examination_ID"].asstr()[...].astype(str)
        row_keep = np.fromiter((item in selected_set for item in row_ids), dtype=bool)
        row_idx = np.flatnonzero(row_keep)
        times = _as_float(features["Time"][row_idx])
        kept_ids = row_ids[row_idx]
        order = np.lexsort((times, kept_ids))
        row_idx = row_idx[order]
        kept_ids = kept_ids[order]
        times = times[order]
        time_validity = (
            _h5_take(published_masks["Time"], row_idx).astype(bool)
            if published_masks is not None and "Time" in published_masks
            else np.isfinite(times)
        )

        unique_ids, starts = np.unique(kept_ids, return_index=True)
        ends = np.r_[starts[1:], len(kept_ids)]
        row_ranges = {exam_id: (int(a), int(b)) for exam_id, a, b in zip(unique_ids, starts, ends)}

        n = len(selected_ids)
        tmax = cfg.max_steps
        k = len(cfg.channels)
        y = np.zeros((n, tmax, k), dtype=np.float32)
        y_mask = np.zeros((n, tmax, k), dtype=bool)
        load = np.zeros((n, tmax, 1), dtype=np.float32)
        phase = np.zeros((n, tmax), dtype=np.int64)
        seq_mask = np.zeros((n, tmax), dtype=bool)
        raw_seq_mask = np.zeros_like(seq_mask) if published_masks is not None else None
        raw_load_mask = np.zeros_like(seq_mask) if published_masks is not None else None
        raw_phase_mask = np.zeros_like(seq_mask) if published_masks is not None else None
        phase_transition = np.zeros_like(seq_mask) if grid_masks is not None else None
        time_origin = np.zeros(n, dtype=np.float32)

        channel_rows = {
            name: _as_float(_h5_take(features[name], row_idx)) for name in cfg.channels
        }
        load_rows = _as_float(_h5_take(features[cfg.load_column], row_idx))
        phase_rows = _as_float(_h5_take(features[cfg.phase_column], row_idx))
        channel_validity = {
            name: _h5_take(published_masks[name], row_idx).astype(bool)
            if published_masks is not None and name in published_masks
            else _valid_channel_mask(name, channel_rows[name])
            for name in cfg.channels
        }
        load_validity = (
            _h5_take(published_masks[cfg.load_column], row_idx).astype(bool)
            if published_masks is not None and cfg.load_column in published_masks
            else np.isfinite(load_rows)
        )
        phase_validity = (
            _h5_take(published_masks[cfg.phase_column], row_idx).astype(bool)
            if published_masks is not None and cfg.phase_column in published_masks
            else np.isfinite(phase_rows)
        )
        protocol_validity = (load_validity & np.isfinite(load_rows) & phase_validity
                             & np.isin(phase_rows, [0, 1, 2]))
        row_present = np.ones(len(row_idx), dtype=bool)
        transition_rows = np.zeros(len(row_idx), dtype=bool)
        if grid_masks is not None:
            if "empty_source_window" in grid_masks:
                row_present = ~_h5_take(grid_masks["empty_source_window"], row_idx).astype(bool)
                transition_rows = _h5_take(grid_masks["phase_transition_in_window"], row_idx).astype(bool)
            elif {"no_supported_core_observation", "phase_transition_between_endpoints"} <= set(grid_masks):
                # Registered Standard has no interpolation, but does not expose
                # raw-window transition evidence. Do not invent such evidence.
                # Its finite workload/phase masks already reject empty queries.
                # Transition placeholders are unused by the non-patent model.
                pass
            else:
                raise ValueError(f"{path}:{split} unknown grid-mask provenance")
            declared = _h5_take(grid_masks["model_condition_supported"], row_idx).astype(bool)
            if not np.array_equal(declared, row_present & protocol_validity):
                raise ValueError(f"{path}:{split} protocol-support mask disagrees with load/phase")

        for out_i, exam_id in enumerate(selected_ids):
            if exam_id not in row_ranges:
                continue
            a, b = row_ranges[exam_id]
            exam_times = times[a:b]
            finite_time = np.isfinite(exam_times) & time_validity[a:b]
            if not finite_time.any():
                continue
            origin = float(np.nanmin(exam_times[finite_time]))
            time_origin[out_i] = origin
            slots = np.rint((exam_times - origin) / cfg.time_grid_seconds).astype(np.int64)
            valid_slots = finite_time & (slots >= 0) & (slots < tmax)
            for local_i in np.flatnonzero(valid_slots):
                slot = int(slots[local_i])
                source_i = a + int(local_i)
                # Missing protocol values are not genuine zero-load/rest inputs.
                # Preserve legacy behavior only for files without producer masks.
                seq_mask[out_i, slot] = bool(row_present[source_i] and protocol_validity[source_i]) if published_masks is not None else True
                if raw_seq_mask is not None:
                    raw_seq_mask[out_i, slot] = row_present[source_i]
                    raw_load_mask[out_i, slot] = load_validity[source_i] and np.isfinite(load_rows[source_i])
                    raw_phase_mask[out_i, slot] = phase_validity[source_i] and np.isin(phase_rows[source_i], [0, 1, 2])
                if phase_transition is not None:
                    phase_transition[out_i, slot] = transition_rows[source_i]
                raw_load = load_rows[source_i]
                if load_validity[source_i] and np.isfinite(raw_load):
                    # Published v5 derivatives already provide the observation
                    # state. Do not clamp a genuine protocol measurement here;
                    # retain legacy clipping only for older files without those
                    # producer masks.
                    load[out_i, slot, 0] = float(
                        raw_load if published_masks is not None else np.clip(raw_load, 0.0, 1000.0)
                    )
                raw_phase = phase_rows[source_i]
                if phase_validity[source_i] and np.isfinite(raw_phase):
                    phase[out_i, slot] = int(np.clip(round(float(raw_phase)), 0, 2))
                for channel_i, name in enumerate(cfg.channels):
                    value = channel_rows[name][source_i]
                    if channel_validity[name][source_i] and np.isfinite(value):
                        y[out_i, slot, channel_i] = float(value)
                        y_mask[out_i, slot, channel_i] = True

        centers = sorted(set(meta["Institute_Name"][meta_idx].astype(str).tolist()))
        center_to_index = {name: i for i, name in enumerate(centers)}
        device_names = meta["Source_Device"][meta_idx].astype(str)
        device = np.asarray(
            [DEVICE_TO_INDEX.get(name, 3) for name in device_names], dtype=np.int64
        )
        center = np.asarray(
            [center_to_index[name] for name in meta["Institute_Name"][meta_idx].astype(str)],
            dtype=np.int64,
        )
        static = np.column_stack(
            [_as_float(meta[name][meta_idx]) for name in cfg.static_columns]
        ).astype(np.float32)
        raw_y_mask = y_mask.copy() if published_masks is not None else None
        if published_masks is not None:
            y_mask &= seq_mask[:, :, None]
        return CPETRecords(
            exam_ids=selected_ids,
            y=y,
            y_mask=y_mask,
            load=load,
            phase=phase,
            seq_mask=seq_mask,
            static=static,
            device=device,
            center=center,
            time_origin=time_origin,
            channels=list(cfg.channels),
            centers=centers,
            raw_seq_mask=raw_seq_mask,
            raw_y_mask=raw_y_mask,
            raw_load_mask=raw_load_mask,
            raw_phase_mask=raw_phase_mask,
            phase_transition=phase_transition,
        )


def concatenate_records(*parts: CPETRecords) -> CPETRecords:
    if not parts:
        raise ValueError("At least one record collection is required")
    channels = parts[0].channels
    if any(part.channels != channels for part in parts):
        raise ValueError("Cannot concatenate records with different channels")
    all_centers = sorted({center for part in parts for center in part.centers})
    center_to_index = {name: i for i, name in enumerate(all_centers)}
    remapped_centers = []
    for part in parts:
        remapped_centers.append(
            np.asarray([center_to_index[part.centers[int(i)]] for i in part.center], dtype=np.int64)
        )
    return CPETRecords(
        exam_ids=np.concatenate([part.exam_ids for part in parts]),
        y=np.concatenate([part.y for part in parts]),
        y_mask=np.concatenate([part.y_mask for part in parts]),
        load=np.concatenate([part.load for part in parts]),
        phase=np.concatenate([part.phase for part in parts]),
        seq_mask=np.concatenate([part.seq_mask for part in parts]),
        static=np.concatenate([part.static for part in parts]),
        device=np.concatenate([part.device for part in parts]),
        center=np.concatenate(remapped_centers),
        time_origin=np.concatenate([part.time_origin for part in parts]),
        channels=channels,
        centers=all_centers,
        time_seconds=None if parts[0].time_seconds is None else np.concatenate([p.time_seconds for p in parts]),
        raw_seq_mask=None if parts[0].raw_seq_mask is None else np.concatenate([p.raw_seq_mask for p in parts]),
        raw_y_mask=None if parts[0].raw_y_mask is None else np.concatenate([p.raw_y_mask for p in parts]),
        phase_transition=None if parts[0].phase_transition is None else np.concatenate([p.phase_transition for p in parts]),
        preprocessing_version=parts[0].preprocessing_version,
        raw_load_mask=None if parts[0].raw_load_mask is None else np.concatenate([p.raw_load_mask for p in parts]),
        raw_phase_mask=None if parts[0].raw_phase_mask is None else np.concatenate([p.raw_phase_mask for p in parts]),
        rejections=[r for p in parts for r in (p.rejections or [])],
        admission_stats=None if parts[0].admission_stats is None else {
            key: np.concatenate([p.admission_stats[key] for p in parts])
            for key in parts[0].admission_stats
        },
    )


def examination_keys(records: CPETRecords) -> np.ndarray:
    """Return explicit examination IDs; do not infer patient or trace identity."""
    return records.exam_ids.astype(str)


def load_study_splits(
    cfg: DataConfig,
) -> tuple[CPETRecords, CPETRecords, CPETRecords, dict[str, int | str]]:
    original_train = load_h5_split(
        cfg.internal_h5, "train", cfg,
        None if cfg.max_train_records is None else cfg.max_train_records,
    )
    original_val = load_h5_split(
        cfg.internal_h5, "val", cfg,
        None if cfg.max_val_records is None else cfg.max_val_records,
    )
    # The producer owns membership. Model seeds never repartition or silently
    # remove records; unreliable patient identifiers are not consulted.
    train, validation = original_train, original_val
    external = (original_val.subset([]) if cfg.internal_only else
                load_h5_split(cfg.external_h5, "test", cfg, cfg.max_external_records))
    partitions = {"train": train, "validation": validation, "external": external}
    ids = {name: set(examination_keys(records)) for name, records in partitions.items()}
    for name, records in partitions.items():
        if len(ids[name]) != len(records):
            raise ValueError(f"Duplicate Examination_ID within {name}")
    for left, right in (("train", "validation"), ("train", "external"), ("validation", "external")):
        if ids[left] & ids[right]:
            raise ValueError(f"Examination identity overlap between {left} and {right}")
    info = {
        "original_train_records": len(original_train),
        "original_validation_records": len(original_val),
        "derived_train_records": len(train),
        "derived_validation_records": len(validation),
        "split_strategy": "preserved_upstream_examination_split",
        "isolation_scope": "examination; no patient identity guarantee",
    }
    return train, validation, external, info


def compute_normalization(
    records: CPETRecords,
    standard_device: str = "COSMED",
) -> NormalizationStats:
    reference = records.reference_indices(standard_device)
    if len(reference) == 0:
        raise ValueError(f"No {standard_device} records were found")
    y_mean: list[float] = []
    y_std: list[float] = []
    cycle_y_scale: list[float] = []
    for channel_i in range(records.y.shape[-1]):
        values = records.y[:, :, channel_i][records.y_mask[:, :, channel_i]]
        if values.size == 0:
            raise ValueError(f"Channel {records.channels[channel_i]} has no valid values")
        y_mean.append(float(np.mean(values)))
        y_std.append(float(max(np.std(values), 1.0e-6)))
        q25, q75 = np.percentile(values, [25, 75])
        # A zero IQR (common for nearly constant SpO2) uses the frozen std.
        robust_scale = float((q75 - q25) / 1.349)
        cycle_y_scale.append(robust_scale if robust_scale > 1.0e-6 else y_std[-1])
    valid_load = records.load[:, :, 0][records.seq_mask]
    load_mean = float(np.mean(valid_load))
    load_std = float(max(np.std(valid_load), 1.0e-6))
    static_mean = np.nanmean(records.static, axis=0)
    static_std = np.nanstd(records.static, axis=0)
    static_std = np.where(static_std < 1.0e-6, 1.0, static_std)
    target_load = records.load[reference, :, 0][records.seq_mask[reference]]
    return NormalizationStats(
        y_mean=y_mean,
        y_std=y_std,
        load_mean=load_mean,
        load_std=load_std,
        static_mean=static_mean.astype(float).tolist(),
        static_std=static_std.astype(float).tolist(),
        target_load_p95=float(np.percentile(target_load, 95)),
        cycle_y_scale=cycle_y_scale,
        channel_names=list(records.channels),
        trained_device_ids=sorted(np.unique(records.device).astype(int).tolist()) if records.preprocessing_version else None,
        preprocessing_version=records.preprocessing_version,
    )


def normalized_arrays(
    records: CPETRecords,
    stats: NormalizationStats,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_mean = np.asarray(stats.y_mean, dtype=np.float32)
    y_std = np.asarray(stats.y_std, dtype=np.float32)
    y = (records.y - y_mean[None, None, :]) / y_std[None, None, :]
    y = np.where(records.y_mask, y, 0.0).astype(np.float32)
    load = (records.load - stats.load_mean) / stats.load_std
    load = np.where(records.seq_mask[:, :, None], load, 0.0).astype(np.float32)
    static_mean = np.asarray(stats.static_mean, dtype=np.float32)
    static_std = np.asarray(stats.static_std, dtype=np.float32)
    static = (records.static - static_mean[None, :]) / static_std[None, :]
    static = np.nan_to_num(static, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return y, load, static


class CPETTensorDataset(Dataset[dict[str, torch.Tensor | str]]):
    def __init__(self, records: CPETRecords, stats: NormalizationStats):
        if stats.preprocessing_version:
            if records.preprocessing_version != stats.preprocessing_version:
                raise ValueError("Normalization and input preprocessing versions differ")
            if not set(records.device.tolist()).issubset(set(stats.trained_device_ids or [])):
                raise ValueError("Input device was not present in the frozen training pool")
        self.records = records
        self.stats = stats
        self.y, self.load, self.static = normalized_arrays(records, stats)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        item = {
            "index": torch.tensor(index, dtype=torch.long),
            "exam_id": str(self.records.exam_ids[index]),
            "y": torch.from_numpy(self.y[index]),
            "y_mask": torch.from_numpy(self.records.y_mask[index]),
            "load": torch.from_numpy(self.load[index]),
            "phase": torch.from_numpy(self.records.phase[index]),
            "seq_mask": torch.from_numpy(self.records.seq_mask[index]),
            "static": torch.from_numpy(self.static[index]),
            "static_raw": torch.from_numpy(self.records.static[index]),
            "device": torch.tensor(self.records.device[index], dtype=torch.long),
            "center": torch.tensor(self.records.center[index], dtype=torch.long),
        }
        if self.records.time_seconds is not None:
            item.update(time_seconds=torch.from_numpy(self.records.time_seconds[index]),
                        raw_seq_mask=torch.from_numpy(self.records.raw_seq_mask[index]),
                        raw_y_mask=torch.from_numpy(self.records.raw_y_mask[index]),
                        phase_transition=torch.from_numpy(self.records.phase_transition[index]))
        return item


def summarize_records(records: CPETRecords) -> dict[str, object]:
    devices = {
        INDEX_TO_DEVICE.get(int(device), "UNKNOWN"): int(np.sum(records.device == device))
        for device in np.unique(records.device)
    }
    channel_validity = {
        name: float(records.y_mask[:, :, i].sum() / max(records.seq_mask.sum(), 1))
        for i, name in enumerate(records.channels)
    }
    lengths = records.seq_mask.sum(axis=1)
    return {
        "records": len(records),
        "raw_present_positions": int(records.raw_seq_mask.sum()) if records.raw_seq_mask is not None else int(records.seq_mask.sum()),
        "protocol_supported_positions": int(records.seq_mask.sum()),
        "devices": devices,
        "centers": records.centers,
        "channel_validity": channel_validity,
        "sequence_length": {
            "median": float(np.median(lengths)) if len(lengths) else None,
            "p05": float(np.percentile(lengths, 5)) if len(lengths) else None,
            "p95": float(np.percentile(lengths, 95)) if len(lengths) else None,
            "max": int(np.max(lengths)) if len(lengths) else None,
        },
    }


def physiology_summaries(dataset: CPETTensorDataset, preserve_missing: bool = False) -> torch.Tensor:
    y = torch.from_numpy(dataset.y)
    mask = torch.from_numpy(dataset.records.y_mask)
    load = torch.from_numpy(dataset.load[:, :, 0])
    phase = torch.from_numpy(dataset.records.phase)
    seq = torch.from_numpy(dataset.records.seq_mask)
    static = torch.from_numpy(dataset.static)
    denom = mask.sum(dim=1).clamp_min(1)
    means = (y * mask).sum(dim=1) / denom
    time = torch.linspace(0.0, 1.0, y.shape[1]).view(1, -1, 1)
    centered_t = time - 0.5
    slopes = (y * mask * centered_t).sum(dim=1) / (mask * centered_t.square()).sum(dim=1).clamp_min(1.0e-6)
    load_peak = load.masked_fill(~seq, -1.0e6).max(dim=1).values.unsqueeze(1)
    load_auc = (load * seq).sum(dim=1, keepdim=True) / seq.sum(dim=1, keepdim=True).clamp_min(1)
    phase_duration = torch.stack([(phase.eq(i) & seq).float().mean(dim=1) for i in range(3)], dim=1)
    vo2 = y[:, :, 0]
    vco2 = y[:, :, 1]
    ve = y[:, :, 2]
    hr = y[:, :, 3]
    rel_mask = mask[:, :, 0] & mask[:, :, 1] & mask[:, :, 2] & mask[:, :, 3]
    rer = ((vco2 / vo2.clamp_min(0.1)) * rel_mask).sum(dim=1) / rel_mask.sum(dim=1).clamp_min(1)
    o2pulse = ((vo2 / hr.clamp_min(0.1)) * rel_mask).sum(dim=1) / rel_mask.sum(dim=1).clamp_min(1)
    vevco2 = ((ve / vco2.clamp_min(0.1)) * rel_mask).sum(dim=1) / rel_mask.sum(dim=1).clamp_min(1)
    summary = torch.cat(
        [means, slopes, load_peak, load_auc, phase_duration, rer[:, None], o2pulse[:, None], vevco2[:, None], static],
        dim=1,
    )
    summary = torch.nan_to_num(summary, nan=0.0, posinf=0.0, neginf=0.0)
    if preserve_missing:
        observed = mask.sum(dim=1) > 0
        trend = (mask * centered_t.square()).sum(dim=1) > 1.0e-6
        load_support = seq.any(dim=1, keepdim=True)
        relation_support = rel_mask.any(dim=1, keepdim=True)
        support = torch.cat([observed, trend, load_support.expand(-1, 2),
                             load_support.expand(-1, 3), relation_support.expand(-1, 3),
                             torch.isfinite(torch.from_numpy(dataset.records.static))], dim=1)
        summary = summary.masked_fill(~support, float("nan"))
    return summary.float()


def make_standard_query(
    records: CPETRecords,
    stats: NormalizationStats,
    indices: Iterable[int],
    max_steps: int = 240,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = np.asarray(list(indices), dtype=np.int64)
    if stats.preprocessing_version and stats.standard_query is None:
        raise ValueError("Patent deployment requires a frozen training reference template")
    if stats.standard_query is not None:
        from .patent import validate_template
        q = stats.standard_query
        validate_template(q, stats)
        if len(q["load_w"]) != max_steps:
            raise ValueError("Query width differs from the frozen template")
        load = np.broadcast_to(np.asarray(q["load_w"], dtype=np.float32)[None, :, None], (len(idx), max_steps, 1)).copy()
        mask = np.broadcast_to(np.asarray(q["net_mask"], dtype=bool), (len(idx), max_steps)).copy()
        phase = np.broadcast_to(np.asarray(q["phase"], dtype=np.int64), (len(idx), max_steps)).copy()
        load = np.where(mask[:, :, None], (load - stats.load_mean) / stats.load_std, 0).astype(np.float32)
        return torch.from_numpy(load), torch.from_numpy(phase), torch.from_numpy(mask)
    n = len(idx)
    load = np.zeros((n, max_steps, 1), dtype=np.float32)
    phase = np.zeros((n, max_steps), dtype=np.int64)
    mask = np.zeros((n, max_steps), dtype=bool)
    # 180 s rest, 120 s warm-up, 600 s ramp, 300 s recovery at 10 s/grid.
    rest, warmup, ramp, recovery = 18, 12, 60, 30
    total = rest + warmup + ramp + recovery
    for out_i, record_i in enumerate(idx):
        peak = float(np.max(records.load[record_i, :, 0][records.seq_mask[record_i]]))
        w_ref = min(0.8 * peak, stats.target_load_p95)
        load[out_i, rest : rest + warmup, 0] = 10.0
        load[out_i, rest + warmup : rest + warmup + ramp, 0] = np.linspace(10.0, w_ref, ramp)
        phase[out_i, rest : rest + warmup + ramp] = 1
        phase[out_i, rest + warmup + ramp : total] = 2
        mask[out_i, :total] = True
    load = (load - stats.load_mean) / stats.load_std
    load = np.where(mask[:, :, None], load, 0.0).astype(np.float32)
    return torch.from_numpy(load), torch.from_numpy(phase), torch.from_numpy(mask)
