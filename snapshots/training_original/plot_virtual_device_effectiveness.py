from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import TwoSlopeNorm

from .config import load_config
from .data import (
    INDEX_TO_DEVICE,
    CPETRecords,
    CPETTensorDataset,
    NormalizationStats,
    load_study_splits,
    physiology_summaries,
)
from .model import VirtualStandardCPET
from .train import _encode_indices
from .uot import solve_uot


PHASE_NAMES = ("rest", "exercise", "recovery")
PHASE_LENGTHS = (18, 72, 30)
PHASE_COLORS = ("#F3F4F6", "#ECFDF5", "#FFF7ED")
CHANNEL_UNITS = ("mL/min", "mL/min", "L/min", "bpm", "%")
SOURCE_COLOR = "#6B7280"
CONTROL_COLOR = "#D97706"
PROPOSED_COLOR = "#007C83"
REFERENCE_COLOR = "#2563EB"


def _phase_align(
    values: np.ndarray,
    value_mask: np.ndarray,
    phase: np.ndarray,
    seq_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if values.ndim == 1:
        values = values[:, None]
        value_mask = value_mask[:, None]
    result = np.full((sum(PHASE_LENGTHS), values.shape[1]), np.nan, dtype=np.float32)
    valid_result = np.zeros_like(result, dtype=bool)
    offset = 0
    for phase_value, target_length in enumerate(PHASE_LENGTHS):
        phase_slots = np.flatnonzero(seq_mask & (phase == phase_value))
        for channel in range(values.shape[1]):
            source_slots = phase_slots[value_mask[phase_slots, channel]]
            if source_slots.size == 0:
                continue
            source_values = values[source_slots, channel].astype(np.float64)
            if source_slots.size == 1:
                aligned = np.repeat(source_values, target_length)
            else:
                aligned = np.interp(
                    np.linspace(0.0, 1.0, target_length),
                    np.linspace(0.0, 1.0, source_slots.size),
                    source_values,
                )
            result[offset : offset + target_length, channel] = aligned
            valid_result[offset : offset + target_length, channel] = True
        offset += target_length
    return result, valid_result


def _add_phase_background(ax: plt.Axes, lengths: Iterable[int] = PHASE_LENGTHS) -> None:
    offset = 0
    total = sum(lengths)
    for name, length, color in zip(PHASE_NAMES, lengths, PHASE_COLORS, strict=True):
        start, end = offset / 6.0, (offset + length) / 6.0
        ax.axvspan(start, end, color=color, alpha=0.48, lw=0)
        ax.text((start + end) / 2.0, 0.98, name, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7, color="#6B7280")
        offset += length
    ax.set_xlim(0, total / 6.0)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    keep = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not keep.any():
        return float("nan")
    x = values[keep]
    w = weights[keep]
    order = np.argsort(x)
    x, w = x[order], w[order]
    cumulative = np.cumsum(w) / np.sum(w)
    return float(np.interp(quantile, cumulative, x))


def _reference_statistics(
    aligned_targets: np.ndarray,
    target_masks: np.ndarray,
    local_indices: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    curves = aligned_targets[local_indices]
    masks = target_masks[local_indices]
    weights = probabilities / max(float(probabilities.sum()), 1.0e-20)
    mean = np.full(curves.shape[1:], np.nan, dtype=np.float32)
    q25 = np.full_like(mean, np.nan)
    q75 = np.full_like(mean, np.nan)
    for time_index in range(curves.shape[1]):
        for channel in range(curves.shape[2]):
            valid = masks[:, time_index, channel]
            if not valid.any():
                continue
            local_weights = weights[valid]
            local_weights = local_weights / local_weights.sum()
            local_values = curves[valid, time_index, channel]
            mean[time_index, channel] = float(np.sum(local_values * local_weights))
            q25[time_index, channel] = _weighted_quantile(local_values, local_weights, 0.25)
            q75[time_index, channel] = _weighted_quantile(local_values, local_weights, 0.75)
    return mean, q25, q75


def _normalized_rmse(curve: np.ndarray, reference: np.ndarray, scale: np.ndarray) -> float:
    valid = np.isfinite(curve) & np.isfinite(reference)
    if not valid.any():
        return float("nan")
    normalized = (curve - reference) / scale[None, :]
    return float(np.sqrt(np.mean(np.square(normalized[valid]))))


def _native_phase_spans(ax: plt.Axes, phase: np.ndarray, seq_mask: np.ndarray) -> None:
    valid = np.flatnonzero(seq_mask)
    if valid.size == 0:
        return
    start = int(valid[0])
    current = int(phase[start])
    for position in range(start + 1, int(valid[-1]) + 2):
        changed = position > int(valid[-1]) or int(phase[position]) != current
        if changed:
            begin, end = start / 6.0, position / 6.0
            ax.axvspan(begin, end, color=PHASE_COLORS[current], alpha=0.55, lw=0)
            ax.text((begin + end) / 2.0, 0.98, PHASE_NAMES[current],
                    transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=7, color="#6B7280")
            if position <= int(valid[-1]):
                start = position
                current = int(phase[position])


def _source_indices(records: CPETRecords, exam_ids: np.ndarray) -> np.ndarray:
    lookup = {str(value): index for index, value in enumerate(records.exam_ids)}
    return np.asarray([lookup[str(value)] for value in exam_ids], dtype=np.int64)


@torch.no_grad()
def _source_specific_reference_plans(
    run_dir: Path,
    source_groups: dict[str, tuple[CPETRecords, np.ndarray]],
    train_records: CPETRecords,
    stats: NormalizationStats,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    cfg = load_config(run_dir / "config.resolved.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(run_dir / "checkpoints" / "best.pt", map_location=device, weights_only=False)
    model = VirtualStandardCPET(cfg.model, len(cfg.data.channels), len(cfg.data.static_columns))
    ema_encoder = model.ema_encoder().to(device)
    ema_encoder.load_state_dict(checkpoint["ema_encoder"])
    ema_encoder.eval()

    target_dataset = CPETTensorDataset(train_records, stats)
    target_global = train_records.reference_indices(cfg.data.standard_device)
    target_state = _encode_indices(ema_encoder, target_dataset, target_global, device, cfg.training.batch_size)
    target_summary = physiology_summaries(target_dataset)[target_global]
    target_static = torch.from_numpy(train_records.static[target_global])

    aligned_targets, aligned_masks = [], []
    for index in target_global:
        aligned, mask = _phase_align(
            train_records.y[index], train_records.y_mask[index],
            train_records.phase[index], train_records.seq_mask[index],
        )
        aligned_targets.append(aligned)
        aligned_masks.append(mask)
    aligned_target_array = np.stack(aligned_targets)
    aligned_target_mask = np.stack(aligned_masks)

    plans: dict[str, object] = {}
    for domain, (records, indices) in source_groups.items():
        source_dataset = CPETTensorDataset(records, stats)
        source_state = _encode_indices(ema_encoder, source_dataset, indices, device, cfg.training.batch_size)
        source_summary = physiology_summaries(source_dataset)[indices]
        source_static = torch.from_numpy(records.static[indices])
        plans[domain] = solve_uot(
            source_state.to(device), target_state.to(device),
            source_summary.to(device), target_summary.to(device),
            source_static.to(device), target_static.to(device), cfg.uot,
        )
    return plans, aligned_target_array, aligned_target_mask


def build_figure(proposed_run: Path, control_run: Path, output_dir: Path) -> tuple[Path, Path, Path]:
    proposed = np.load(proposed_run / "generated_examples.npz", allow_pickle=False)
    control = np.load(control_run / "generated_examples.npz", allow_pickle=False)
    cfg = load_config(proposed_run / "config.resolved.yaml")
    stats = NormalizationStats.load(proposed_run / "normalization.json")
    train_records, validation_records, external_records, _ = load_study_splits(cfg.data)
    records_by_domain = {"internal": validation_records, "external": external_records}
    indices_by_domain = {
        domain: _source_indices(records, proposed[f"{domain}_exam_ids"])
        for domain, records in records_by_domain.items()
    }
    plans, aligned_targets, aligned_target_masks = _source_specific_reference_plans(
        proposed_run,
        {domain: (records_by_domain[domain], indices_by_domain[domain]) for domain in records_by_domain},
        train_records,
        stats,
    )

    examples: list[dict[str, object]] = []
    topk = cfg.uot.endpoint_expectation_topk
    for domain, records in records_by_domain.items():
        plan = plans[domain]
        for local_index, source_index in enumerate(indices_by_domain[domain]):
            source_aligned, source_mask = _phase_align(
                records.y[source_index], records.y_mask[source_index],
                records.phase[source_index], records.seq_mask[source_index],
            )
            reference_mean, reference_q25, reference_q75 = _reference_statistics(
                aligned_targets, aligned_target_masks,
                plan.target_indices[local_index, :topk], plan.probabilities[local_index, :topk],
            )
            proposed_curve = proposed[f"{domain}_standard_y"][local_index, : sum(PHASE_LENGTHS)].copy()
            control_curve = control[f"{domain}_standard_y"][local_index, : sum(PHASE_LENGTHS)].copy()
            standard_support = proposed[f"{domain}_standard_support"][local_index, : sum(PHASE_LENGTHS)]
            proposed_curve[~standard_support] = np.nan
            control_curve[~standard_support] = np.nan
            examples.append({
                "domain": domain,
                "exam_id": str(proposed[f"{domain}_exam_ids"][local_index]),
                "records": records,
                "source_index": int(source_index),
                "source": source_aligned,
                "source_mask": source_mask,
                "proposed": proposed_curve,
                "control": control_curve,
                "reference": reference_mean,
                "q25": reference_q25,
                "q75": reference_q75,
                "supported": bool(plan.supported[local_index]),
            })

    representative = next(item for item in examples if item["domain"] == "external")
    records = representative["records"]
    source_index = representative["source_index"]
    channels = list(records.channels)
    time_standard = np.arange(sum(PHASE_LENGTHS)) / 6.0
    native_valid = np.flatnonzero(records.seq_mask[source_index])
    time_native = np.arange(records.y.shape[1]) / 6.0

    fig = plt.figure(figsize=(20, 20), constrained_layout=True)
    outer = fig.add_gridspec(2, 2, height_ratios=(2.05, 1.0))
    native_grid = outer[0, 0].subgridspec(6, 1, hspace=0.05)
    aligned_grid = outer[0, 1].subgridspec(5, 1, hspace=0.05)
    native_axes = [fig.add_subplot(native_grid[i, 0]) for i in range(6)]
    aligned_axes = [fig.add_subplot(aligned_grid[i, 0]) for i in range(5)]

    exam_id = representative["exam_id"]
    device_name = INDEX_TO_DEVICE.get(int(records.device[source_index]), "UNKNOWN")
    native_axes[0].set_title(
        f"A  Native source protocol — fixed first external example\n{exam_id} | {device_name}",
        loc="left", fontsize=13, fontweight="bold",
    )
    for ax in native_axes:
        _native_phase_spans(ax, records.phase[source_index], records.seq_mask[source_index])
    native_axes[0].plot(time_native, np.where(records.seq_mask[source_index],
                                               records.load[source_index, :, 0], np.nan),
                        color="#111827", lw=1.7)
    native_axes[0].set_ylabel("Load\n(W)")
    for channel_index, channel in enumerate(channels):
        ax = native_axes[channel_index + 1]
        mask = records.y_mask[source_index, :, channel_index]
        ax.plot(time_native, np.where(mask, records.y[source_index, :, channel_index], np.nan),
                color=SOURCE_COLOR, lw=1.35)
        ax.set_ylabel(f"{channel}\n({CHANNEL_UNITS[channel_index]})")
    if native_valid.size:
        native_max = float(native_valid[-1] + 1) / 6.0
        for ax in native_axes:
            ax.set_xlim(0, native_max)
    native_axes[-1].set_xlabel("Native protocol time (min)")

    aligned_axes[0].set_title(
        "B  Phase-aligned conversion and source-specific CPET-UOT reference",
        loc="left", fontsize=13, fontweight="bold",
    )
    for channel_index, channel in enumerate(channels):
        ax = aligned_axes[channel_index]
        _add_phase_background(ax)
        ax.fill_between(time_standard, representative["q25"][:, channel_index],
                        representative["q75"][:, channel_index], color=REFERENCE_COLOR,
                        alpha=0.15, label="UOT Top-4 COSMED IQR" if channel_index == 0 else None)
        ax.plot(time_standard, representative["source"][:, channel_index], color=SOURCE_COLOR,
                lw=1.15, alpha=0.82, label="phase-aligned source" if channel_index == 0 else None)
        ax.plot(time_standard, representative["control"][:, channel_index], color=CONTROL_COLOR,
                lw=1.35, label="Euclidean endpoint" if channel_index == 0 else None)
        ax.plot(time_standard, representative["proposed"][:, channel_index], color=PROPOSED_COLOR,
                lw=1.55, label="CPET-UOT endpoint" if channel_index == 0 else None)
        ax.set_ylabel(f"{channel}\n({CHANNEL_UNITS[channel_index]})")
    aligned_axes[0].legend(loc="upper left", ncol=2, fontsize=8, frameon=False)
    aligned_axes[-1].set_xlabel("Standardized phase time (min)")

    ax_distance = fig.add_subplot(outer[1, 0])
    positions = np.arange(3)
    distance_rows = []
    for item in examples:
        values = [
            _normalized_rmse(item["source"], item["reference"], np.asarray(stats.y_std)),
            _normalized_rmse(item["control"], item["reference"], np.asarray(stats.y_std)),
            _normalized_rmse(item["proposed"], item["reference"], np.asarray(stats.y_std)),
        ]
        color = "#60A5FA" if item["domain"] == "internal" else "#A78BFA"
        ax_distance.plot(positions, values, color=color, alpha=0.42, lw=1.0, marker="o", ms=3)
        distance_rows.append(values)
    distance_array = np.asarray(distance_rows)
    medians = np.nanmedian(distance_array, axis=0)
    ax_distance.plot(positions, medians, color="#111827", lw=2.8, marker="o", ms=7,
                     label="median of 16 fixed examples")
    ax_distance.set_xticks(positions, ["Phase-aligned\nsource", "Euclidean-endpoint\nvirtual device",
                                      "CPET-UOT-endpoint\nvirtual device"])
    ax_distance.set_ylabel("Normalized RMSE to source-specific\nUOT Top-4 COSMED reference mean")
    ax_distance.set_title("C  Descriptive per-exam distance to reference endpoints", loc="left",
                          fontsize=13, fontweight="bold")
    ax_distance.legend(frameon=False, loc="best")

    reductions = np.zeros((len(channels), len(PHASE_LENGTHS)), dtype=np.float64)
    starts = np.cumsum((0, *PHASE_LENGTHS[:-1]))
    for channel_index in range(len(channels)):
        for phase_index, (start, length) in enumerate(zip(starts, PHASE_LENGTHS, strict=True)):
            proposed_errors, control_errors = [], []
            for item in examples:
                ref = item["reference"][start : start + length, channel_index]
                prop = item["proposed"][start : start + length, channel_index]
                ctrl = item["control"][start : start + length, channel_index]
                scale = float(stats.y_std[channel_index])
                proposed_errors.append(_normalized_rmse(prop[:, None], ref[:, None], np.asarray([scale])))
                control_errors.append(_normalized_rmse(ctrl[:, None], ref[:, None], np.asarray([scale])))
            prop_mean = float(np.nanmean(proposed_errors))
            ctrl_mean = float(np.nanmean(control_errors))
            reductions[channel_index, phase_index] = 100.0 * (ctrl_mean - prop_mean) / max(ctrl_mean, 1.0e-12)

    ax_heatmap = fig.add_subplot(outer[1, 1])
    max_abs = max(float(np.nanmax(np.abs(reductions))), 1.0)
    image = ax_heatmap.imshow(reductions, cmap="RdBu", norm=TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs),
                              aspect="auto")
    ax_heatmap.set_xticks(range(3), PHASE_NAMES)
    ax_heatmap.set_yticks(range(len(channels)), channels)
    for row in range(reductions.shape[0]):
        for column in range(reductions.shape[1]):
            value = reductions[row, column]
            ax_heatmap.text(column, row, f"{value:+.1f}%", ha="center", va="center",
                            color="white" if abs(value) > 0.55 * max_abs else "#111827", fontweight="bold")
    ax_heatmap.set_title("D  CPET-UOT error reduction vs Euclidean endpoint\npositive = closer to UOT reference",
                         loc="left", fontsize=13, fontweight="bold")
    fig.colorbar(image, ax=ax_heatmap, fraction=0.046, pad=0.04, label="Normalized RMSE reduction (%)")

    for ax in [*native_axes, *aligned_axes, ax_distance]:
        ax.grid(axis="y", color="#D1D5DB", alpha=0.5, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    for axes in (native_axes, aligned_axes):
        for ax in axes[:-1]:
            ax.tick_params(labelbottom=False)

    fig.suptitle(
        "Virtual-device conversion effectiveness: protocol-aware, endpoint-grounded evidence\n"
        "Reference bands are source-specific unpaired COSMED endpoints, not same-patient ground truth",
        fontsize=17, fontweight="bold",
    )
    fig.text(
        0.5, 0.002,
        "Panels C-D use the 16 fixed saved examples (8 internal, 8 external) and are descriptive. "
        "Patient-level accuracy requires paired same-test COSMED data.",
        ha="center", va="bottom", fontsize=9, color="#4B5563",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "virtual_device_effectiveness.png"
    pdf_path = output_dir / "virtual_device_effectiveness.pdf"
    json_path = output_dir / "virtual_device_effectiveness_metrics.json"
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    payload = {
        "contract": "unpaired-descriptive-virtual-device-effectiveness-v1",
        "examples": len(examples),
        "internal_examples": sum(item["domain"] == "internal" for item in examples),
        "external_examples": sum(item["domain"] == "external" for item in examples),
        "distance_median": {
            "phase_aligned_source": float(medians[0]),
            "euclidean_endpoint_virtual": float(medians[1]),
            "cpet_uot_endpoint_virtual": float(medians[2]),
        },
        "stage_channel_reduction_percent_vs_euclidean": {
            channel: {phase: float(reductions[i, j]) for j, phase in enumerate(PHASE_NAMES)}
            for i, channel in enumerate(channels)
        },
        "reference": "source-specific CPET-UOT Top-4 training COSMED endpoints",
        "limitations": "Unpaired descriptive evidence; not same-patient COSMED ground truth.",
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return png_path, pdf_path, json_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the virtual-device effectiveness evidence figure")
    parser.add_argument("--proposed-run", type=Path, required=True)
    parser.add_argument("--control-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = build_figure(args.proposed_run, args.control_run, args.output_dir)
    for path in paths:
        print(path.resolve())


if __name__ == "__main__":
    main()
