from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from .config import load_config
from .data import INDEX_TO_DEVICE, CPETRecords, load_study_splits


CHANNEL_UNITS = {
    "VO2": "mL/min",
    "VCO2": "mL/min",
    "VE": "L/min",
    "HR": "bpm",
    "SpO2": "%",
}
COLORS = {
    "source": "#6B7280",
    "proposed": "#007C83",
    "control": "#D97706",
    "load": "#111827",
}


def _lookup(records: CPETRecords) -> dict[str, int]:
    return {str(exam_id): i for i, exam_id in enumerate(records.exam_ids)}


def _masked(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask, values, np.nan)


def _phase_background(ax: plt.Axes, phase: np.ndarray, support: np.ndarray) -> None:
    colors = {0: "#F3F4F6", 1: "#ECFDF5", 2: "#FFF7ED"}
    labels = {0: "rest", 1: "exercise", 2: "recovery"}
    valid = np.flatnonzero(support)
    if valid.size == 0:
        return
    start = int(valid[0])
    current = int(phase[start])
    for pos in range(start + 1, int(valid[-1]) + 2):
        changed = pos > int(valid[-1]) or int(phase[pos]) != current
        if changed:
            ax.axvspan(start / 6.0, pos / 6.0, color=colors[current], alpha=0.34, lw=0)
            ax.text(
                (start + pos) / 12.0,
                0.98,
                labels[current],
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=7,
                color="#6B7280",
            )
            if pos <= int(valid[-1]):
                start = pos
                current = int(phase[pos])


def _plot_exam(
    domain: str,
    exam_id: str,
    source_records: CPETRecords,
    source_index: int,
    proposed: np.lib.npyio.NpzFile,
    control: np.lib.npyio.NpzFile,
    saved_index: int,
) -> plt.Figure:
    channels = source_records.channels
    support = proposed[f"{domain}_standard_support"][saved_index].astype(bool)
    phase = proposed[f"{domain}_standard_phase"][saved_index]
    target_load = proposed[f"{domain}_standard_load"][saved_index, :, 0]
    source_support = source_records.seq_mask[source_index].astype(bool)
    source_mask = source_records.y_mask[source_index]
    source_y = source_records.y[source_index]
    proposed_y = proposed[f"{domain}_standard_y"][saved_index]
    proposed_u = proposed[f"{domain}_standard_y_uncertainty"][saved_index]
    control_y = control[f"{domain}_standard_y"][saved_index]
    control_u = control[f"{domain}_standard_y_uncertainty"][saved_index]
    device = INDEX_TO_DEVICE.get(int(source_records.device[source_index]), "UNKNOWN")
    minutes = np.arange(len(target_load), dtype=np.float32) / 6.0
    visible = np.flatnonzero(support | source_support)
    max_minute = (float(visible[-1] + 1) / 6.0) if visible.size else (len(target_load) / 6.0)

    fig, axes = plt.subplots(6, 1, figsize=(12.0, 14.0), sharex=True, constrained_layout=True)
    fig.suptitle(
        f"{domain.upper()} | exam {exam_id} | source device: {device}\n"
        "Unpaired virtual-COSMED comparison; source is not paired COSMED ground truth",
        fontsize=13,
        fontweight="bold",
    )

    _phase_background(axes[0], phase, support)
    axes[0].plot(minutes, _masked(target_load, support), color=COLORS["load"], lw=1.8)
    axes[0].set_ylabel("Load\n(W)")

    for channel_index, channel in enumerate(channels):
        ax = axes[channel_index + 1]
        _phase_background(ax, phase, support)
        raw = _masked(source_y[:, channel_index], source_support & source_mask[:, channel_index])
        prop = _masked(proposed_y[:, channel_index], support)
        ctrl = _masked(control_y[:, channel_index], support)
        prop_low = _masked(proposed_y[:, channel_index] - proposed_u[:, channel_index], support)
        prop_high = _masked(proposed_y[:, channel_index] + proposed_u[:, channel_index], support)
        ctrl_low = _masked(control_y[:, channel_index] - control_u[:, channel_index], support)
        ctrl_high = _masked(control_y[:, channel_index] + control_u[:, channel_index], support)

        ax.fill_between(minutes, ctrl_low, ctrl_high, color=COLORS["control"], alpha=0.09, lw=0)
        ax.fill_between(minutes, prop_low, prop_high, color=COLORS["proposed"], alpha=0.12, lw=0)
        ax.plot(minutes, raw, color=COLORS["source"], lw=1.2, alpha=0.80, label=f"source {device}")
        ax.plot(minutes, ctrl, color=COLORS["control"], lw=1.35, label="Euclidean endpoint control")
        ax.plot(minutes, prop, color=COLORS["proposed"], lw=1.55, label="CPET-UOT endpoint")
        ax.set_ylabel(f"{channel}\n({CHANNEL_UNITS.get(channel, '')})")
        if channel_index == 0:
            ax.legend(loc="upper left", ncol=3, fontsize=8, frameon=False)

    axes[-1].set_xlabel("Time (min), 10-second grid")
    for ax in axes:
        ax.grid(axis="y", color="#D1D5DB", alpha=0.55, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, max_minute)
    return fig


def plot_comparison(proposed_run: Path, control_run: Path, output_dir: Path) -> tuple[Path, Path]:
    proposed = np.load(proposed_run / "generated_examples.npz", allow_pickle=False)
    control = np.load(control_run / "generated_examples.npz", allow_pickle=False)
    cfg = load_config(proposed_run / "config.resolved.yaml")
    _, validation_records, external_records, _ = load_study_splits(cfg.data)
    domains = {"internal": validation_records, "external": external_records}

    for domain in domains:
        key = f"{domain}_exam_ids"
        if not np.array_equal(proposed[key], control[key]):
            raise ValueError(f"The two runs do not contain the same {domain} examination IDs")

    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "full_curve_comparison_all_16.pdf"
    preview_path = output_dir / "full_curve_comparison_preview.png"

    preview_figures: list[plt.Figure] = []
    with PdfPages(pdf_path) as pdf:
        for domain, records in domains.items():
            lookup = _lookup(records)
            ids = proposed[f"{domain}_exam_ids"]
            for saved_index, value in enumerate(ids):
                exam_id = str(value)
                if exam_id not in lookup:
                    raise KeyError(f"Examination ID {exam_id} was not found in {domain} records")
                fig = _plot_exam(
                    domain,
                    exam_id,
                    records,
                    lookup[exam_id],
                    proposed,
                    control,
                    saved_index,
                )
                pdf.savefig(fig, dpi=180)
                if saved_index == 0:
                    preview_figures.append(fig)
                else:
                    plt.close(fig)

    preview, preview_axes = plt.subplots(2, 1, figsize=(16, 18), constrained_layout=True)
    preview.suptitle("Fixed first example from each domain — complete CPET curves", fontsize=16, fontweight="bold")
    for target_ax, source_fig in zip(preview_axes, preview_figures, strict=True):
        source_fig.canvas.draw()
        image = np.asarray(source_fig.canvas.buffer_rgba())
        target_ax.imshow(image)
        target_ax.axis("off")
        plt.close(source_fig)
    preview.savefig(preview_path, dpi=160, bbox_inches="tight")
    plt.close(preview)
    return pdf_path, preview_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot complete CPET curves for endpoint ablation runs")
    parser.add_argument("--proposed-run", type=Path, required=True)
    parser.add_argument("--control-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    pdf_path, preview_path = plot_comparison(args.proposed_run, args.control_run, args.output_dir)
    print(f"pdf={pdf_path.resolve()}")
    print(f"preview={preview_path.resolve()}")


if __name__ == "__main__":
    main()
