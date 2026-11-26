"""Train Virtual CPET from a pre-split HDF5 file."""

import argparse
from pathlib import Path

import torch

from .config import load_config
from .data import CPETTensorDataset, compute_normalization, load_study_splits
from .fixed_selection import prepare_selection
from .fixed_training import run_fixed_fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg.data.internal_h5 = str(args.data.resolve(strict=True))
    cfg.data.internal_only = True
    training, validation, _, _ = load_study_splits(cfg.data)
    stats = compute_normalization(training, cfg.data.standard_device)
    train_dataset = CPETTensorDataset(training, stats)
    val_dataset = CPETTensorDataset(validation, stats)

    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    cfg.training.fixed_selection_dir = str(root / "selection")
    prepare_selection(val_dataset, cfg, cfg.training.fixed_selection_dir)
    run_fixed_fit(cfg, train_dataset, val_dataset, root / "fit", device=torch.device(args.device))


if __name__ == "__main__":
    main()
