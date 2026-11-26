"""Portable source-release checks. The CLI demo separately tests full execution."""
import json
from pathlib import Path
from types import SimpleNamespace
import importlib.util

import numpy as np
import pytest

from virtual_cpet_reproduction.workflow import make_demo_h5, prepare_workspace, verify_workspace, require_new, compare_normalization


def test_workspace_binds_data_masks_and_rejects_changed_inputs(tmp_path):
    paths = [tmp_path / x for x in ["internal.h5", "source.h5", "reference.h5"]]
    make_demo_h5(paths[0], {"train": 16, "val": 8})
    make_demo_h5(paths[1], {"test": 8}, source_only=True)
    make_demo_h5(paths[2], {"test": 8}, reference_only=True)
    root = prepare_workspace(tmp_path / "workspace", *paths, demo=True)
    _, manifest = verify_workspace(root)
    assert manifest["demo"] is True
    assert manifest["cohort_counts"] == {"train": 16, "validation": 8}
    from virtual_standard_cpet.config import load_config
    from virtual_standard_cpet.data import load_h5_split
    cfg = load_config(root / manifest["configurations"]["A0_direct_20260909"])
    records = load_h5_split(paths[0], "train", cfg.data)
    assert not records.y_mask[:, :, 8].all()
    assert records.seq_mask.all()
    import h5py
    with h5py.File(paths[0], "r+") as handle:
        handle["splits/train/features/VO2"][0] += 1
    with pytest.raises(ValueError, match="Bound input changed"):
        verify_workspace(root)


def test_output_overwrite_is_rejected(tmp_path):
    with pytest.raises(FileExistsError):
        require_new(tmp_path)


def test_normalization_allows_roundoff_but_rejects_scientific_changes():
    expected = {"y_mean": [100., 200.], "channel_names": ["VO2", "VCO2"], "standard_query": None}
    actual = dict(expected, y_mean=[100.000001, 200.000002])
    assert compare_normalization(actual, expected)["runtime_scalers"] == "canonical frozen training-only values"
    with pytest.raises(ValueError, match="arithmetic tolerance"):
        compare_normalization(dict(expected, y_mean=[101., 200.]), expected)
