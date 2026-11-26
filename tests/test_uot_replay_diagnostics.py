"""Check mass accounting, endpoint indexing and pre-refresh checkpoint choice."""
from pathlib import Path

import numpy as np
import torch

from replay_uot_diagnostics import truncation_arrays, checkpoint_before, endpoint_agreement


def test_retained_mass_uses_dense_denominator_and_missing_descriptor_support():
    dense = torch.tensor([[4., 3., 2., 1.], [1., 1., 1., 1.]])
    summaries = torch.tensor([[1., 2., 3.], [2., 3., 4.], [3., 4., 5.], [4., float("nan"), 6.]])
    result = truncation_arrays(dense, summaries, 3, 1)
    np.testing.assert_allclose(result["top16_retained"], [.9, .75])
    np.testing.assert_allclose(result["top4_retained"], [.4, .25])
    assert abs(result["top16_VO2_mean_shift_abs_normalized"][0] - 2/9) < 1e-6
    assert abs(result["top4_VCO2_mean_shift_abs_normalized"][0] - 7/9) < 1e-6
    assert np.isfinite(result["top16_VCO2_mean_shift_abs_normalized"]).all()


def test_endpoint_comparison_ignores_order_and_zero_mass_padding():
    from types import SimpleNamespace
    plan = SimpleNamespace(probabilities=np.array([[.7, .3, 0.]]), target_indices=np.array([[2, 1, 0]]))
    saved = {"probabilities": np.array([[.3, .7, 0.]]), "target_indices": np.array([[1, 2, 3]])}
    result = endpoint_agreement(plan, saved, 4)
    assert result["endpoint_total_variation_max"] == 0
    assert result["endpoint_distribution_agreement"]
    saved["target_indices"] = np.array([[0, 2, 3]])
    assert not endpoint_agreement(plan, saved, 4)["endpoint_distribution_agreement"]


def test_retention_preserves_historical_topk_boundary_tie():
    dense = torch.tensor([[4., 2., 2., 2.]])
    summary = torch.tensor([[1., 1., 1.], [2., 2., 2.], [3., 3., 3.], [4., 4., 4.]])
    result = truncation_arrays(dense, summary, 2, 1, np.asarray([[0, 3]]))
    np.testing.assert_allclose(result["top16_retained"], [.6])
    np.testing.assert_allclose(result["top4_retained"], [.4])
    # Historical index 3, rather than an arbitrary new tied endpoint, matters
    # for the supervised descriptor even though retained mass is identical.
    np.testing.assert_allclose(result["top16_VO2_mean_shift_abs_normalized"], [.2], atol=1e-6)


def test_plan_refresh_uses_previous_not_current_joint_encoder(tmp_path):
    directory = tmp_path / "checkpoints"
    directory.mkdir()
    for name in ["masked_pretraining_epoch_005.pt", "target_self_flow_epoch_003.pt",
                 "joint_epoch_005.pt", "joint_epoch_006.pt"]:
        (directory / name).touch()
    assert checkpoint_before(tmp_path, 1).name == "target_self_flow_epoch_003.pt"
    assert checkpoint_before(tmp_path, 6).name == "joint_epoch_005.pt"
