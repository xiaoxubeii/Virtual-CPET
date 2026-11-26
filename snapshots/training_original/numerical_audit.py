"""Audit-only generated-output checks in physical units, without clipping.

Observed support and generated support are separate denominators. Only padding
is excluded from the latter. Historical SpO2 screening is deliberately retained
as a separate description, not made a loss or eligibility condition.
"""
from __future__ import annotations

import torch

from .data import NormalizationStats


class NonfiniteGenerationError(FloatingPointError):
    def __init__(self, report: dict):
        self.report = report
        super().__init__("Nonfinite generated value at a nonpadding query position")


def require_finite(value: torch.Tensor, name: str) -> None:
    if not bool(torch.isfinite(value.detach()).all()):
        raise FloatingPointError(f"Nonfinite {name}; no replacement or denominator reduction is permitted")


@torch.no_grad()
def audit_generated(
    prediction: torch.Tensor,
    seq_mask: torch.Tensor,
    stats: NormalizationStats,
    observed_mask: torch.Tensor | None = None,
    *,
    provenance: str = "generated",
    absolute_tolerance: float = 1.e-6,
    relative_tolerance: float = 1.e-6,
) -> dict:
    if prediction.ndim != 3 or tuple(seq_mask.shape) != tuple(prediction.shape[:2]):
        raise ValueError("Expected prediction [exam,time,channel] and aligned sequence mask")
    names = stats.channel_names
    if names is None or len(names) != prediction.shape[-1]:
        raise ValueError("Numerical audit requires explicit aligned channel names")
    if observed_mask is not None and observed_mask.shape != prediction.shape:
        raise ValueError("Observed support is not aligned with generated values")
    if absolute_tolerance < 0 or relative_tolerance < 0:
        raise ValueError("Tolerances must be nonnegative")
    mean = prediction.new_tensor(stats.y_mean, dtype=torch.float64)
    scale = prediction.new_tensor(stats.y_std, dtype=torch.float64)
    if not bool(torch.isfinite(mean).all() and torch.isfinite(scale).all() and (scale > 0).all()):
        raise ValueError("Invalid frozen normalization")
    physical = prediction.detach().double() * scale + mean
    sequence = seq_mask.bool()
    finite = torch.isfinite(physical)
    report = {"contract": "generated-numerical-audit-v1", "provenance": provenance,
              "absolute_tolerance": absolute_tolerance, "relative_tolerance": relative_tolerance,
              "stops_training_for_finite_violation": False, "channels": [], "historical_spo2": None}
    any_violation = torch.zeros(sequence.shape[0], dtype=torch.bool, device=physical.device)
    any_tolerant = torch.zeros_like(any_violation)
    any_nonfinite = False
    nonnegative = {"VO2", "VCO2", "VE", "HR", "Bf", "VT", "PetCO2", "PetO2", "SpO2"}
    for index, name in enumerate(names):
        if name not in nonnegative:
            raise ValueError(f"No preregistered numerical rule for {name}")
        value = physical[..., index]
        lower, upper = 0., (100. if name == "SpO2" else None)
        bad_finite = ~finite[..., index]
        low, low_tol = value < lower, value < -absolute_tolerance
        high = torch.zeros_like(low) if upper is None else value > upper
        high_tol = torch.zeros_like(low) if upper is None else value > upper + absolute_tolerance + relative_tolerance * upper
        item = {"channel": name, "lower": lower, "upper": upper}
        supports = {"all_generated": sequence}
        if observed_mask is not None:
            supports["observed_support"] = sequence & observed_mask[..., index].bool()
        for label, valid in supports.items():
            finite_valid = valid & ~bad_finite
            selected = value[finite_valid]
            item[label] = {
                "points": int(valid.sum()), "examinations": int(valid.any(1).sum()),
                "nonfinite": int((bad_finite & valid).sum()),
                "below_lower": int((low & valid).sum()), "above_upper": int((high & valid).sum()),
                "below_lower_tolerance": int((low_tol & valid).sum()),
                "above_upper_tolerance": int((high_tol & valid).sum()),
                "flagged_examinations": int(((low | high | bad_finite) & valid).any(1).sum()),
                "flagged_examinations_tolerance": int(((low_tol | high_tol | bad_finite) & valid).any(1).sum()),
                "minimum": float(selected.min()) if selected.numel() else None,
                "maximum": float(selected.max()) if selected.numel() else None,
                "maximum_lower_excursion": float((-selected).clamp_min(0).max()) if selected.numel() else None,
                "maximum_upper_excursion": (float((selected - upper).clamp_min(0).max()) if selected.numel() else None) if upper is not None else None,
            }
        report["channels"].append(item)
        any_violation |= ((low | high | bad_finite) & sequence).any(1)
        any_tolerant |= ((low_tol | high_tol | bad_finite) & sequence).any(1)
        any_nonfinite |= bool((bad_finite & sequence).any())
        if name == "SpO2":
            below, above = (value < 50.) & sequence, high & sequence
            report["historical_spo2"] = {
                "points": int(sequence.sum()), "examinations": int(sequence.any(1).sum()),
                "below_50_points": int(below.sum()), "below_50_examinations": int(below.any(1).sum()),
                "above_100_points": int(above.sum()), "above_100_examinations": int(above.any(1).sum()),
                "above_100_tolerance_points": int((high_tol & sequence).sum()),
                "above_100_tolerance_examinations": int((high_tol & sequence).any(1).sum()),
                "used_for_loss_or_selection": False,
            }
    report.update(flagged_examinations=int(any_violation.sum()),
                  flagged_examinations_tolerance=int(any_tolerant.sum()), nonfinite_failure=any_nonfinite)
    if any_nonfinite:
        raise NonfiniteGenerationError(report)
    return report
