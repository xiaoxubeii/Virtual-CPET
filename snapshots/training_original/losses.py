from __future__ import annotations

import torch
from torch.nn import functional as F

from .data import NormalizationStats
from .channels import CORE_CHANNELS, physical_bounds


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.float()
    return ((prediction - target).square() * weights).sum() / weights.sum().clamp_min(1.0)


def masked_flow_loss(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return masked_mse(prediction, target, mask)


def stopped_state_squared_loss(generated_state: torch.Tensor, source_state: torch.Tensor) -> torch.Tensor:
    """Mean per-record squared L2 norm, with only the source anchor detached."""
    return (generated_state.float() - source_state.detach().float()).square().sum(dim=-1).mean()


def source_curve_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    normalization_scale: list[float],
    curve_scale: list[float],
    channel_weights: list[float],
    quality: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, int]:
    """Per-source quality/validity-normalized curve error, then batch mean.

    Inputs are z-scores. Multiplication by normalization_scale / curve_scale
    recovers the physical residual divided by the frozen patent loss scale.
    Empty sources are excluded, counted, and never reported as perfect fits.
    """
    norm = prediction.new_tensor(normalization_scale, dtype=torch.float32)
    scale = prediction.new_tensor(curve_scale, dtype=torch.float32)
    channels = prediction.new_tensor(channel_weights, dtype=torch.float32)
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Curve scales must be finite and positive")
    if quality is None:
        quality = torch.ones_like(target, dtype=torch.float32)
    if not torch.isfinite(quality).all() or (quality < 0).any() or (quality > 1).any():
        raise ValueError("Source quality must be finite and within [0, 1]")
    weights = mask.float() * quality.float() * channels
    denominator = weights.sum(dim=(1, 2))
    valid_rows = denominator > 0
    skipped = int((~valid_rows).sum().item())
    if not valid_rows.any():
        return None, skipped
    # Mask before subtraction/squaring so missing NaNs cannot contaminate loss/gradients.
    pred = torch.where(weights > 0, prediction.float(), 0.0)
    truth = torch.where(weights > 0, target.float(), 0.0)
    error = ((pred - truth) * (norm / scale)).square()
    numerator = (error * weights).sum(dim=(1, 2))
    return (numerator[valid_rows] / denominator[valid_rows]).mean(), skipped


def variance_covariance_loss(state: torch.Tensor) -> torch.Tensor:
    """Regularize patient features before L2 normalization."""
    if state.shape[0] < 2:
        return state.new_tensor(0.0)
    std = torch.sqrt(state.var(dim=0) + 1.0e-4)
    variance = F.relu(1.0 - std).mean()
    centered = state - state.mean(dim=0)
    covariance = centered.T @ centered / (state.shape[0] - 1)
    covariance = covariance - torch.diag(torch.diag(covariance))
    return variance + covariance.square().sum() / state.shape[1]


def device_disentanglement_loss(patient_state: torch.Tensor, device_state: torch.Tensor) -> torch.Tensor:
    """Penalize batch-level linear dependence between patient and device codes."""
    if patient_state.shape[0] < 2 or device_state.shape[-1] == 0:
        return patient_state.new_tensor(0.0)
    patient = patient_state.float() - patient_state.float().mean(dim=0)
    device = device_state.float() - device_state.float().mean(dim=0)
    cross = patient.T @ device / (patient.shape[0] - 1)
    return cross.square().mean()


def pairwise_dependence_loss(source_state: torch.Tensor, generated_state: torch.Tensor) -> torch.Tensor:
    """Preserve between-patient geometry under a common target condition."""
    if source_state.shape[0] < 2:
        return source_state.new_tensor(0.0)
    source_distance = 1.0 - F.normalize(source_state.detach().float(), dim=-1) @ F.normalize(source_state.detach().float(), dim=-1).T
    generated_distance = 1.0 - F.normalize(generated_state.float(), dim=-1) @ F.normalize(generated_state.float(), dim=-1).T
    upper = torch.triu(torch.ones_like(source_distance, dtype=torch.bool), diagonal=1)
    return F.smooth_l1_loss(generated_distance[upper], source_distance[upper])


def stochastic_diversity_loss(samples: torch.Tensor, mask: torch.Tensor, floor: float) -> torch.Tensor:
    """Discourage identical outputs across independent flow-noise samples."""
    if samples.shape[0] < 2 or floor <= 0:
        return samples.new_tensor(0.0)
    valid = mask.float()
    differences = []
    for left in range(samples.shape[0] - 1):
        delta = (samples[left + 1 :] - samples[left]).abs() * valid
        denominator = valid.sum(dim=(1, 2)).clamp_min(1.0)
        differences.append(delta.sum(dim=(2, 3)) / denominator[None, :])
    per_record = torch.cat(differences, dim=0)
    return F.relu(floor - per_record).square().mean()


def physiology_loss(
    normalized_y: torch.Tensor,
    y_mask: torch.Tensor,
    seq_mask: torch.Tensor,
    phase: torch.Tensor,
    stats: NormalizationStats,
) -> torch.Tensor:
    mean = torch.tensor(stats.y_mean, device=normalized_y.device, dtype=normalized_y.dtype)
    std = torch.tensor(stats.y_std, device=normalized_y.device, dtype=normalized_y.dtype)
    y = normalized_y * std + mean
    valid = y_mask & seq_mask[:, :, None]
    names = stats.channel_names or (CORE_CHANNELS + ["SpO2"])[:len(stats.y_mean)]
    if len(names) != y.shape[-1]:
        raise ValueError("Missing channel identities for extended physiology loss")
    lower, upper = physical_bounds(names)
    lower_physical = torch.tensor(lower, device=y.device, dtype=y.dtype)
    upper_physical = torch.tensor(upper, device=y.device, dtype=y.dtype)
    lower_normalized = (lower_physical - mean) / std
    upper_normalized = (upper_physical - mean) / std
    bound_error = F.relu(lower_normalized - normalized_y) + F.relu(normalized_y - upper_normalized)
    bounds = (bound_error.square() * valid).sum() / valid.sum().clamp_min(1)
    if y.shape[1] > 1:
        delta = y[:, 1:] - y[:, :-1]
        adjacent = valid[:, 1:] & valid[:, :-1]
        scaled_delta = delta / std
        jump = (F.relu(scaled_delta.abs() - 4.0).square() * adjacent).sum() / adjacent.sum().clamp_min(1)
        recovery = phase[:, 1:].eq(2) & phase[:, :-1].eq(2) & seq_mask[:, 1:] & seq_mask[:, :-1]
        vo2_hr_increase = F.relu(delta[:, :, [0, 3]] / std[[0, 3]])
        recovery_loss = (vo2_hr_increase.square() * recovery[:, :, None]).sum() / recovery.sum().clamp_min(1)
        gas_opposition = F.relu(-(scaled_delta[:, :, 0] * scaled_delta[:, :, 1]) - 0.25)
        gas_support = adjacent[:, :, 0] & adjacent[:, :, 1]
        coupling_loss = (gas_opposition.square() * gas_support).sum() / gas_support.sum().clamp_min(1)
    else:
        jump = normalized_y.new_tensor(0.0)
        recovery_loss = normalized_y.new_tensor(0.0)
        coupling_loss = normalized_y.new_tensor(0.0)
    if y.shape[1] > 2:
        acceleration = normalized_y[:, 2:] - 2.0 * normalized_y[:, 1:-1] + normalized_y[:, :-2]
        triple = valid[:, 2:] & valid[:, 1:-1] & valid[:, :-2]
        roughness = (F.relu(acceleration.abs() - 2.0).square() * triple).sum() / triple.sum().clamp_min(1)
    else:
        roughness = normalized_y.new_tensor(0.0)
    return bounds + 0.1 * jump + 0.1 * recovery_loss + 0.05 * coupling_loss + 0.05 * roughness


def view_consistency_loss(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(first, second, dim=-1).mean()
