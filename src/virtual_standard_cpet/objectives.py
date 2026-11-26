"""Differentiable ODE state preservation and source-curve reconstruction."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .config import TrainingConfig
from .data import NormalizationStats
from .losses import source_curve_loss, stopped_state_squared_loss
from .model import VirtualStandardCPET
from .numerical_audit import audit_generated


@dataclass
class ODEReconstruction:
    standardized: torch.Tensor
    standardized_state: torch.Tensor
    reconstructed: torch.Tensor
    state_loss: torch.Tensor
    cycle_loss: torch.Tensor | None
    skipped_source_rows: int
    generated_samples: torch.Tensor
    numerical_audits: list[dict] = field(default_factory=list)


def ode_reconstruction(
    model: VirtualStandardCPET,
    source_state: torch.Tensor,
    source: dict[str, torch.Tensor],
    target: dict[str, torch.Tensor],
    cfg: TrainingConfig,
    stats: NormalizationStats,
    noise_bank: torch.Tensor | None = None,
    source_device_state: torch.Tensor | None = None,
    fixed_forward_anchor: torch.Tensor | None = None,
) -> ODEReconstruction:
    """ODE -> sample mean -> re-encode -> ODE -> sample mean -> curve loss.

    Target supplies only the sampled reference's actual load/phase/validity and
    device conditions, never its observed physiological curve. Patient static
    background remains that of the source. Each direction reuses r_m exactly;
    a new bank is sampled on every call (batch), not a deployment noise bank.
    """
    if stats.cycle_y_scale is None:
        raise ValueError("ODE training requires frozen training-only cycle_y_scale")
    expected_shape = (cfg.ode_noise_samples, *source["y"].shape)
    if noise_bank is None:
        noise_bank = torch.randn(expected_shape, device=source_state.device, dtype=source["y"].dtype)
    if tuple(noise_bank.shape) != expected_shape:
        raise ValueError(f"Expected common noise bank shape {expected_shape}")
    if target["load"].shape[:2] != source["load"].shape[:2]:
        raise ValueError("Forward/reverse queries must share the padded time grid")
    query = {key: value for key, value in target.items() if key != "y"}
    query["static"] = source["static"]
    query["y_mask"] = target["y_mask"] & target["seq_mask"][:, :, None]
    if stats.preprocessing_version:
        from .conditioning import generator_condition
        query = generator_condition(source, query)
    if model.cfg.source_anchor:
        query["anchor"] = fixed_forward_anchor if fixed_forward_anchor is not None else model.source_anchor(source, target)
    if model.cfg.condition_on_device_state:
        if source_device_state is None:
            raise ValueError("source_device_state is required for device-state conditioning")
        query["source_device_state"] = source_device_state
    audits = []
    def generate(state,condition,noise,route):
        value = model.generate(state,condition,steps=cfg.ode_steps,noise=noise,
                               checkpoint_steps=cfg.ode_checkpoint)
        if cfg.numerical_audit_only:
            audits.append(audit_generated(value,condition["seq_mask"],stats,
                          observed_mask=condition["y_mask"],provenance=route))
        return value
    generated_samples = torch.stack([generate(source_state,query,noise,"forward") for noise in noise_bank])
    generated = generated_samples.mean(dim=0)
    standardized = dict(query, y=generated)
    if stats.preprocessing_version:
        standardized["y_mask"] = query["input_y_mask"] & torch.isfinite(generated)
    standardized_out = model.encode(standardized, adversarial_alpha=0.0)
    state = standardized_out["state"]
    reverse = dict(source)
    if stats.preprocessing_version:
        reverse = generator_condition(standardized, reverse)
    if model.cfg.source_anchor:
        reverse["anchor"] = model.source_anchor(standardized, source)
    if model.cfg.condition_on_device_state:
        reverse["source_device_state"] = standardized_out["device_state"]
    reconstructed = torch.stack([generate(state,reverse,noise,"cycle") for noise in noise_bank]).mean(dim=0)
    cycle, skipped = source_curve_loss(
        reconstructed, source["y"], source["y_mask"] & source["seq_mask"][:, :, None],
        stats.y_std, stats.cycle_y_scale, cfg.cycle_channel_weights,
        quality=source.get("y_quality"),
    )
    return ODEReconstruction(
        generated, state, reconstructed,
        stopped_state_squared_loss(state, source_state), cycle, skipped,
        generated_samples,
        audits,
    )
