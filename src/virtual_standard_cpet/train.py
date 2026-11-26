from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, default_collate

from .audit_data import build_audit
from .config import ExperimentConfig, load_config
from .channels import physical_bounds, summary_slices
from .data import (
    CPETTensorDataset,
    NormalizationStats,
    compute_normalization,
    load_study_splits,
    physiology_summaries,
)
from .losses import (
    device_disentanglement_loss,
    masked_flow_loss,
    masked_mse,
    pairwise_dependence_loss,
    physiology_loss,
    stochastic_diversity_loss,
    variance_covariance_loss,
    view_consistency_loss,
)
from .model import StateEncoder, VirtualStandardCPET, update_ema
from .patent import generator_condition, query_support_mask
from .objectives import ode_reconstruction
from .dynamic_transport import dynamic_descriptors, local_support_mask
from .uot import SparseTransportPlan, solve_uot
from .utils import append_jsonl, atomic_json, git_revision, move_batch, save_yaml, set_seed, utc_now
from .numerical_audit import audit_generated, require_finite


def _strict_optimizer_guard(model, loss, cfg, *, gradients=False):
    if not cfg.training.numerical_audit_only:
        return
    require_finite(loss,"training total loss")
    for name,parameter in model.named_parameters():
        require_finite(parameter,f"parameter {name}")
        if gradients and parameter.grad is not None:
            require_finite(parameter.grad,f"unscaled gradient {name}")


def _batch_from_indices(dataset: CPETTensorDataset, indices: Iterable[int], device: torch.device) -> dict[str, Any]:
    batch = default_collate([dataset[int(i)] for i in indices])
    return move_batch(batch, device)


@torch.no_grad()
def _encode_indices(
    encoder: StateEncoder,
    dataset: CPETTensorDataset,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    encoder.eval()
    states = []
    for start in range(0, len(indices), batch_size):
        batch = _batch_from_indices(dataset, indices[start : start + batch_size], device)
        states.append(
            encoder(
                batch["y"], batch["y_mask"], batch["load"], batch["phase"],
                batch["seq_mask"], batch["static"], batch["device"], 0.0,
            )["state"].cpu()
        )
    return torch.cat(states, dim=0)


def _save_checkpoint(
    path: Path,
    model: VirtualStandardCPET,
    ema_encoder: StateEncoder,
    optimizer: torch.optim.Optimizer,
    stage: str,
    epoch: int,
    best_validation: float,
    stats: NormalizationStats,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "ema_encoder": ema_encoder.state_dict(),
            "optimizer": optimizer.state_dict(),
            "stage": stage,
            "epoch": epoch,
            "best_validation": best_validation,
            "normalization": stats.__dict__,
        },
        path,
    )


def _pretrain_epoch(
    model: VirtualStandardCPET,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    cfg: ExperimentConfig,
) -> dict[str, float]:
    model.train()
    totals = {"loss": 0.0, "mask": 0.0, "response": 0.0, "adv": 0.0, "device": 0.0,
              "disentangle": 0.0, "var": 0.0, "view": 0.0}
    count = 0
    autocast_enabled = cfg.training.amp and device.type == "cuda"
    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        selected = (
            torch.rand_like(batch["y"]) < cfg.training.mask_probability
        ) & batch["y_mask"]
        corrupted = dict(batch)
        corrupted["y"] = batch["y"].masked_fill(selected, 0.0)
        corrupted["y_mask"] = batch["y_mask"] & ~selected
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=autocast_enabled):
            first = model.encode(corrupted)
            mask_loss = masked_mse(first["reconstruction"], batch["y"], selected)
            next_mask = batch["y_mask"][:, 1:] & batch["y_mask"][:, :-1]
            response_loss = masked_mse(first["load_response"][:, :-1], batch["y"][:, 1:], next_mask)
            adv_loss = F.cross_entropy(first["domain_logits"], batch["device"])
            if cfg.model.disentangle_device:
                device_loss = F.cross_entropy(first["device_logits"], batch["device"])
                disentangle_loss = device_disentanglement_loss(first["state"], first["device_state"])
            else:
                device_loss = adv_loss.new_zeros(())
                disentangle_loss = adv_loss.new_zeros(())
            var_loss = variance_covariance_loss(first["state_raw"])
            jittered = dict(corrupted)
            jittered["y"] = corrupted["y"] + 0.01 * torch.randn_like(corrupted["y"]) * corrupted["y_mask"]
            second_state = model.encode(jittered, adversarial_alpha=0.0)["state"]
            view_loss = view_consistency_loss(first["state"], second_state)
            loss = (
                cfg.training.lambda_mask * mask_loss
                + 0.2 * response_loss
                + cfg.training.lambda_adversarial * adv_loss
                + cfg.training.lambda_device * device_loss
                + cfg.training.lambda_disentangle * disentangle_loss
                + cfg.training.lambda_variance * var_loss
                + cfg.training.lambda_view * view_loss
            )
        _strict_optimizer_guard(model,loss,cfg)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        _strict_optimizer_guard(model,loss,cfg,gradients=True)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        _strict_optimizer_guard(model,loss,cfg)
        values = {
            "loss": loss, "mask": mask_loss, "response": response_loss,
            "adv": adv_loss, "device": device_loss, "disentangle": disentangle_loss,
            "var": var_loss, "view": view_loss,
        }
        for key, value in values.items():
            totals[key] += float(value.detach())
        count += 1
    return {key: value / max(count, 1) for key, value in totals.items()}


def _self_flow_epoch(
    model: VirtualStandardCPET,
    dataset: CPETTensorDataset,
    reference_indices: np.ndarray,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    cfg: ExperimentConfig,
    rng: np.random.Generator,
) -> dict[str, float]:
    model.train()
    order = rng.permutation(reference_indices)
    total = 0.0
    batches = 0
    autocast_enabled = cfg.training.amp and device.type == "cuda"
    for start in range(0, len(order), cfg.training.batch_size):
        batch = _batch_from_indices(dataset, order[start : start + cfg.training.batch_size], device)
        if cfg.data.patent_contract:
            batch = generator_condition(batch, batch)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=autocast_enabled):
            encoded = model.encode(batch)
            state = encoded["state"]
            anchor = batch["y"] if cfg.model.source_anchor else None
            velocity, target_velocity, _, _ = model.flow_matching(
                state, batch, anchor=anchor, source_device_state=encoded["device_state"]
            )
            loss = masked_flow_loss(velocity, target_velocity, batch["y_mask"] & batch["seq_mask"][:, :, None])
        _strict_optimizer_guard(model,loss,cfg)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        _strict_optimizer_guard(model,loss,cfg,gradients=True)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        _strict_optimizer_guard(model,loss,cfg)
        total += float(loss.detach())
        batches += 1
    return {"loss": total / max(batches, 1)}


def _build_plan(
    ema_encoder: StateEncoder,
    dataset: CPETTensorDataset,
    source_indices: np.ndarray,
    target_indices: np.ndarray,
    summaries: torch.Tensor,
    device: torch.device,
    cfg: ExperimentConfig,
) -> SparseTransportPlan:
    source_state = _encode_indices(ema_encoder, dataset, source_indices, device, cfg.training.batch_size)
    target_state = _encode_indices(ema_encoder, dataset, target_indices, device, cfg.training.batch_size)
    source_summary = summaries[source_indices]
    target_summary = summaries[target_indices]
    source_raw = torch.from_numpy(dataset.records.static[source_indices])
    target_raw = torch.from_numpy(dataset.records.static[target_indices])
    dynamic = None
    if cfg.uot.cost_mode == "cpet_dynamic":
        values, masks = dynamic_descriptors(dataset)
        dynamic = (values[source_indices].to(device), masks[source_indices].to(device),
                   values[target_indices].to(device), masks[target_indices].to(device))
    # Cost construction and dense UOT are GPU-accelerated; the sparse result is returned on CPU.
    return solve_uot(
        source_state.to(device), target_state.to(device), source_summary.to(device), target_summary.to(device),
        source_raw.to(device), target_raw.to(device), cfg.uot, dynamic=dynamic,
    )


def _plan_endpoint_audit(
    plan: SparseTransportPlan,
    comparator: SparseTransportPlan,
    dataset: CPETTensorDataset,
    source_indices: np.ndarray,
    target_indices: np.ndarray,
    summaries: torch.Tensor,
    channels: list[str],
) -> dict[str, Any]:
    primary_top1 = plan.target_indices[:, 0]
    comparator_top1 = comparator.target_indices[:, 0]
    topk_overlap = []
    js_values = []
    for row in range(len(primary_top1)):
        left_indices = plan.target_indices[row]
        right_indices = comparator.target_indices[row]
        left_set = set(left_indices.tolist())
        right_set = set(right_indices.tolist())
        topk_overlap.append(len(left_set & right_set) / max(len(left_set | right_set), 1))
        union = sorted(left_set | right_set)
        left_map = dict(zip(left_indices.tolist(), plan.probabilities[row].tolist()))
        right_map = dict(zip(right_indices.tolist(), comparator.probabilities[row].tolist()))
        left = np.asarray([left_map.get(index, 0.0) for index in union], dtype=np.float64)
        right = np.asarray([right_map.get(index, 0.0) for index in union], dtype=np.float64)
        left /= max(float(left.sum()), 1.0e-20)
        right /= max(float(right.sum()), 1.0e-20)
        midpoint = 0.5 * (left + right)
        left_term = np.zeros_like(left)
        right_term = np.zeros_like(right)
        left_positive = left > 0.0
        right_positive = right > 0.0
        left_term[left_positive] = left[left_positive] * np.log(
            left[left_positive] / np.maximum(midpoint[left_positive], 1.0e-20)
        )
        right_term[right_positive] = right[right_positive] * np.log(
            right[right_positive] / np.maximum(midpoint[right_positive], 1.0e-20)
        )
        js_values.append(float(0.5 * (left_term.sum() + right_term.sum())))

    primary_global = target_indices[primary_top1]
    comparator_global = target_indices[comparator_top1]
    records = dataset.records
    common_y = records.y_mask[primary_global] & records.y_mask[comparator_global]
    endpoint_mae: dict[str, float | None] = {}
    for channel_index, channel in enumerate(channels):
        mask = common_y[:, :, channel_index]
        if mask.any():
            delta = np.abs(
                records.y[primary_global, :, channel_index]
                - records.y[comparator_global, :, channel_index]
            )
            endpoint_mae[channel] = float(delta[mask].mean())
        else:
            endpoint_mae[channel] = None
    common_load = records.seq_mask[primary_global] & records.seq_mask[comparator_global]
    load_delta = np.abs(records.load[primary_global, :, 0] - records.load[comparator_global, :, 0])

    source_summary = summaries[source_indices].numpy()
    target_summary = summaries[target_indices].numpy()
    component_slices = summary_slices(summaries.shape[1])
    component_slices.pop("means")
    summary_match = {}
    for name, component_slice in component_slices.items():
        primary_delta = source_summary[:, component_slice] - target_summary[primary_top1, component_slice]
        comparator_delta = source_summary[:, component_slice] - target_summary[comparator_top1, component_slice]
        summary_match[name] = {
            "primary_mse": float(np.square(primary_delta[np.isfinite(primary_delta)]).mean()) if np.isfinite(primary_delta).any() else None,
            "ordinary_euclidean_ot_mse": float(np.square(comparator_delta[np.isfinite(comparator_delta)]).mean()) if np.isfinite(comparator_delta).any() else None,
            "primary_compared_components": int(np.isfinite(primary_delta).sum()),
            "comparator_compared_components": int(np.isfinite(comparator_delta).sum()),
        }
    return {
        "contract_version": "cpet-uot-endpoint-audit-v1",
        "pairing_mode": plan.pairing_mode,
        "ordinary_ot_comparison_applicable": plan.pairing_mode == "uot",
        "source_rows": int(len(primary_top1)),
        "top1_endpoint_changed_fraction": float(np.mean(primary_top1 != comparator_top1)),
        "mean_topk_jaccard": float(np.mean(topk_overlap)),
        "mean_plan_js_divergence": float(np.mean(js_values)),
        "flow_target_velocity_identity": "With shared noise, v_target=Y_endpoint-noise; endpoint delta equals target-velocity delta.",
        "top1_flow_endpoint_mae_by_channel": endpoint_mae,
        "top1_endpoint_load_mae": float(load_delta[common_load].mean()) if common_load.any() else None,
        "cpet_summary_match": summary_match,
    }


def _joint_epoch(
    model: VirtualStandardCPET,
    ema_encoder: StateEncoder,
    dataset: CPETTensorDataset,
    source_indices: np.ndarray,
    target_indices: np.ndarray,
    plan: SparseTransportPlan,
    endpoint_plan: SparseTransportPlan,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    cfg: ExperimentConfig,
    stats: NormalizationStats,
    rng: np.random.Generator,
    evidence_path: Path | None = None,
) -> dict[str, float | int | None]:
    model.train()
    support_plan = endpoint_plan if cfg.training.source_support_plan == "endpoint" else plan
    supported_local = np.flatnonzero(support_plan.supported)
    if len(supported_local) == 0:
        raise RuntimeError("UOT produced no supported source rows")
    order = rng.permutation(supported_local)
    names = ["loss", "flow", "state", "cycle", "physics", "dependence", "diversity",
             "adv", "device", "disentangle", "view", "mask", "var", "uot_alignment"]
    totals = {name: 0.0 for name in names}
    batches = 0
    cycle_batches = 0
    skipped_source_rows = 0
    skipped_optimizer_batches = 0
    ode_batches = 0
    ode_source_rows = 0
    auxiliary_batches = 0
    flow_valid_points = flow_original_points = flow_empty_sources = 0
    numerical_audits = []
    autocast_enabled = cfg.training.amp and device.type == "cuda"
    for start in range(0, len(order), cfg.training.batch_size):
        local_source = order[start : start + cfg.training.batch_size]
        global_source = source_indices[local_source]
        source = _batch_from_indices(dataset, global_source, device)
        if cfg.uot.endpoint_objective == "expected":
            local_targets, endpoint_weights = endpoint_plan.expectation_endpoints(
                local_source, cfg.uot.endpoint_expectation_topk, rng,
            )
            endpoint_count = local_targets.shape[1]
        else:
            endpoint_count = 1
            local_targets = endpoint_plan.sample(local_source, rng)[:, None]
            endpoint_weights = np.ones((len(local_source), 1), dtype=np.float64)
        global_targets = target_indices[local_targets.reshape(-1)]
        multi_target = _batch_from_indices(dataset, global_targets, device)
        multi_target["static"] = source["static"].repeat_interleave(endpoint_count, dim=0)
        multi_target["device"] = torch.zeros_like(multi_target["device"])
        if cfg.data.patent_contract:
            repeated_source = {key: value.repeat_interleave(endpoint_count, dim=0)
                               for key, value in source.items() if isinstance(value, torch.Tensor)}
            multi_target = generator_condition(repeated_source, multi_target)
        if cfg.training.cycle_objective == "ode_reconstruction":
            # One actual query j sampled from the same retained transport row;
            # the main Flow objective still integrates all Top-K endpoints.
            query_columns = np.asarray([
                rng.choice(endpoint_count, p=weights) for weights in endpoint_weights
            ])
            query_targets = local_targets[np.arange(len(local_source)), query_columns]
        else:
            query_targets = local_targets[:, 0]
        target = _batch_from_indices(dataset, target_indices[query_targets], device)
        target["static"] = source["static"]
        target["device"] = torch.zeros_like(source["device"])
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=autocast_enabled):
            source_out = model.encode(source)
            shared_noise = torch.randn_like(source["y"])
            shared_tau = torch.rand(len(local_source), device=device)
            multi_source = {
                key: value.repeat_interleave(endpoint_count, dim=0)
                for key, value in source.items() if isinstance(value, torch.Tensor)
            }
            multi_anchor = model.source_anchor(multi_source, multi_target) if cfg.model.source_anchor else None
            velocity, target_velocity, multi_endpoint_proxy, _ = model.flow_matching(
                source_out["state"].repeat_interleave(endpoint_count, dim=0),
                multi_target,
                noise=shared_noise.repeat_interleave(endpoint_count, dim=0),
                tau=shared_tau.repeat_interleave(endpoint_count),
                anchor=multi_anchor,
                source_device_state=source_out["device_state"].repeat_interleave(endpoint_count, dim=0),
            )
            if cfg.training.numerical_audit_only:
                require_finite(velocity[multi_target["seq_mask"]],"joint native prediction")
                if cfg.model.generator_mode == "direct_tcn":
                    numerical_audits.append(audit_generated(velocity,multi_target["seq_mask"],stats,
                                            multi_target["y_mask"],provenance="training_endpoint"))
            multi_support = multi_target["y_mask"] & multi_target["seq_mask"][:, :, None]
            flow_original_points += int(multi_support.sum())
            if cfg.training.local_flow_support:
                repeated_source = {k: source[k].repeat_interleave(endpoint_count, dim=0)
                                   for k in ("load", "phase", "seq_mask", "y_mask")}
                multi_support = local_support_mask(repeated_source, multi_target, stats.load_std)
            flow_valid_points += int(multi_support.sum())
            squared_error = (velocity - target_velocity).square() * multi_support
            per_endpoint_flow = squared_error.sum(dim=(1, 2)) / multi_support.sum(dim=(1, 2)).clamp_min(1)
            weight_tensor = torch.as_tensor(
                endpoint_weights,
                device=device,
                dtype=per_endpoint_flow.dtype,
            )
            valid_endpoint = multi_support.sum(dim=(1, 2)).reshape(len(local_source), endpoint_count) > 0
            weight_tensor = weight_tensor * valid_endpoint
            total_weight = weight_tensor.sum(dim=1)
            flow_empty_sources += int((total_weight == 0).sum())
            weighted_flow = (per_endpoint_flow.reshape(len(local_source), endpoint_count) * weight_tensor).sum(dim=1)
            flow_loss = (weighted_flow[total_weight > 0] / total_weight[total_weight > 0]).mean() if (total_weight > 0).any() else velocity.sum() * 0.
            state_loss = cycle_loss = physics = dependence_loss = diversity_loss = None
            if cfg.model.query_only:
                # Source metadata has already been copied into the permitted
                # query static fields. No source encoder, reconstruction,
                # identity/cycle or source-mask auxiliary is evaluated here.
                if batches % cfg.training.ode_every_batches == 0:
                    aux_count=min(cfg.training.ode_aux_batch_size or len(local_source),len(local_source))
                    aux_target={key:value[:aux_count] for key,value in target.items() if isinstance(value,torch.Tensor)}
                    zero_state=aux_target["static"].new_zeros((aux_count,cfg.model.state_dim))
                    samples=torch.stack([model.generate(zero_state,aux_target,steps=cfg.training.ode_steps,
                                         checkpoint_steps=(cfg.model.generator_mode == 'ode'
                                                           and cfg.training.ode_checkpoint))
                                         for _ in range(cfg.training.ode_noise_samples)])
                    support=aux_target["y_mask"] & aux_target["seq_mask"][...,None]
                    for draw,generated in enumerate(samples):
                        numerical_audits.append(audit_generated(generated,aux_target["seq_mask"],stats,support,
                                                provenance=f"query_only_training_draw_{draw}"))
                    diversity_loss=stochastic_diversity_loss(samples,support,cfg.training.diversity_floor)
                    ode_batches+=1;ode_source_rows+=aux_count
            elif cfg.training.cycle_objective == "ode_reconstruction":
                if batches % cfg.training.ode_every_batches == 0:
                    aux_count = min(cfg.training.ode_aux_batch_size or len(local_source), len(local_source))
                    selected = torch.randperm(len(local_source), device=device)[:aux_count]
                    aux_source = {key: value[selected] for key, value in source.items() if isinstance(value, torch.Tensor)}
                    aux_target = {key: value[selected] for key, value in target.items() if isinstance(value, torch.Tensor)}
                    reconstruction = ode_reconstruction(
                        model, source_out["state"][selected], aux_source, aux_target, cfg.training, stats,
                        source_device_state=source_out["device_state"][selected],
                    )
                    state_loss = reconstruction.state_loss
                    cycle_loss = reconstruction.cycle_loss
                    support = aux_target["y_mask"] & aux_target["seq_mask"][:, :, None]
                    if not cfg.training.numerical_audit_only:
                        physics = physiology_loss(
                            reconstruction.standardized, support, aux_target["seq_mask"], aux_target["phase"], stats,
                        )
                    numerical_audits.extend(reconstruction.numerical_audits)
                    dependence_loss = pairwise_dependence_loss(
                        source_out["state"][selected], reconstruction.standardized_state,
                    )
                    diversity_loss = stochastic_diversity_loss(
                        reconstruction.generated_samples, support, cfg.training.diversity_floor,
                    )
                    skipped_source_rows += reconstruction.skipped_source_rows
                    ode_batches += 1
                    ode_source_rows += aux_count
            else:
                # Explicit historical mode: do not relabel old experiments as ODE training.
                generated_y = multi_endpoint_proxy.reshape(
                    len(local_source), endpoint_count, *multi_endpoint_proxy.shape[1:]
                )[:, 0]
                support = target["y_mask"] & target["seq_mask"][:, :, None]
                standardized = dict(target, y=generated_y, y_mask=support)
                if cfg.data.patent_contract:
                    standardized["y_mask"] = query_support_mask(source, target) & torch.isfinite(generated_y)
                standardized_out = model.encode(standardized, adversarial_alpha=0.0)
                state_loss = (1.0 - F.cosine_similarity(source_out["state"], standardized_out["state"], dim=-1)).mean()
                cycle_velocity, cycle_target, _, _ = model.flow_matching(
                    standardized_out["state"], generator_condition(standardized, source) if cfg.data.patent_contract else source,
                    source_device_state=standardized_out["device_state"],
                )
                cycle_loss = masked_flow_loss(
                    cycle_velocity, cycle_target, source["y_mask"] & source["seq_mask"][:, :, None]
                )
                if not cfg.training.numerical_audit_only:
                    physics = physiology_loss(generated_y, support, target["seq_mask"], target["phase"], stats)
            adv_loss = flow_loss.new_zeros(()) if cfg.model.query_only else F.cross_entropy(source_out["domain_logits"], source["device"])
            if cfg.model.disentangle_device and not cfg.model.query_only:
                device_loss = F.cross_entropy(source_out["device_logits"], source["device"])
                disentangle_loss = device_disentanglement_loss(
                    source_out["state"], source_out["device_state"],
                )
            else:
                device_loss = adv_loss.new_zeros(())
                disentangle_loss = adv_loss.new_zeros(())
            if cfg.model.query_only:
                view_loss=mask_loss=var_loss=flow_loss.new_zeros(())
            else:
                jittered = dict(source)
                jittered["y"] = source["y"] + 0.01 * torch.randn_like(source["y"]) * source["y_mask"]
                view_state = model.encode(jittered, adversarial_alpha=0.0)["state"]
                view_loss = view_consistency_loss(source_out["state"], view_state)
                masked = (torch.rand_like(source["y"]) < cfg.training.mask_probability) & source["y_mask"]
                mask_loss = masked_mse(source_out["reconstruction"], source["y"], masked)
                var_loss = variance_covariance_loss(source_out["state_raw"])
            if cfg.training.lambda_uot_alignment > 0.0:
                uot_local_target = plan.sample(local_source, rng)
                uot_global_target = target_indices[uot_local_target]
                uot_target = _batch_from_indices(dataset, uot_global_target, device)
                uot_target_state = model.encode(uot_target, adversarial_alpha=0.0)["state"]
                uot_alignment = (
                    1.0 - F.cosine_similarity(source_out["state"], uot_target_state, dim=-1)
                ).mean()
            else:
                uot_alignment = flow_loss.new_zeros(())
            loss = (
                flow_loss
                + cfg.training.lambda_adversarial * adv_loss
                + cfg.training.lambda_device * device_loss
                + cfg.training.lambda_disentangle * disentangle_loss
                + cfg.training.lambda_view * view_loss
                + cfg.training.lambda_mask * mask_loss
                + cfg.training.lambda_variance * var_loss
                + cfg.training.lambda_uot_alignment * uot_alignment
            )
            # Sparse auxiliary updates deliberately change the training schedule.
            # No inverse-frequency multiplier or single-step proxy on skipped batches.
            if state_loss is not None:
                loss = loss + cfg.training.lambda_state * state_loss
            if physics is not None:
                loss = loss + cfg.training.lambda_physics * physics
            if cycle_loss is not None:
                loss = loss + cfg.training.lambda_cycle * cycle_loss
            if dependence_loss is not None:
                loss = loss + cfg.training.lambda_dependence * dependence_loss
            if diversity_loss is not None:
                loss = loss + cfg.training.lambda_diversity * diversity_loss
        _strict_optimizer_guard(model,loss,cfg)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        _strict_optimizer_guard(model,loss,cfg,gradients=True)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        _strict_optimizer_guard(model,loss,cfg)
        step_skipped = scaler.get_scale() < previous_scale
        skipped_optimizer_batches += int(step_skipped)
        if not step_skipped and ema_encoder is not None:
            update_ema(ema_encoder, model.encoder, cfg.training.ema_decay)
        values = {
            "loss": loss, "flow": flow_loss, "state": state_loss, "cycle": cycle_loss,
            "physics": physics, "dependence": dependence_loss, "diversity": diversity_loss,
            "adv": adv_loss, "device": device_loss, "disentangle": disentangle_loss,
            "view": view_loss, "mask": mask_loss, "var": var_loss,
            "uot_alignment": uot_alignment,
        }
        for name, value in values.items():
            if value is not None:
                totals[name] += float(value.detach())
        cycle_batches += int(cycle_loss is not None)
        auxiliary_batches += int(state_loss is not None or diversity_loss is not None)
        batches += 1
        if evidence_path is not None:
            append_jsonl(evidence_path,{"batch":batches,"source_indices":global_source.tolist(),
                "source_examination_ids":dataset.records.exam_ids[global_source].astype(str).tolist(),
                "endpoint_indices":global_targets.reshape(len(local_source),endpoint_count).tolist(),
                "endpoint_weights":endpoint_weights.tolist(),"query_indices":target_indices[query_targets].tolist(),
                "observed_supervised_points":int(multi_support.sum()),"loss":float(loss.detach()),
                "optimizer_step_skipped":step_skipped})
    metrics = {name: value / max(batches, 1) for name, value in totals.items()}
    metrics.update(flow_support_fraction=flow_valid_points / max(flow_original_points, 1),
                   flow_supervised_points=flow_valid_points, flow_empty_sources=flow_empty_sources)
    metrics["cycle"] = totals["cycle"] / cycle_batches if cycle_batches else None
    for name in ("state", "physics", "dependence", "diversity"):
        metrics[name] = totals[name] / auxiliary_batches if auxiliary_batches else None
    metrics["auxiliary_weighted_contribution_per_batch"] = (
        cfg.training.lambda_state * totals["state"] + cfg.training.lambda_cycle * totals["cycle"]
        + cfg.training.lambda_physics * totals["physics"]
        + cfg.training.lambda_dependence * totals["dependence"]
        + cfg.training.lambda_diversity * totals["diversity"]
    ) / max(batches, 1)
    metrics["training_batches"] = batches
    metrics["ode_batches"] = ode_batches
    metrics["ode_source_rows"] = ode_source_rows
    metrics["ode_batch_fraction"] = ode_batches / max(batches, 1)
    metrics["cycle_skipped_source_rows"] = skipped_source_rows
    metrics["cycle_supervised_batches"] = cycle_batches
    metrics["optimizer_skipped_batches"] = skipped_optimizer_batches
    if cfg.training.numerical_audit_only:
        metrics["physics"] = None
        metrics["numerical_audits"] = numerical_audits
    if cfg.model.query_only:
        for name in ("state","cycle","dependence","adv","device","disentangle","view","mask","var","uot_alignment"):
            metrics[name]=None
    return metrics


@torch.no_grad()
def _validation_flow(
    model: VirtualStandardCPET,
    dataset: CPETTensorDataset,
    reference_indices: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> float:
    model.eval()
    losses = []
    generator = torch.Generator(device=device).manual_seed(17)
    for start in range(0, len(reference_indices), batch_size):
        batch = _batch_from_indices(dataset, reference_indices[start : start + batch_size], device)
        if dataset.records.preprocessing_version:
            batch = generator_condition(batch, batch)
        encoded = model.encode(batch, adversarial_alpha=0.0)
        state = encoded["state"]
        noise = torch.randn(batch["y"].shape, device=device, generator=generator)
        tau = torch.full((batch["y"].shape[0],), 0.5, device=device)
        anchor = batch["y"] if model.cfg.source_anchor else None
        velocity, target, _, _ = model.flow_matching(
            state, batch, noise=noise, tau=tau, anchor=anchor,
            source_device_state=encoded["device_state"],
        )
        losses.append(float(masked_flow_loss(velocity, target, batch["y_mask"]).cpu()))
    return float(np.mean(losses)) if losses else math.inf


@torch.no_grad()
def _validation_fullcurve(
    model: VirtualStandardCPET,
    dataset: CPETTensorDataset,
    source_indices: np.ndarray,
    target_indices: np.ndarray,
    plan: SparseTransportPlan,
    device: torch.device,
    cfg: ExperimentConfig,
    stats: NormalizationStats,
) -> dict[str, float | bool]:
    """Inference-aligned validation used for full-curve checkpoint selection."""
    model.eval()
    supported = np.flatnonzero(plan.supported)[: cfg.training.fullcurve_selection_records]
    if len(supported) == 0:
        return {"cycle": math.inf, "state": math.inf, "physics": math.inf,
                "dependence": math.inf, "diversity": math.inf,
                "bound_violation_rate": 1.0, "passes_gate": False}
    validation_cfg = copy.deepcopy(cfg.training)
    validation_cfg.ode_steps = cfg.training.fullcurve_selection_steps
    validation_cfg.ode_checkpoint = False
    totals = {name: 0.0 for name in ("cycle", "state", "physics", "dependence", "diversity")}
    batches = violations = supported_points = 0
    mean = torch.as_tensor(stats.y_mean, device=device)
    std = torch.as_tensor(stats.y_std, device=device)
    lower_values, upper_values = physical_bounds(cfg.data.channels)
    lower = torch.tensor(lower_values, device=device)
    upper = torch.tensor(upper_values, device=device)
    for start in range(0, len(supported), min(cfg.training.batch_size, 16)):
        local = supported[start : start + min(cfg.training.batch_size, 16)]
        source = _batch_from_indices(dataset, source_indices[local], device)
        endpoint = plan.validation_endpoints(local, np.random.default_rng(1701 + start))
        target = _batch_from_indices(dataset, target_indices[endpoint], device)
        target["static"] = source["static"]
        target["device"] = torch.zeros_like(source["device"])
        encoded = model.encode(source, adversarial_alpha=0.0)
        state = encoded["state"]
        generator = torch.Generator(device=device).manual_seed(1701 + start)
        noise = torch.randn(
            (validation_cfg.ode_noise_samples, *source["y"].shape),
            device=device, generator=generator,
        )
        result = ode_reconstruction(
            model, state, source, target, validation_cfg, stats, noise,
            source_device_state=encoded["device_state"],
        )
        support = target["y_mask"] & target["seq_mask"][:, :, None]
        values = {
            "cycle": result.cycle_loss if result.cycle_loss is not None else state.new_tensor(float("inf")),
            "state": result.state_loss,
            "physics": physiology_loss(result.standardized, support, target["seq_mask"], target["phase"], stats),
            "dependence": pairwise_dependence_loss(state, result.standardized_state),
            "diversity": stochastic_diversity_loss(result.generated_samples, support, validation_cfg.diversity_floor),
        }
        for name, value in values.items():
            totals[name] += float(value.cpu())
        physical = result.standardized * std + mean
        outside = ((physical < lower) | (physical > upper)) & support
        violations += int(outside.sum())
        supported_points += int(support.sum())
        batches += 1
    metrics = {name: value / max(batches, 1) for name, value in totals.items()}
    metrics["bound_violation_rate"] = violations / max(supported_points, 1)
    metrics["passes_gate"] = bool(
        all(np.isfinite(value) for value in metrics.values())
        and metrics["bound_violation_rate"] <= cfg.training.fullcurve_selection_bound_limit
    )
    return metrics


def _smoke_overrides(cfg: ExperimentConfig) -> None:
    cfg.data.max_train_records = 256
    cfg.data.max_val_records = 96
    cfg.data.max_external_records = 96
    cfg.model.hidden_dim = 48
    cfg.model.state_dim = 24
    cfg.model.condition_dim = 24
    cfg.model.num_heads = 4
    cfg.model.encoder_layers = 1
    cfg.model.flow_layers = 1
    cfg.model.ff_dim = 96
    cfg.model.lag_kernels = [3, 5]
    cfg.uot.candidate_topk = 16
    cfg.uot.endpoint_topk = 8
    # Small smoke subsets can converge more slowly under the balanced
    # comparator used for the endpoint audit even though the primary plan is
    # unbalanced. Keep the production tolerance and allow more iterations.
    cfg.uot.max_iter = 1000
    cfg.training.batch_size = 16
    cfg.training.pretrain_epochs = 1
    cfg.training.self_flow_epochs = 1
    cfg.training.joint_epochs = 2
    cfg.training.early_stopping_patience = 3
    cfg.training.ode_steps = 4
    cfg.training.ode_noise_samples = 1
    cfg.evaluation.ode_steps = 4
    cfg.evaluation.noise_samples = 2
    cfg.evaluation.max_internal_records = 64
    cfg.evaluation.max_external_records = 64


def train(config_path: str, run_id: str, smoke: bool = False) -> Path:
    cfg = load_config(config_path)
    if cfg.training.fixed_selection_dir:
        if smoke:
            raise ValueError("Fixed r2 training must not silently apply smoke overrides")
        from .fixed_training import train_fixed_protocol
        return train_fixed_protocol(cfg,config_path,run_id)
    if cfg.data.patent_contract and not cfg.data.template_exam_id:
        raise ValueError("Select data.template_exam_id from patent_cli --list-templates before starting a run")
    if smoke:
        _smoke_overrides(cfg)
        if cfg.data.patent_contract:
            cfg.data.max_steps = 240
    set_seed(cfg.training.seed)
    root = Path(__file__).resolve().parent.parent
    run_dir = root / "virtual_standard_cpet" / "runs" / run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Run directory already exists and is not empty: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(run_dir / "config.resolved.yaml", cfg.to_dict())
    objective_contract = {
        "version": (
            "direct-temporal-source-anchor-v1"
            if cfg.model.generator_mode == "direct_tcn"
            else ("fullcurve-source-anchor-v1" if cfg.model.source_anchor else ("ode-source-curve-v1" if cfg.training.cycle_objective == "ode_reconstruction" else "legacy-proxy-flow-v1"))
        ),
        "generator_mode": cfg.model.generator_mode,
        "cycle_objective": cfg.training.cycle_objective,
        "ode_solver": "rk4" if cfg.model.generator_mode == "ode" else None,
        "ode_steps": cfg.training.ode_steps if cfg.model.generator_mode == "ode" else None,
        "noise_samples": cfg.training.ode_noise_samples,
        "sample_summary": "arithmetic_mean",
        "common_forward_reverse_noise": cfg.training.cycle_objective == "ode_reconstruction",
        "state_anchor_stop_gradient": cfg.training.cycle_objective == "ode_reconstruction",
        "channel_weights": cfg.training.cycle_channel_weights,
        "source_anchor": cfg.model.source_anchor,
        "anchor_input_enabled": cfg.model.anchor_input_enabled,
        "anchor_coordinates": "within-phase progress plus normalized workload",
        "anchor_noise_scale": cfg.model.anchor_noise_scale,
        "patient_device_disentanglement": cfg.model.disentangle_device,
        "device_state_dim": cfg.model.device_state_dim if cfg.model.disentangle_device else 0,
        "condition_on_device_state": cfg.model.condition_on_device_state,
        "input_dependence_loss": "pairwise patient-state geometry" if cfg.training.lambda_dependence > 0 else None,
        "anti_collapse_loss": "minimum stochastic sample separation" if cfg.training.lambda_diversity > 0 else None,
        "checkpoint_selection": "reference flow plus gated full-curve audit" if cfg.model.source_anchor else "reference flow",
        "quality_policy": "binary observed validity; Q=1 on valid H5 positions",
        "generation_support": "source-to-query per-channel workload support for input; endpoint observation mask for supervision" if cfg.data.patent_contract else "sampled reference observation and sequence masks; not full deployment gate",
        "local_flow_support": cfg.training.local_flow_support,
        "local_support_contract": "Main flow only: same phase, <=20 W, <=0.25 phase progress, observed channel; no splicing; auxiliaries unchanged",
        "query_selection": "transport-weighted sample within retained endpoints" if cfg.training.cycle_objective == "ode_reconstruction" else "first endpoint",
        "source_sha256": {
            name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in ("model.py", "train.py", "objectives.py", "losses.py", "data.py", "config.py", "uot.py", "dynamic_transport.py", "patent.py")
        },
    }
    if cfg.training.cycle_objective == "legacy_flow_matching":
        objective_contract.update(ode_solver=None, ode_steps=None, noise_samples=None,
                                  sample_summary="single_step_endpoint_proxy")
    else:
        objective_contract.update(
            ode_every_batches=cfg.training.ode_every_batches,
            ode_aux_batch_size=cfg.training.ode_aux_batch_size,
            auxiliary_weighting="nominal coefficients on scheduled batches only; no frequency compensation",
        )
        if cfg.model.generator_mode == "ode" and (cfg.training.ode_every_batches != 1 or cfg.training.ode_aux_batch_size is not None):
            objective_contract["version"] = "ode-source-curve-v2-scheduled"
    atomic_json(run_dir / "training_objectives.json", objective_contract)
    audit = build_audit(run_dir / "config.resolved.yaml", run_dir / "data_audit.json")

    train_records, val_records, _, split_info = load_study_splits(cfg.data)
    stats = compute_normalization(train_records, cfg.data.standard_device)
    if cfg.data.patent_contract:
        from .patent import freeze_template
        query = freeze_template(train_records, stats, cfg.data.template_exam_id)
        atomic_json(run_dir / "standard_query.json", query)
        objective_contract["preprocessing_version"] = stats.preprocessing_version
        objective_contract["deployment_query_sha256"] = query["sha256"]
        objective_contract["phase_progress"] = "actual elapsed time, stage endpoints, gaps preserved"
        objective_contract["condition_mask"] = "training and deployment: source-query range support; real endpoint observations used only for supervision"
    stats.save(run_dir / "normalization.json")
    objective_contract["cycle_scale_method"] = "training IQR / 1.349, std fallback for zero IQR"
    objective_contract["cycle_y_scale"] = stats.cycle_y_scale
    atomic_json(run_dir / "training_objectives.json", objective_contract)
    train_dataset = CPETTensorDataset(train_records, stats)
    val_dataset = CPETTensorDataset(val_records, stats)
    source_indices = train_records.source_indices(cfg.data.standard_device)
    target_indices = train_records.reference_indices(cfg.data.standard_device)
    val_reference = val_records.reference_indices(cfg.data.standard_device)
    val_source = val_records.source_indices(cfg.data.standard_device)
    if len(source_indices) == 0 or len(target_indices) == 0 or len(val_reference) == 0:
        raise ValueError(
            f"Insufficient domain records: source={len(source_indices)}, target={len(target_indices)}, val_target={len(val_reference)}"
        )
    summaries = physiology_summaries(
        train_dataset, preserve_missing=cfg.data.patent_contract or cfg.training.summary_preserve_missing)
    val_summaries = physiology_summaries(
        val_dataset, preserve_missing=cfg.data.patent_contract or cfg.training.summary_preserve_missing)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VirtualStandardCPET(cfg.model, channels=len(cfg.data.channels), static_dim=len(cfg.data.static_columns)).to(device)
    ema_encoder = model.ema_encoder().to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": cfg.training.encoder_lr},
            {"params": model.flow.parameters(), "lr": cfg.training.flow_lr},
        ],
        weight_decay=cfg.training.weight_decay,
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=cfg.training.amp and device.type == "cuda",
        init_scale=cfg.training.amp_init_scale if cfg.training.cycle_objective == "ode_reconstruction" else 65536.0,
    )
    loader = DataLoader(
        train_dataset, batch_size=cfg.training.batch_size, shuffle=True,
        num_workers=cfg.training.num_workers, pin_memory=device.type == "cuda",
    )
    rng = np.random.default_rng(cfg.training.seed)
    history_path = run_dir / "history.jsonl"
    best_validation = math.inf
    best_path = run_dir / "checkpoints" / "best.pt"

    for epoch in range(cfg.training.pretrain_epochs):
        metrics = _pretrain_epoch(model, loader, optimizer, scaler, device, cfg)
        update_ema(ema_encoder, model.encoder, cfg.training.ema_decay)
        record = {"stage": "masked_pretraining", "epoch": epoch + 1, "created_at": utc_now(), **metrics}
        append_jsonl(history_path, record)
        print(json.dumps(record), flush=True)
    _save_checkpoint(
        run_dir / "checkpoints" / "pretrain.pt", model, ema_encoder, optimizer,
        "masked_pretraining", cfg.training.pretrain_epochs, best_validation, stats,
    )

    for epoch in range(cfg.training.self_flow_epochs):
        metrics = _self_flow_epoch(model, train_dataset, target_indices, optimizer, scaler, device, cfg, rng)
        update_ema(ema_encoder, model.encoder, cfg.training.ema_decay)
        validation = _validation_flow(model, val_dataset, val_reference, device, cfg.training.batch_size)
        record = {"stage": "target_self_flow", "epoch": epoch + 1, "validation_flow": validation, "created_at": utc_now(), **metrics}
        append_jsonl(history_path, record)
        print(json.dumps(record), flush=True)
    _save_checkpoint(
        run_dir / "checkpoints" / "self_flow.pt", model, ema_encoder, optimizer,
        "target_self_flow", cfg.training.self_flow_epochs, best_validation, stats,
    )

    plan: SparseTransportPlan | None = None
    endpoint_plan: SparseTransportPlan | None = None
    validation_plan: SparseTransportPlan | None = None
    patience = 0
    for epoch in range(cfg.training.joint_epochs):
        if plan is None or epoch % cfg.uot.plan_update_epochs == 0:
            plan = _build_plan(
                ema_encoder, train_dataset, source_indices, target_indices,
                summaries, device, cfg,
            )
            ordinary_cfg = copy.deepcopy(cfg)
            ordinary_cfg.uot.cost_mode = "euclidean"
            ordinary_cfg.uot.mass_mode = "balanced"
            # The balanced Euclidean plan is an audit comparator only. Some
            # later encoder states need more Sinkhorn iterations to satisfy the
            # same residual tolerance; do not abort primary training at 200.
            ordinary_cfg.uot.max_iter = max(ordinary_cfg.uot.max_iter, 1000)
            ordinary_plan = plan if cfg.uot.pairing_mode == "uniform_candidates" else _build_plan(
                ema_encoder, train_dataset, source_indices, target_indices,
                summaries, device, ordinary_cfg,
            )
            endpoint_plan = ordinary_plan if cfg.uot.flow_endpoint_mode == "euclidean" else plan
            validation_plan = _build_plan(
                ema_encoder, val_dataset, val_source, val_reference,
                val_summaries, device, cfg,
            )
            plan_dir = run_dir / "uot"
            plan_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                plan_dir / f"plan_epoch_{epoch + 1:03d}.npz",
                target_indices=plan.target_indices,
                probabilities=plan.probabilities,
                row_mass=plan.row_mass,
                effective_neighbors=plan.effective_neighbors,
                supported=plan.supported,
            )
            np.savez_compressed(
                plan_dir / f"flow_endpoint_plan_epoch_{epoch + 1:03d}.npz",
                target_indices=endpoint_plan.target_indices,
                probabilities=endpoint_plan.probabilities,
                row_mass=endpoint_plan.row_mass,
                effective_neighbors=endpoint_plan.effective_neighbors,
                supported=endpoint_plan.supported,
            )
            atomic_json(
                plan_dir / f"endpoint_effect_epoch_{epoch + 1:03d}.json",
                {
                    "primary_cost_mode": cfg.uot.cost_mode,
                    "primary_mass_mode": cfg.uot.mass_mode,
                    "flow_endpoint_mode": cfg.uot.flow_endpoint_mode,
                    "endpoint_objective": cfg.uot.endpoint_objective,
                    "endpoint_expectation_topk": cfg.uot.endpoint_expectation_topk,
                    "ordinary_comparator": {
                        "applicable": cfg.uot.pairing_mode == "uot",
                        "cost_mode": "euclidean",
                        "mass_mode": "balanced",
                    },
                    **_plan_endpoint_audit(
                        plan,
                        ordinary_plan,
                        train_dataset,
                        source_indices,
                        target_indices,
                        summaries,
                        cfg.data.channels,
                    ),
                },
            )
            atomic_json(
                plan_dir / f"plan_epoch_{epoch + 1:03d}.json",
                {
                    "iterations": plan.iterations,
                    "pairing_mode": cfg.uot.pairing_mode,
                    "candidate_sha256": plan.candidate_hash,
                    "marginal_audit": plan.marginal_audit,
                    "flow_endpoint_marginal_audit": endpoint_plan.marginal_audit,
                    "ordinary_marginal_audit": ordinary_plan.marginal_audit,
                    "max_change": plan.max_change,
                    "cost_scale": plan.cost_scale,
                    "supported_rows": int(plan.supported.sum()),
                    "total_rows": int(len(plan.supported)),
                    "cost_mode": cfg.uot.cost_mode,
                    "mass_mode": cfg.uot.mass_mode,
                    "flow_endpoint_mode": cfg.uot.flow_endpoint_mode,
                },
            )
        assert endpoint_plan is not None
        metrics = _joint_epoch(
            model, ema_encoder, train_dataset, source_indices, target_indices, plan,
            endpoint_plan, optimizer, scaler, device, cfg, stats, rng,
        )
        validation_flow = _validation_flow(model, val_dataset, val_reference, device, cfg.training.batch_size)
        if cfg.model.source_anchor:
            assert validation_plan is not None
            fullcurve = _validation_fullcurve(
                model, val_dataset, val_source, val_reference, validation_plan,
                device, cfg, stats,
            )
            validation = (
                validation_flow
                + cfg.training.lambda_cycle * float(fullcurve["cycle"])
                + cfg.training.lambda_state * float(fullcurve["state"])
                + cfg.training.lambda_physics * float(fullcurve["physics"])
                + cfg.training.lambda_dependence * float(fullcurve["dependence"])
                + cfg.training.lambda_diversity * float(fullcurve["diversity"])
                + 10.0 * max(
                    float(fullcurve["bound_violation_rate"])
                    - cfg.training.fullcurve_selection_bound_limit,
                    0.0,
                )
            )
        else:
            fullcurve = None
            validation = validation_flow
        record = {
            "stage": "uot_flow_joint", "epoch": epoch + 1,
            "validation_flow": validation_flow, "validation_selection_score": validation,
            "validation_fullcurve": fullcurve,
            "uot_supported_fraction": float(plan.supported.mean()), "created_at": utc_now(), **metrics,
            "uot_cost_mode": cfg.uot.cost_mode,
            "uot_mass_mode": cfg.uot.mass_mode,
            "flow_endpoint_mode": cfg.uot.flow_endpoint_mode,
            "endpoint_objective": cfg.uot.endpoint_objective,
            "cycle_objective": cfg.training.cycle_objective,
        }
        append_jsonl(history_path, record)
        print(json.dumps(record), flush=True)
        _save_checkpoint(
            run_dir / "checkpoints" / "last.pt", model, ema_encoder, optimizer,
            "uot_flow_joint", epoch + 1, min(best_validation, validation), stats,
        )
        if validation < best_validation:
            best_validation = validation
            patience = 0
            _save_checkpoint(best_path, model, ema_encoder, optimizer, "uot_flow_joint", epoch + 1, validation, stats)
        else:
            patience += 1
            if patience >= cfg.training.early_stopping_patience:
                break

    if not best_path.exists():
        _save_checkpoint(best_path, model, ema_encoder, optimizer, "final", 0, best_validation, stats)
    manifest = {
        "contract_version": "virtual-standard-cpet-v1",
        "run_id": run_id,
        "created_at": utc_now(),
        "status": "training_complete",
        "independent_from": ["pace_former", "pipelines/v4"],
        "time_grid_seconds": 10,
        "standard_device": "COSMED",
        "training_objectives": objective_contract,
        "transport_design": {
            "cost_mode": cfg.uot.cost_mode,
            "mass_mode": cfg.uot.mass_mode,
            "flow_endpoint_mode": cfg.uot.flow_endpoint_mode,
            "endpoint_objective": cfg.uot.endpoint_objective,
            "endpoint_expectation_topk": cfg.uot.endpoint_expectation_topk,
            "lambda_uot_alignment": cfg.training.lambda_uot_alignment,
            "lambda_cycle": cfg.training.lambda_cycle,
            "gate_enabled": cfg.evaluation.enable_gate,
        },
        "git_revision": git_revision(),
        "smoke": smoke,
        "data": {
            "train_records": len(train_records),
            "validation_records": len(val_records),
            "source_train_records": len(source_indices),
            "reference_train_records": len(target_indices),
            "reference_validation_records": len(val_reference),
            "subject_split": split_info,
        },
        "artifacts": {
            "best_checkpoint": str(best_path.relative_to(run_dir)),
            "last_checkpoint": "checkpoints/last.pt",
            "pretrain_checkpoint": "checkpoints/pretrain.pt",
            "self_flow_checkpoint": "checkpoints/self_flow.pt",
            "normalization": "normalization.json",
            "data_audit": "data_audit.json",
            "history": "history.jsonl",
        },
        "best_validation_score": best_validation,
        "selection_contract": "reference self-flow plus gated full-curve cycle/state/physics/dependence/diversity" if cfg.model.source_anchor else "reference self-flow",
    }
    atomic_json(run_dir / "manifest.json", manifest)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the standalone 10-second COSMED virtual-standard CPET model.")
    parser.add_argument("--config", default="virtual_standard_cpet/config.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run_dir = train(args.config, args.run_id, smoke=args.smoke)
    print(json.dumps({"run_dir": str(run_dir.resolve()), "status": "training_complete"}), flush=True)


if __name__ == "__main__":
    main()
