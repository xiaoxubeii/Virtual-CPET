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
from .conditioning import generator_condition, query_support_mask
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
