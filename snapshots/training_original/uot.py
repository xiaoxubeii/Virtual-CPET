from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np
import torch

from .config import UOTConfig
from .channels import summary_slices


@dataclass
class SparseTransportPlan:
    target_indices: np.ndarray
    probabilities: np.ndarray
    row_mass: np.ndarray
    effective_neighbors: np.ndarray
    supported: np.ndarray
    iterations: int
    max_change: float
    cost_scale: float
    candidate_hash: str = ""
    marginal_audit: dict | None = None
    pairing_mode: str = "uot"
    component_audit: dict | None = None
    candidate_indices: np.ndarray | None = None

    def validation_endpoints(
        self, source_indices: np.ndarray, rng: np.random.Generator,
    ) -> np.ndarray:
        """Use a frozen uniform draw for the ablation; preserve UOT top-1."""
        if self.pairing_mode == "uniform_candidates":
            return self.sample(source_indices, rng)
        return self.target_indices[source_indices, 0]

    def expectation_endpoints(
        self, source_indices: np.ndarray, count: int, rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        if count < 1:
            raise ValueError("Endpoint count must be positive")
        count = min(count, self.target_indices.shape[1])
        if self.pairing_mode == "uniform_candidates":
            # Four Monte Carlo endpoints retain the baseline compute budget,
            # without arbitrarily truncating equal-weight candidates by ID.
            targets = np.stack([self.sample(source_indices, rng) for _ in range(count)], axis=1)
            return targets, np.full(targets.shape, 1.0 / count, dtype=np.float64)
        targets = self.target_indices[source_indices, :count]
        weights = self.probabilities[source_indices, :count]
        return targets, weights / np.maximum(weights.sum(axis=1, keepdims=True), 1.0e-20)

    def sample(self, source_indices: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        result = np.empty(len(source_indices), dtype=np.int64)
        for out_i, source_i in enumerate(source_indices):
            probabilities = np.maximum(self.probabilities[source_i].astype(np.float64, copy=True), 0.0)
            total = float(probabilities.sum())
            if not np.isfinite(total) or total <= 0.0:
                probabilities.fill(1.0 / len(probabilities))
            else:
                probabilities /= total
                # Generator.choice applies a stricter sum check than allclose; force exact closure.
                probabilities[-1] = max(0.0, 1.0 - float(probabilities[:-1].sum()))
                probabilities /= probabilities.sum()
            result[out_i] = self.target_indices[source_i, rng.choice(len(probabilities), p=probabilities)]
        return result


def _pairwise_squared(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if torch.isfinite(a).all() and torch.isfinite(b).all():
        return torch.cdist(a, b, p=2).square()
    a_valid, b_valid = torch.isfinite(a), torch.isfinite(b)
    left, right = torch.where(a_valid, a, 0), torch.where(b_valid, b, 0)
    left_support, right_support = a_valid.to(a.dtype), b_valid.to(b.dtype)
    count = left_support @ right_support.T
    squared = (left.square() @ right_support.T + left_support @ right.square().T
               - 2 * left @ right.T).clamp_min(0)
    return squared * a.shape[1] / count.clamp_min(1)


def _sampled_median(value: torch.Tensor, max_samples: int = 1_000_000) -> torch.Tensor:
    flat = value.detach().reshape(-1)
    if flat.numel() > max_samples:
        stride = int(np.ceil(flat.numel() / max_samples))
        flat = flat[::stride]
    return torch.median(flat).clamp_min(1.0e-6)


def build_cpet_cost(
    source_state: torch.Tensor,
    target_state: torch.Tensor,
    source_summary: torch.Tensor,
    target_summary: torch.Tensor,
    source_static_raw: torch.Tensor,
    target_static_raw: torch.Tensor,
    candidate_topk: int,
    include_physiology: bool = True,
    component_weights: list[float] | None = None,
    phase_normalized: bool = False,
    diagnostics: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if source_summary.shape[1] != target_summary.shape[1]:
        raise ValueError("Source and reference summary layouts differ")
    layout = summary_slices(source_summary.shape[1])
    load = layout["load_history"]
    lag = layout["lag_response"]
    rel = layout["physiology_relations"]
    phase = layout["phase_occupancy"]
    static = layout["static_context"]
    d_u = _pairwise_squared(source_summary[:, load], target_summary[:, load])
    d_z = _pairwise_squared(source_state, target_state)
    d_lag = _pairwise_squared(source_summary[:, lag], target_summary[:, lag])
    d_rel = _pairwise_squared(source_summary[:, rel], target_summary[:, rel])
    d_phase = _pairwise_squared(source_summary[:, phase], target_summary[:, phase])
    d_static = _pairwise_squared(source_summary[:, static], target_summary[:, static])
    components = [d_u, d_z, d_lag, d_rel, d_phase, d_static]
    groups = [(source_summary[:, load], target_summary[:, load]),
              (source_state, target_state), (source_summary[:, lag], target_summary[:, lag]),
              (source_summary[:, rel], target_summary[:, rel]),
              (source_summary[:, phase], target_summary[:, phase]),
              (source_summary[:, static], target_summary[:, static])]
    available = [(torch.isfinite(a).float() @ torch.isfinite(b).float().T) > 0 for a, b in groups]
    normalized = []
    scales = []
    for component, support in zip(components, available):
        scale = _sampled_median(component[support]) if support.any() else component.new_tensor(1.0)
        normalized.append(component / scale)
        scales.append(float(scale))
    # Candidate retrieval always retains the original phase/count descriptors.
    # B3 changes the scoring component only, not the candidate graph.
    candidate_normalized = list(normalized)
    candidate_available = list(available)
    if phase_normalized:
        def phase_fraction(value):
            total = value.sum(1,keepdim=True)
            return torch.where(torch.isfinite(total) & (total > 0),value/total.clamp_min(1.e-12),float("nan"))
        source_phase = phase_fraction(source_summary[:,phase])
        target_phase = phase_fraction(target_summary[:,phase])
        d_phase = _pairwise_squared(source_phase,target_phase)
        available[4] = (torch.isfinite(source_phase).float() @ torch.isfinite(target_phase).float().T) > 0
        scale = _sampled_median(d_phase[available[4]]) if available[4].any() else d_phase.new_tensor(1.)
        normalized[4] = d_phase / scale
        scales[4] = float(scale)
    weights = torch.tensor(
        component_weights if component_weights is not None else [0.20, 0.30, 0.20, 0.15, 0.10, 0.05],
        device=source_state.device,
        dtype=source_state.dtype,
    )
    if not include_physiology:
        # Remove the CPET lag-response and cross-variable physiological terms
        # while retaining load, latent state, phase and static matching.
        weights[2:4] = 0.0
        weights = weights / weights.sum()
    if weights.shape != (6,) or not torch.isfinite(weights).all() or (weights < 0).any() or not weights.sum() > 0:
        raise ValueError("Invalid CPET component weights")
    if diagnostics is not None:
        diagnostics.update(component_names=["load","state","trend","ratio","phase","static"],
                           normalized_weights=(weights/weights.sum()).tolist(),scales=scales,
                           comparable_pairs=[int(s.sum()) for s in available],
                           phase_normalized_for_cost_only=phase_normalized)
    effective_weight = sum(weight * support for weight, support in zip(weights, available))
    cost = sum(weight * component * support for weight, component, support
               in zip(weights, normalized, available)) / effective_weight.clamp_min(1.0e-12)
    cost = cost.masked_fill(effective_weight == 0, float("inf"))
    source_gender = source_static_raw[:, 0].round().long()
    target_gender = target_static_raw[:, 0].round().long()
    source_age = source_static_raw[:, 1]
    target_age = target_static_raw[:, 1]
    candidate = source_gender[:, None].eq(target_gender[None, :]) & (
        (source_age[:, None] - target_age[None, :]).abs() <= 10.0
    )
    fixed_support = sum(candidate_available[index].float() for index in (0, 4, 5))
    fixed_cost = sum(candidate_normalized[index] * candidate_available[index] for index in (0, 4, 5))
    fixed_cost = (3 * fixed_cost / fixed_support.clamp_min(1)).masked_fill(fixed_support == 0, float("inf"))
    candidate &= torch.isfinite(fixed_cost) & torch.isfinite(cost)
    fixed_cost = fixed_cost.masked_fill(~candidate, float("inf"))
    topk = min(candidate_topk, target_state.shape[0])
    top_indices = torch.topk(fixed_cost, k=topk, largest=False, dim=1).indices
    top_mask = torch.zeros_like(candidate)
    top_mask.scatter_(1, top_indices, True)
    candidate = candidate & top_mask
    no_candidate = ~candidate.any(dim=1)
    if no_candidate.any():
        fallback_support = available[0].float() + available[5].float()
        fallback_cost = 2 * (normalized[0] * available[0] + normalized[5] * available[5]) / fallback_support.clamp_min(1)
        fallback_cost = fallback_cost.masked_fill((fallback_support == 0) | ~torch.isfinite(cost), float("inf"))
        fallback = torch.topk(fallback_cost[no_candidate], k=topk, largest=False, dim=1).indices
        rows = torch.nonzero(no_candidate, as_tuple=False).flatten()[:, None].expand_as(fallback)
        candidate[rows, fallback] = torch.isfinite(fallback_cost[rows, fallback])
    if not candidate.any(dim=1).all():
        raise ValueError("A source row has no candidate with comparable matching evidence")
    return cost, candidate


def build_transport_cost(
    source_state: torch.Tensor,
    target_state: torch.Tensor,
    source_summary: torch.Tensor,
    target_summary: torch.Tensor,
    source_static_raw: torch.Tensor,
    target_static_raw: torch.Tensor,
    cfg: UOTConfig,
    diagnostics: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cfg.cost_mode == "euclidean":
        cost = _pairwise_squared(source_state, target_state)
        topk = min(cfg.candidate_topk, target_state.shape[0])
        indices = torch.topk(cost, k=topk, largest=False, dim=1).indices
        candidate = torch.zeros_like(cost, dtype=torch.bool)
        candidate.scatter_(1, indices, True)
        if cfg.candidate_mode == "fixed_cpet":
            _, candidate = build_cpet_cost(source_state, target_state, source_summary, target_summary,
                                           source_static_raw, target_static_raw, cfg.candidate_topk)
        if diagnostics is not None:
            diagnostics.update(cost_mode="euclidean",candidate_policy=cfg.candidate_mode)
        return cost, candidate
    return build_cpet_cost(
        source_state,
        target_state,
        source_summary,
        target_summary,
        source_static_raw,
        target_static_raw,
        cfg.candidate_topk,
        include_physiology=cfg.cost_mode in {"cpet", "cpet_dynamic"},
        component_weights=cfg.component_weights,
        phase_normalized=cfg.phase_normalized,
        diagnostics=diagnostics,
    )


def transport_marginals(candidate_mask: torch.Tensor, dtype, mode: str):
    """Cost-independent priors; feasible mode has an explicit positive coupling witness."""
    n, m = candidate_mask.shape
    a = torch.full((n,), 1.0 / n, device=candidate_mask.device, dtype=dtype)
    if mode == "uniform":
        b = torch.full((m,), 1.0 / m, device=candidate_mask.device, dtype=dtype)
    elif mode == "candidate_feasible":
        degree = candidate_mask.sum(1)
        if (degree == 0).any() or (~candidate_mask.any(0)).any():
            raise ValueError("Feasible marginals require covered source and target nodes")
        b = (candidate_mask.to(dtype) * (a / degree)[:, None]).sum(0)
    else:
        raise ValueError(mode)
    return a, b


def generalized_sinkhorn(
    cost: torch.Tensor,
    candidate_mask: torch.Tensor,
    cfg: UOTConfig,
) -> tuple[torch.Tensor, int, float, float]:
    finite_cost = cost[candidate_mask]
    cost_scale = float(_sampled_median(finite_cost))
    normalized_cost = cost / cost_scale
    blocked = torch.tensor(1.0e4, device=cost.device, dtype=cost.dtype)
    normalized_cost = torch.where(candidate_mask, normalized_cost, blocked)
    n_source, n_target = cost.shape
    a, b = transport_marginals(candidate_mask, cost.dtype, cfg.marginal_mode)
    log_a, log_b = a.log(), b.log()
    log_k = -normalized_cost / cfg.epsilon
    if cfg.marginal_mode == "candidate_feasible":
        log_k = log_k.masked_fill(~candidate_mask, -torch.inf)
    if cfg.mass_mode == "balanced":
        tau_source = 1.0
        tau_target = 1.0
    else:
        tau_source = cfg.rho_source / (cfg.rho_source + cfg.epsilon)
        tau_target = cfg.rho_target / (cfg.rho_target + cfg.epsilon)
    log_u = torch.zeros_like(log_a)
    log_v = torch.zeros_like(log_b)
    max_change = float("inf")
    stable = 0
    iterations = 0
    for iteration in range(cfg.max_iter):
        new_log_u = tau_source * (log_a - torch.logsumexp(log_k + log_v[None, :], dim=1))
        new_log_v = tau_target * (log_b - torch.logsumexp(log_k + new_log_u[:, None], dim=0))
        max_change = float(torch.max(torch.abs(new_log_u - log_u)).item())
        log_u, log_v = new_log_u, new_log_v
        iterations = iteration + 1
        stable = stable + 1 if max_change < cfg.tolerance else 0
        if cfg.mass_mode == "balanced" and cfg.marginal_mode == "candidate_feasible":
            if iterations % 20 == 0 or iterations == cfg.max_iter:
                check = (log_u[:, None] + log_k + log_v[None, :]).exp()
                residual = max(float(((check.sum(1) - a).abs() / a).max()),
                               float(((check.sum(0) - b).abs() / b).max()))
                if residual <= cfg.balanced_residual_tolerance:
                    break
            continue
        if stable >= 5:
            break
    log_plan = log_u[:, None] + log_k + log_v[None, :]
    plan = torch.exp(log_plan).masked_fill(~candidate_mask, 0.0)
    if cfg.mass_mode == "balanced" and cfg.marginal_mode == "candidate_feasible":
        residual = max(float(((plan.sum(1) - a).abs() / a).max()),
                       float(((plan.sum(0) - b).abs() / b).max()))
        if not np.isfinite(residual) or residual > cfg.balanced_residual_tolerance:
            raise RuntimeError(f"Balanced marginal constraint failed: {residual}; iterations={iterations}")
    return plan, iterations, max_change, cost_scale


def sparse_plan_from_dense(plan: torch.Tensor, cfg: UOTConfig, metadata: tuple[int, float, float]) -> SparseTransportPlan:
    row_mass = plan.sum(dim=1)
    row_probabilities = plan / row_mass[:, None].clamp_min(1.0e-20)
    topk = min(cfg.endpoint_topk, plan.shape[1])
    probabilities, indices = torch.topk(row_probabilities, k=topk, dim=1)
    probabilities = probabilities / probabilities.sum(dim=1, keepdim=True).clamp_min(1.0e-20)
    entropy = -(row_probabilities.clamp_min(1.0e-20) * row_probabilities.clamp_min(1.0e-20).log()).sum(dim=1)
    effective = entropy.exp()
    expected_mass = 1.0 / plan.shape[0]
    supported = (row_mass >= cfg.row_mass_min_fraction * expected_mass) & (
        effective >= cfg.min_effective_neighbors
    )
    iterations, max_change, cost_scale = metadata
    return SparseTransportPlan(
        target_indices=indices.cpu().numpy().astype(np.int32),
        probabilities=probabilities.cpu().numpy().astype(np.float64),
        row_mass=row_mass.cpu().numpy().astype(np.float64),
        effective_neighbors=effective.cpu().numpy().astype(np.float64),
        supported=supported.cpu().numpy(),
        iterations=iterations,
        max_change=max_change,
        cost_scale=cost_scale,
    )


def restrict_to_covered_targets(
    cost: torch.Tensor,
    candidate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drop reference endpoints with no admissible incoming edge.

    The returned target map converts column indices in the restricted graph
    back to column indices in the original reference pool.
    """
    covered_targets = candidate.any(dim=0)
    target_map = torch.nonzero(covered_targets, as_tuple=False).flatten()
    if target_map.numel() == 0:
        raise ValueError("Candidate graph contains no covered reference endpoints")
    return cost[:, covered_targets], candidate[:, covered_targets], target_map


def solve_uot(
    source_state: torch.Tensor,
    target_state: torch.Tensor,
    source_summary: torch.Tensor,
    target_summary: torch.Tensor,
    source_static_raw: torch.Tensor,
    target_static_raw: torch.Tensor,
    cfg: UOTConfig,
    dynamic: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> SparseTransportPlan:
    diagnostics = {}
    cost, candidate = build_transport_cost(
        source_state, target_state, source_summary, target_summary,
        source_static_raw, target_static_raw, cfg,diagnostics=diagnostics,
    )
    graph = candidate.cpu().numpy()
    width = int(graph.sum(1).max())
    candidate_indices = np.full((len(graph),width),-1,dtype=np.int32)
    for row,mask in enumerate(graph):
        eligible = np.flatnonzero(mask)
        candidate_indices[row,:len(eligible)] = eligible
    if cfg.pairing_mode == "uniform_candidates":
        # Preserve the full fixed candidate graph. No cost-based reweighting,
        # transport solver, marginal balancing, or transport-mass eligibility.
        graph = candidate.cpu().numpy()
        counts = graph.sum(axis=1)
        if not counts.all():
            raise ValueError("Uniform pairing requires at least one candidate per source")
        width = int(counts.max())
        indices = np.zeros((len(graph), width), dtype=np.int32)
        probabilities = np.zeros((len(graph), width), dtype=np.float64)
        for row, mask in enumerate(graph):
            eligible = np.flatnonzero(mask)
            indices[row] = eligible[0]  # Zero-probability padding is never sampled.
            indices[row, :len(eligible)] = eligible
            probabilities[row, :len(eligible)] = 1.0 / len(eligible)
        return SparseTransportPlan(
            target_indices=indices, probabilities=probabilities,
            row_mass=np.full(len(graph), 1.0 / len(graph)),
            effective_neighbors=counts.astype(np.float64),
            supported=np.ones(len(graph), dtype=bool), iterations=0,
            max_change=0.0, cost_scale=1.0,
            candidate_hash=hashlib.sha256(graph.tobytes()).hexdigest(),
            pairing_mode="uniform_candidates",
            component_audit=diagnostics,candidate_indices=candidate_indices,
            marginal_audit={
                "pairing_mode": "uniform_candidates", "transport_solver_used": False,
                "original_target_count": int(graph.shape[1]),
                "covered_target_count": int(graph.any(axis=0).sum()),
                "candidate_count_min": int(counts.min()),
                "candidate_count_max": int(counts.max()),
                "blocked_mass": 0.0,
                "endpoint_expectation": "equal-weight Monte Carlo draws from all candidates",
            },
        )
    if cfg.cost_mode == "cpet_dynamic":
        from .dynamic_transport import masked_pair_distance
        if dynamic is None:
            raise ValueError("Dynamic CPET cost requires observed dynamic descriptors")
        response = masked_pair_distance(*dynamic)
        cost = ((1 - cfg.dynamic_weight) * cost / _sampled_median(cost[candidate])
                + cfg.dynamic_weight * response / _sampled_median(response[candidate]))
    # Candidate construction guarantees at least one endpoint for every source,
    # but a strict age/sex graph can leave some reference records disconnected.
    # Such targets have zero feasible prior mass and cannot participate in any
    # admissible coupling. Remove them explicitly before constructing feasible
    # marginals, then map sparse endpoint indices back to the full reference pool.
    original_candidate = candidate
    covered_targets = candidate.any(dim=0)
    cost, candidate, target_map = restrict_to_covered_targets(cost, candidate)
    dense, iterations, max_change, cost_scale = generalized_sinkhorn(cost, candidate, cfg)
    result = sparse_plan_from_dense(dense, cfg, (iterations, max_change, cost_scale))
    mapped_indices = target_map.cpu().numpy()[result.target_indices]
    result.target_indices = mapped_indices.astype(np.int32, copy=False)
    result.candidate_hash = hashlib.sha256(original_candidate.cpu().numpy().tobytes()).hexdigest()
    result.candidate_indices = candidate_indices
    result.component_audit = diagnostics
    a, b = transport_marginals(candidate, dense.dtype, cfg.marginal_mode)
    result.marginal_audit = {
        "mode": cfg.marginal_mode,
        "original_target_count": int(original_candidate.shape[1]),
        "covered_target_count": int(covered_targets.sum()),
        "dropped_uncovered_target_count": int((~covered_targets).sum()),
        "prior_sha256": hashlib.sha256(a.cpu().numpy().tobytes() + b.cpu().numpy().tobytes()).hexdigest(),
        "row_max_relative_residual": float(((dense.sum(1) - a).abs() / a).max()),
        "column_max_relative_residual": float(((dense.sum(0) - b).abs() / b).max()),
        "blocked_mass": float(dense[~candidate].sum()),
        "target_prior_min": float(b.min()), "target_prior_max": float(b.max()),
        "dense_total_mass": float(dense.sum()),
    }
    return result
