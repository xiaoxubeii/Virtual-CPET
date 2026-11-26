from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.alpha * grad_output, None


def gradient_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    return GradientReversalFunction.apply(x, alpha)


def sinusoidal_embedding(value: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    frequency = torch.exp(
        torch.arange(half, device=value.device, dtype=value.dtype)
        * (-math.log(10_000.0) / max(half - 1, 1))
    )
    angles = value.reshape(-1, 1) * frequency.reshape(1, -1)
    result = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if result.shape[-1] < dim:
        result = F.pad(result, (0, dim - result.shape[-1]))
    return result


class MultiScaleLagModule(nn.Module):
    def __init__(self, dim: int, kernels: list[int], dropout: float):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(dim, dim, kernel, groups=dim, padding=0),
                    nn.GELU(),
                    nn.Conv1d(dim, dim, 1),
                )
                for kernel in kernels
            ]
        )
        self.kernels = kernels
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        outputs = []
        for kernel, branch in zip(self.kernels, self.branches):
            padded = F.pad(xt, (kernel - 1, 0))
            outputs.append(branch(padded).transpose(1, 2))
        return self.out(torch.stack(outputs, dim=0).mean(dim=0))


class CPETLoadResponseAttention(nn.Module):
    """Channel-specific causal attention over workload changes.

    A physiological channel at time t reads workload events at j <= t. Its
    score combines content, a query/event phase bias, and a patient-dependent
    lag preference. The signed workload change is the attended value.
    """

    def __init__(self, cfg: ModelConfig, channels: int):
        super().__init__()
        self.channels = channels
        self.phases = cfg.num_phases
        self.rank = cfg.load_response_rank
        self.max_lag = cfg.load_response_max_lag_steps
        self.use_stage = cfg.load_response_use_stage
        self.use_lag = cfg.load_response_use_lag
        self.use_patient = cfg.load_response_use_patient
        self.query = nn.Linear(cfg.hidden_dim, channels * self.rank)
        self.key = nn.Linear(2 + self.phases, channels * self.rank)
        self.phase_bias = nn.Parameter(torch.zeros(self.phases, self.phases, channels))
        self.lag_parameters = nn.Linear(cfg.state_dim, channels * self.phases * 2)
        self.patient_gain = nn.Linear(cfg.state_dim, channels)
        nn.init.zeros_(self.lag_parameters.weight)
        nn.init.zeros_(self.lag_parameters.bias)
        with torch.no_grad():
            self.lag_parameters.bias[0::2] = -math.log(3.0)
            self.lag_parameters.bias[1::2] = 7.0
        nn.init.zeros_(self.patient_gain.weight)
        nn.init.constant_(self.patient_gain.bias, 0.1)

    def forward(
        self,
        hidden: torch.Tensor,
        load: torch.Tensor,
        phase: torch.Tensor,
        state: torch.Tensor,
        seq_mask: torch.Tensor,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch, steps, _ = hidden.shape
        phase = phase.clamp(0, self.phases - 1)
        # The first sample is a workload level, not an observed change event.
        change = F.pad(load[:, 1:, 0] - load[:, :-1, 0], (1, 0))
        change = change * seq_mask
        phase_features = F.one_hot(phase, self.phases).to(load.dtype)
        if not self.use_stage:
            phase_features = torch.zeros_like(phase_features)
        event = torch.cat((load, change[..., None], phase_features), dim=-1)
        query = self.query(hidden).view(batch, steps, self.channels, self.rank).permute(0, 2, 1, 3)
        key = self.key(event).view(batch, steps, self.channels, self.rank).permute(0, 2, 1, 3)
        score = torch.einsum("bctr,bcjr->bctj", query, key) / math.sqrt(self.rank)

        if self.use_stage:
            stage_bias = self.phase_bias[phase[:, :, None], phase[:, None, :]]
            score = score + stage_bias.permute(0, 3, 1, 2)
        if self.use_lag:
            patient = state if self.use_patient else torch.zeros_like(state)
            parameters = self.lag_parameters(patient).view(batch, self.channels, self.phases, 2)
            # A stage ablation must also remove stage selection of the lag
            # kernel; otherwise phase information still reaches the response.
            lag_phase = phase if self.use_stage else torch.zeros_like(phase)
            selected = parameters.gather(
                2, lag_phase[:, None, :, None].expand(batch, self.channels, steps, 2)
            )
            center = torch.sigmoid(selected[..., 0]) * self.max_lag
            width = F.softplus(selected[..., 1]) + 1.0
            index = torch.arange(steps, device=load.device)
            distance = (index[:, None] - index[None, :]).to(load.dtype)
            score = score - 0.5 * ((distance[None, None] - center[..., None]) / width[..., None]).square()

        index = torch.arange(steps, device=load.device)
        lag = index[:, None] - index[None, :]
        available = (lag >= 0) & (lag <= self.max_lag)
        event_mask = change.abs() > 1.0e-6
        available = available[None, None] & seq_mask[:, None, None, :] & event_mask[:, None, None, :]
        # Independent event gates preserve cumulative ramp responses: a
        # softmax average of equal workload increments cannot identify delay.
        weights = torch.sigmoid(score.float()).to(score.dtype) * available
        response = torch.einsum("bctj,bj->btc", weights, change)
        patient = state if self.use_patient else torch.zeros_like(state)
        # Signed gain permits falling channels such as SpO2 to respond to
        # increasing work without forcing the backbone to cancel this branch.
        gain = torch.tanh(self.patient_gain(patient))
        response = response * gain[:, None, :] * seq_mask[:, :, None]
        if return_weights:
            return response, weights * seq_mask[:, None, :, None]
        return response


class ConditionedConformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        ff_dim: int,
        condition_dim: int,
        kernels: list[int],
        dropout: float,
    ):
        super().__init__()
        self.ff1_norm = nn.LayerNorm(dim)
        self.ff1 = nn.Sequential(nn.Linear(dim, ff_dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(ff_dim, dim))
        self.attn_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.lag_norm = nn.LayerNorm(dim)
        self.lag = MultiScaleLagModule(dim, kernels, dropout)
        self.ff2_norm = nn.LayerNorm(dim)
        self.ff2 = nn.Sequential(nn.Linear(dim, ff_dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(ff_dim, dim))
        self.film = nn.Linear(condition_dim, dim * 2)
        self.out_norm = nn.LayerNorm(dim)

    def forward(
        self,
        x: torch.Tensor,
        load_history: torch.Tensor,
        condition: torch.Tensor,
        seq_mask: torch.Tensor,
    ) -> torch.Tensor:
        length = x.shape[1]
        causal = torch.triu(torch.ones(length, length, device=x.device, dtype=torch.bool), diagonal=1)
        # A query with no valid causal history must not softmax all -inf.
        allowed = ~causal[None] & seq_mask[:, None, :]
        has_history = allowed.any(dim=-1)
        allowed = allowed | (~has_history[:, :, None] & torch.eye(length, device=x.device, dtype=torch.bool)[None])
        attention_mask = (~allowed).repeat_interleave(self.self_attn.num_heads, dim=0)
        x = x.masked_fill(~seq_mask[:, :, None], 0)
        load_history = load_history.masked_fill(~seq_mask[:, :, None], 0)
        x = x + 0.5 * self.ff1(self.ff1_norm(x))
        q = self.attn_norm(x)
        attn, _ = self.self_attn(q, q, q, attn_mask=attention_mask, need_weights=False)
        x = x + attn.masked_fill(~(seq_mask & has_history)[:, :, None], 0)
        cross, _ = self.cross_attn(
            self.cross_norm(x), load_history, load_history,
            attn_mask=attention_mask, need_weights=False,
        )
        x = (x + cross.masked_fill(~(seq_mask & has_history)[:, :, None], 0)).masked_fill(~seq_mask[:, :, None], 0)
        x = x + self.lag(self.lag_norm(x).masked_fill(~seq_mask[:, :, None], 0))
        gamma, beta = self.film(condition).chunk(2, dim=-1)
        x = (1.0 + gamma[:, None, :]) * x + beta[:, None, :]
        x = x + 0.5 * self.ff2(self.ff2_norm(x))
        return self.out_norm(x) * seq_mask[:, :, None]


class StateEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig, channels: int = 5, static_dim: int = 4):
        super().__init__()
        self.cfg = cfg
        input_dim = channels + channels + 1 + cfg.num_phases
        self.input_projection = nn.Linear(input_dim, cfg.hidden_dim)
        self.load_projection = nn.Linear(1 + cfg.num_phases, cfg.hidden_dim)
        self.device_embedding = nn.Embedding(cfg.num_devices, cfg.condition_dim)
        self.static_projection = nn.Sequential(nn.Linear(static_dim, cfg.condition_dim), nn.SiLU(), nn.Linear(cfg.condition_dim, cfg.condition_dim))
        self.position = nn.Parameter(torch.zeros(1, 240, cfg.hidden_dim))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList(
            [
                ConditionedConformerBlock(
                    cfg.hidden_dim, cfg.num_heads, cfg.ff_dim, cfg.condition_dim,
                    cfg.lag_kernels, cfg.dropout,
                )
                for _ in range(cfg.encoder_layers)
            ]
        )
        self.state_head = nn.Sequential(nn.LayerNorm(cfg.hidden_dim), nn.Linear(cfg.hidden_dim, cfg.state_dim))
        self.device_state_head = nn.Sequential(
            nn.LayerNorm(cfg.hidden_dim), nn.Linear(cfg.hidden_dim, cfg.device_state_dim)
        ) if cfg.disentangle_device else None
        self.reconstruction_head = nn.Linear(cfg.hidden_dim, channels)
        self.load_response_head = nn.Linear(cfg.hidden_dim, channels)
        self.domain_classifier = nn.Sequential(
            nn.Linear(cfg.state_dim, cfg.state_dim), nn.ReLU(), nn.Linear(cfg.state_dim, cfg.num_devices)
        )
        self.device_classifier = nn.Sequential(
            nn.Linear(cfg.device_state_dim, cfg.device_state_dim), nn.ReLU(),
            nn.Linear(cfg.device_state_dim, cfg.num_devices),
        ) if cfg.disentangle_device else None

    def forward(
        self,
        y: torch.Tensor,
        y_mask: torch.Tensor,
        load: torch.Tensor,
        phase: torch.Tensor,
        seq_mask: torch.Tensor,
        static: torch.Tensor,
        device: torch.Tensor,
        adversarial_alpha: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        phase_onehot = F.one_hot(phase.clamp(0, self.cfg.num_phases - 1), self.cfg.num_phases).float()
        input_features = torch.cat([y * y_mask, y_mask.float(), load, phase_onehot], dim=-1)
        x = self.input_projection(input_features) + self.position[:, : y.shape[1]]
        load_history = self.load_projection(torch.cat([load, phase_onehot], dim=-1))
        condition = self.device_embedding(device) + self.static_projection(static)
        for block in self.blocks:
            x = block(x, load_history, condition, seq_mask)
        weights = (seq_mask.float() * y_mask.float().mean(dim=-1)).clamp_min(0.0)
        pooled = (x * weights[:, :, None]).sum(dim=1) / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        state_raw = self.state_head(pooled)
        state = F.normalize(state_raw, dim=-1)
        domain_logits = self.domain_classifier(gradient_reverse(state, adversarial_alpha))
        if self.device_state_head is not None:
            device_state = F.normalize(self.device_state_head(pooled), dim=-1)
            device_logits = self.device_classifier(device_state)
        else:
            device_state = state.new_zeros((state.shape[0], 0))
            device_logits = domain_logits.new_zeros(domain_logits.shape)
        return {
            "state_raw": state_raw,
            "state": state,
            "patient_state": state,
            "device_state": device_state,
            "device_logits": device_logits,
            "hidden": x,
            "reconstruction": self.reconstruction_head(x),
            "load_response": self.load_response_head(x),
            "domain_logits": domain_logits,
        }


class VelocityNetwork(nn.Module):
    def __init__(self, cfg: ModelConfig, channels: int = 5, static_dim: int = 4):
        super().__init__()
        self.cfg = cfg
        input_dim = channels + channels + 1 + cfg.num_phases
        if cfg.source_anchor:
            input_dim += channels
        self.input_projection = nn.Linear(input_dim, cfg.hidden_dim)
        self.load_projection = nn.Linear(1 + cfg.num_phases, cfg.hidden_dim)
        self.state_projection = nn.Linear(cfg.state_dim, cfg.condition_dim)
        self.device_state_projection = (
            nn.Linear(cfg.device_state_dim, cfg.condition_dim, bias=False)
            if cfg.condition_on_device_state else None
        )
        if self.device_state_projection is not None:
            nn.init.zeros_(self.device_state_projection.weight)
        self.device_embedding = nn.Embedding(cfg.num_devices, cfg.condition_dim)
        self.static_projection = nn.Linear(static_dim, cfg.condition_dim)
        self.tau_projection = nn.Sequential(nn.Linear(cfg.condition_dim, cfg.condition_dim), nn.SiLU(), nn.Linear(cfg.condition_dim, cfg.condition_dim))
        self.position = nn.Parameter(torch.zeros(1, 240, cfg.hidden_dim))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList(
            [
                ConditionedConformerBlock(
                    cfg.hidden_dim, cfg.num_heads, cfg.ff_dim, cfg.condition_dim,
                    cfg.lag_kernels, cfg.dropout,
                )
                for _ in range(cfg.flow_layers)
            ]
        )
        self.output = nn.Sequential(nn.LayerNorm(cfg.hidden_dim), nn.Linear(cfg.hidden_dim, channels))
        self.load_response_attention = (
            CPETLoadResponseAttention(cfg, channels) if cfg.load_response_attention else None
        )

    def forward(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        state: torch.Tensor,
        load: torch.Tensor,
        phase: torch.Tensor,
        seq_mask: torch.Tensor,
        y_mask: torch.Tensor,
        static: torch.Tensor,
        device: torch.Tensor,
        anchor: torch.Tensor | None = None,
        source_device_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        phase_onehot = F.one_hot(phase.clamp(0, self.cfg.num_phases - 1), self.cfg.num_phases).float()
        features = [x_tau, y_mask.float(), load, phase_onehot]
        if self.cfg.source_anchor:
            features.append(torch.zeros_like(x_tau) if anchor is None or not self.cfg.anchor_input_enabled else anchor)
        x = self.input_projection(torch.cat(features, dim=-1))
        x = x + self.position[:, : x.shape[1]]
        load_history = self.load_projection(torch.cat([load, phase_onehot], dim=-1))
        tau_embed = self.tau_projection(sinusoidal_embedding(tau, self.cfg.condition_dim))
        condition = (
            self.state_projection(state)
            + self.device_embedding(device)
            + self.static_projection(static)
            + tau_embed
        )
        if self.device_state_projection is not None:
            if source_device_state is None:
                raise ValueError("source_device_state is required for device-state conditioning")
            condition = condition + self.device_state_projection(source_device_state)
        for block in self.blocks:
            x = block(x, load_history, condition, seq_mask)
        prediction = self.output(x)
        if self.load_response_attention is not None:
            prediction = prediction + self.load_response_attention(x, load, phase, state, seq_mask)
        return prediction * seq_mask[:, :, None]


class VirtualStandardCPET(nn.Module):
    def __init__(self, cfg: ModelConfig, channels: int = 5, static_dim: int = 4):
        super().__init__()
        self.cfg = cfg
        self.channels = channels
        self.encoder = None if cfg.query_only else StateEncoder(cfg, channels, static_dim)
        self.flow = VelocityNetwork(cfg, channels, static_dim)

    def encode(self, batch: dict[str, torch.Tensor], adversarial_alpha: float = 1.0) -> dict[str, torch.Tensor]:
        if self.cfg.query_only:
            # Shape only; no source physiology, observation mask, identity or
            # device feature is accessed. Static/query features enter the flow.
            reference = batch["static"]
            return {"state":reference.new_zeros((reference.shape[0],self.cfg.state_dim)),
                    "device_state":reference.new_zeros((reference.shape[0],self.cfg.device_state_dim))}
        return self.encoder(
            batch["y"], batch["y_mask"], batch["load"], batch["phase"],
            batch["seq_mask"], batch["static"], batch["device"], adversarial_alpha,
        )

    @staticmethod
    def _phase_progress(phase: torch.Tensor, seq_mask: torch.Tensor, time_seconds: torch.Tensor | None = None) -> torch.Tensor:
        """Return normalized progress within each CPET phase."""
        progress = torch.zeros_like(phase, dtype=torch.float32)
        for value in range(3):
            present = phase.eq(value) & seq_mask
            if time_seconds is not None:
                present = present & torch.isfinite(time_seconds)
                first = time_seconds.masked_fill(~present, float("inf")).amin(dim=1, keepdim=True)
                last = time_seconds.masked_fill(~present, -float("inf")).amax(dim=1, keepdim=True)
                span = last - first
                values = (time_seconds - first) / span.clamp_min(1e-8)
                progress = torch.where(present & (span > 0), values, progress)
                continue
            order = present.cumsum(dim=1).float() - 1.0
            total = present.sum(dim=1, keepdim=True).float()
            progress = torch.where(present, order / (total - 1.0).clamp_min(1.0), progress)
        return progress

    def source_anchor(
        self,
        source: dict[str, torch.Tensor],
        target: dict[str, torch.Tensor],
        workload_weight: float = 0.5,
        temperature: float = 0.05,
        return_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Align observed source physiology to the target phase/workload grid."""
        if self.cfg.query_only:
            empty=target["load"].new_zeros((*target["seq_mask"].shape,self.channels))
            return (empty,torch.zeros_like(empty,dtype=torch.bool)) if return_mask else empty
        if not self.cfg.anchor_input_enabled:
            empty=source["y"].new_zeros((*target["seq_mask"].shape, self.channels))
            return (empty,torch.zeros_like(empty,dtype=torch.bool)) if return_mask else empty
        source_progress = self._phase_progress(source["phase"], source["seq_mask"], source.get("time_seconds"))
        target_progress = self._phase_progress(target["phase"], target["seq_mask"], target.get("time_seconds"))
        progress_distance = (target_progress[:, :, None] - source_progress[:, None, :]).square()
        load_distance = (target["load"][:, :, 0, None] - source["load"][:, None, :, 0]).square()
        support = (
            target["phase"][:, :, None].eq(source["phase"][:, None, :])
            & target["seq_mask"][:, :, None]
            & source["seq_mask"][:, None, :]
        )
        logits = -(progress_distance + workload_weight * load_distance) / max(temperature, 1.0e-6)
        kernel = logits.masked_fill(~support, -60.0).exp() * support
        anchors, masks = [], []
        for channel in range(self.channels):
            observed = source["y_mask"][:, :, channel].float()
            weights = kernel * observed[:, None, :]
            mass = weights.sum(dim=-1)
            # Normalize before bmm in float32. Under AMP, dividing a half-
            # precision bmm result by tiny kernel mass sends an enormous
            # adjoint into bmm even though the final weighted mean is finite.
            # The equivalent normalized-weight form has bounded value gradients.
            with torch.autocast(device_type=source["y"].device.type,enabled=False):
                normalized=weights.float()/mass.float().clamp_min(1.0e-8)[...,None]
                mean=torch.bmm(normalized,source["y"][:, :, channel : channel + 1].float()).squeeze(-1)
                anchors.append(torch.where(mass >= 1e-8,mean,0))
            masks.append((mass >= 1e-8) & target["seq_mask"])
        anchor = torch.stack(anchors, dim=-1)
        anchor=anchor * target["seq_mask"][:, :, None]
        return (anchor,torch.stack(masks,dim=-1)) if return_mask else anchor

    def flow_matching(
        self,
        state: torch.Tensor,
        target: dict[str, torch.Tensor],
        noise: torch.Tensor | None = None,
        tau: torch.Tensor | None = None,
        anchor: torch.Tensor | None = None,
        source_device_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.cfg.query_only:
            target = dict(target,input_y_mask=target["seq_mask"][...,None].expand_as(target["y"]))
            anchor = None
            source_device_state = None
            state = target["static"].new_zeros((target["static"].shape[0],self.cfg.state_dim))
        batch_size = target["y"].shape[0]
        if noise is None:
            noise = torch.randn_like(target["y"])
        if tau is None:
            tau = torch.rand(batch_size, device=target["y"].device)
        base = noise
        if self.cfg.source_anchor and not self.cfg.anchor_input_enabled:
            anchor = torch.zeros_like(noise)
        if self.cfg.source_anchor and anchor is not None:
            base = anchor + self.cfg.anchor_noise_scale * noise
        if self.cfg.generator_mode == "direct_tcn":
            # Matched-capacity direct temporal baseline. It uses the identical
            # conditional temporal network and stochastic source anchor, but
            # predicts the endpoint in one pass instead of integrating a
            # learned velocity field. Returning prediction/target preserves
            # the training loop's weighted endpoint objective contract.
            direct_tau = torch.ones(batch_size, device=target["y"].device)
            prediction = self.flow(
                base, direct_tau, state, target["load"], target["phase"],
                target["seq_mask"], target.get("input_y_mask", target["y_mask"]), target["static"],
                target["device"], anchor,
                source_device_state,
            )
            return prediction, target["y"], prediction, direct_tau
        x_tau = (1.0 - tau[:, None, None]) * base + tau[:, None, None] * target["y"]
        velocity_target = target["y"] - base
        velocity = self.flow(
            x_tau, tau, state, target["load"], target["phase"], target["seq_mask"],
            target.get("input_y_mask", target["y_mask"]), target["static"], target["device"], anchor,
            source_device_state,
        )
        endpoint_proxy = x_tau + (1.0 - tau[:, None, None]) * velocity
        return velocity, velocity_target, endpoint_proxy, tau

    def generate(
        self,
        state: torch.Tensor,
        condition: dict[str, torch.Tensor],
        steps: int = 16,
        noise: torch.Tensor | None = None,
        checkpoint_steps: bool = False,
    ) -> torch.Tensor:
        if steps < 1:
            raise ValueError("Generation steps must be positive")
        if self.cfg.query_only:
            condition = {k:v for k,v in condition.items() if k not in ("anchor","source_device_state")}
            condition["input_y_mask"] = condition["seq_mask"][...,None].expand(-1,-1,self.channels)
            state = condition["static"].new_zeros((condition["static"].shape[0],self.cfg.state_dim))
        if noise is None:
            noise = torch.randn(
                state.shape[0], condition["load"].shape[1], self.channels,
                device=state.device, dtype=state.dtype,
            )
        anchor = condition.get("anchor")
        source_device_state = condition.get("source_device_state")
        if self.cfg.source_anchor and not self.cfg.anchor_input_enabled:
            anchor = torch.zeros_like(noise)
        x = noise
        if self.cfg.source_anchor and anchor is not None:
            x = anchor + self.cfg.anchor_noise_scale * noise
        if self.cfg.generator_mode == "direct_tcn":
            tau = torch.ones((state.shape[0],), device=state.device, dtype=state.dtype)
            return self.flow(
                x, tau, state, condition["load"], condition["phase"],
                condition["seq_mask"], condition.get("input_y_mask", condition["y_mask"]), condition["static"],
                condition["device"], anchor,
                source_device_state,
            ) * condition["seq_mask"][:, :, None]
        dt = 1.0 / steps

        def velocity(value: torch.Tensor, tau_value: float) -> torch.Tensor:
            tau = torch.full((state.shape[0],), tau_value, device=state.device, dtype=state.dtype)
            return self.flow(
                value, tau, state, condition["load"], condition["phase"],
                condition["seq_mask"], condition.get("input_y_mask", condition["y_mask"]), condition["static"],
                condition["device"], anchor,
                source_device_state,
            )

        def rk4_step(value: torch.Tensor, t: float) -> torch.Tensor:
            k1 = velocity(value, t)
            k2 = velocity(value + 0.5 * dt * k1, t + 0.5 * dt)
            k3 = velocity(value + 0.5 * dt * k2, t + 0.5 * dt)
            k4 = velocity(value + dt * k3, t + dt)
            return value + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        for step in range(steps):
            # Pass time explicitly: a closure over the loop variable would replay
            # every checkpoint at the final time during backward.
            if checkpoint_steps and torch.is_grad_enabled():
                x = checkpoint(rk4_step, x, step * dt, use_reentrant=False)
            else:
                x = rk4_step(x, step * dt)
        return x * condition["seq_mask"][:, :, None]

    def ema_encoder(self) -> StateEncoder:
        if self.cfg.query_only:
            raise ValueError("query-only has no source encoder or encoder EMA")
        result = copy.deepcopy(self.encoder)
        result.requires_grad_(False)
        result.eval()
        return result


@torch.no_grad()
def update_ema(target: nn.Module, source: nn.Module, decay: float) -> None:
    target_state = dict(target.named_parameters())
    for name, parameter in source.named_parameters():
        target_state[name].mul_(decay).add_(parameter, alpha=1.0 - decay)
    target_buffers = dict(target.named_buffers())
    for name, buffer in source.named_buffers():
        target_buffers[name].copy_(buffer)
