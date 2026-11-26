from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    internal_h5: str = "artifacts/dataset/split/cpet_dataset_internal.h5"
    external_h5: str = "artifacts/dataset/split/cpet_dataset_external.h5"
    standard_device: str = "COSMED"
    time_grid_seconds: int = 10
    max_steps: int = 240
    channels: list[str] = field(
        default_factory=lambda: ["VO2", "VCO2", "VE", "HR", "SpO2"]
    )
    load_column: str = "Power_Load"
    phase_column: str = "Load_Phase"
    static_columns: list[str] = field(
        default_factory=lambda: ["Gender", "Age", "Height_cm", "Weight_kg"]
    )
    max_train_records: int | None = None
    max_val_records: int | None = None
    max_external_records: int | None = None
    seed: int = 20260828
    patent_contract: bool = False
    internal_only: bool = False
    template_exam_id: str | None = None
    device_aliases: dict[str, str] = field(default_factory=dict)


@dataclass
class ModelConfig:
    # Independent input control. No source encoder or source-derived support.
    query_only: bool = False
    generator_mode: str = "ode"
    hidden_dim: int = 128
    state_dim: int = 64
    condition_dim: int = 64
    num_heads: int = 4
    encoder_layers: int = 4
    flow_layers: int = 4
    ff_dim: int = 256
    dropout: float = 0.1
    lag_kernels: list[int] = field(default_factory=lambda: [3, 9, 25])
    num_devices: int = 4
    num_phases: int = 3
    source_anchor: bool = False
    # Disable anchor information without changing capacity or selection policy.
    anchor_input_enabled: bool = True
    anchor_noise_scale: float = 0.15
    disentangle_device: bool = False
    device_state_dim: int = 16
    condition_on_device_state: bool = False
    # Optional channel-specific workload-event attention for direct generation.
    load_response_attention: bool = False
    load_response_max_lag_steps: int = 36
    load_response_rank: int = 8
    load_response_use_stage: bool = True
    load_response_use_lag: bool = True
    load_response_use_patient: bool = True


@dataclass
class UOTConfig:
    pairing_mode: str = "uot"
    cost_mode: str = "cpet"
    mass_mode: str = "unbalanced"
    flow_endpoint_mode: str = "transport"
    endpoint_objective: str = "expected"
    endpoint_expectation_topk: int = 4
    epsilon: float = 0.05
    rho_source: float = 1.0
    rho_target: float = 1.0
    max_iter: int = 200
    tolerance: float = 1.0e-4
    candidate_topk: int = 64
    endpoint_topk: int = 16
    plan_update_epochs: int = 5
    row_mass_min_fraction: float = 0.20
    min_effective_neighbors: float = 2.0
    candidate_mode: str = "legacy"
    marginal_mode: str = "uniform"
    balanced_residual_tolerance: float = 1.0e-3
    dynamic_weight: float = 0.35
    component_weights: list[float] = field(default_factory=lambda: [0.20,0.30,0.20,0.15,0.10,0.05])
    phase_normalized: bool = False


@dataclass
class TrainingConfig:
    batch_size: int = 64
    num_workers: int = 0
    pretrain_epochs: int = 5
    self_flow_epochs: int = 3
    joint_epochs: int = 50
    encoder_lr: float = 1.0e-5
    flow_lr: float = 1.0e-4
    weight_decay: float = 1.0e-4
    grad_clip: float = 1.0
    mask_probability: float = 0.15
    early_stopping_patience: int = 10
    amp: bool = True
    ema_decay: float = 0.995
    seed: int = 20260828
    checkpoint_every: int = 1
    lambda_state: float = 0.2
    lambda_cycle: float = 0.1
    lambda_physics: float = 0.1
    lambda_adversarial: float = 0.05
    lambda_view: float = 0.2
    lambda_mask: float = 0.5
    lambda_variance: float = 0.05
    lambda_uot_alignment: float = 0.0
    lambda_device: float = 0.05
    lambda_disentangle: float = 0.02
    lambda_dependence: float = 0.10
    lambda_diversity: float = 0.01
    diversity_floor: float = 0.02
    local_flow_support: bool = False
    source_support_plan: str = "primary"
    cycle_objective: str = "ode_reconstruction"
    ode_steps: int = 16
    ode_noise_samples: int = 2
    ode_checkpoint: bool = True
    # Defaults retain the dense schedule when loading older resolved configs.
    ode_every_batches: int = 1
    ode_aux_batch_size: int | None = None
    amp_init_scale: float = 1024.0
    cycle_channel_weights: list[float] = field(default_factory=lambda: [1.0] * 5)
    fullcurve_selection_records: int = 128
    summary_preserve_missing: bool = False
    fullcurve_selection_steps: int = 8
    fullcurve_selection_bound_limit: float = 0.01
    # Opt-in study protocol. Historical configurations retain their behavior.
    fixed_selection_dir: str | None = None
    numerical_audit_only: bool = False
    transport_replay_dir: str | None = None
    replay_uniform_weights: bool = False


@dataclass
class EvaluationConfig:
    batch_size: int = 32
    ode_steps: int = 16
    noise_samples: int = 4
    max_internal_records: int | None = 512
    max_external_records: int | None = 512
    uncertainty_quantile: float = 0.95
    state_ood_quantile: float = 0.95
    enable_gate: bool = True


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    uot: UOTConfig = field(default_factory=UOTConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_dataclass(instance: Any, values: dict[str, Any]) -> Any:
    valid = {k: v for k, v in values.items() if hasattr(instance, k)}
    for key, value in valid.items():
        setattr(instance, key, value)
    return instance


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    base_config = raw.get("base_config")
    cfg = load_config(path.parent / base_config) if base_config else ExperimentConfig()
    for section in ("data", "model", "uot", "training", "evaluation"):
        if section in raw:
            _merge_dataclass(getattr(cfg, section), raw[section])
    if cfg.data.time_grid_seconds != 10:
        raise ValueError("This implementation is fixed to a 10-second time grid.")
    from .channels import physical_bounds
    physical_bounds(cfg.data.channels)
    if len(cfg.data.static_columns) != 4:
        raise ValueError("CPET summaries require four static fields")
    if cfg.data.patent_contract:
        if cfg.model.generator_mode != "direct_tcn" or not cfg.model.source_anchor or not cfg.model.anchor_input_enabled:
            raise ValueError("Patent configuration requires direct generation with an enabled source anchor")
        if cfg.data.max_steps != 240 or cfg.data.channels != ["VO2", "VCO2", "VE", "HR", "SpO2"]:
            raise ValueError("Patent implementation uses 240 positions and the five declared channels")
    if cfg.data.standard_device.upper() != "COSMED":
        raise ValueError("The standard/reference device must be COSMED.")
    if cfg.model.load_response_attention and cfg.model.generator_mode != "direct_tcn":
        raise ValueError("load_response_attention currently requires direct_tcn generation")
    if cfg.model.load_response_max_lag_steps < 1 or cfg.model.load_response_rank < 1:
        raise ValueError("Load-response lag and rank must be positive")
    if cfg.uot.cost_mode not in {"cpet", "cpet_no_physiology", "euclidean", "cpet_dynamic"}:
        raise ValueError(f"Unsupported UOT cost_mode: {cfg.uot.cost_mode}")
    if cfg.uot.pairing_mode not in {"uot", "uniform_candidates"}:
        raise ValueError("Unknown pairing mode")
    if cfg.uot.pairing_mode == "uniform_candidates" and (
        cfg.uot.candidate_mode != "fixed_cpet" or cfg.uot.flow_endpoint_mode != "transport"
    ):
        raise ValueError("Uniform candidate pairing requires fixed_cpet and transport endpoints")
    if cfg.uot.candidate_mode not in {"legacy", "fixed_cpet"}:
        raise ValueError("Unknown candidate mode")
    if cfg.uot.marginal_mode not in {"uniform", "candidate_feasible"}:
        raise ValueError("Unknown marginal mode")
    if not 0 <= cfg.uot.dynamic_weight <= 1:
        raise ValueError("dynamic_weight must be in [0,1]")
    if cfg.uot.mass_mode not in {"unbalanced", "balanced"}:
        raise ValueError(f"Unsupported UOT mass_mode: {cfg.uot.mass_mode}")
    if cfg.uot.flow_endpoint_mode not in {"transport", "euclidean"}:
        raise ValueError(f"Unsupported flow_endpoint_mode: {cfg.uot.flow_endpoint_mode}")
    if cfg.uot.endpoint_objective not in {"sampled", "expected"}:
        raise ValueError(f"Unsupported endpoint_objective: {cfg.uot.endpoint_objective}")
    if cfg.uot.endpoint_expectation_topk < 1:
        raise ValueError("endpoint_expectation_topk must be positive")
    if cfg.training.cycle_objective not in {"ode_reconstruction", "legacy_flow_matching"}:
        raise ValueError(f"Unsupported cycle_objective: {cfg.training.cycle_objective}")
    if cfg.training.ode_steps < 1 or cfg.training.ode_noise_samples < 1:
        raise ValueError("Training ODE steps and noise samples must be positive")
    if cfg.training.ode_every_batches < 1:
        raise ValueError("ode_every_batches must be positive")
    if cfg.training.ode_aux_batch_size is not None and cfg.training.ode_aux_batch_size < 1:
        raise ValueError("ode_aux_batch_size must be positive or null")
    if not 0 < cfg.training.amp_init_scale < float("inf"):
        raise ValueError("amp_init_scale must be finite and positive")
    if cfg.model.anchor_noise_scale < 0:
        raise ValueError("anchor_noise_scale must be nonnegative")
    if cfg.model.generator_mode not in {"ode", "direct_tcn"}:
        raise ValueError(f"Unsupported generator_mode: {cfg.model.generator_mode}")
    if cfg.model.device_state_dim < 1:
        raise ValueError("device_state_dim must be positive")
    if cfg.model.condition_on_device_state and not cfg.model.disentangle_device:
        raise ValueError("condition_on_device_state requires disentangle_device")
    if cfg.model.query_only and (cfg.model.source_anchor or cfg.model.condition_on_device_state):
        raise ValueError("query-only forbids source anchors and source-device latent conditioning")
    if cfg.training.numerical_audit_only and cfg.training.lambda_physics != 0:
        raise ValueError("Audit-only numerical protocol must disable physiology loss")
    if cfg.training.fixed_selection_dir and (cfg.training.fullcurve_selection_steps != 16 or cfg.evaluation.ode_steps != 16):
        raise ValueError("Fixed selection and final ODE evaluation both require 16 steps")
    if cfg.model.query_only:
        if not cfg.training.transport_replay_dir or cfg.training.pretrain_epochs or cfg.training.self_flow_epochs:
            raise ValueError("query-only requires A0 replay and no source/identity pretraining")
        for name in ("lambda_state","lambda_cycle","lambda_adversarial","lambda_view","lambda_mask",
                     "lambda_variance","lambda_uot_alignment","lambda_device","lambda_disentangle","lambda_dependence"):
            if getattr(cfg.training,name) != 0:
                raise ValueError(f"query-only has no applicable {name}")
    weights = cfg.uot.component_weights
    if len(weights) != 6 or not all(0 <= w < float("inf") for w in weights) or not any(weights):
        raise ValueError("CPET component weights must be six finite nonnegative values, not all zero")
    for name in ("lambda_device", "lambda_disentangle", "lambda_dependence", "lambda_diversity"):
        value = getattr(cfg.training, name)
        if not 0 <= value < float("inf"):
            raise ValueError(f"{name} must be finite and nonnegative")
    if cfg.training.diversity_floor < 0:
        raise ValueError("diversity_floor must be nonnegative")
    if cfg.training.fullcurve_selection_records < 1 or cfg.training.fullcurve_selection_steps < 1:
        raise ValueError("Full-curve selection sizes must be positive")
    if not 0 <= cfg.training.fullcurve_selection_bound_limit <= 1:
        raise ValueError("fullcurve_selection_bound_limit must be in [0,1]")
    weights = cfg.training.cycle_channel_weights
    if len(weights) != len(cfg.data.channels) or not all(0 <= w < float("inf") for w in weights) or not any(weights):
        raise ValueError("cycle_channel_weights must be finite, nonnegative, channel-matched and nonzero")
    return cfg
