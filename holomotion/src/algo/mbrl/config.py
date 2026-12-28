"""Resolve MBRL run defaults and construct learner and world-model configs."""
from __future__ import annotations
import math
from copy import deepcopy
from dataclasses import dataclass, fields
from numbers import Real
from pathlib import Path

from holomotion.src.utils.config_io import load_config

from holomotion.src.models.world_model import WorldModelConfig
from holomotion.src.models.policies.flow.dit import validate_flow_steps

# Runtime inputs, including checkpoint paths, still come from the caller.
_REMOVED_EXPERIMENT_OPTIONS = (
    "execution_drift_kind",
    "torch_profiler_cycles",
    "wm_torch_profiler_cycles",
    "actor_conditional_action_diagnostics",
)

# The fallback recipe is composed from the same owners as the public workflow.
# Retired hooks remain rejectable inputs, but are never implicit defaults.
_DEFAULT_RECIPE = (
    Path(__file__).resolve().parents[3]
    / "config/training/motion_tracking/mbrl/prior6_defaults.yaml"
)
PRIOR6_TRAINING_DEFAULTS = {
    name: value
    for name, value in load_config(_DEFAULT_RECIPE).items()
    if name not in _REMOVED_EXPERIMENT_OPTIONS
}


def validate_experiment_options(spec):
    """Reject enabled legacy experiment hooks instead of silently ignoring them."""
    keys = _REMOVED_EXPERIMENT_OPTIONS
    active = [key for key in keys if spec.get(key)]
    audit = spec.get("wm_action_derivative_audit")
    if audit and (not isinstance(audit, dict) or audit.get("enabled")):
        active.append("wm_action_derivative_audit")
    if active:
        raise ValueError(
            "Removed experimental training options: "
            + ", ".join(active)
        )


def resolve_native_training_defaults(spec, *, architecture="moe_flow"):
    """Fill omitted settings from Prior6 without changing explicit overrides.

    Explicitly disabled prerequisites also disable an omitted dependent option.
    Explicit contradictions still reach the existing validation gates.
    """
    resolved = dict(spec)
    for name, value in PRIOR6_TRAINING_DEFAULTS.items():
        if name not in spec:
            resolved[name] = deepcopy(value)
    if resolved["actor_initialization"] == "scratch":
        if "required_initial_step" not in spec:
            resolved["required_initial_step"] = 0
        if "attest_source_checkpoint_sha256" not in spec:
            resolved["attest_source_checkpoint_sha256"] = False
    if "actor_updates" in spec and "cycles" not in spec:
        resolved["cycles"] = spec["actor_updates"]
    if "learning_rate_total_updates" not in spec:
        resolved["learning_rate_total_updates"] = resolved["actor_updates"]
    if spec.get("critic_enabled") is False:
        if "critic_backend" not in spec:
            resolved["critic_backend"] = "independent"
        if "critic_input_normalization" not in spec:
            resolved["critic_input_normalization"] = "none"
    if (
        "wm_prediction_mode" not in spec
        and spec.get("contact_prediction_enabled") is True
    ):
        resolved["wm_prediction_mode"] = "state_residual"
    if "wm_reference_semantics" not in spec:
        resolved["wm_reference_semantics"] = (
            resolved["wm_prediction_mode"] == "official_gencoord"
        )
    if "wm_collection_dynamics_adaptation" not in spec and (
        resolved["wm_prediction_mode"] != "official_gencoord"
        or not resolved["wm_reference_semantics"]
    ):
        resolved["wm_collection_dynamics_adaptation"] = False
    if (
        "collection_randomization" not in spec
        and not resolved["wm_collection_dynamics_adaptation"]
    ):
        resolved["collection_randomization"] = None
    if (
        "batch_tracking_computations" not in spec
        and not resolved["batched_rollout_values"]
    ):
        resolved["batch_tracking_computations"] = False
    if "compile_rollout_fk" not in spec and (
        not resolved["reuse_rollout_fk"]
        or resolved.get("depth_rollout_fk", False)
    ):
        resolved["compile_rollout_fk"] = False
    if (
        architecture != "sparse_moe_flow"
        and "checkpoint_prior_encoder" not in spec
    ):
        resolved["checkpoint_prior_encoder"] = False
    if architecture not in ("moe_flow", "sparse_moe_flow"):
        for name, value in (
            ("expert_gemm_backend", "torch"),
            ("reuse_flow_router_encoding", False),
            ("checkpoint_actor_obs_embed", False),
        ):
            if name not in spec:
                resolved[name] = value
    return resolved


@dataclass(frozen=True)
class MBRLConfig:
    """Low-level/legacy defaults; native training resolves its production spec first."""

    horizon: int = 4
    flow_steps: int = 8
    actor_lr: float = 1e-5
    optimizer_backend: str = 'adam'
    actor_adam_betas: tuple[float, float] = (.9, .999)
    actor_coordinate_grad_clip: float | None = None
    critic_lr: float = 3e-4
    gamma: float = .99
    gae_lambda: float = .95
    critic_enabled: bool = True
    critic_fit_source: str = "imagined"
    critic_target_mode: str = "none"
    critic_target_ema_decay: float = .995
    critic_hidden_dims: tuple[int, ...] = (256, 256)
    critic_hidden_layer_norm: bool = False
    critic_input_normalization: str = "none"
    critic_normalizer_minimum_scale: float = 1e-3
    critic_epochs: int = 5
    critic_minibatches: int = 4
    validation_every: int = 20
    batched_rollout_values: bool = False
    batch_tracking_computations: bool = False
    critic_feature_chunk_steps: int = 0
    defer_critic_features: bool = False
    reuse_rollout_fk: bool = False
    compile_rollout_fk: bool = False
    depth_rollout_fk: bool = False
    bc_coef: float = 0.
    anchor_coef: float = 0.
    cold_anchor_coef: float = 0.
    clip_actions: float = 100.
    max_grad_norm: float = 1.
    actor_accumulation_steps: int = 1

    def __post_init__(self):
        if self.optimizer_backend not in ('adam', 'official_muon_adam'):
            raise ValueError('Unsupported optimizer_backend')
        if type(self.depth_rollout_fk) is not bool:
            raise ValueError('depth_rollout_fk must be boolean')
        if self.depth_rollout_fk and not self.reuse_rollout_fk:
            raise ValueError('Depth-batched FK requires scoped result reuse')
        if self.depth_rollout_fk and self.compile_rollout_fk:
            raise ValueError('Depth-batched and compiled FK must be tested separately')
        if type(self.compile_rollout_fk) is not bool:
            raise ValueError("compile_rollout_fk must be boolean")
        if self.compile_rollout_fk and not self.reuse_rollout_fk:
            raise ValueError("Compiled rollout FK requires scoped result reuse")
        if type(self.reuse_rollout_fk) is not bool:
            raise ValueError("reuse_rollout_fk must be boolean")
        if type(self.batch_tracking_computations) is not bool:
            raise ValueError("batch_tracking_computations must be boolean")
        if self.batch_tracking_computations and not self.batched_rollout_values:
            raise ValueError("Time-batched tracking requires batched rollout values")
        chunk_steps = self.critic_feature_chunk_steps
        if type(chunk_steps) is not int or chunk_steps < 0:
            raise ValueError("critic_feature_chunk_steps must be a nonnegative integer")
        if type(self.defer_critic_features) is not bool:
            raise ValueError("defer_critic_features must be boolean")
        if self.defer_critic_features and not (
            self.critic_enabled and self.critic_fit_source == "imagined" and self.batch_tracking_computations
        ):
            raise ValueError("Critic feature deferral requires time-batched imagined Critic fitting")
        if type(self.batched_rollout_values) is not bool:
            raise ValueError("batched_rollout_values must be boolean")
        if self.critic_fit_source not in ("imagined", "native_replay"):
            raise ValueError("critic_fit_source must be imagined or native_replay")
        if self.critic_fit_source == "native_replay" and not self.critic_enabled:
            raise ValueError("Native replay fitting requires an enabled Critic")
        value = self.cold_anchor_coef
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError("cold_anchor_coef must be a finite nonnegative real value; bool is invalid")
        object.__setattr__(self, "cold_anchor_coef", float(value))
        if type(self.critic_hidden_layer_norm) is not bool:
            raise ValueError("critic_hidden_layer_norm must be boolean")
        if (not isinstance(self.actor_adam_betas, (tuple, list)) or len(self.actor_adam_betas) != 2
                or any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
                       or not 0 <= v < 1 for v in self.actor_adam_betas)):
            raise ValueError('actor_adam_betas must be two finite real values in [0,1); bool is invalid')
        object.__setattr__(self, 'actor_adam_betas', tuple(float(v) for v in self.actor_adam_betas))
        if self.actor_coordinate_grad_clip is not None:
            value = self.actor_coordinate_grad_clip
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
                raise ValueError('actor_coordinate_grad_clip must be a positive finite real value or None')
            object.__setattr__(self, 'actor_coordinate_grad_clip', float(value))
        if self.critic_target_mode not in ("none", "ema"):
            raise ValueError("Critic target mode must be none or ema")
        if not math.isfinite(self.critic_target_ema_decay) or not 0 <= self.critic_target_ema_decay < 1:
            raise ValueError("Critic target EMA decay must be finite in [0,1)")
        if self.critic_target_mode == "ema" and not self.critic_enabled:
            raise ValueError("EMA target requires an enabled Critic")
        if self.critic_input_normalization not in ("none", "replay_frozen", "native_ema"):
            raise ValueError("Critic normalization must be none or replay_frozen")
        if not math.isfinite(self.critic_normalizer_minimum_scale) or self.critic_normalizer_minimum_scale <= 0:
            raise ValueError("Critic normalizer minimum scale must be finite and positive")
        validate_flow_steps(self.flow_steps)
        if self.horizon < 1:
            raise ValueError('Model-Based RL requires a positive horizon')
        if not 0 < self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError('Invalid discount or GAE lambda')
        if min(self.actor_lr, self.critic_lr, self.clip_actions, self.max_grad_norm) <= 0:
            raise ValueError('Learning rates, action clipping and gradient bound must be positive')
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0
               for value in (self.critic_epochs, self.critic_minibatches, self.actor_accumulation_steps)):
            raise ValueError('Critic epochs, minibatches and accumulation steps must be positive integers')
        if type(self.validation_every) is not int or self.validation_every < 0:
            raise ValueError('Validation interval must be a nonnegative integer; zero disables validation')
        for name in ('bc_coef', 'anchor_coef', 'cold_anchor_coef'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value != 0:
                raise ValueError(name + ' was removed; only zero is accepted for legacy config compatibility')
        if min(self.bc_coef, self.anchor_coef) < 0:
            raise ValueError('Regularizer coefficients must be nonnegative')
        if not all(math.isfinite(float(v)) for v in (self.actor_lr, self.critic_lr,
                self.gamma, self.gae_lambda, self.bc_coef, self.anchor_coef,
                self.clip_actions, self.max_grad_norm)):
            raise ValueError('Non-finite Model-Based RL configuration')


def validate_masked_optimization_spec(spec):
    objective = spec.get('tracking_objective', 'actor_masked')
    if objective not in ('actor_masked', 'saved_native'):
        raise ValueError('tracking_objective must be actor_masked or saved_native')
    masked = objective == 'actor_masked'
    expected = dict(control_point_source="actor_contract", masked_point_tracking=masked,
                    masked_world_position_termination=masked, mask_anchor_terminations=False)
    unknown = {key for key in spec if key.startswith(("masked_", "mask_anchor_", "control_point_"))} - set(expected)
    if unknown:
        raise ValueError("Unknown Model-Based RL mask configuration: " + str(sorted(unknown)))
    for key, value in expected.items():
        if key not in spec or type(spec[key]) is not type(value) or spec[key] != value:
            raise ValueError("Model-Based RL requires explicit " + key + "=" + repr(value))
    return expected


def contact_prediction_requested(spec):
    """Only explicit legacy opt-in creates/trains the retired contact predictor."""
    enabled = spec.get('contact_prediction_enabled', False)
    if type(enabled) is not bool:
        raise ValueError('contact_prediction_enabled must be boolean')
    if not enabled and spec.get('contact_head_selection_enabled', False):
        raise ValueError('Contact selection requires explicitly enabled legacy contact prediction')
    return enabled


def imagined_contact_mode_for_spec(spec):
    expected = 'legacy_predict' if contact_prediction_requested(spec) else 'omit'
    mode = spec.get('imagined_contact_mode', expected)
    if mode != expected:
        raise ValueError('imagined_contact_mode disagrees with contact_prediction_enabled')
    return mode


def build_world_model_config(spec, *, contact_body_names=(), simulation_decimation=None, collection_mass_body_names=()):
    spec = resolve_native_training_defaults(spec)
    enabled = contact_prediction_requested(spec)
    mode = spec.get('wm_prediction_mode', 'state_residual')
    if mode == 'official_gencoord' and simulation_decimation is None:
        raise ValueError('Official GenCoord requires the actual native simulation decimation')
    return WorldModelConfig(
        hidden_dims=tuple(spec.get('wm_hidden_dims', [512, 512, 512])),
        context_dim=(122 + len(collection_mass_body_names) if spec.get('wm_collection_dynamics_adaptation', False) else 33) if spec.get('wm_reference_semantics', False) else 0,
        collection_mass_body_names=collection_mass_body_names,
        collection_dynamics_adaptation=bool(spec.get('wm_collection_dynamics_adaptation', False)),
        reference_semantics=bool(spec.get('wm_reference_semantics', False)),
        prediction_mode=mode,
        simulation_decimation=simulation_decimation if mode == 'official_gencoord' else 1,
        action_history_steps=2, contact_prediction_enabled=enabled,
        contact_body_names=tuple(contact_body_names) if enabled else (),
        contact_hidden_dims=tuple(spec.get('contact_hidden_dims', [128, 128])),
        contact_loss_weight=float(spec.get('contact_loss_weight', 1.)))


def build_mbrl_config(spec, *, clip_actions):
    """Single validated configuration source; do not overwrite solver requests."""
    spec = resolve_native_training_defaults(spec)
    accepted = {field.name for field in fields(MBRLConfig)}
    values = {key: value for key, value in spec.items() if key in accepted}
    values.update(horizon=int(spec.get('horizon', 4)),
        flow_steps=validate_flow_steps(spec.get('flow_steps', 8)),
        actor_lr=float(spec.get('actor_lr', 1e-5)), clip_actions=float(clip_actions))
    return MBRLConfig(**values)


def resolve_run_spec(recipe, spec):
    architecture = recipe.get("student", {}).get("model", {}).get("architecture", "moe_flow")
    spec = resolve_native_training_defaults(spec, architecture=architecture)
    validate_flow_steps(spec.get('flow_steps', 8))
    validate_experiment_options(spec)
    if spec.get("spatial_mode_weights") is not None:
        from holomotion.src.core.representation.sparse_goals import native_spatial_modes

        native_spatial_modes(spec["spatial_mode_weights"])
    return architecture, spec
