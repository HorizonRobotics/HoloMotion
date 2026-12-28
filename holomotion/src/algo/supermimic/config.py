"""Validated training options shared by CLI and framework configuration."""

import math
from holomotion.src.env.reference_tracking.release_objective import RECIPES
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Mapping

from holomotion.src.algo.supermimic.runtime.schedule import rate

MUON_SCOPES = ("none", "public", "actor", "world", "critic")


@dataclass(frozen=True)
class SuperMimicConfig:
    """Reference recipe; logical batches remain distinct from microbatches."""

    manifest: Path
    robot_urdf: Path
    output: Path
    jax_execution: str = "optimized"
    reference_storage: str = "eager"
    reference_bank_frames: int | None = None
    reference_cache_clips: int | None = None
    reference_workers: int = 4
    reference_publication: str = "banks"
    reference_page_preparation: str = "parent"
    reference_ram_reuse: str = "off"
    reference_read_ahead: str = "memory"
    reference_startup_overlap: str | None = None
    evaluation_manifest: Path | None = None
    actor: str = "mlp"
    world_model: str = "mlp"
    training_cuda_graph: bool = False
    wm_normalization: str = "online"
    wm_loss_reduction: str = "sum"
    wm_window_sampling: str = "prefix"
    tracking_recipe: str = "native"
    soft_termination_mode: str = "product"
    wm_prediction: str = "state_delta"
    wm_activation: str = "silu"
    actor_head_scale: float = 0.01
    normalization_timing: str = "before_action"
    wm_context: str = "compact"
    critic_model: str = "mlp"
    actor_input: str = "supermimic"
    kv_reuse: bool = False
    actor_fine_experts: int = 0
    actor_top_k: int = 0
    stage1_data_parallel: str | None = None
    stage2_entmax_active_ramp: bool = False
    stage3_bank: Path | None = None
    stage3_parent_training: Path | None = None
    stage3_calibration: Path | None = None
    stage3_train_experts: bool = False
    stage3_residual_gate: str = "off"
    policy_eval_ema: bool = False
    policy_eval_ema_paired: bool = False
    policy_eval_ema_decay: float = 0.999
    frozen_moe: bool = False
    shared_stage_steps: int = 0
    routed_stage_steps: int = 0
    train_shared_moe: bool = False
    continue_shared: bool = False
    frozen_parent_policy: Path | None = None
    warmstart_models: Path | None = None
    resume: Path | None = None
    resume_finetune_manifest: Path | None = None
    device: str = "cuda:0"
    profile: str = "paper"
    num_envs: int = 4096
    buffer_steps: int = 1000
    max_hours: float = 2.0
    training_hours: float | None = None
    max_vector_steps: int = 800064
    max_updates: int = 320000
    utd: str = "0.4"
    horizon: int = 32
    goal_frames: int = 10
    goal_stride: int = 1
    hist: int = 10
    wm_window: int = 8
    wm_batches: int = 10
    wm_batch: int = 2048
    pi_batch: int = 4096
    pi_microbatch: int = 512
    lr: float = 0.0002
    gamma: float = 0.99
    return_sampler: str = "legacy"
    return_sampler_mixture: str = "global"
    lam: float = 0.95
    action_noise: float = 0.1
    critic_epochs: int = 5
    critic_minibatches: int = 4
    no_critic: bool = False
    value_upper_bound: bool = False
    warmup_steps: int = 64
    world_only_updates: int = 500
    shared_actor_lr_multiplier: float = 1.0
    lr_decay_updates: int = 250000
    optimization_schedule: str = "baseline"
    policy_snapshot_minutes: float = 0.0
    policy_snapshot_active_minutes: float = 0.0
    checkpoint_minutes: float = 15.0
    evaluate_minutes: float = 30.0
    log_steps: int = 50
    seed: int = 0
    amp: str = "bf16"
    compile: bool = True
    capture_graph: bool = True
    reset_ground_guard: bool = False
    reset_velocity_guard: bool = False
    reset_ground_max_penetration: float = 0.02
    reuse_collision_workspace: bool = False
    release_phase_cache: bool = True
    preflight_only: bool = False
    skip_evaluation: bool = False
    eval_continue_after_failure: bool = False
    terminate_height: bool = True
    terminate_tilt: bool = True
    benchmark_plants: Path | None = None
    actuator_model: str = "implicit_pd"
    physics_backend: str = "mujoco_warp"
    reference_actor_clip_clamp: bool = False
    critic_k2_fma: bool = False
    reference_stationary_compact: bool = False
    reference_compact: bool = False
    reference_residency: str = "gpu"
    physics_constraint_capacity: int = 768
    training_physics_integrator: str = "implicitfast"
    training_physics_substeps: int = 4
    physics_sanity_v1: bool = False
    deterministic: bool = False
    budget_mode: str = "wall"
    checkpoint_evaluation_hook: Path | None = None
    checkpoint_steps: int = 0
    evaluate_steps: int = 0
    checkpoint_start_step: int = 0
    evaluate_start_step: int = 0
    muon_scope: str = "none"

    @classmethod
    def from_mapping(cls, values: Mapping):
        known = {field.name for field in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown SuperMimic options: {sorted(unknown)}")
        converted = dict(values)
        for key in (
            "resume",
            "resume_finetune_manifest",
            "warmstart_models", "frozen_parent_policy",
            "stage3_bank", "stage3_parent_training", "stage3_calibration",
            "manifest",
            "evaluation_manifest",
            "checkpoint_evaluation_hook",
            "robot_urdf",
            "output",
        ):
            if converted.get(key) is not None:
                converted[key] = Path(converted[key]).expanduser().resolve()
        result = cls(**converted)
        result.validate()
        return result

    def validate(self):
        validate_critic_k2_fma_contract(self)
        if self.tracking_recipe == "supermimic_official" and not (
            self.terminate_height and self.terminate_tilt and self.soft_termination_mode == "normalized_max"
        ):
            raise ValueError("Official SuperMimic requires height/tilt termination and normalized_max survival")
        if self.benchmark_plants is not None and not (self.actuator_model == "mixed" and self.skip_evaluation and self.physics_backend == "mujoco_warp"):
            raise ValueError("Benchmark training requires paired Warp environments and external benchmark evaluation")
        if type(self.reference_stationary_compact) is not bool:
            raise ValueError("Stationary reference switch must be boolean")
        if self.reference_stationary_compact and self.reference_storage == "eager":
            if self.reference_compact or self.reference_residency != "gpu":
                raise ValueError("Stationary reference requires its own GPU-only opt-in")
            if not self.critic_k2_fma:
                raise ValueError("Stationary candidate requires the qualified native+K2 baseline")
        if self.reference_stationary_compact and self.reference_storage == "async" and not (
            self.critic_k2_fma and self.reference_storage == "async" and self.reference_compact
        ):
            raise ValueError("Paged stationary reconstruction requires async compact references and K2")

        if self.jax_execution not in ("reference", "optimized"):
            raise ValueError("Unknown JAX execution mode")
        if type(self.reference_actor_clip_clamp) is not bool:
            raise ValueError("Actor reference clip clamp must be boolean")
        if self.reference_actor_clip_clamp and not self.reference_compact:
            raise ValueError("Actor reference clip clamp requires compact references")
        if self.reference_storage == "async" and self.reference_residency != "gpu":
            raise ValueError("Async references require GPU residency")
        if type(self.reference_compact) is not bool:
            raise ValueError("Compact reference switch must be boolean")
        if self.reference_residency not in ("gpu", "host"):
            raise ValueError("Compact residency must be gpu or host")
        if self.reference_residency == "host" and not self.reference_compact:
            raise ValueError("Host residency requires compact references")
        if type(self.reset_ground_guard) is not bool:
            raise ValueError("Ground reset guard switch must be boolean")
        if type(self.reset_velocity_guard) is not bool:
            raise ValueError("Reset velocity guard switch must be boolean")
        if not 0.001 <= self.reset_ground_max_penetration <= 0.05:
            raise ValueError(
                "Ground reset penetration must be in [0.001, 0.05] metres"
            )
        if self.reset_ground_guard and self.physics_backend != "mujoco_warp":
            raise ValueError(
                "Ground reset guard requires MuJoCo Warp geometry"
            )
        if self.reset_velocity_guard and not self.reset_ground_guard:
            raise ValueError(
                "Reset velocity guard requires ground/finite-state rejection"
            )
        if self.reference_storage not in ("eager", "async"):
            raise ValueError("Unknown reference storage mode")
        if self.reference_publication not in ("banks", "pages"):
            raise ValueError("Unknown reference publication mode")
        if (self.reference_publication == "pages"
                and self.reference_storage != "async"):
            raise ValueError("Page publication requires async references")
        if self.reference_page_preparation not in ("parent", "workers"):
            raise ValueError("Unknown reference page preparation mode")
        if (self.reference_page_preparation == "workers"
                and self.reference_publication != "pages"):
            raise ValueError(
                "Worker page preparation requires page publication"
            )
        if self.reference_ram_reuse not in ("off", "auto"):
            raise ValueError("Unknown reference RAM reuse mode")
        if (self.reference_ram_reuse != "off"
                and self.reference_publication != "pages"):
            raise ValueError("RAM reuse requires page publication")
        if self.reference_read_ahead not in ("memory", "region"):
            raise ValueError("Unknown reference read-ahead mode")
        if self.reference_read_ahead == "region":
            if self.reference_publication != "pages":
                raise ValueError("Region read-ahead requires page publication")
            if self.reference_ram_reuse != "off":
                raise ValueError("Region read-ahead requires RAM reuse off")
        if self.reference_startup_overlap not in (None, "off", "on"):
            raise ValueError("Unknown reference startup overlap mode")
        if self.reference_startup_overlap is not None and (
            self.reference_storage != "async"
            or self.reference_publication != "pages"
            or self.reference_page_preparation != "workers"
            or not self.deterministic
            or self.physics_backend != "mujoco_warp"
            or self.reuse_collision_workspace
        ):
            raise ValueError(
                "Startup overlap requires deterministic Warp CPU worker pages "
                "without collision-workspace reuse"
            )
        if (
            type(self.reference_workers) is not int
            or self.reference_workers < 0
        ):
            raise ValueError("Reference worker count must be nonnegative")
        if self.reference_storage == "async":
            if self.reference_bank_frames is not None and (
                type(self.reference_bank_frames) is not int
                or self.reference_bank_frames
                < 44
                + self.horizon
                + (self.goal_frames - 1) * self.goal_stride
                + 2
            ):
                raise ValueError(
                    "Async references require a full-clip bank budget"
                )
            if self.reference_cache_clips is not None and (
                type(self.reference_cache_clips) is not int
                or self.reference_cache_clips < 1
            ):
                raise ValueError("Async cache clip capacity must be positive")
            if self.physics_backend != "mujoco_warp" or not self.deterministic:
                raise ValueError(
                    "Async supply requires pinned deterministic physics"
                )
            if self.return_sampler != "official":
                raise ValueError(
                    "Async supply requires the official ReturnSampler"
                )
            if self.resume is not None and (
                self.reference_publication != "pages" or self.reference_ram_reuse != "off"
            ):
                raise ValueError("Async reference resume requires pages with RAM reuse off")
            if not self.skip_evaluation and self.evaluation_manifest is None:
                raise ValueError(
                    "Async supply requires an independent evaluation manifest"
                )
        elif (
            self.reference_bank_frames is not None
            or self.reference_cache_clips is not None
        ):
            raise ValueError("Reference bank capacities require async storage")
        if (
            self.evaluation_manifest is not None
            and not self.evaluation_manifest.is_file()
        ):
            raise ValueError("Evaluation manifest must exist")
        if type(self.eval_continue_after_failure) is not bool:
            raise ValueError("Evaluation continuation must be a boolean")
        if self.eval_continue_after_failure and self.physics_backend != "mujoco_warp":
            raise ValueError("Single-pass dual-view evaluation requires MuJoCo Warp")
        if self.actor_head_scale not in (0.01, 1.0):
            raise ValueError("Actor head scale must be 0.01 or 1.0")
        if self.actor_head_scale != 0.01 and self.actor != "shared_transformer":
            raise ValueError("Head scale requires the native Transformer actor")
        if self.normalization_timing not in ("before_action", "after_collection"):
            raise ValueError("Unknown normalization timing")
        if self.wm_activation not in ("silu", "gelu"):
            raise ValueError("Unknown WM activation")
        if self.wm_activation != "silu" and self.world_model != "mlp":
            raise ValueError("WM activation requires the MLP world model")
        if self.optimization_schedule not in ("baseline", "blink_lr", "constant"):
            raise ValueError("Unknown optimization schedule")
        if self.resume_finetune_manifest is not None and (self.resume is None or self.optimization_schedule != "constant"):
            raise ValueError("Fine-tune manifest requires resume with the constant LR schedule")
        if self.optimization_schedule == "blink_lr" and not (
            (self.budget_mode == "steps" and self.max_vector_steps > 0)
            or (self.budget_mode == "wall" and self.training_hours is not None)
        ):
            raise ValueError(
                "Budget learning-rate decay requires a positive step budget or an active training time budget"
            )
        if self.return_sampler_mixture not in ("global", "eligible-components"):
            raise ValueError("Unknown return sampler mixture")
        if self.return_sampler_mixture == "eligible-components" and self.return_sampler != "official":
            raise ValueError("Eligible components require the official return sampler")
        if self.return_sampler not in ("legacy", "official"):
            raise ValueError("Unknown return sampler")
        if self.return_sampler == "official" and (
            self.physics_backend != "mujoco_warp" or not 0 < self.gamma < 1
        ):
            raise ValueError(
                "Official return sampling requires MuJoCo Warp and gamma in (0, 1)"
            )
        active_snapshot_minutes = self.policy_snapshot_active_minutes
        if (
            not math.isfinite(active_snapshot_minutes)
            or active_snapshot_minutes < 0
        ):
            raise ValueError(
                "Active policy snapshot minutes must be finite and nonnegative"
            )
        if active_snapshot_minutes > 0:
            if self.resume is not None:
                raise ValueError(
                    "Active policy snapshots cannot be combined with resume"
                )
            if self.policy_snapshot_minutes > 0:
                raise ValueError("Choose only one policy snapshot clock")
            if (
                self.budget_mode != "steps"
                or not self.deterministic
                or self.preflight_only
            ):
                raise ValueError(
                    "Active policy snapshots require a fresh deterministic fixed-step run"
                )
        if self.reuse_collision_workspace and (
            not self.deterministic or self.physics_backend != "mujoco_warp"
        ):
            raise ValueError(
                "Collision workspace reuse requires pinned deterministic MuJoCo Warp"
            )
        if self.policy_eval_ema_paired and (
            not self.policy_eval_ema or self.skip_evaluation
        ):
            raise ValueError(
                "Paired EMA evaluation requires EMA and enabled evaluation"
            )
        if self.policy_eval_ema_paired and self.actuator_model != "mixed":
            raise ValueError("Paired EMA evaluation requires mixed actuators")
        if not 0 <= self.policy_eval_ema_decay < 1:
            raise ValueError("Policy evaluation EMA decay must be in [0, 1)")
        if self.policy_eval_ema and self.physics_backend != "mujoco_warp":
            raise ValueError("Policy evaluation EMA currently requires MuJoCo Warp")
        if self.shared_actor_lr_multiplier <= 0:
            raise ValueError("Shared actor learning rate multiplier must be positive")
        if self.checkpoint_start_step < 0 or self.evaluate_start_step < 0:
            raise ValueError("Checkpoint and evaluation start steps must be nonnegative")
        if self.shared_stage_steps or self.routed_stage_steps:
            if (self.shared_stage_steps <= 0 or self.routed_stage_steps <= 0
                or self.max_vector_steps != self.shared_stage_steps + self.routed_stage_steps
                or self.budget_mode != "steps" or self.actor != "shared_transformer"
                or self.actor_fine_experts != 0 or self.actor_top_k != 0
                or self.frozen_moe or self.continue_shared or self.warmstart_models is not None
                or self.policy_snapshot_minutes > 0):
                raise ValueError("Two-stage training requires positive stage lengths, their sum as step budget, and a shared-only actor")
        for name, choices in (
            ("wm_normalization", ("online", "frozen")),
            ("wm_loss_reduction", ("sum", "mean")),
            ("wm_window_sampling", ("prefix", "complete")),
            ("tracking_recipe", ("native", "supermimic_official", "humanoid_gpt_paper", "scalebfm_repo", "sonic_release_no_contact", "sonic_v11_no_contact", "teleopit_no_contact", "heft_finetune_no_contact", *RECIPES)),
            ("soft_termination_mode", ("product", "normalized_max")),
            ("wm_prediction", ("state_delta", "velocity_integrator")),
            ("wm_context", ("compact", "expanded")),
        ):
            if getattr(self, name) not in choices:
                raise ValueError(f"Unknown {name}")
        if self.wm_context == "expanded" and (
            self.world_model != "mlp" or self.physics_backend != "mujoco_warp"
            or self.wm_context != "compact"
        ):
            raise ValueError(
                "Expanded context requires MLP World and MuJoCo Warp"
            )
        if self.wm_normalization == "frozen" and (
            self.warmup_steps < 1 or self.resume is not None
        ):
            raise ValueError(
                "Frozen World normalization needs fresh physical calibration"
            )
        if self.actuator_model not in ("implicit_pd", "unitree", "mixed"):
            raise ValueError("Unknown actuator model")
        if (
            self.actuator_model in ("unitree", "mixed")
            and self.physics_backend != "mujoco_warp"
        ):
            raise ValueError("Unitree reference actuator requires MuJoCo Warp")
        if self.actuator_model == "mixed" and (
            (self.benchmark_plants is None and self.num_envs % 2) or self.wm_context != "compact" or self.world_model != "mlp"
        ):
            raise ValueError("Mixed actuators require even environments and an MLP world with compact context")
        for key in (
            "kv_reuse",
            "compile",
            "training_cuda_graph",
            "capture_graph",
            "reuse_collision_workspace",
            "release_phase_cache",
            "policy_eval_ema",
            "policy_eval_ema_paired",
            "no_critic",
            "preflight_only",
            "skip_evaluation",
            "terminate_height",
            "terminate_tilt",
            "deterministic",
        ):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be a boolean")
        if self.training_cuda_graph and (
            self.device.partition(":")[0] != "cuda"
            or not self.compile
            or self.world_model != "mlp"
            or self.wm_normalization != "online"
            or self.wm_context != "compact"
        ):
            raise ValueError(
                "World loss CUDA graph requires CUDA and compile, plus an MLP "
                "world with online normalization and compact context"
            )
        if self.training_cuda_graph and (
            not self.deterministic or not self.capture_graph
        ):
            raise ValueError(
                "Training CUDA graph requires captured deterministic physics"
            )
        if self.actor not in ("mlp", "shared_transformer"):
            raise ValueError("Unknown actor")
        if self.wm_prediction == "velocity_integrator" and (
            self.world_model != "mlp" or self.physics_backend != "mujoco_warp"
            or self.wm_context != "compact"
        ):
            raise ValueError("Velocity integration requires the compact-context MLP MuJoCo world model")
        if self.critic_model not in ("mlp", "dense_transformer"):
            raise ValueError("Unknown critic model")
        if self.world_model not in ("mlp", "dense_transformer"):
            raise ValueError("Unknown world model")
        if self.muon_scope not in MUON_SCOPES:
            raise ValueError("Unknown Muon scope")
        if self.muon_scope in ("public", "world") and self.world_model != "mlp":
            raise ValueError("World-model Muon requires the MLP world model")
        if (
            self.muon_scope in ("public", "actor")
            and self.actor != "shared_transformer"
        ):
            raise ValueError("Actor Muon requires the shared Transformer actor")
        if self.muon_scope == "critic" and (
            self.critic_model != "dense_transformer" or self.no_critic
        ):
            raise ValueError(
                "Critic Muon requires an active dense Transformer critic"
            )
        if self.muon_scope != "none" and (
            self.frozen_moe
            or self.continue_shared
            or self.warmstart_models is not None
        ):
            raise ValueError(
                "Muon requires a single recipe without checkpoint migration"
            )
        if self.actor_input not in (
            "supermimic",
            "original_moe",
            "sm823_style",
            "old38",
            "vel35",
            "new38",
            "sonic_style",
            "cuboi_style",
            "humit_style",
            "sonic11_style",
            "grit_style",
            "heft_style",
            "heft_endpos",
            "heft_heading",
            "heft_refvel",
            "humanoidgpt_style",
            "scalebfm_style",
        ):
            raise ValueError("Unknown actor input")
        if self.actor_input != "supermimic" and (
            self.actor != "shared_transformer"
            or self.goal_frames not in (4, 10)
            or self.profile != "paper"
            or (self.resume is not None and not (self.frozen_moe or self.continue_shared
                or self.shared_stage_steps or self.reference_storage == "async"))
        ):
            raise ValueError(
                "Reference-encoding input requires a fresh shared Transformer, paper task and 4 or 10 future frames"
            )
        if self.kv_reuse and self.actor != "shared_transformer":
            raise ValueError("KV reuse requires a shared Transformer")
        if (
            type(self.actor_fine_experts) is not int
            or type(self.actor_top_k) is not int
            or self.actor_fine_experts < 0
            or self.actor_top_k < 0
            or self.actor_top_k > self.actor_fine_experts
            or (self.actor_fine_experts == 0) != (self.actor_top_k == 0)
        ):
            raise ValueError("Invalid actor expert count or top_k")
        if self.actor_fine_experts and self.actor != "shared_transformer":
            raise ValueError("Routed experts require a shared Transformer")
        if self.frozen_parent_policy is not None and (
            self.resume or self.warmstart_models or self.frozen_moe or self.train_shared_moe
            or self.shared_stage_steps or self.routed_stage_steps or not self.frozen_parent_policy.is_file()
            or self.actor_fine_experts < 1 or self.actor_top_k != self.actor_fine_experts
        ):
            raise ValueError("Frozen parent specialization requires fresh dense expert training")
        if self.train_shared_moe and not self.frozen_moe:
            raise ValueError("train_shared_moe requires frozen_moe migration")
        if self.frozen_moe and (
            self.resume is None or self.actor != "shared_transformer"
            or self.actor_input not in ("original_moe", "heft_style", "heft_heading")
            or not self.kv_reuse
            or self.actor_fine_experts < 1
            or (self.actor_top_k != self.actor_fine_experts
                and (self.actor_fine_experts, self.actor_top_k) not in ((4, 2), (8, 2)))
            or self.continue_shared
        ):
            raise ValueError("Frozen MoE needs a resumed supported-input Transformer and a valid expert/top-k pair")
        if self.continue_shared and (
            self.resume is None or self.actor != "shared_transformer"
            or self.actor_input != "original_moe" or not self.kv_reuse
            or self.actor_fine_experts != 0 or self.actor_top_k != 0
            or self.frozen_moe
        ):
            raise ValueError("Shared-only continuation requires its original resumed Transformer")
        if self.warmstart_models is not None and (
            self.resume is not None or self.frozen_moe or self.continue_shared
            or self.actor != "shared_transformer" or self.actor_input != "original_moe"
            or not self.kv_reuse or self.actor_fine_experts != 0 or self.actor_top_k != 0
            or not self.warmstart_models.is_file() or self.preflight_only
        ):
            raise ValueError("Model-only warm start requires a fresh shared Transformer run and an existing checkpoint")
        if (
            self.actor == "shared_transformer"
            and self.physics_backend != "mujoco_warp"
        ):
            raise ValueError("Shared Transformer currently requires MuJoCo")
        if type(self.seed) is not int:
            raise ValueError("Seed must be an integer")
        if self.training_hours is not None:
            if (
                not math.isfinite(self.training_hours)
                or self.training_hours <= 0
            ):
                raise ValueError("training_hours must be finite and positive")
            if self.resume is not None:
                raise ValueError(
                    "Active-training budgets currently require a fresh run"
                )
            if self.budget_mode != "wall":
                raise ValueError("training_hours requires budget_mode=wall")
        stage3_paths = (self.stage3_bank, self.stage3_parent_training, self.stage3_calibration)
        if self.stage3_residual_gate not in ("off", "joint", "fresh", "warmstart"):
            raise ValueError("Unknown Stage 3 residual gate mode")
        if self.stage3_residual_gate != "off" and (
            self.stage3_bank is None or self.stage3_train_experts or self.policy_eval_ema
        ):
            raise ValueError("The Stage 3 residual gate requires a pinned, frozen expert bank")
        if any(path is not None for path in stage3_paths) or self.stage3_train_experts:
            if (
                not all(path is not None and path.is_file() for path in stage3_paths)
                or self.training_hours is None
                or self.resume or self.warmstart_models or self.frozen_parent_policy
                or self.frozen_moe or self.continue_shared or self.stage2_entmax_active_ramp
                or self.actor != "shared_transformer" or self.actor_input != "heft_style"
                or self.actor_fine_experts != 1024 or self.actor_top_k != 1024
                or self.num_envs != 4096 or self.hist != 8 or self.horizon != 24
                or self.goal_frames != 4 or self.wm_window != 8 or self.no_critic
            ):
                raise ValueError("Stage 3 requires a verified bank, calibration, and the native C5 H8 recipe")
        if self.stage2_entmax_active_ramp and (
            self.training_hours is None or self.frozen_parent_policy is None
            or self.actor_fine_experts < 2
        ):
            raise ValueError("Stage 2 active ramp requires an active budget and a frozen shared policy with at least two routed experts")
        if self.budget_mode not in ("wall", "steps"):
            raise ValueError("Budget mode must be wall or steps")
        if self.deterministic:
            if (
                self.physics_backend != "mujoco_warp"
                or self.profile != "paper"
            ):
                raise ValueError(
                    "Deterministic training requires the paper MuJoCo G1 task"
                )
            if self.budget_mode != "steps" and self.training_hours is None:
                raise ValueError(
                    "Deterministic wall budgets require explicit training_hours; compare common iterations"
                )
            if self.resume is not None and not (self.frozen_moe or self.continue_shared or self.physics_sanity_v1):
                raise ValueError(
                    "Deterministic training currently requires a fresh run"
                )
            if self.policy_snapshot_minutes > 0:
                raise ValueError(
                    "Deterministic snapshots must use checkpoint_steps"
                )
        positive = (
            "num_envs",
            "buffer_steps",
            "max_vector_steps",
            "max_updates",
            "horizon",
            "goal_frames",
            "goal_stride",
            "hist",
            "wm_window",
            "wm_batches",
            "wm_batch",
            "pi_batch",
            "pi_microbatch",
            "critic_epochs",
            "critic_minibatches",
            "lr_decay_updates",
            "log_steps",
        )
        for key in positive:
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in (
            "warmup_steps",
            "world_only_updates",
            "checkpoint_steps",
            "evaluate_steps",
        ):
            value = getattr(self, key)
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        for key in (
            "max_hours",
            "lr",
            "checkpoint_minutes",
            "evaluate_minutes",
        ):
            value = getattr(self, key)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if (
            not math.isfinite(self.policy_snapshot_minutes)
            or self.policy_snapshot_minutes < 0
        ):
            raise ValueError(
                "Policy snapshot minutes must be finite and nonnegative"
            )
        if self.resume is not None and self.policy_snapshot_minutes > 0:
            raise ValueError(
                "Policy progress snapshots cannot be combined with resume"
            )
        if not math.isfinite(self.action_noise) or self.action_noise < 0:
            raise ValueError("Action noise must be finite and nonnegative")
        if not 0 <= self.gamma < 1 or not 0 <= self.lam <= 1:
            raise ValueError("Invalid discount or lambda")
        if self.profile not in ("paper", "vibed") or self.amp not in (
            "none",
            "bf16",
        ):
            raise ValueError("Unknown observation profile or precision")
        if type(self.physics_constraint_capacity) is not int or self.physics_constraint_capacity < 1:
            raise ValueError("Physics constraint capacity must be a positive integer")
        if type(self.reset_velocity_guard) is not bool:
            raise ValueError("Reset velocity guard switch must be boolean")
        if self.reset_velocity_guard and not self.reset_ground_guard:
            raise ValueError("Reset velocity guard requires ground/finite-state rejection")
        if type(self.reset_ground_guard) is not bool:
            raise ValueError("Ground reset guard switch must be boolean")
        if not 0.001 <= self.reset_ground_max_penetration <= 0.05:
            raise ValueError("Ground reset penetration threshold must be in [0.001, 0.05] metres")
        if self.reset_ground_guard and self.physics_backend != "mujoco_warp":
            raise ValueError("Ground reset guard requires MuJoCo Warp geometry")
        if type(self.training_physics_substeps) is not int or self.training_physics_substeps not in (4, 8, 16, 32, 64):
            raise ValueError("Unsupported training physics substep count")
        if self.training_physics_substeps != 4 and (
            not self.deterministic or self.physics_backend != "mujoco_warp"
        ):
            raise ValueError("Training substeps require deterministic MuJoCo Warp")
        if self.training_physics_integrator not in ("implicitfast", "implicit"):
            raise ValueError("Unknown training physics integrator")
        if self.training_physics_integrator == "implicit" and (
            not self.deterministic or self.physics_backend != "mujoco_warp"
        ):
            raise ValueError("Implicit training requires deterministic MuJoCo Warp")
        if type(self.physics_sanity_v1) is not bool:
            raise ValueError("Physics sanity flag must be boolean")
        if self.physics_sanity_v1 and (
            not self.deterministic
            or self.preflight_only
            or self.physics_backend != "mujoco_warp"
        ):
            raise ValueError(
                "Physics sanity v1 requires deterministic MuJoCo Warp learning"
            )
        if self.physics_backend not in ("mujoco_warp", "isaac_physx"):
            raise ValueError("Unknown physics backend")
        if rate(self.utd) <= 0:
            raise ValueError("Update-to-data rate must be positive")
        first_fit_step = self.warmup_steps + math.ceil(1 / rate(self.utd))
        if not self.preflight_only and first_fit_step < self.wm_window:
            raise ValueError(
                "Warmup must populate a complete world-model window before its first update"
            )
        if self.buffer_steps < max(
            self.wm_window, self.hist, self.warmup_steps
        ):
            raise ValueError(
                "Replay must retain model windows, policy history and warmup"
            )
        if (self.pi_batch * self.horizon) % self.critic_minibatches:
            raise ValueError(
                "Critic minibatches must cover every imagined sample"
            )
        if not self.manifest.is_file() or not self.robot_urdf.is_file():
            raise ValueError("Manifest and original robot URDF must exist")
        if self.output.exists() and any(self.output.iterdir()):
            raise ValueError("Choose an empty training output directory")
        if self.resume is not None:
            if not self.resume.is_file() or self.preflight_only:
                raise ValueError(
                    "Resume requires a training checkpoint and learning mode"
                )
            if self.physics_backend != "mujoco_warp":
                raise ValueError(
                    "Episode-boundary resume currently requires MuJoCo Warp"
                )


CRITIC_K2_FMA_CONTRACT = {
    "actor": "shared_transformer", "actor_input": "heft_style",
    "critic_model": "dense_transformer", "world_model": "mlp",
    "actuator_model": "mixed", "physics_backend": "mujoco_warp",
    "profile": "paper", "device": "cuda:0", "amp": "bf16",
    "hist": 8, "horizon": 24, "goal_frames": 4, "goal_stride": 5,
    "num_envs": 4096, "pi_batch": 4096, "pi_microbatch": 4096,
    "critic_epochs": 5, "critic_minibatches": 4, "no_critic": False,
    "kv_reuse": True, "actor_fine_experts": 0, "actor_top_k": 0,
    "reference_compact": False, "reference_residency": "gpu",
    "policy_eval_ema": False, "policy_eval_ema_paired": False,
    "wm_prediction": "velocity_integrator", "wm_context": "compact",
    "wm_activation": "silu", "actor_head_scale": 1.0,
    "normalization_timing": "after_collection",
    "soft_termination_mode": "normalized_max", "return_sampler": "official",
    "utd": "0.4",
}


def validate_critic_k2_fma_contract(config):
    enabled = getattr(config, "critic_k2_fma", False)
    if type(enabled) is not bool:
        raise ValueError("Critic K2 FMA switch must be boolean")
    if not enabled:
        return
    contract = CRITIC_K2_FMA_CONTRACT
    if getattr(config, "reference_stationary_compact", False) and getattr(config, "reference_storage", None) == "async":
        if config.hist not in (4, 8, 16, 32, 64) or getattr(config, "jax_execution", "optimized") == "reference":
            raise ValueError("Paged stationary reconstruction requires the indexed Critic and 4, 8, 16, 32 or 64 history frames")
        contract = dict(contract, hist=config.hist, reference_compact=True)
    if (
        getattr(config, "frozen_parent_policy", None) is not None
        or getattr(config, "stage3_bank", None) is not None
    ):
        # Expert count only changes the actor. Critic inputs and minibatches stay fixed.
        contract = dict(contract, actor_fine_experts=config.actor_fine_experts, actor_top_k=config.actor_top_k)
    if getattr(config, "stage1_data_parallel", None) == "fixed-batch":
        contract = dict(contract, pi_batch=2048, pi_microbatch=2048, utd="0.8")
    changed = [key for key, value in contract.items()
               if getattr(config, key, None) != value]
    if changed:
        raise ValueError("Critic K2 FMA requires the fixed experimental C8 recipe: "
                         + ", ".join(changed))


def validate_critic_k2_fma_backend(config, environment):
    if not getattr(config, "critic_k2_fma", False):
        return
    if any(environment.get(key) != "1" for key in (
            "HOLOMOTION_XMIMIC_JAX", "HOLOMOTION_XMIMIC_DEFERRED",
            "HOLOMOTION_XMIMIC_REMAT")):
        raise ValueError("Critic K2 FMA requires the native JAX/deferred/remat backend")
