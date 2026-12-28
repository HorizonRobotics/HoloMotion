# Project HoloMotion
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Native mjlab engine hooks for the committed Holo Transformer-MoE learner.

PPOTF model construction, sequence storage/minibatches, causal masks, KV resets,
normalization, auxiliary loss computation and optimizer updates are inherited.
Only environment-dependent hooks and native auxiliary targets live here.
"""

import random
import json
import math
import os
from pathlib import Path
import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, TorchDynamoPlugin
from loguru import logger
from tensordict import TensorDict

from holomotion.src.algo.ppo.base import BaseOnpolicyRL
from holomotion.src.algo.ppo.storage import PpoAuxTransition
from holomotion.src.algo.ppo.ppo import PPO
from holomotion.src.algo.ppo.ppo_tf import PPOTF
from holomotion.src.env.mjlab.components.state import name_indices
from holomotion.src.env.mjlab.motion_tracking import MjlabTrackingEnv
from holomotion.src.core.representation.link_observation.link_observation import quat_apply_wxyz
from holomotion.src.core.representation.link_observation.link_observation import quat_conjugate_wxyz


def _ddp_tensor_dict_outputs(module, args, output):
    """DDP's autograd graph discovery understands dict, not TensorDict.

    Return the original tensor leaves without detaching or changing state keys.
    Keep height outputs: committed PPOTF gives the inactive height head a zero
    graph connection, so its DDP behavior must remain unchanged as well.
    """
    if isinstance(output, TensorDict):
        return output.to_dict()
    return output


class _MjlabRuntimeHooks(BaseOnpolicyRL):
    """Replace BaseOnpolicyRL's Isaac hooks through cooperative inheritance."""

    def _setup_environment(self):
        from holomotion.src.env.mjlab.distributed import contract_digest
        from holomotion.src.env.mjlab.distributed import verify_contract
        from omegaconf import OmegaConf
        source = os.environ.get('HOLOMOTION_PACKAGE_SOURCE_SHA256', '')
        if self.accelerator.num_processes > 8 and not source:
            raise ValueError('Multi-node launch requires the package source fingerprint')
        digest = contract_digest(OmegaConf.to_container(self.env_config.composed, resolve=True), source)
        verify_contract(digest, torch.distributed)
        self.env = MjlabTrackingEnv(self.env_config.composed, device=str(self.device),
            rank=int(self.accelerator.process_index), world_size=int(self.accelerator.num_processes),
            mesh_dir=self.env_config.get("mesh_dir"))

    def _setup_configs(self):
        self.num_envs = self.env.num_envs
        self.num_actions = int(self.env.config.robot.actions_dim)
        self.num_privileged_obs = 0
        self.command_name = "ref_motion"
        self.command_term = self.env.command
        self.save_interval = int(self.config.save_interval)
        self.log_interval = int(self.config.log_interval)
        self.num_steps_per_env = int(self.config.num_steps_per_env)
        self.rollout_forward_chunk_size = int(self.config.get("rollout_forward_chunk_size", 0))
        if self.rollout_forward_chunk_size < 0:
            raise ValueError("rollout_forward_chunk_size must be >= 0")
        self.num_learning_iterations = int(self.config.num_learning_iterations)
        self.total_learning_iterations = self.num_learning_iterations

    def _setup_seeding(self):
        self.seed = self.env.seed_value
        self.base_seed = self.seed - int(self.process_rank)
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed(self.seed)
        self.env.cache.set_seed(self.seed, reinitialize=False)


class MjlabPPOTF(PPOTF, _MjlabRuntimeHooks):
    def compilation_audit(self):
        """Inspect live wrappers without unwrapping/mutating the train graph."""
        result = {'requested_backend': self.config.get('dynamo_backend'), 'models': {}}
        for label, model in (('actor', self.actor), ('critic', self.critic)):
            compiled = hasattr(model, '_orig_mod')
            inner = model._orig_mod if compiled else model
            ddp = isinstance(inner, torch.nn.parallel.DistributedDataParallel)
            if self.is_distributed and not ddp:
                raise RuntimeError('Live native training model lost DDP: ' + label)
            if self.config.get('dynamo_backend') == 'inductor' and not compiled:
                raise RuntimeError('Requested Inductor wrapper missing: ' + label)
            result['models'][label] = dict(compiled=compiled, ddp=ddp)
        from torch._dynamo.utils import counters
        result['dynamo_counters'] = {k: dict(counters[k]) for k in ('stats', 'inductor')}
        return result

    def validate_optimizer_step(self, losses, gradient_norms):
        """Reuse pre-clip norms; one collective before either optimizer mutates."""
        from holomotion.src.env.mjlab.diagnostics import collective_safety_check
        flags = [~torch.isfinite(loss).all() for loss in losses]
        for model, norm in zip((self.actor, self.critic), gradient_norms):
            if norm is None:
                # Explicit fallback for disabled clipping / delayed AMP steps.
                values = [~torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
                flags.append(torch.stack(values).any() if values else torch.zeros((), dtype=torch.bool, device=self.device))
            else:
                flags.append(~torch.isfinite(norm).all())
        collective_safety_check(flags, distributed=torch.distributed,
            message='Nonfinite native PPO loss/gradient before optimizer')

    def _setup_models_and_optimizer(self):
        super()._setup_models_and_optimizer()
        if self.config.get("combined_actor_critic_backward", False):
            actor_parameters = {id(p) for p in self.actor.parameters()}
            critic_parameters = {id(p) for p in self.critic.parameters()}
            if actor_parameters & critic_parameters:
                raise ValueError("Combined backward requires disjoint actor/critic parameters")
        self._native_norm_calls = {"actor": 0, "critic": 0}
        if self.is_distributed:
            for label, model in (("actor", self.actor), ("critic", self.critic)):
                module = self.accelerator.unwrap_model(model, keep_torch_compile=False)
                module._mjlab_normalization_label = label
                module.register_forward_hook(self._normalization_after_forward, with_kwargs=True)
                module.register_forward_hook(_ddp_tensor_dict_outputs)

    def _normalization_after_forward(self, module, args, kwargs, output):
        if kwargs.get("update_obs_norm", False) and module.obs_norm_enabled:
            label = module._mjlab_normalization_label
            self._native_norm_calls[label] += 1
            interval = int(self.config.module_dict[label].get("obs_norm", {}).get("sync_interval_steps", 1))
            if interval < 1:
                raise ValueError("Normalization sync interval must be positive")
            if self._native_norm_calls[label] % interval == 0:
                # ActorRef has separate state and future-feature EMA buffers.
                # Keep the original path when a single normalizer is configured.
                normalizers = (
                    (module.state_obs_normalizer, module.future_obs_normalizer)
                    if hasattr(module, "state_obs_normalizer")
                    else (module.obs_normalizer,)
                )
                for normalizer in normalizers:
                    normalizer.sync_stats_across_processes(self.accelerator)

    def _compute_returns(self, obs_td):
        self.env.runtime.validate_rollout(torch.distributed)
        super()._compute_returns(obs_td)
        if self.is_distributed:
            # Critic bootstrap is one extra normalizer update. Complete the
            # partial interval before sequence optimization and checkpointing.
            for model in (self.actor, self.critic):
                module = self.accelerator.unwrap_model(model, keep_torch_compile=False)
                if module.obs_norm_enabled:
                    module.obs_normalizer.sync_stats_across_processes(self.accelerator)

    def _setup_symmetry(self):
        raise ValueError("The current mjlab recipe disables symmetry loss; enabled symmetry requires a mapped joint-order contract")

    def _setup_data_buffers(self):
        # PPO supplies the shared counters and transition selection. PPOTF's
        # corresponding hook only adds engine-specific sensors, replaced below.
        PPO._setup_data_buffers(self)
        if self.use_aux_state_pred:
            self.transition_cls = PpoAuxTransition
            if self.use_aux_root_height:
                raise ValueError("Root-height auxiliary is disabled in the current recipe; enabled mode requires native terrain raycast")
            # RobotState is deliberately in Holo order rather than asset order.
            self._aux_keybody_body_ids = name_indices(self.env.observation.body_names,
                self.aux_state_pred_keybody_rel_pos_names, self.device)
            threshold = self.config.get("aux_state_pred", {}).get(
                "keybody_contact_force_threshold_n")
            self._aux_contact_force_threshold_n = (
                None if threshold is None else float(threshold))
            if threshold is not None and (
                    not math.isfinite(self._aux_contact_force_threshold_n)
                    or self._aux_contact_force_threshold_n < 0):
                raise ValueError("Auxiliary contact force threshold must be finite and nonnegative (N)")
            sensor = self.env.runtime.scene["contact_forces"]
            self._aux_contact_body_ids = name_indices(
                [n.removeprefix("robot/") for n in sensor.primary_names],
                self.aux_state_pred_keybody_contact_names, self.device)

    def _build_transition(self, obs_td, actor_out, critic_out):
        transition = PPO._build_transition(self, obs_td, actor_out, critic_out) if not self.use_aux_state_pred else None
        if transition is not None:
            return transition
        state = self.env.runtime.adapter.read()
        reference = self.env.lifecycle._reference()
        ids = self._aux_keybody_body_ids
        reference_pos, _ = reference.body_local_pose()
        robot_pos, _ = state.body_local_pose()
        sensor_data = self.env.runtime.scene["contact_forces"].data
        if self._aux_contact_force_threshold_n is None:
            # Keep legacy native targets unless a force threshold is configured.
            contact = sensor_data.current_contact_time
            if contact is None:
                raise RuntimeError("Active auxiliary contact supervision requires native contact timers")
            contact_targets = contact[:, self._aux_contact_body_ids] > 0
        else:
            contact_force = sensor_data.force
            if contact_force is None:
                raise RuntimeError("Force-based auxiliary contact supervision requires native net-force sensor data")
            contact_targets = torch.linalg.vector_norm(
                contact_force[:, self._aux_contact_body_ids], dim=-1
            ) > self._aux_contact_force_threshold_n
        actions = actor_out.get("actions")
        zero = torch.zeros(self.num_envs, 1, device=self.device)
        return self.transition_cls(obs=obs_td, actions=actions.detach(), teacher_actions=torch.zeros_like(actions),
            mu=actor_out.get("mu").detach(), sigma=actor_out.get("sigma").detach(),
            actions_log_prob=actor_out.get("actions_log_prob")[..., None].detach(),
            values=critic_out.get("values").detach(), rewards=zero.clone(),
            dones=zero.bool(), returns=zero.clone(), advantages=zero.clone(),
            gt_base_lin_vel_b=quat_apply_wxyz(quat_conjugate_wxyz(state.root_quat_wxyz), state.root_lin_vel_w).detach(),
            gt_root_height_rel_terrain=zero.clone(),
            gt_keybody_contacts=contact_targets.float().detach(),
            gt_ref_keybody_rel_pos=reference_pos[:, ids].detach(),
            gt_robot_keybody_rel_pos=robot_pos[:, ids].detach(), batch_size=[self.num_envs], device=self.device)

    def _post_env_step_hook(self, rewards, dones, time_outs, infos):
        # S1 metrics and S2 pre-reset causes are already recorded by lifecycle.
        # The composed baseline uses source_adaptive, not reward curriculum.
        if self.sampling_strategy == "curriculum":
            raise ValueError("Reward curriculum is not mapped on the current native task")

    def _post_iteration_hook(self, it):
        obs = self.env.lifecycle.rollout_barrier(self.accelerator)
        return None if obs is None else self._wrap_obs_dict(obs)

    def _post_training_hook(self):
        self.env.close()

    def _post_update_hook(self, loss_dict):
        if any(value is not None and not math.isfinite(float(value)) for value in loss_dict.values()):
            raise FloatingPointError("Non-finite PPOTF loss in native tracking update")
        self._last_learning_window = self.env.learning_metrics.pop_window()
        self.env.runtime.capacity_diagnostics.report_warnings()
        audit = getattr(self.env, "iteration_audit", {})
        interval = audit.get("interval", 1)
        if not audit.get("enabled", False) or (int(self.current_learning_iteration) + 1) % interval:
            return
        lengths = self.env.cache.current_batch.lengths
        event = {"schema": 1, "phase": "post_update_before_cache_barrier",
            "iteration": int(self.current_learning_iteration), "rank": self.process_rank,
            "world_size": self.gpu_world_size, "seed": self.seed,
            "effective_optimizer_updates": int(self._last_update_metrics["0-Train/num_updates_executed"]),
            "actor_lr": float(self.actor_learning_rate), "critic_lr": float(self.critic_learning_rate),
            "losses": loss_dict, "learning": self._last_learning_window,
            "cache_swap_index": int(self.env.cache.swap_index),
            "cache_clip_frames_min": int(lengths.min()), "cache_clip_frames_max": int(lengths.max()),
            "source_sampling": self.env.cache.source_sampling_metrics(),
            "failure_replay": dict(self.env.command.stats),
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else None}
        event['gpu_peak_reserved_bytes'] = torch.cuda.max_memory_reserved(self.device) if self.device.type == 'cuda' else None
        event['initialization_guard'] = self.env.runtime.initialization_guard.diagnostics()
        event['native_capacity'] = self.env.runtime.capacity_diagnostics.snapshot()
        event['compilation'] = self.compilation_audit()
        with (Path(self.log_dir) / f"rank_audit_{self.process_rank:04d}.jsonl").open("a") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")


    def _extra_checkpoint_state(self):
        cache = self.env.cache
        state = {"native_normalization_sync_counters": dict(self._native_norm_calls)}
        if cache.adaptive_sampling_enabled:
            state["source_adaptive_sampling"] = cache.adaptive_sampling_state_dict()
        return state

    def _load_extra_checkpoint_state(self, checkpoint):
        if self.is_offline_eval or str(self.config.get("checkpoint_load_mode", "resume")) != "resume":
            return
        if "adaptive_weighted_bin" in checkpoint:
            raise ValueError("Legacy weighted-bin state cannot restore the current S1 sampler")
        active = self.env.cache.adaptive_sampling_enabled
        if active != ("source_adaptive_sampling" in checkpoint):
            raise ValueError("Resume requires a matching source-adaptive checkpoint contract")
        if active:
            self.env.cache.load_adaptive_sampling_state_dict(checkpoint["source_adaptive_sampling"])
        self._native_norm_calls.update(checkpoint.get("native_normalization_sync_counters", {}))

    def _get_additional_log_metrics(self):
        metrics = dict(self._last_update_metrics)
        metrics.update({"0-Train/actor_learning_rate": float(self.actor_learning_rate),
                        "0-Train/critic_learning_rate": float(self.critic_learning_rate),
                        "0-Train/entropy_coef_effective": float(self._get_effective_entropy_coef()),
                        "0-Train/mean_noise_std": float(self._get_mean_policy_std()),
                        "1-Perf/Cache/swap_index": float(self.env.cache.swap_index)})
        for label, method in (("SourceSampling", self.env.cache.source_sampling_metrics),
                              ("Adaptive", self.env.cache.adaptive_sampling_metrics)):
            for key, value in (method() or {}).items():
                metrics[f"1-Perf/Cache/{label}/{key}"] = float(value)
        metrics.update({f"1-Perf/FailureReplay/{key}": float(value) for key, value in self.env.command.stats.items()})
        for key, value in getattr(self, "_last_learning_window", {}).items():
            if isinstance(value, (int, float)):
                metrics[f"Learning/{key}"] = value
        return metrics

    def load(self, ckpt_path):
        result = super().load(ckpt_path)
        if ckpt_path and str(self.config.get("checkpoint_load_mode", "resume")) == "resume":
            # Baseline serializes the last completed iteration. Avoid replaying
            # that update; restore the adaptive LR from optimizer param groups.
            self.current_learning_iteration += 1
            self.actor_learning_rate = float(self.actor_optimizer.param_groups[0]["lr"])
            self.critic_learning_rate = float(self.critic_optimizer.param_groups[0]["lr"])
        return result

    def _restore_optimizer_state(self, optimizer, loaded_state_dict, *, optimizer_name):
        restored = super()._restore_optimizer_state(optimizer, loaded_state_dict, optimizer_name=optimizer_name)
        if not restored:
            raise ValueError(f"Native training resume requires compatible {optimizer_name} optimizer state")
        return restored

    def save(self, path, infos=None):
        export = bool(self.config.get("export_policy", False))
        # Retain PPO's model and optimizer checkpoint format. Its exporter
        # attaches Isaac scene metadata, so replace only that final operation.
        self.config.export_policy = False
        try:
            super().save(path, infos)
        finally:
            self.config.export_policy = export
        if export and self.is_main_process:
            self._export_policy_checkpoint(path)

    def _setup_accelerator(self):
        import os

        Path(self.log_dir).mkdir(parents=True, exist_ok=True)
        kwargs = {"kwargs_handlers": [DistributedDataParallelKwargs(
            find_unused_parameters=bool(self.config.get("ddp_find_unused_parameters", True)),
            broadcast_buffers=False,
            gradient_as_bucket_view=bool(self.config.get("ddp_gradient_as_bucket_view", False)))],
            "log_with": "tensorboard", "project_config": ProjectConfiguration(
                project_dir=self.log_dir, logging_dir=self.log_dir)}
        precision = self.config.get("mixed_precision")
        if precision in ("fp16", "bf16"):
            kwargs["mixed_precision"] = precision
        backend = self.config.get("dynamo_backend")
        if os.environ.get("TORCH_COMPILE_DISABLE") != "1" and backend in ("inductor", "aot_eager", "cudagraphs"):
            kwargs["dynamo_plugin"] = TorchDynamoPlugin(backend=backend,
                mode=self.config.get("dynamo_mode", "default"),
                dynamic=bool(self.config.get("dynamo_dynamic", True)),
                fullgraph=bool(self.config.get("dynamo_fullgraph", False)))
        self.accelerator = Accelerator(cpu=bool(self.config.get("accelerator_cpu", False)), **kwargs)
        self.local_rank = int(self.accelerator.local_process_index)
        self.process_rank = self.gpu_global_rank = int(self.accelerator.process_index)
        self.gpu_world_size = int(self.accelerator.num_processes)
        self.is_distributed = self.gpu_world_size > 1
        self.is_main_process = self.accelerator.is_main_process
        self.device = self.accelerator.device
        if self.device.type == "cpu":
            # Accelerate MULTI_CPU reports cpu:0; Warp's CPU device is 'cpu'.
            self.device = torch.device("cpu")
        if self.device.type == "cuda":
            if self.device.index is None:
                self.device = torch.device("cuda", self.local_rank)
            torch.cuda.set_device(self.device)
        self.accelerator.init_trackers("holomotion", config={"precision": precision or "fp32", "engine": "mjlab"})
        logger.remove()
        logger.add(str(Path(self.log_dir) / f"run_rank_{self.process_rank:04d}.log"), colorize=False)
        if self.is_main_process:
            import sys
            logger.add(sys.stdout, colorize=False)
        logger.info("mjlab learner rank={}/{} local_rank={} device={} find_unused_parameters={}",
                    self.process_rank, self.gpu_world_size, self.local_rank, self.device,
                    bool(self.config.get("ddp_find_unused_parameters", True)))
