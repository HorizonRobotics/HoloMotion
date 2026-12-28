# Project HoloMotion
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Learner-facing Holo HDF5 tracking task on native mjlab scaffolding.

The input is the fully composed Holo recipe. Private data and mesh overrides
are supplied by the caller; no internal locations are defaults in this module.
"""

from pathlib import Path
import json
import random
import math
import re

import numpy as np
import torch
from mjlab.scene import SceneCfg
from omegaconf import OmegaConf

from holomotion.src.env.mjlab.components.entity import g1_entity_cfg
from holomotion.src.env.mjlab.components.observations import AtomicObservationHistory, LinkObservationRuntime
from holomotion.src.env.mjlab.components.reference import Hdf5ReferenceCommand
from holomotion.src.env.mjlab.components.robot import G1SceneRuntime, body_contact_sensor_cfg, full_forward_batch
from holomotion.src.env.mjlab.components.terrain import terrain_cfg
from holomotion.src.core.kinematics.link_fk import SharedLinkFK
from holomotion.src.data.reference.cache import MotionClipBatchCache
from holomotion.src.data.reference.dataset import Hdf5RootDofDataset
from holomotion.src.data.reference.window_sampling import normalize_hdf5_root_entries
from holomotion.src.env.learning_metrics import TrackingLearningMetrics


from holomotion.src.env.mjlab.components.rewards import gravity_projection_termination, tracking_reward_terms, weighted_reward
from holomotion.src.env.mjlab.components.state import name_indices, quat_apply_wxyz
from holomotion.src.env.mjlab.components.observations import merge_snapshot_rows


class TrackingLifecycle:
    def __init__(self, *, runtime, command, observation, history, body_names,
                 reward_specs, termination_specs, joint_limits,
                 undesired_contact_names, episode_length_s=10.,
                 anchor_body_name="torso_link"):
        self.runtime, self.command = runtime, command
        self.observation, self.history = observation, history
        self.body_names = tuple(body_names)
        self.reward_specs, self.termination_specs = reward_specs, termination_specs
        unsupported = set(termination_specs) - {"time_out", "ref_gravity_projection_far", "anchor_ref_z_far", "joint_vel_out_of_manual_limit", "global_keybodylink_pos_far"}
        if unsupported:
            raise ValueError(f"Unsupported active terminations: {sorted(unsupported)}")
        if "joint_vel_out_of_manual_limit" in termination_specs:
            limit = float(termination_specs["joint_vel_out_of_manual_limit"]["params"]["max_velocity"])
            if not math.isfinite(limit) or limit <= 0:
                raise ValueError("Joint velocity termination limit must be finite and positive")
        self.world_position_body_ids = None
        if "global_keybodylink_pos_far" in termination_specs:
            params = termination_specs["global_keybodylink_pos_far"]["params"]
            threshold = float(params["threshold"])
            if not math.isfinite(threshold) or threshold <= 0:
                raise ValueError("World position termination threshold must be finite and positive")
            requested = params["keybody_names"]
            if not requested or len(set(requested)) != len(requested):
                raise ValueError("World position termination requires unique selected bodies")
            self.world_position_body_ids = name_indices(body_names, requested, runtime.device)
        self.joint_limits = joint_limits
        self.contact_ids = name_indices(body_names, undesired_contact_names, runtime.device)
        self.anchor_id = int(name_indices(body_names, [anchor_body_name])[0])
        if episode_length_s <= 0:
            raise ValueError("Episode duration must be positive")
        self.max_episode_steps = math.ceil(episode_length_s / runtime.policy_dt)
        self.episode_steps = torch.zeros(runtime.num_envs, dtype=torch.long, device=runtime.device)
        self.num_envs, self.device = runtime.num_envs, runtime.device
        self.last_snapshot = None
        self.termination_fk_body_ids = name_indices(observation.fk.body_names, body_names, runtime.device)

    def _reference(self, offset=0):
        return self.command.state(fk_body_names=self.observation.fk.body_names,
                                  body_names=self.body_names,
                                  env_origins=self.runtime.scene.env_origins, offset=offset)

    def _observe(self, reset_ids=(), *, advance=True):
        schedule = getattr(self.runtime, 'forward_schedule', None)
        if schedule is not None:
            schedule.flush()
        self.runtime.sim.sense()
        snapshot = self.observation.snapshot(self.runtime.adapter.read(), self.runtime.actions,
            **({} if advance else {"noise_ids": reset_ids}))
        self.last_snapshot = snapshot if advance else merge_snapshot_rows(self.last_snapshot, snapshot, reset_ids)
        values = self.history.append(self.last_snapshot["atomic"], reset_ids, advance=advance)
        return {"unified": values}

    def _align(self, ids, *, reset_episode=True, trace_kind=None):
        if ids.numel():
            self.runtime.reset_to_reference(self._reference(), ids, reset_history=reset_episode,
                **({'trace_kind': trace_kind} if trace_kind is not None else {}))
            if reset_episode:
                self.episode_steps[ids] = 0

    @full_forward_batch
    def reset(self, env_ids=None):
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else self.command._ids(env_ids)
        self.command.reset(ids)
        self._align(ids)
        return self._observe(ids, advance=False), {}

    @full_forward_batch
    def rollout_barrier(self, accelerator=None):
        ids = self.command.rollout_barrier(accelerator)
        if not ids.numel():
            return None
        self._align(ids, reset_episode=False, trace_kind='cache_realign')
        return self._observe(ids, advance=False)

    def termination_body_positions(self, robot):
        # Current qpos-derived link positions. Do not run dynamics, advance time,
        # or change the reward/observation timing of the frozen baseline.
        root = self.runtime.adapter.root_link_pose_from_qpos()
        local_pos, _ = self.observation.fk(robot.joint_pos[:, self.observation.fk_joint_ids])
        local_pos = local_pos.index_select(1, self.termination_fk_body_ids)
        return root[:, None, :3] + quat_apply_wxyz(root[:, None, 3:7], local_pos)

    def terminations(self, robot, reference):
        positions = self.termination_body_positions(robot)
        max_abs_joint_velocity = robot.joint_vel.abs().amax(dim=-1)
        values = {}
        for name, spec in self.termination_specs.items():
            if name == "time_out":
                values[name] = self.episode_steps >= self.max_episode_steps
            elif name == "anchor_ref_z_far":
                # Same torso anchor and world-frame Z error as Unitree.
                # Do not constrain uncommanded hands/feet in sparse modes.
                values[name] = (positions[:, self.anchor_id, 2] -
                    reference.body_pos_w[:, self.anchor_id, 2]).abs() > spec["params"]["threshold"]
            elif name == "global_keybodylink_pos_far":
                # Current qpos FK and immediate-next reference share scene world coordinates.
                # ScaleBFM bad_global_body_pos: any selected point, strict > threshold.
                ids = self.world_position_body_ids
                error = (positions[:, ids] - reference.body_pos_w[:, ids]).norm(dim=-1)
                values[name] = (error > spec["params"]["threshold"]).any(dim=-1)
            elif name == "joint_vel_out_of_manual_limit":
                values[name] = max_abs_joint_velocity > spec["params"]["max_velocity"]
            else:
                values[name] = gravity_projection_termination(
                    robot.body_quat_wxyz[:, self.anchor_id], reference.body_quat_wxyz[:, self.anchor_id],
                    spec["params"]["threshold"])
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        timeouts = torch.zeros_like(terminated)
        for name, value in values.items():
            if self.termination_specs[name].get("time_out", False):
                timeouts |= value
            else:
                terminated |= value
        self.last_termination_inputs = {"anchor_actual_z": positions[:, self.anchor_id, 2],
            "anchor_reference_z": reference.body_pos_w[:, self.anchor_id, 2],
            "ee_max_z_error": torch.zeros(self.num_envs, device=self.device),
            "max_abs_joint_velocity": max_abs_joint_velocity}
        return terminated, timeouts, values

    @torch.no_grad()
    @full_forward_batch
    def step(self, actions):
        robot = self.runtime.step(actions)
        self.episode_steps += 1
        reference = self._reference(offset=1)
        terminated, timeouts, values = self.terminations(robot, reference)
        reward_calculator = getattr(self, "reward_calculator", tracking_reward_terms)
        terms = reward_calculator(robot, reference, body_names=self.body_names,
            specs=self.reward_specs, actions=self.runtime.actions,
            previous_actions=self.runtime.previous_actions, joint_limits=self.joint_limits,
            contact_force_history=self.runtime.contact_force_history(self.body_names),
            undesired_contact_ids=self.contact_ids, terminated=terminated,
            check_finite=getattr(self.runtime, 'diagnostic_profile', 'production') != 'production')
        rewards = weighted_reward(terms, self.reward_specs, self.runtime.policy_dt)
        done = terminated | timeouts
        ids = done.nonzero().flatten()
        # Preserve terminal state before any engine buffer can be overwritten.
        terminal = {name: getattr(robot, name)[ids].clone() for name in robot.__dataclass_fields__}
        lengths = self.episode_steps[ids].clone()
        # Baseline S1 excludes reset rows. Its metric is immediate-next-reference
        # whole-body MPKPE, recorded before reference indices are advanced.
        error = (robot.body_pos_w - reference.body_pos_w).norm(dim=-1).mean(-1)
        continuing = (~done).nonzero().flatten()
        self.command.record_tracking_error(error[continuing], continuing)
        if ids.numel():
            self.command.reset(ids, termination_values=values)
            self._align(ids)
        ended = self.command.advance(reset_ids=ids)
        # Clip exhaustion realigns pose/velocity; it is not an episode timeout.
        # Preserve episode counters, actuator/action and observation history.
        self._align(ended, reset_episode=False, trace_kind='clip_realign')
        push_ids = torch.empty(0, dtype=torch.long, device=self.device)
        if self.runtime.domain_randomization is not None:
            push_ids = self.runtime.domain_randomization.advance(self.runtime.policy_dt)
        obs = self._observe(ids)
        if getattr(self.runtime, 'diagnostic_profile', 'production') == 'production':
            self.runtime.finite_diagnostics.sample([*obs.values(), rewards])
        infos = dict(terminated=terminated, termination_terms=values,
                     max_abs_joint_velocity=robot.joint_vel.abs().max().detach(),
                     terminal_env_ids=ids, terminal_state=terminal,
                     terminal_episode_steps=lengths, reference_reset_ids=ended,
                     external_velocity_event_ids=push_ids,
                     recurrent_reset_mask=done,
                     reward_terms=terms, log={"Task/MPKPE_WholeBody": error.mean()})
        return obs, rewards, done, timeouts, infos


class MjlabTrackingEnv:
    def __init__(self, composed, *, device, rank=0, world_size=1, mesh_dir=None):
        # Resolve while top-level interpolations still have their original root.
        self.composed = OmegaConf.create(OmegaConf.to_container(composed, resolve=True))
        cfg = self.composed
        self.config = cfg.env.config
        self.iteration_audit = dict(cfg.mjlab.get("iteration_audit", {}))
        audit_interval = self.iteration_audit.get("interval", 1)
        if isinstance(audit_interval, bool) or not isinstance(audit_interval, int) or audit_interval < 1:
            raise ValueError("MJLab iteration audit interval must be a positive integer")
        simulation = self.config.simulation
        if (int(simulation.sim_freq), int(simulation.control_decimation), int(cfg.obs.target_fps)) != (200, 4, 50):
            raise ValueError("Current native task requires physics 200Hz, decimation4 and reference50Hz")
        self.device = torch.device(device)
        self.num_envs = int(self.config.num_envs)
        self.seed_value = int(self.config.seed) + rank
        self.seed(self.seed_value)
        public = Path(__file__).resolve().parents[4]
        self.public_root = public
        motion = self.config.robot.motion
        if motion.backend != "hdf5_v2":
            raise ValueError("mjlab tracking requires the Holo HDF5 v2 pipeline")
        if not motion.world_frame_normalization:
            raise ValueError("HDF5 v2 reference FK requires world-frame normalization")
        roots, _ = normalize_hdf5_root_entries(motion.train_hdf5_roots)
        manifests = [str(Path(root) if str(root).endswith(".json") else Path(root) / "manifest.json")
                     for root in roots]
        urdf = public / cfg.robot.asset.urdf_file
        names = list(cfg.robot.dof_names)
        reference_mirror = dict(motion.get("reference_mirror", {}))
        if reference_mirror != dict(cfg.robot.motion.get("reference_mirror", {})):
            raise ValueError("Root and resolved env reference_mirror configs disagree")
        self.reference_mirror_config = reference_mirror
        self.reference_mirror_rank = int(rank)
        self._reference_mirror_receipt_written = False
        self.dataset = Hdf5RootDofDataset(manifests,
            max_frame_length=int(motion.max_frame_length), min_window_length=int(motion.min_frame_length),
            handpicked_motion_names=motion.handpicked_motion_names,
            excluded_motion_names=motion.excluded_motion_names,
            fk_robot_file_path=str(urdf), expected_dof_names=names,
            reference_mirror=reference_mirror,
            mirror_dof_sign_by_name=dict(cfg.robot.get("dof_sign_by_name", {})),
            mirror_seed=self.seed_value)
        val_roots, _ = normalize_hdf5_root_entries(motion.get("val_hdf5_roots"))
        self.val_dataset = None
        if val_roots and val_roots != roots:
            self.val_dataset = Hdf5RootDofDataset(
                [str(Path(root) if str(root).endswith(".json") else Path(root) / "manifest.json") for root in val_roots],
                max_frame_length=int(motion.max_frame_length), min_window_length=int(motion.min_frame_length),
                handpicked_motion_names=motion.handpicked_motion_names,
                excluded_motion_names=motion.excluded_motion_names,
                fk_robot_file_path=str(urdf), expected_dof_names=names)
        loader = motion.dataloader
        self.cache = MotionClipBatchCache(self.dataset, val_dataset=self.val_dataset,
            batch_size=int(motion.cache.max_num_clips), stage_device=self.device,
            num_workers=int(loader.num_workers), prefetch_factor=int(loader.prefetch_factor),
            pin_memory=bool(loader.pin_memory), persistent_workers=bool(loader.persistent_workers),
            sampler_rank=rank, sampler_world_size=world_size, seed=self.seed_value,
            loader_timeout=float(loader.timeout), allowed_prefixes=list(motion.cache.allowed_prefixes),
            swap_interval_steps=int(motion.cache.swap_interval_steps), batch_progress_bar=False,
            stage_on_swap_only=bool(motion.get("stage_on_swap_only", True)))
        strategy = str(motion.sampling_strategy)
        if strategy == "source_adaptive":
            self.cache.enable_source_adaptive_sampling(
                source_probabilities=dict(motion.source_sampling.probabilities),
                source_adaptive_cfg=OmegaConf.to_container(motion.source_adaptive),
                group_by=motion.source_adaptive.group_by)
        elif strategy == "uniform":
            probabilities = motion.get("source_sampling", {}).get("probabilities")
            if probabilities:
                self.cache.enable_source_fixed_sampling(source_probabilities=dict(probabilities))
        else:
            raise ValueError(f"Unmapped active Holo sampling strategy: {strategy}")
        link = OmegaConf.to_container(cfg.link_observation)
        terms = OmegaConf.to_container(cfg.terminations)
        self.command = Hdf5ReferenceCommand(self.cache, num_envs=self.num_envs,
            link_names=link["link_names"], mask_config=link["mask"],
            failure_replay=OmegaConf.to_container(motion.failure_replay),
            failure_guidance=(OmegaConf.to_container(motion.failure_guidance) if motion.get("failure_guidance") is not None else None),
            failure_next_frame=cfg.mjlab.get("reference_tracking", {}).get("failure_next_frame", False),
            termination_terms=list(terms), timeout_terms=[n for n, t in terms.items() if t.get("time_out", False)],
            device=device)
        scale = []
        for name in names:
            values = [float(v) for pattern, v in cfg.robot.actuators.action_scale.items()
                      if re.fullmatch(pattern, name)]
            if len(values) != 1:
                raise ValueError(f"Action scale must match exactly once: {name}")
            scale.append(values[0])
        dr = OmegaConf.to_container(cfg.domain_rand)
        delay = dr["action_delay"]
        if delay.get("enabled", False) and int(delay["min_delay"]) != 0:
            raise ValueError("Current command delay contract requires min_delay=0")
        if dr.get("erfi", {}).get("enabled", False):
            raise ValueError("ERFI is disabled in the migration recipe; enabled ERFI is not mapped")
        terrain = OmegaConf.to_container(cfg.terrain)
        body_names = list(cfg.robot.body_names)
        robot = g1_entity_cfg(public / cfg.robot.asset.assetFileName, names,
            dict(cfg.robot.init_state.default_joint_angles), cfg.robot.init_state.pos, mesh_dir,
            unitree_collision_excludes=cfg.mjlab.get('unitree_collision_excludes', False),
            simple_collision=cfg.mjlab.get('simple_collision', {}).get('enabled', False),
            foot_friction_priority=cfg.mjlab.get('foot_friction_priority', 0))
        guard = OmegaConf.to_container(cfg.mjlab.get('initialization_velocity_guard', {})) if 'initialization_velocity_guard' in cfg.mjlab else {}
        if guard.get('enabled', False):
            guard.update(root_linear_limit_m_s=float(cfg.robot.asset.max_linear_velocity),
                         root_angular_limit_deg_s=float(cfg.robot.asset.max_angular_velocity),
                         joint_velocity_limits_rad_s=OmegaConf.to_container(cfg.robot.actuators.all_joints.velocity_limit_sim))
        if cfg.mjlab.get('partial_state_refresh', {}).get('enabled', False):
            raise ValueError('Partial state refresh is not supported by MJLab tracking')
        self.runtime = G1SceneRuntime(scene_cfg=SceneCfg(num_envs=self.num_envs,
            terrain=terrain_cfg(terrain, seed=self.seed_value), entities={"robot": robot},
            sensors=(body_contact_sensor_cfg(),)), joint_names=names, body_names=body_names,
            default_joint_pos=[cfg.robot.init_state.default_joint_angles[n] for n in names],
            action_scale=scale, device=device, terrain_config=terrain,
            max_action_delay=int(delay["max_delay"]) if delay.get("enabled", False) else 0,
            clip_actions=float(self.config.normalization.clip_actions),
            reset_perturb_config=dr["motion_init_perturb"], domain_rand_config=dr,
            initialization_guard_config=guard,
            diagnostic_profile=str(cfg.mjlab.get('diagnostic_profile', 'production')),
            full_forward_schedule_config=dict(cfg.mjlab.get('merge_full_forward', {})),
            mujoco_solver_config=dict(cfg.mjlab.get('mujoco_solver', {})),
            initial_data_template_config=dict(cfg.mjlab.get('initial_data_template', {})),
            contact_match_warning_only=cfg.mjlab.get('contact_match_warning_only', False),
            velocity_convention=cfg.mjlab.get('velocity_convention', 'link_origin'),
            native_capacity_config=OmegaConf.to_container(cfg.mjlab.native_capacity)
                if 'native_capacity' in cfg.mjlab else None)
        import json
        protocol_path = Path(cfg.experiment_dir) / f'native_forward_protocol_rank_{rank:04d}.json'
        protocol_path.write_text(json.dumps(self.runtime.forward_protocol_snapshot(), indent=2) + '\n')
        if cfg.mjlab.get('simple_collision', {}).get('enabled', False):
            from holomotion.src.env.mjlab.components.entity import select_g1_asset
            from holomotion.src.env.mjlab.diagnostics import collision_asset_summary
            asset_audit = collision_asset_summary(self.runtime.sim.mj_model, select_g1_asset(public / cfg.robot.asset.assetFileName, True))
            (Path(cfg.experiment_dir) / f'native_collision_asset_rank_{rank:04d}.json').write_text(json.dumps(asset_audit, indent=2) + '\n')
        template = getattr(self.runtime.sim, 'initial_data_template_receipt', None)
        if template is not None:
            (Path(cfg.experiment_dir) / f'native_initial_data_template_rank_{rank:04d}.json').write_text(json.dumps(template, indent=2) + '\n')
        ext = OmegaConf.to_container(self.config.get("tracking_extensions", {}))
        rewards = OmegaConf.to_container(cfg.rewards)
        if ext and ext.get("enabled", True):
            rewards.update(ext.get("rewards", {}))
            link["command_noise"] = ext.get("command_noise")
        self.observation = LinkObservationRuntime(command=self.command,
            fk=SharedLinkFK(str(urdf), device=device, joint_names=names),
            joint_names=names, body_names=body_names, default_joint_pos=self.runtime.default, config=link)
        group = cfg.obs.obs_groups.unified
        atomic_specs = list(group.atomic_obs_list) + list(
            group.get("additional_atomic_obs_list", [])
        )
        specs = {name: spec for item in atomic_specs
                 for name, spec in item.items()}
        self.history = AtomicObservationHistory(specs)
        patterns = rewards["undesired_contacts"]["params"]["sensor_cfg"]["body_names"]
        self.lifecycle = TrackingLifecycle(runtime=self.runtime, command=self.command,
            observation=self.observation, history=self.history, body_names=body_names,
            reward_specs=rewards, termination_specs=terms,
            joint_limits=self.runtime.robot.data.soft_joint_pos_limits[:, self.runtime.adapter.joint_ids],
            undesired_contact_names=[n for n in body_names if any(re.fullmatch(p, n) for p in patterns)],
            episode_length_s=float(self.config.simulation.episode_length_s))
        self.learning_metrics = TrackingLearningMetrics(self.num_envs, self.device, rewards,
            self.runtime.policy_dt, self.lifecycle.max_episode_steps,
            mode_names=self.command.mode_sampler.mode_names)
        self.runtime.failure_output = Path(cfg.experiment_dir) / 'physics_failures'
        self.runtime.failure_rank = rank
        self.runtime.failure_context = self._failure_context
        self.runtime.failure_history_context = self._failure_history_context

    def _failure_history_context(self):
        """Device-only assignment snapshots; decode motion keys only on fault."""
        return {'clip_indices': self.command._clip_indices.detach().clone(),
                'frames': self.command._frame_indices.detach().clone(),
                'episode_steps': self.lifecycle.episode_steps.detach().clone(),
                'mode_indices': self.command.mode_indices.detach().clone(),
                'cache_swap_index': int(self.cache.swap_index),
                'cache_motion_keys': tuple(self.cache.current_batch.motion_keys)}

    def _failure_context(self, ids):
        clips = self.command._clip_indices[ids].cpu().tolist()
        return {'motion_keys': [self.cache.current_batch.motion_keys[i] for i in clips],
                'frames': self.command._frame_indices[ids].cpu().tolist(),
                'episode_steps': self.lifecycle.episode_steps[ids].cpu().tolist(),
                'seed': self.seed_value, 'cache_swap_index': int(self.cache.swap_index)}

    def seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    def reset_all(self):
        self.learning_metrics.reset()
        observations = self.lifecycle.reset()
        mirror = getattr(self, "reference_mirror_config", {})
        if (mirror.get("enabled", False) and self.cache.mode == "train"
                and not self._reference_mirror_receipt_written):
            summary = self.cache.reference_mirror_summary()
            if (not summary["configured_enabled"] or summary["windows"] <= 0
                    or summary["probability"] != float(mirror["probability"])):
                raise RuntimeError("Reference mirror did not reach the loaded training cache")
            target = Path(self.composed.experiment_dir) / (
                f"native_reference_mirror_rank_{self.reference_mirror_rank:04d}.json")
            target.write_text(json.dumps(summary, indent=2) + "\n")
            self._reference_mirror_receipt_written = True
        return observations

    def step(self, actions):
        step_modes = self.command.mode_indices.clone()
        result = self.lifecycle.step(actions)
        _, reward, done, timeout, info = result
        self.learning_metrics.record(reward, done, timeout, info, step_mode_indices=step_modes)
        return result

    def close(self):
        self.cache.close()
        self.dataset.close()
        if self.val_dataset is not None:
            self.val_dataset.close()
