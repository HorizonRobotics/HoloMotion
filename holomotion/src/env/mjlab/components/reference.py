# Project HoloMotion
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Cache-backed reference scheduling, independent of simulator managers.

Extracted from RefMotionCommand's cache/reset paths. Robot alignment is returned
to the caller as environment IDs; this module never writes simulator state.
The caller must clear observation/history/KV state for those IDs after alignment.
"""

from collections import Counter

import torch

from holomotion.src.core.representation.link_observation.control_mask import ModeMaskSampler
from holomotion.src.core.representation.link_observation.link_observation import LinkObservationInput
from holomotion.src.env.mjlab.components.state import RobotState, name_indices
from holomotion.src.core.kinematics.reference_motion import derive_reference_kinematics_torch
from holomotion.src.data.reference.sampling.failure_replay import FailureReplayConfig
from holomotion.src.data.reference.sampling.failure_replay import RollingSourceExposure
from holomotion.src.data.reference.sampling.failure_replay import retry_start_frames
from holomotion.src.data.reference.sampling.failure_replay import select_failure_replays
from holomotion.src.data.reference.sampling.feedback import WindowErrorAccumulator
from holomotion.src.data.reference.sampling.feedback import synchronize_command_sampler
from holomotion.src.core.representation.reference_prefix import resolve_reference_tensor_key


class Hdf5ReferenceCommand:
    """Own assignments, modes and S1/S2; retain the existing HDF5 cache unchanged.

    Configure source fixed/adaptive sampling on the cache before construction.
    Termination terms passed to reset are pre-reset boolean values; timeout terms
    are explicitly separated and cannot trigger replay. Advance runs after reward
    and reset, with freshly reset IDs excluded, matching the baseline timing.
    """

    def __init__(self, cache, *, num_envs, link_names, mask_config,
                 failure_replay=None, failure_guidance=None, termination_terms=(), timeout_terms=(), failure_next_frame=False,
                 device="cpu", fps=50.0, n_future_frames=5):
        if num_envs < 1 or fps <= 0 or n_future_frames != 5:
            raise ValueError("Expected positive environment count/fps and five future frames")
        self._motion_cache = cache
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.fps = float(fps)
        self.n_future_frames = n_future_frames
        self._is_evaluating = cache.mode != "train"
        self.mode_sampler = ModeMaskSampler(link_names, mask_config, device)
        self.mode_indices = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.link_mask = torch.zeros(num_envs, len(link_names), device=device)
        self._clip_indices = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._frame_indices = torch.zeros_like(self._clip_indices)
        self.start_frames = torch.zeros_like(self._clip_indices)
        self.retry_counts = torch.zeros_like(self._clip_indices)
        self.initialized = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.motion_end = torch.zeros_like(self.initialized)
        self._swap_pending = False
        self._swap_step_counter = 0
        self._adaptive_window_metrics = None
        self._adaptive_metrics_batch = None
        self.stats = Counter()
        if not isinstance(failure_next_frame, bool):
            raise ValueError("failure_next_frame must be boolean")
        self.failure_next_frame = failure_next_frame
        self._continuation_failures = tuple(n for n in termination_terms if n not in timeout_terms)
        self._continuation_timeouts = tuple(timeout_terms)
        self.replay_cfg = FailureReplayConfig.parse(failure_replay)
        if self.failure_next_frame and self.replay_cfg is not None:
            raise ValueError("Failure-next-frame continuation and S2 replay are mutually exclusive")
        self.failure_guidance = None
        if failure_guidance and failure_guidance.get('enabled', False) and not self._is_evaluating:
            if self.replay_cfg is not None:
                raise ValueError('Failure guidance cannot be combined with same-motion failure replay')
            from holomotion.src.data.reference.sampling.failure_guidance import FailureGuidance
            self.failure_guidance = FailureGuidance(cache, failure_guidance, self.n_future_frames, self.device)
        self.failure_guidance_terms = tuple(n for n in termination_terms if n not in timeout_terms)
        self.exposure = None
        if self.replay_cfg is not None:
            missing = set(self.replay_cfg.trigger_termination_terms) - set(termination_terms)
            timed = set(self.replay_cfg.trigger_termination_terms) & set(timeout_terms)
            if missing or timed:
                raise ValueError(f"Invalid replay triggers: missing={sorted(missing)}, timeout={sorted(timed)}")
            if self.replay_cfg.count_against_source_budget:
                if not cache.source_sampling_enabled:
                    raise ValueError("Replay source budget requires source sampling")
                self.exposure = RollingSourceExposure(
                    len(cache.source_names), self.replay_cfg.source_budget_window_assignments, device)
                self.upper_probabilities = cache.source_upper_probabilities(
                    self.replay_cfg.source_budget_upper_multiplier, device=device)

    def _ids(self, ids):
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device).reshape(-1)
        if ids.unique().numel() != ids.numel() or bool(((ids < 0) | (ids >= self.num_envs)).any()):
            raise ValueError("Environment IDs must be unique and in range")
        return ids

    def reset(self, env_ids, *, termination_values=None):
        ids = self._ids(env_ids)
        if ids.numel() == 0:
            return ids
        if self.failure_guidance is not None:
            self.failure_guidance.refresh()
            if termination_values is not None:
                ended = ids[self.initialized[ids]]
                failed = torch.zeros(ended.numel(), dtype=torch.bool, device=self.device)
                for name in self.failure_guidance_terms:
                    failed |= termination_values[name][ended]
                self.failure_guidance.record(self._clip_indices[ended], self._frame_indices[ended], failed)
        if self.failure_next_frame and not self._is_evaluating and termination_values is not None:
            return self._reset_failure_next_frame(ids, termination_values)
        cfg = self.replay_cfg
        selected = torch.zeros(ids.numel(), dtype=torch.bool, device=self.device)
        if cfg is not None and not self._is_evaluating and termination_values is not None:
            failure = torch.zeros_like(selected)
            for name in cfg.trigger_termination_terms:
                term = termination_values[name]
                if term.shape != (self.num_envs,) or term.dtype != torch.bool:
                    raise ValueError("Termination terms must be full boolean environment vectors")
                failure |= term.to(self.device)[ids]
            failure &= self.initialized[ids]
            selected = select_failure_replays(
                failure, self.retry_counts[ids], torch.rand(ids.numel(), device=self.device), config=cfg)
        clips, frames = self._motion_cache.sample_env_assignments(
            ids.numel(), self.n_future_frames, self.device, deterministic_start=self._is_evaluating)
        low_return = getattr(self, 'low_return_sampler', None)
        if low_return is not None:
            clips, frames = low_return.sample(clips, frames)
        if self.failure_guidance is not None:
            clips, frames = self.failure_guidance.sample(clips, frames)
        if self.exposure is not None and bool(selected.any()):
            previous = self._motion_cache.source_indices_for_indices(self._clip_indices[ids])
            plan = self.exposure.plan_replays(
                self._motion_cache.source_indices_for_indices(clips),
                torch.where(selected, previous, torch.full_like(previous, -1)), self.upper_probabilities)
            self.stats["blocked_source_budget"] += int((selected & ~plan.accepted_mask).sum())
            selected = plan.accepted_mask
        ordinary = ids[~selected]
        self._clip_indices[ordinary] = clips[~selected]
        self._frame_indices[ordinary] = frames[~selected]
        self.retry_counts[ordinary] = 0
        replayed = ids[selected]
        if replayed.numel():
            self._frame_indices[replayed] = retry_start_frames(
                self._frame_indices[replayed],
                self._motion_cache.lengths_for_indices(self._clip_indices[replayed]),
                n_future_frames=self.n_future_frames,
                backtrack_frames=round(cfg.backtrack_seconds * self.fps),
                replay_start_mode=cfg.replay_start_mode)
            self.retry_counts[replayed] += 1
        resample_modes = ordinary if cfg is not None and cfg.preserve_mode_mask else ids
        modes, masks = self.mode_sampler.sample(resample_modes.numel())
        self.mode_indices[resample_modes], self.link_mask[resample_modes] = modes, masks
        self.start_frames[ids] = self._frame_indices[ids]
        self.initialized[ids] = True
        self.motion_end[ids] = False
        if self.exposure is not None and not self._is_evaluating:
            self.exposure.record(self._motion_cache.source_indices_for_indices(self._clip_indices[ids]))
        self.stats["accepted_replays"] += replayed.numel()
        self.stats["ordinary_assignments"] += ordinary.numel()
        return ids

    def _reset_failure_next_frame(self, ids, termination_values):
        """Retain failed assignments; ordinary resets still use the existing sampler.

        The environment subsequently aligns the robot to this reference frame,
        resets episode/action history and resets recurrent policy state via done.
        Continuations are not new source draws. Source exposure by elapsed steps
        can therefore differ from the source draw priors.
        """
        failure = torch.zeros(ids.numel(), dtype=torch.bool, device=self.device)
        timeout = torch.zeros_like(failure)
        for names, target in [(self._continuation_failures, failure),
                              (self._continuation_timeouts, timeout)]:
            for name in names:
                term = termination_values[name]
                if term.shape != (self.num_envs,) or term.dtype != torch.bool:
                    raise ValueError("Continuation terms require full boolean environment vectors")
                target |= term.to(self.device)[ids]
        maximum = (self._motion_cache.lengths_for_indices(self._clip_indices[ids])
                   - 1 - self.n_future_frames).clamp_min(0)
        keep = (failure & ~timeout & self.initialized[ids]
                & (self._frame_indices[ids] + 1 <= maximum))
        continued, ordinary = ids[keep], ids[~keep]
        if ordinary.numel():
            # None prevents recursion; grouped sampling and cache budgets stay intact.
            self.reset(ordinary, termination_values=None)
        if continued.numel():
            self._frame_indices[continued] += 1
            self.start_frames[continued] = self._frame_indices[continued]
            self.retry_counts[continued] = 0
            self.motion_end[continued] = False
            self.stats["failure_next_frame_continuations"] += continued.numel()
        self.stats["failure_next_frame_boundary_fallbacks"] += int((failure & ~timeout & ~keep).sum())
        return ids


    def advance(self, reset_ids=()):
        if not bool(self.initialized.all()):
            raise RuntimeError("All environments must be initialized before advancing")
        continuing = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        continuing[self._ids(reset_ids)] = False
        self._frame_indices[continuing] += 1
        self._swap_step_counter += 1
        self._swap_pending |= self._swap_step_counter >= self._motion_cache.swap_interval_steps
        maximum = (self._motion_cache.lengths_for_indices(self._clip_indices) - 1 - self.n_future_frames).clamp_min(0)
        ended = (self._frame_indices > maximum).nonzero().flatten()
        self.motion_end.zero_()
        self.reset(ended)
        self.motion_end[ended] = True
        return ended

    def gather(self, base_key, offsets=None, prefix="ref_"):
        if not bool(self.initialized.all()):
            raise RuntimeError("Reference gather requires initialized assignments")
        key = resolve_reference_tensor_key(
            batch_tensors=self._motion_cache.current_batch.tensors, base_key=base_key, prefix=prefix)
        offsets = list(range(self.n_future_frames + 1)) if offsets is None else offsets
        return self._motion_cache.gather_tensor_offsets(
            key, clip_indices=self._clip_indices, frame_indices=self._frame_indices, frame_offsets=offsets)

    def kinematics(self, prefix="ref_"):
        # Match baseline: clamped one-frame past plus current through future+1.
        offsets = list(range(-1, self.n_future_frames + 2))
        pos = self.gather("root_pos", offsets, prefix)[0]
        rot = self.gather("root_rot", offsets, prefix)[0][..., [3, 0, 1, 2]]
        dof = self.gather("dof_pos", offsets, prefix)[0]
        qpos = torch.cat((pos, rot, dof), dim=-1).contiguous()
        return derive_reference_kinematics_torch(qpos, fps=self.fps).sliced(
            (slice(None), slice(1, 2 + self.n_future_frames)))

    def link_observation_input(self, *, fk_body_names, measured_root_quat_wxyz,
                               measured_link_pos_local, measured_link_quat_local_wxyz):
        """Build the canonical five-future input without privileged actor FK.

        HDF5 FK order is independent of simulator order. The caller supplies FK
        from its measured joints, already in configured command-link order.
        Reference coordinates stay in the dataset frame; scene origins are not
        added here (the encoding is translation invariant).
        """
        body_ids = name_indices(fk_body_names, self.mode_sampler.link_names, self.device)
        positions, valid = self.gather("rg_pos", [1, 2, 3, 4, 5])
        rotations, rot_valid = self.gather("rb_rot", [1, 2, 3, 4, 5])
        root, _ = self.gather("root_pos", [0])
        return LinkObservationInput(
            reference_link_pos=positions.index_select(2, body_ids),
            reference_link_quat_wxyz=rotations.index_select(2, body_ids)[..., [3, 0, 1, 2]],
            reference_root_pos=root[:, 0],
            robot_root_quat_wxyz=measured_root_quat_wxyz,
            robot_link_pos_local=measured_link_pos_local,
            robot_link_quat_local_wxyz=measured_link_quat_local_wxyz,
            frame_offsets=torch.arange(1, 6, device=self.device),
            link_mask=self.link_mask,
            time_valid=valid & rot_valid)

    def state(self, *, fk_body_names, body_names, env_origins, offset=0):
        """Return clean reference link state in scene world coordinates.

        Offset zero initializes pose AND velocity. Offset one is the existing
        reward target evaluated after physics and before command advancement.
        Root velocities use canonical qpos-derived temporal kinematics; body
        velocities retain the unchanged HDF5 FK derivation.
        """
        if offset not in (0, 1):
            raise ValueError("Reference state supports current or immediate-next")
        body_ids = name_indices(fk_body_names, body_names, self.device)
        def value(key):
            return self.gather(key, [offset])[0][:, 0]
        kin = self.kinematics()
        return RobotState(
            joint_pos=value("dof_pos"), joint_vel=kin.dof_vel[:, offset],
            root_pos_w=value("root_pos") + env_origins,
            root_quat_wxyz=value("root_rot")[..., [3, 0, 1, 2]],
            root_lin_vel_w=kin.root_linvel_world[:, offset],
            root_ang_vel_w=kin.root_angvel_world[:, offset],
            body_pos_w=value("rg_pos").index_select(1, body_ids) + env_origins[:, None],
            body_quat_wxyz=value("rb_rot").index_select(1, body_ids)[..., [3, 0, 1, 2]],
            body_lin_vel_w=value("body_vel").index_select(1, body_ids),
            body_ang_vel_w=value("body_ang_vel").index_select(1, body_ids),
            env_origins=env_origins)

    def record_tracking_error(self, errors, env_ids=None):
        if not self._motion_cache.adaptive_sampling_enabled or self._is_evaluating:
            return
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else self._ids(env_ids)
        if errors.shape != (ids.numel(),):
            raise ValueError("Tracking errors must align with selected environments")
        batch = self._motion_cache.current_batch
        marker = (id(batch), self._motion_cache.swap_index)
        if self._adaptive_metrics_batch != marker or self._adaptive_window_metrics is None:
            self._adaptive_window_metrics = WindowErrorAccumulator(batch.window_indices, self.device)
            self._adaptive_metrics_batch = marker
        self._adaptive_window_metrics.record(self._clip_indices[ids], errors)

    def rollout_barrier(self, accelerator=None):
        # Every adaptive rank participates even when no swap is pending.
        if self._motion_cache.adaptive_sampling_enabled:
            synchronize_command_sampler(self, accelerator)
        if not self._swap_pending:
            return torch.empty(0, dtype=torch.long, device=self.device)
        self._motion_cache.advance()
        self._swap_pending = False
        self._swap_step_counter = 0
        self.initialized.zero_()
        self.retry_counts.zero_()
        self._adaptive_metrics_batch = None
        self._adaptive_window_metrics = None
        return self.reset(torch.arange(self.num_envs, device=self.device))
