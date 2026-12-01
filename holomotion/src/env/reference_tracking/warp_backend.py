"""Batched MuJoCo Warp physics for the reference-method experiment.

Each world has its own articulation, infinite floor, friction and torso COM.
The backend records physical next states before reset and executes direct PD
setpoints without the v1 controller's additional delay or randomization.
"""

import os
import time

import mujoco
import mujoco_warp as mjw
from holomotion.src.algo.supermimic.reference_retirement import (
    eligible_reset_probabilities,
)
from .evaluation_horizon import step_done as evaluation_step_done

import torch
from .sonic_release import update_height
import warp as wp

from .mdp import flatten_state
from .robot import G1_JOINT_NAMES, action_scale, default_joint_pos_list
from .rotations import mat_to_quat, quat_to_mat, so3_exp


def _preload_convex_kernels(model, device, kernel_builder=None):
    """Compile existing non-heightfield CCD specializations concurrently."""
    from mujoco_warp._src.collision_convex import ccd_kernel_builder
    from mujoco_warp._src.collision_driver import MJ_COLLISION_TABLE
    from mujoco_warp._src.math import upper_trid_index
    from mujoco_warp._src.types import CollisionType, DisableBit, GeomType

    if kernel_builder is not None:
        ccd_kernel_builder = kernel_builder
    table = dict(MJ_COLLISION_TABLE)
    if model.opt.disableflags & DisableBit.NATIVECCD:
        table[(GeomType.BOX, GeomType.BOX)] = CollisionType.PRIMITIVE
    pairs = [pair for pair, kind in table.items() if kind == CollisionType.CONVEX]

    def index(first, second):
        return upper_trid_index(len(GeomType), first.value, second.value)

    counts = model.geom_pair_type_count
    total = sum(counts[index(first, second)] for first, second in pairs)
    box_pair = (GeomType.BOX, GeomType.BOX)
    boxbox = counts[index(*box_pair)] if box_pair in pairs else 0
    epa = 16 if boxbox == total else model.opt.ccd_iterations
    multiccd = (model.opt.disableflags & DisableBit.MULTICCD) == 0
    modules = []
    for first, second in pairs:
        pair_index = index(first, second)
        if not counts[pair_index] or GeomType.HFIELD in (first, second):
            continue
        kernel = ccd_kernel_builder(
            first.value, second.value, model.opt.ccd_iterations, epa,
            multiccd, pair_index, model.block_dim.convex_ccd,
            int(model.opt.warn_overflow),
        )
        modules.append(kernel.module)
    if not modules:
        return
    started = time.monotonic()
    print("parallel_ccd_preload_start", len(modules), flush=True)
    wp.force_load(
        device=device, modules=modules,
        block_dim=model.block_dim.convex_ccd, max_workers=4,
    )
    print("parallel_ccd_preload_done", time.monotonic() - started, flush=True)


class WarpTrackingBackend:
    def __init__(
        self,
        model,
        motion,
        mdp,
        num_envs,
        *,
        device="cuda:0",
        gamma=0.99,
        evaluation=False,
        max_episode_steps=500,
        nconmax=128,
        njmax=768,
        capture_graph=True,
        reset_ground_guard=False,
        reset_velocity_guard=False,
        reset_ground_max_penetration=0.02,
        physics_sanity_v1=False,
        protection_output=None,
    ):
        if num_envs < 1 or max_episode_steps < 1 or not 0 <= gamma < 1:
            raise ValueError("Invalid physical rollout dimensions")
        from .mixed_actuation import is_mixed_model

        self.mixed_actuators = is_mixed_model(model)
        if self.mixed_actuators and num_envs % 2:
            raise ValueError("Mixed actuators require an even number of worlds")
        self.cpu_model, self.motion, self.mdp = model, motion, mdp
        self.N, self.device, self.gamma = num_envs, device, gamma
        self.wp_module, self.mjw_module = wp, mjw
        self.physics_protection = None
        self.eval_mode = evaluation
        self.sonic_height = (torch.zeros(num_envs, device=device)
                             if mdp.cfg.tracking_recipe in ("sonic_release_no_contact", "sonic_v11_no_contact") else None)
        self.max_episode_steps = 10**9 if evaluation or self.sonic_height is not None else max_episode_steps
        self.heft = mdp.cfg.tracking_recipe == "heft_finetune_no_contact"
        if self.heft:
            if not hasattr(self, "plant"):
                raise ValueError("HEFT needs benchmark plant torque limits")
            self.max_episode_steps = 1000
            self.heft_xy = torch.zeros(num_envs, 50, 2, device=device)
            self.heft_ids = torch.arange(num_envs, device=device)
            self.heft_counts = torch.zeros(num_envs, 2, dtype=torch.int32, device=device)
            self.heft_penultimate_qd = torch.zeros(num_envs, 29, device=device)
        self.reset_noise = not evaluation
        self._transition_graph = None
        wp.init()
        self.torch_stream = torch.cuda.current_stream(device)
        self.stream = wp.stream_from_torch(self.torch_stream)
        self.default_q = torch.tensor(default_joint_pos_list(), device=device)
        self.alpha = torch.tensor(
            [action_scale(name) for name in G1_JOINT_NAMES], device=device
        )
        self._torso_id = model.body("torso_link").id
        self._ground_id = model.geom(getattr(self, "floor_name", "floor")).id
        with wp.ScopedDevice(device), wp.ScopedStream(self.stream):
            batches = {"geom_friction": num_envs, "body_ipos": num_envs}
            if self.mixed_actuators:
                batches.update(actuator_gainprm=2, actuator_biasprm=2, actuator_forcerange=2)
            self.model = mjw.put_model(model, batch_sizes=batches)
            self.model.opt.warn_overflow = 0
            if os.environ.get("HOLOMOTION_PARALLEL_CCD_COMPILE") == "1":
                _preload_convex_kernels(
                    self.model, device,
                    getattr(self, "_convex_kernel_builder", None),
                )
            initial = mujoco.MjData(model)
            initial.qpos[:3] = [0, 0, 1.0]
            initial.qpos[7:] = self.default_q.cpu().numpy()
            mujoco.mj_forward(model, initial)
            self.data = mjw.put_data(
                model, initial, nworld=num_envs, nconmax=nconmax, njmax=njmax
            )
        self.qpos, self.qvel, self.ctrl = (
            wp.to_torch(value)
            for value in (self.data.qpos, self.data.qvel, self.data.ctrl)
        )
        from .unitree import MixedUnitreeTorque, UnitreeTorque, is_unitree_model

        self.unitree = (MixedUnitreeTorque(self.device, self.model)
                        if self.mixed_actuators else
                        UnitreeTorque(self.device) if is_unitree_model(model) else None)
        self.position_target = torch.zeros(num_envs, 29, device=self.device)
        self._friction = wp.to_torch(self.model.geom_friction)
        self._com = wp.to_torch(self.model.body_ipos)
        self._nominal_com = self._com[:, self._torso_id].clone()
        self.xi = torch.zeros(num_envs, 33, device=device)
        if not evaluation:
            self.xi[:, 30:33] = torch.rand(
                num_envs, 3, device=device
            ) * torch.tensor([0.05, 0.1, 0.1], device=device) - torch.tensor(
                [0.025, 0.05, 0.05], device=device
            )
        self._com[:, self._torso_id] = self._nominal_com + self.xi[:, 30:33]
        capture_reset = reset_ground_guard or reset_velocity_guard or physics_sanity_v1
        self._initial_qpos = (
            torch.empty_like(self.qpos) if capture_reset else None
        )
        self._initial_qvel = (
            torch.empty_like(self.qvel) if capture_reset else None
        )
        self._initial_frame = (
            torch.zeros(num_envs, dtype=torch.long, device=device)
            if capture_reset
            else None
        )
        self.f = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.ep_step = torch.zeros_like(self.f)
        self.episode_horizons = (torch.empty_like(self.f) if not evaluation and
                                 mdp.cfg.tracking_recipe == "humanoid_gpt_paper" else None)
        self.a_prev = torch.zeros(num_envs, 29, device=device)
        self.start_bin = torch.zeros_like(self.f)
        self.ep_disc_ret = torch.zeros(num_envs, device=device)
        self.ep_ret = torch.zeros_like(self.ep_disc_ret)
        self.G_max = mdp.max_step_reward / (1 - gamma)
        self.bin_G = torch.zeros(motion.num_bins, device=device)
        self.bin_w_avg = torch.full_like(self.bin_G, 1 / motion.num_bins)
        self.done_eval = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.failed_eval = torch.zeros_like(self.done_eval)
        self._overflow_seen = torch.zeros(
            num_envs, dtype=torch.int32, device=device
        )
        # MuJoCo Warp also stores ordinary bounded solver-iteration statuses in
        # its overflow bitset. These are distinct from truncated contact or
        # constraint buffers. Retain both; reject only capacity/invalid states.
        solver_limits = (
            mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS
        )
        self.capacity_mask = int(mjw.OverflowType.ALL & ~solver_limits)
        self.graph = None
        self.reset_guard = None
        self.reset_velocity_guard = None
        if reset_velocity_guard:
            if evaluation or not reset_ground_guard:
                raise ValueError(
                    "Velocity reset protection requires training "
                    "ground/finite-state rejection"
                )
            from holomotion.src.env.reference_tracking import (
                reset_velocity_guard as velocity_guard_module,
            )

            self.reset_velocity_guard = velocity_guard_module.ResetVelocityGuard(
                device
            )
        if reset_ground_guard:
            if evaluation:
                raise ValueError("Ground reset correction is training-only")
            from holomotion.src.env.reference_tracking import (
                reset_ground_guard as ground_guard_module,
            )

            self.reset_guard = ground_guard_module.ResetGroundGuard(
                model,
                getattr(self, "plant_kin", mdp.kin),
                max_penetration=reset_ground_max_penetration,
                floor_name=getattr(self, "floor_name", "floor"),
                benchmark_graphs=getattr(self, "benchmark_reset_graphs", False),
            )
        if physics_sanity_v1:
            if evaluation or not hasattr(self, "canonical"):
                raise ValueError(
                    "Physics sample guard v1 requires deterministic training"
                )
            from .physics_sanity import NativePhysicsGuard

            self.physics_protection = NativePhysicsGuard(
                self, output=protection_output
            )
        self.reset(torch.arange(num_envs, device=device))
        # Eager compilation precedes graph capture. These preparation steps are
        # excluded from the physical training transition counter.
        with wp.ScopedDevice(device), wp.ScopedStream(self.stream):
            self._advance()
            if capture_graph:
                self._capture_advance()
        if self.physics_protection is not None:
            self.physics_protection.persist(
                frame=self.f,
                episode_step=self.ep_step,
                action=self.a_prev,
                context=self.xi,
                stage="initialization",
            )
        self.reset(torch.arange(num_envs, device=device))
        self._overflow_seen.zero_()
        if self.physics_protection is not None:
            self.physics_protection.begin_control()

    def _capture_advance(self):
        # Warp-only graphs retain their original capture behavior. A backend
        # which allocates Torch temporaries must use a Torch-owned graph pool.
        torch.cuda.synchronize(self.device)
        self.capture_stream = wp.Stream(self.device)
        with (
            torch.cuda.stream(wp.stream_to_torch(self.capture_stream)),
            wp.ScopedStream(self.capture_stream),
        ):
            with wp.ScopedCapture(stream=self.capture_stream) as capture:
                self._advance()
        self.graph = capture.graph

    def _replay_advance(self):
        wp.capture_launch(self.graph, stream=self.stream)

    def _update_actuator(self):
        if self.unitree is not None:
            self.unitree.update(self.data, self.position_target)

    def _advance(self):
        for _ in range(4):
            self._update_actuator()
            mjw.step(self.model, self.data)
            self._overflow_seen.bitwise_or_(wp.to_torch(self.data.overflow))

    def state(self):
        p, quat = self.qpos[:, :3].clone(), self.qpos[:, 3:7].clone()
        rotation = quat_to_mat(quat)
        # MuJoCo's free-joint angular generalized velocity is body-local.
        angular = (rotation @ self.qvel[:, 3:6].unsqueeze(-1)).squeeze(-1)
        return (
            p,
            rotation,
            self.qvel[:, :3].clone(),
            angular,
            self.qpos[:, 7:].clone(),
            self.qvel[:, 6:].clone(),
        )

    def sample_frames(self, n):
        motion = self.motion
        sampler = getattr(self, "reset_sampler", None)
        if sampler is None:
            soft = torch.softmax(-25 * self.bin_G / self.G_max, 0)
            self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
            probabilities = (
                0.5 / motion.num_bins
                + 0.4 * soft
                + 0.1 * self.bin_w_avg / self.bin_w_avg.sum()
            )
        else:
            global_bins = getattr(motion, "bin_global", None)
            if sampler.cfg.mixture == "eligible-components":
                if global_bins is None:
                    global_bins = torch.arange(motion.num_bins, device=self.device)
                eligible = eligible_reset_probabilities(
                    motion, torch.ones_like(global_bins, dtype=torch.float32)
                ).bool()
                probabilities = sampler.eligible_distribution(global_bins, eligible, group_ends=getattr(motion, "dataset_group_bin_ends", None), group_mass=getattr(motion, "dataset_group_mass", None))
            else:
                probabilities = sampler.weights
                if global_bins is not None:
                    probabilities = probabilities[global_bins]
        probabilities = eligible_reset_probabilities(motion, probabilities)
        if hasattr(motion, "dataset_bin_group"):
            from .reference_groups import group_probabilities_for_motion
            probabilities = group_probabilities_for_motion(motion, probabilities, None if sampler is None else sampler.updates)
        bins = torch.multinomial(probabilities, n, replacement=True)
        start = motion.bin_start[bins]
        end = torch.minimum(start + 50, motion.clip_end[motion.bin_clip[bins]])
        frame = (
            start
            + (
                torch.rand(n, device=self.device) * (end - start).float()
            ).long()
        )
        return frame, bins

    def _reset_state_candidate(self, frames):
        state = tuple(value.clone() for value in self.motion.ref_state(frames))
        p, rotation, v, w, q, qd = state
        if self.reset_noise:

            def uniform(half):
                return (
                    2 * torch.rand(len(frames), len(half), device=self.device)
                    - 1
                ) * torch.tensor(half, device=self.device)

            p += uniform([0.05, 0.05, 0.01])
            rotation.copy_(so3_exp(uniform([0.1, 0.1, 0.2])) @ rotation)
            v += uniform([0.5, 0.5, 0.2])
            w += uniform([0.52, 0.52, 0.78])
            q += uniform([0.1] * 29)
        q.clamp_(self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        if getattr(self, "reset_guard", None) is not None:
            # Validate the normalized pose actually written to MuJoCo.
            rotation.copy_(quat_to_mat(mat_to_quat(rotation)))
        velocity_guard = getattr(self, "reset_velocity_guard", None)
        if velocity_guard is not None:
            velocity_guard.apply(state)
        return state

    def reset(self, ids, frames=None):
        if not len(ids):
            return
        if frames is None:
            frames, bins = self.sample_frames(len(ids))
        else:
            frames = frames.clone()
            bins = self.motion.frame_bin[frames]
        if self.episode_horizons is not None:
            self.episode_horizons[ids] = torch.randint(600, 1201, (len(ids),), device=self.device)
        state = self._reset_state_candidate(frames)
        guard = getattr(self, "reset_guard", None)
        if guard is not None:
            rejected = guard.apply(state, frames)
            for _ in range(128):
                if guard.last_rejected_count == 0:
                    break
                indices = rejected.nonzero().flatten()
                new_frames, new_bins = self.sample_frames(len(indices))
                candidate = self._reset_state_candidate(new_frames)
                retry_rejected = guard.apply(candidate, new_frames)
                frames[indices], bins[indices] = new_frames, new_bins
                for original, replacement in zip(state, candidate, strict=True):
                    original[indices] = replacement
                rejected[indices] = retry_rejected
            if guard.last_rejected_count:
                raise RuntimeError(
                    "Ground reset rejection exhausted 128 retries: "
                    f"{guard.summary()}"
                )
        p, rotation, v, w, q, qd = state
        mask = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        mask[ids] = True
        with wp.ScopedDevice(self.device), wp.ScopedStream(self.stream):
            mjw.reset_data(self.model, self.data, wp.from_torch(mask))
        self.qpos[ids] = torch.cat((p, mat_to_quat(rotation), q), -1)
        self.qvel[ids] = torch.cat(
            (
                v,
                (rotation.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1),
                qd,
            ),
            -1,
        )
        if self._initial_qpos is not None:
            self._initial_qpos[ids] = self.qpos[ids]
            self._initial_qvel[ids] = self.qvel[ids]
            self._initial_frame[ids] = frames
        self.position_target[ids] = q
        self.ctrl[ids] = q if self.unitree is None else 0.0
        self.f[ids], self.ep_step[ids], self.a_prev[ids] = frames, 0, 0.0
        self.start_bin[ids] = bins
        if self.heft:
            self.heft_counts[ids] = 0
            self.heft_xy[ids] = (p[:, :2] - self.motion.root_p[frames][:, :2])[:, None]
        if self.sonic_height is not None:
            self.sonic_height[ids] = self.motion.root_p[frames][..., 2]
        self.ep_disc_ret[ids], self.ep_ret[ids] = 0.0, 0.0
        if self.eval_mode:
            self.xi[ids, :30] = 0.0
            self.xi[ids, 0] = 1.0
        else:
            self.xi[ids, 0] = torch.empty(
                len(ids), device=self.device
            ).uniform_(0.3, 1.2)
            self.xi[ids, 1:30] = torch.empty(
                len(ids), 29, device=self.device
            ).uniform_(-0.01, 0.01)
        self._friction[ids, :, 0] = self.xi[ids, :1]
        self._friction[ids, self._ground_id, 0] = (
            1.0 if self.eval_mode else 0.3
        )

    def _transition_labels(self, frame, action, previous, step, *states):
        state, next_state = states[:6], states[6:]
        next_frame = torch.minimum(
            frame + 1, self.motion.clip_end[self.motion.clip_id[frame]]
        )
        if self.mdp.cfg.tracking_recipe in ("native", "supermimic_official"):
            reward, terms = self.mdp.reward(next_state, next_frame, action, previous, terms=True)
            terminated = self.mdp.termination(next_state, next_frame)
        elif self.heft:
            reward, _, _, terms = self.mdp.release_labels(
                next_state, next_frame, action, previous, state[5], applied_torque=self.ctrl,
                heft_context=(self.heft_xy[self.heft_ids, step % 50], self.limit,
                              .5*(self.heft_penultimate_qd + next_state[5])))
            over = torch.stack((terms["heft_height"],terms["heft_gravity"]), -1) > 1
            terminated = ((self.heft_counts >= 4) & over).any(-1)
        else:
            reward, terminated, _, terms = self.mdp.release_labels(
                next_state, next_frame, action, previous, state[5],
                None if self.sonic_height is None else update_height(
                    self.sonic_height, self.motion.root_p[next_frame][..., 2]),
                applied_torque=self.ctrl if self.mdp.cfg.tracking_recipe == "sonic_v11_no_contact" else None,
            )
        timeout = (
            next_frame >= self.motion.clip_end[self.motion.clip_id[frame]]
        ) | (step + 1 >= (self.episode_horizons if self.episode_horizons is not None else self.max_episode_steps))
        if self.heft:
            timeout = timeout | (self.motion.root_p[next_frame][:, :2].abs().amax(-1) > 15)
        return (
            next_frame,
            reward,
            terms,
            terminated,
            evaluation_step_done(terminated, timeout, evaluation=self.eval_mode,
                continue_after_failure=getattr(self,"continue_after_failure",False)),
            flatten_state(state),
            flatten_state(next_state),
        )

    @torch.no_grad()
    def step(self, action):
        if self.eval_mode:
            # Worlds are independent. Completed trials contribute no further
            # metrics and stay at a neutral, finite preparation state.
            ids = self.done_eval.nonzero().flatten()
            self.qpos[ids, :3] = torch.tensor(
                [0.0, 0.0, 1.0], device=self.device
            )
            self.qpos[ids, 3:7] = torch.tensor(
                [1.0, 0.0, 0.0, 0.0], device=self.device
            )
            self.qpos[ids, 7:] = self.default_q
            self.qvel[ids] = 0.0
            action = torch.where(self.done_eval[:, None], 0.0, action)
        if self.physics_protection is not None:
            self.physics_protection.begin_control()
        state, frame = self.state(), self.f.clone()
        previous, context, step = (
            self.a_prev.clone(),
            self.xi.clone(),
            self.ep_step.clone(),
        )
        self.position_target.copy_(
            self.default_q + context[:, 1:30] + self.alpha * action
        )
        if self.unitree is None:
            self.ctrl.copy_(self.position_target)
        with wp.ScopedDevice(self.device), wp.ScopedStream(self.stream):
            if self.graph is None:
                self._advance()
            else:
                self._replay_advance()
        capacity_failed = (self._overflow_seen & self.capacity_mask) != 0
        if self.physics_protection is not None:
            next_state = self.state()
            # Existing post-step checks share one readback. The invalid flag
            # also avoids a separate nonzero()/host fence on healthy controls.
            has_capacity_failure, has_invalid, *finite_state = torch.stack(
                [
                    capacity_failed.any(),
                    self.physics_protection.invalid.any(),
                    *(torch.isfinite(value).all() for value in next_state),
                ]
            ).tolist()
        else:
            has_capacity_failure = bool(capacity_failed.any())
        if (
            has_capacity_failure
            and self.physics_protection is not None
            and has_invalid
        ):
            has_capacity_failure = bool(
                (capacity_failed & ~self.physics_protection.invalid).any()
            )
        if has_capacity_failure:
            error = RuntimeError(
                f"MuJoCo Warp status bitmask {self._overflow_seen.tolist()}; rollout stopped for diagnosis"
            )
            error.physics_diagnostic = dict(
                status_bits=self._overflow_seen.clone(),
                qpos=self.qpos.clone(),
                qvel=self.qvel.clone(),
                action=action.clone(),
                context=context,
                active_constraints=wp.to_torch(self.data.nefc).clone(),
                contacts=wp.to_torch(self.data.nacon).clone(),
            )
            raise error
        if self.physics_protection is None:
            next_state = self.state()
            finite_state = (
                torch.isfinite(value).all() for value in next_state
            )
        if not all(finite_state):
            error = FloatingPointError(
                "Invalid physical state; rollout rejected"
            )
            error.physics_diagnostic = dict(
                failure_kind="nonfinite_physical_state",
                initial_qpos=(
                    self._initial_qpos.clone()
                    if self._initial_qpos is not None
                    else None
                ),
                initial_qvel=(
                    self._initial_qvel.clone()
                    if self._initial_qvel is not None
                    else None
                ),
                initial_frame=(
                    self._initial_frame.clone()
                    if self._initial_frame is not None
                    else None
                ),
                reference_frame=frame,
                pre_step_state=tuple(t.clone() for t in state),
                previous_action=previous,
                episode_step=step,
                qpos=self.qpos.clone(),
                qvel=self.qvel.clone(),
                action=action.clone(),
                context=context,
                status_bits=self._overflow_seen.clone(),
                active_constraints=wp.to_torch(self.data.nefc).clone(),
                contacts=wp.to_torch(self.data.nacon).clone(),
            )
            raise error
        valid = None
        if self.physics_protection is not None:
            guard = self.physics_protection
            invalid_count = (
                guard.persist(
                    frame=frame,
                    episode_step=step,
                    action=action,
                    context=context,
                )
                if has_invalid
                else 0
            )
            valid = ~guard.invalid
            # Label only finite placeholders for rejected lanes. Explicit valid
            # masks below exclude them from every learning admission path.
            if invalid_count:
                safe = next_state
                state = tuple(
                    torch.where(
                        valid.reshape((-1,) + (1,) * (value.ndim - 1)),
                        value,
                        replacement,
                    )
                    for value, replacement in zip(state, safe)
                )
                action = torch.where(valid[:, None], action, 0.0)
                previous = torch.where(valid[:, None], previous, 0.0)
        # Capacity and finite-state checks above precede labeling. Episode
        # bookkeeping and the variable-size reset below stay on the caller.
        labels = self._transition_graph or self._transition_labels
        next_frame, reward, terms, terminated, done, s, s1 = labels(
            frame, action, previous, step, *state, *next_state
        )
        if valid is not None and invalid_count:
            terminated = terminated | ~valid
            done = done | ~valid
            reward = torch.where(valid, reward, 0.0)
        out = dict(
            s=s,
            a=action.clone(),
            a_prev=previous,
            xi=context,
            f=frame,
            s1=s1,
            r=reward,
            term=terminated,
            done=done,
            ep_step=step,
            terms=terms,
        )
        if self.heft:
            out["heft_counts"] = self.heft_counts.clone()
            out["heft_xy"] = state[0][:,:2] - self.motion.root_p[frame][:,:2]
            next_p = self.motion.root_p[next_frame]
            self.heft_xy[self.heft_ids, step % 50] = next_state[0][:,:2] - next_p[:,:2]
            over = torch.stack((terms["heft_height"], terms["heft_gravity"]), -1) > 1
            self.heft_counts.copy_(torch.where(over, self.heft_counts+1, 0))
            out["timed_out"] = (step+1 >= self.max_episode_steps) | (next_p[:,:2].abs().amax(-1) > 15)
        if self.sonic_height is not None:
            out["sonic_height"] = self.sonic_height.clone()
            self.sonic_height.copy_(update_height(self.sonic_height, self.motion.root_p[next_frame][..., 2]))
        if self.episode_horizons is not None:
            out["timed_out"] = step + 1 >= self.episode_horizons
        if valid is not None:
            out["valid"] = valid
        self.ep_disc_ret += self.gamma ** step.float() * reward
        self.ep_ret += reward
        self.f, self.ep_step, self.a_prev = (
            next_frame,
            step + 1,
            action.clone(),
        )
        if self.eval_mode:
            self.failed_eval |= terminated & ~self.done_eval
            self.done_eval |= done
            return out
        ids = done.nonzero().flatten()
        if len(ids):
            length = self.ep_step[ids].float()
            bootstrap = torch.where(
                terminated[ids],
                0.0,
                self.gamma**length
                * self.ep_ret[ids]
                / length
                / (1 - self.gamma),
            )
            returns = self.ep_disc_ret[ids] + bootstrap
            if getattr(self, "reset_sampler", None) is None:
                bins = self.start_bin[ids]
                # Parallel episodes can update the same bin. Aggregate first so
                # duplicate scatter writes cannot silently discard other returns.
                totals, counts = (
                    torch.zeros_like(self.bin_G),
                    torch.zeros_like(self.bin_G),
                )
                totals.scatter_add_(0, bins, returns)
                counts.scatter_add_(0, bins, torch.ones_like(returns))
                used = counts > 0
                self.bin_G[used] = (
                    0.8 * self.bin_G[used] + 0.2 * totals[used] / counts[used]
                )
            out["ep_len"], out["ep_ret_norm"] = (
                length,
                self.ep_ret[ids] / (length * self.mdp.max_step_reward),
            )
            self.reset(ids)
        sampler = getattr(self, "reset_sampler", None)
        if sampler is not None and not getattr(self, "paired_sampler_owner", False):
            from holomotion.src.algo.supermimic.official_return_sampler import (
                record_native_transition,
            )

            record_native_transition(sampler, out, self.motion, self.max_episode_steps)
        return out

    def status_summary(self, *, include_world_bits=True):
        result = dict(
            capacity_overflow_worlds_seen=int(
                ((self._overflow_seen & self.capacity_mask) != 0).sum()
            ),
            solver_limit_worlds_seen=int(
                ((self._overflow_seen & ~self.capacity_mask) != 0).sum()
            ),
        )
        sampler = getattr(self, "reset_sampler", None)
        if sampler is not None and sampler.cfg.mixture == "eligible-components":
            bins = getattr(self.motion, "bin_global", None)
            if bins is None:
                bins = torch.arange(self.motion.num_bins, device=self.device)
            eligible = eligible_reset_probabilities(
                self.motion, torch.ones_like(bins, dtype=torch.float32)
            ).bool()
            result["eligible_reset_distribution"] = sampler.eligible_distribution(
                bins, eligible, diagnostics=True,
                group_ends=getattr(self.motion, "dataset_group_bin_ends", None), group_mass=getattr(self.motion, "dataset_group_mass", None)
            )
            if getattr(self.motion, "dataset_group_names", None):
                result["eligible_reset_distribution"]["dataset_group_names"] = self.motion.dataset_group_names
        if include_world_bits:
            result.update(
                physics_status_bits=self._overflow_seen.tolist(),
                capacity_overflow_bits=(
                    self._overflow_seen & self.capacity_mask
                ).tolist(),
            )
        if self.physics_protection is not None:
            result["physics_protection"] = self.physics_protection.summary()
        return result
