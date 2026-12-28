# Project HoloMotion
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Native mjlab scene lifecycle for the Holo G1 policy contract.

Scene/Entity/Simulation organization follows Unitree's tracking task at
1425b15f73bd4095f0df53709d7c389c3eb9e790, adapted to mjlab 1.6 APIs.
This component does not define task rewards, observations or terrain defaults.
"""

import torch
from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import wraps
import hashlib
import numpy as np
import mujoco
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import Simulation, SimulationCfg, MujocoCfg

from holomotion.src.env.mjlab.components.state import MjlabStateAdapter, position_targets


from holomotion.src.env.mjlab.diagnostics import diagnostic_profile as validate_profile
from holomotion.src.env.mjlab.diagnostics import StickyFiniteDiagnostics
from holomotion.src.env.mjlab.diagnostics import NativeCapacityDiagnostics
from holomotion.src.env.mjlab.components.reset import ResetVelocityLimits


def body_contact_sensor_cfg(history_length=3):
    """Unitree contact scaffolding, native net force per Holo link.

    Net reduction matches the baseline's body net-force penalty. The native
    solver/contact material difference is accepted; this is not PhysX parity.
    """
    return ContactSensorCfg(name="contact_forces",
                            primary=ContactMatch(mode="body", pattern=".*", entity="robot"),
                            fields=("found", "force"), reduce="netforce",
                            num_slots=1, history_length=history_length, track_air_time=True)


def native_capacity_kwargs(config=None):
    config = dict(config or {})
    horizon = config.pop('epa_horizon_face_bound', False)
    if type(horizon) is not bool:
        raise ValueError('epa_horizon_face_bound must be boolean')
    if set(config) - {'nconmax', 'njmax'}:
        raise ValueError('Only native nconmax/njmax allocation overrides are supported')
    for value in config.values():
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError('Native capacities must be positive integers or None')
    return config


class EpisodeCommandDelay:
    """Per-environment physics-step command delay, sampled only on reset.

    Delays position/velocity/feedforward together; measured feedback is current.
    A selected reset fills only selected rows with their first new command.
    """

    def __init__(self, num_envs, num_joints, max_delay, device):
        self.history = torch.zeros(max_delay + 1, num_envs, num_joints, 3, device=device)
        self.lags = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.fresh = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.env_ids = torch.arange(num_envs, device=device)
        self.cursor = -1

    def reset(self, env_ids, min_delay=0, max_delay=None):
        if max_delay is None:
            max_delay = self.history.shape[0] - 1
        if not 0 <= min_delay <= max_delay < self.history.shape[0]:
            raise ValueError("Invalid command delay bounds")
        self.fresh[env_ids] = True
        self.lags[env_ids] = torch.randint(
            min_delay, max_delay + 1, self.lags[env_ids].shape,
            device=self.history.device,
        )

    def compute(self, position, velocity, effort):
        command = torch.stack((position, velocity, effort), dim=-1)
        # torch.where avoids a host sync/dynamic-size gather in the step loop.
        self.history[:] = torch.where(
            self.fresh[None, :, None, None], command[None], self.history
        )
        self.fresh[:] = False
        self.cursor = (self.cursor + 1) % self.history.shape[0]
        self.history[self.cursor] = command
        delayed = self.history[(self.cursor - self.lags) % self.history.shape[0], self.env_ids]
        return delayed.unbind(dim=-1)


def mujoco_solver_kwargs(config=None):
    """Explicit native solver limits; absent keys retain framework defaults."""
    result = dict(config or {})
    if set(result) - {"iterations", "ls_iterations"}:
        raise ValueError("Only iterations/ls_iterations may be overridden here")
    if any(type(value) is not int or value < 0 for value in result.values()):
        raise ValueError("MuJoCo solver iteration limits must be nonnegative integers")
    return result


@dataclass(frozen=True)
class FullForwardScheduleConfig:
    enabled: bool = False


class FullForwardSchedule:
    def __init__(self, *, legacy_refresh, full_refresh, config=None):
        config = config or FullForwardScheduleConfig()
        if type(config.enabled) is not bool:
            raise TypeError("merge_full_forward.enabled must be boolean")
        self.enabled = config.enabled
        self.legacy_refresh, self.full_refresh = legacy_refresh, full_refresh
        self.depth, self.pending = 0, False
        self.full_flush_calls = 0

    def request(self, *, velocity_only=False):
        if self.enabled and self.depth:
            self.pending = True
        else:
            # Standalone runtime APIs retain an immediately fresh state.
            self.legacy_refresh(velocity_only=velocity_only)

    def flush(self):
        if self.enabled and self.pending:
            self.full_refresh()
            self.pending = False
            self.full_flush_calls += 1

    @contextmanager
    def batch(self):
        if not self.enabled:
            yield
            return
        self.depth += 1
        try:
            yield
        except BaseException:
            # Do not run forward in finally: preserve the original fault scene.
            self.depth -= 1
            raise
        else:
            self.depth -= 1
            if self.depth == 0:
                self.flush()


def full_forward_batch(method):
    """Merge only a complete lifecycle transaction, not standalone writes."""
    @wraps(method)
    def call(self, *args, **kwargs):
        schedule = getattr(self.runtime, 'forward_schedule', None)
        with schedule.batch() if schedule is not None else nullcontext():
            return method(self, *args, **kwargs)
    return call


def _seed_initial_data(model, data, origin):
    origin = np.asarray(origin, dtype=np.float64)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('A finite existing scene origin is required')
    free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if len(free) != 1:
        raise ValueError('Initial template supports the single floating G1 only')
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, 'init_state')
    if key < 0:
        raise ValueError('Missing composed init_state keyframe')
    qpos0 = model.qpos0.copy()
    before_ncon = int(data.ncon)
    mujoco.mj_resetDataKeyframe(model, data, key)
    adr = int(model.jnt_qposadr[free[0]])
    data.qpos[adr:adr + 3] += origin
    mujoco.mj_forward(model, data)
    if not np.array_equal(qpos0, model.qpos0):
        raise AssertionError('Initialization must not change model.qpos0')
    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qacc).all():
        raise FloatingPointError('Non-finite composed initial data')
    return dict(enabled=True, keyframe='init_state', origin=origin.tolist(),
                before_ncon=before_ncon, after_ncon=int(data.ncon),
                after_nefc=int(data.nefc), qpos0_unchanged=True,
                qpos0_sha256=hashlib.sha256(qpos0.tobytes()).hexdigest(),
                template_broadcast=True, actual_reference_reset_unchanged=True)


def _simulation_with_initial_pose(base, origins, config=None):
    config = dict(config or {})
    if set(config) - {'enabled'}:
        raise ValueError('Unknown initial data template options')
    enabled = config.get('enabled', False)
    if type(enabled) is not bool:
        raise TypeError('Initial data template flag must be boolean')
    if not enabled:
        return base
    # One startup copy, never a per-step host/device synchronization.
    first = origins[0]
    if hasattr(first, 'detach'):
        first = first.detach().cpu().numpy()
    origin = np.array(first, dtype=np.float64, copy=True)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('Invalid scene origin')

    class InitialDataSimulation(base):
        def _finish_init(self):
            self.initial_data_template_receipt = _seed_initial_data(
                self._mj_model, self._mj_data, origin)
            # This is a real fresh CPU contact computation, not clearing ncon
            # to bypass put_data's capacity guard.
            if self._mj_data.ncon > self.cfg.nconmax:
                raise ValueError('Composed initial template exceeds nconmax')
            return super()._finish_init()

    return InitialDataSimulation


class G1SceneRuntime:
    physics_dt = 0.005
    decimation = 4
    policy_dt = physics_dt * decimation

    def __init__(self, *, scene_cfg: SceneCfg, joint_names, body_names,
                 default_joint_pos, action_scale, device="cpu", max_action_delay=2,
                 clip_actions=100.0, reset_perturb_config=None, terrain_config=None,
                 domain_rand_config=None, initialization_guard_config=None, native_capacity_config=None,
                 diagnostic_profile='production',
                 full_forward_schedule_config=None, mujoco_solver_config=None,
                 initial_data_template_config=None, contact_match_warning_only=False,
                 velocity_convention='link_origin'):
        self.device = torch.device(device)
        self.diagnostic_profile = validate_profile(diagnostic_profile)
        self.finite_diagnostics = StickyFiniteDiagnostics(self.device)
        self.scene = Scene(scene_cfg, device=device)
        if terrain_config is not None:
            if self.scene.terrain is None:
                raise ValueError("Terrain configuration requires a real scene terrain")
            from holomotion.src.env.mjlab.components.terrain import randomize_spawn_origins
            randomize_spawn_origins(self.scene.env_origins, terrain_config)
            # Native MuJoCo sliding friction; separate static/dynamic friction
            # and PhysX combine/restitution laws are not reproduced.
            for geom in self.scene.terrain.spec.geoms:
                geom.friction[0] = float(terrain_config["dynamic_friction"])
        model = self.scene.compile()
        native_kwargs = native_capacity_kwargs(native_capacity_config)
        sim_config = SimulationCfg(mujoco=MujocoCfg(timestep=self.physics_dt,
            **mujoco_solver_kwargs(mujoco_solver_config)), **native_kwargs)
        from holomotion.src.env.mjlab.components.epa_capacity import configure_epa_horizon
        self.epa_horizon_allocation = configure_epa_horizon(
            enabled=dict(native_capacity_config or {}).get('epa_horizon_face_bound', False),
            ccd_iterations=sim_config.mujoco.ccd_iterations)
        native_class = _simulation_with_initial_pose(Simulation, self.scene.env_origins, initial_data_template_config)
        self.sim = native_class(scene_cfg.num_envs,
                              sim_config,
                              model=model, device=device)
        self.scene.initialize(self.sim.mj_model, self.sim.model, self.sim.data)
        if self.scene.sensor_context is not None:
            self.sim.set_sensor_context(self.scene.sensor_context)
        self.capacity_diagnostics = NativeCapacityDiagnostics(self.sim, contact_match_warning_only=contact_match_warning_only)
        self.robot = self.scene["robot"]
        self.adapter = MjlabStateAdapter(self.robot, joint_names, body_names,
            self.scene.env_origins, velocity_convention=velocity_convention)
        self.num_envs = scene_cfg.num_envs
        self.initialization_guard = ResetVelocityLimits(initialization_guard_config or {}, joint_names, device)
        self.default = torch.as_tensor(default_joint_pos, device=device, dtype=torch.float32).expand(self.num_envs, -1).clone()
        self.nominal_default = self.default.clone()
        self.action_scale = torch.as_tensor(action_scale, device=device, dtype=torch.float32)
        self.clip_actions = clip_actions
        self.reset_perturb_config = reset_perturb_config
        from holomotion.src.env.mjlab.components.reset import prepare_reset_ranges
        self.reset_perturb_ranges = (prepare_reset_ranges(reset_perturb_config, device=device)
                                    if reset_perturb_config is not None else None)
        self.delay = EpisodeCommandDelay(self.num_envs, len(joint_names), max_action_delay, device)
        self.actions = torch.zeros_like(self.default)
        self.previous_actions = torch.zeros_like(self.default)
        self.physics_steps = 0
        self.domain_randomization = None
        if domain_rand_config is not None:
            from holomotion.src.env.mjlab.components.domain_randomization import DomainRandomization
            self.domain_randomization = DomainRandomization(self, domain_rand_config)
        self.forward_schedule = FullForwardSchedule(legacy_refresh=self._immediate_full_forward,
            full_refresh=self._complete_forward_for_observation,
            config=FullForwardScheduleConfig(**dict(full_forward_schedule_config or {})))

    def _immediate_full_forward(self, *, velocity_only=False):
        """Complete forward for standalone writes, matching the baseline path."""
        self.sim.forward()

    def _observed_for_safety(self, state):
        return dict(joint_pos=state.joint_pos, joint_vel=state.joint_vel,
            root_pos_w=state.root_pos_w, root_lin_vel_w=state.root_lin_vel_w,
            root_ang_vel_w=state.root_ang_vel_w, body_pos_w=state.body_pos_w,
            body_quat_wxyz=state.body_quat_wxyz, body_lin_vel_w=state.body_lin_vel_w,
            body_ang_vel_w=state.body_ang_vel_w, qacc=self.sim.data.qacc,
            contact_force_history=self.scene['contact_forces'].data.force_history)

    def _complete_forward_for_observation(self):
        """Full dynamics after all writes; no extra history/sensor clock tick."""
        self.sim.forward()
        self.capacity_diagnostics.sample()
        # Refresh derived state after every pending pose/velocity write.
        self._check_capacity()
        observed = self._observed_for_safety(self.adapter.read())
        if self.diagnostic_profile == 'production':
            self.finite_diagnostics.sample(observed, phase='fresh_full_forward', physics_step=self.physics_steps)
        elif not all(torch.isfinite(value).all() for value in observed.values()):
            raise FloatingPointError('Non-finite fresh state after merged full forward')

    def forward_protocol_snapshot(self):
        opt = self.sim.mj_model.opt
        return dict(schema=1, merge_enabled=self.forward_schedule.enabled,
            epa_horizon_allocation=self.epa_horizon_allocation,
            velocity_convention=self.adapter.velocity_convention,
            state_write_source='current_qpos_qvel_not_derived_kinematics',
            partial_enabled=False,
            cuda_graph_enabled=bool(self.sim.use_cuda_graph), decimation=self.decimation,
            full_forward_point=('before_observation_after_state_writes'
                if self.forward_schedule.enabled else 'legacy_immediate'),
            reward_termination_phase=('preintegration_derived_lag_one_substep'
                if self.forward_schedule.enabled else 'postphysics_fresh'),
            actual_mujoco=dict(iterations=int(opt.iterations), ls_iterations=int(opt.ls_iterations),
                solver=int(opt.solver), integrator=int(opt.integrator), timestep=float(opt.timestep)))

    def contact_force_history(self, body_names):
        """Return [B,H,L,3] native sensor history in requested named order."""
        from holomotion.src.env.mjlab.components.state import name_indices
        sensor = self.scene["contact_forces"]
        # Entity-scoped sensor names are prefixed by mjlab during attachment.
        names = [name.removeprefix("robot/") for name in sensor.primary_names]
        ids = name_indices(names, body_names, self.device)
        history = sensor.data.force_history
        if history is None:
            raise RuntimeError("Contact history must be enabled for active contact rewards")
        return history.index_select(1, ids).transpose(1, 2)

    def _check_capacity(self):
        """Preserve finite overflow worlds before raising or any native reset."""
        if getattr(self, 'diagnostic_profile', 'production') == 'production':
            return  # Sticky device flags survive reset; read before PPO.
        try:
            self.capacity_diagnostics.raise_if_overflow()
        except RuntimeError as error:
            output = getattr(self, 'failure_output', None)
            if output is None:
                raise
            from holomotion.src.env.mjlab.diagnostics import save_failure
            audit = self.capacity_diagnostics
            ids = (audit.hard_overflow_flags() != 0).nonzero().flatten()
            scope = 'native overflow world IDs'
            if ids.numel() == 0:
                ids = torch.arange(self.num_envs, device=self.device)
                scope = 'global numeric capacity violation; representative worlds, not localized bad worlds'
            current = {name: getattr(self.sim.data, name) for name in ('qpos', 'qvel', 'qacc_warmstart', 'ctrl')}
            history = list(getattr(self, '_fault_history', ()))
            before = history[-1]['state'] if history else current
            fields = {name: getattr(self.sim.model, name) for name in self.sim._expanded_fields}
            receipt = save_failure(output, self.failure_rank, self.physics_steps, before, current,
                self.actions, self.failure_context, history=history, model_fields=fields,
                native_model=self.sim.mj_model, state_writes=list(getattr(self, '_state_write_events', ())),
                forced_env_ids=ids, failure_cause={'kind': 'native capacity overflow',
                    'selection_scope': scope, 'capacity': audit.snapshot(),
                    'saved_native_overflow_flags': audit.sticky_overflow[ids[:16]].cpu().tolist()})
            raise RuntimeError(str(error) + '; fault receipt: ' + str(receipt)) from error

    def reset_to_reference(self, reference, env_ids, *, reset_history=True, apply_perturb=True, trace_kind=None):
        """Clear selected physics/delay/actions and initialize pose plus velocity.

        Reference carries scene origins; adapter writes environment coordinates,
        so subtract exactly once before its own origin addition.
        Physical perturbation/clamp is independent of resetting task history;
        clip exhaustion and cache alignment retain the baseline initialization.
        """
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        trace_before = self.trace_state_write('begin', ids)
        root = torch.cat((reference.root_pos_env[ids], reference.root_quat_wxyz[ids],
                          reference.root_lin_vel_w[ids], reference.root_ang_vel_w[ids]), -1)
        # A clip teleport also invalidates the solver's warm-start/dynamics
        # buffers. Reset native physics for selected worlds before writing the
        # new pose/velocity, while preserving task histories on clip boundaries.
        self.capacity_diagnostics.sample()
        self._check_capacity()
        self.sim.reset(ids)
        if reset_history:
            self.scene.reset(ids)
        joint_pos, joint_vel = reference.joint_pos[ids], reference.joint_vel[ids]
        limits = self.robot.data.soft_joint_pos_limits[ids].index_select(1, self.adapter.joint_ids)
        if apply_perturb and self.reset_perturb_config is not None:
            from holomotion.src.env.mjlab.components.reset import perturb_reset
            root, joint_pos, joint_vel = perturb_reset(
                root, joint_pos, joint_vel, config=self.reset_perturb_config,
                joint_limits=limits, total_envs=self.num_envs, env_ids=ids,
                prepared_ranges=getattr(self, 'reset_perturb_ranges', None))
        joint_pos = joint_pos.clamp(limits[..., 0], limits[..., 1])
        guard = getattr(self, 'initialization_guard', None)
        if guard is not None:
            root, joint_vel = guard.apply(root, joint_vel)
        self.adapter.write_reset(root, joint_pos, joint_vel, ids)
        if reset_history:
            self.delay.reset(ids)
            self.actions[ids] = 0
            self.previous_actions[ids] = 0
            if self.domain_randomization is not None:
                self.domain_randomization.reset(ids)
        self.forward_schedule.request()
        self.capacity_diagnostics.sample()
        self._check_capacity()
        self.trace_state_write(trace_kind or ('episode_reset' if reset_history else 'reference_realign'), ids, trace_before)
        # Derived state is read directly from simulator buffers. A scene update
        # here would roll every sensor's history, including non-reset rows.

    def trace_state_write(self, kind, ids, before=None):
        """Bounded diagnostic state-writer evidence; no RNG or state mutation."""
        if getattr(self, 'diagnostic_profile', 'production') == 'production':
            return None
        if getattr(self, 'failure_output', None) is None:
            return None
        # State-writer evidence must be current even with immediate-forward
        # scheduling: a write can precede its refresh inside a transaction.
        root = torch.cat((self.adapter.root_link_pose_from_qpos(ids),
            self.adapter.root_link_velocity_from_qpos_qvel(ids)), -1).detach().clone()
        if kind == 'begin':
            return root
        if not hasattr(self, '_state_write_events'):
            self._state_write_events = deque(maxlen=64)
        self._state_write_events.append({'kind': kind, 'physics_step': self.physics_steps,
            'env_ids': ids.detach().clone(), 'root_before': before, 'root_after': root})
        return None

    def step(self, actions):
        production = getattr(self, 'diagnostic_profile', 'production') == 'production'
        if actions.shape != self.actions.shape or (not production and not torch.isfinite(actions).all()):
            raise ValueError("Policy actions must be finite [environments,29]")
        if production:
            self.finite_diagnostics.sample({'actions': actions}, phase='policy_actions', physics_step=self.physics_steps)
        diagnostic = None if production else getattr(self, 'failure_output', None)
        before = ({name: getattr(self.sim.data, name).clone() for name in ('qpos', 'qvel', 'qacc_warmstart', 'ctrl')}
                  if diagnostic is not None else {})
        if diagnostic is not None:
            if not hasattr(self, '_fault_history'):
                self._fault_history = deque(maxlen=8)
            self._fault_history.append({'physics_step': self.physics_steps,
                                        'state': before, 'applied_ctrl': []})
            if hasattr(self, 'failure_history_context'):
                self._fault_history[-1]['reference_context'] = self.failure_history_context()
        clipped, target = position_targets(actions, self.default, self.action_scale, self.clip_actions)
        self.previous_actions.copy_(self.actions)
        self.actions.copy_(clipped)
        zeros = torch.zeros_like(target)
        for _ in range(self.decimation):
            pos, vel, effort = self.delay.compute(target, zeros, zeros)
            self.robot.set_joint_position_target(pos, joint_ids=self.adapter.joint_ids)
            self.robot.set_joint_velocity_target(vel, joint_ids=self.adapter.joint_ids)
            self.robot.set_joint_effort_target(effort, joint_ids=self.adapter.joint_ids)
            self.scene.write_data_to_sim()
            if diagnostic is not None:
                self._fault_history[-1]['applied_ctrl'].append(self.sim.data.ctrl.clone())
            self.sim.step()
            self.scene.update(self.physics_dt)
            self.capacity_diagnostics.sample()
            self.physics_steps += 1
        # mj_step leaves derived link poses one substep behind qpos/qvel.
        # Legacy mode refreshes here; merged mode intentionally evaluates task
        # reward/termination before its final full forward, like Unitree.
        # Do not scene.update again: that would shift contact history twice.
        self.forward_schedule.request()
        self.capacity_diagnostics.sample()
        self._check_capacity()
        state = self.adapter.read()
        if diagnostic is not None:
            self._fault_history[-1]['post_physics_root_link_state_w'] = torch.cat((
                self.adapter.root_link_pose_from_qpos(),
                self.adapter.root_link_velocity_from_qpos_qvel()), -1).detach().clone()
        observed = self._observed_for_safety(state)
        if production:
            self.finite_diagnostics.sample(observed, phase='post_policy_physics', physics_step=self.physics_steps)
        elif not all(torch.isfinite(v).all() for v in observed.values()):
            receipt = 'unavailable'
            if diagnostic is not None:
                from holomotion.src.env.mjlab.diagnostics import save_failure
                after = {name: getattr(self.sim.data, name) for name in before}
                after.update(observed)
                model_fields = {name: getattr(self.sim.model, name) for name in self.sim._expanded_fields}
                receipt = save_failure(diagnostic, self.failure_rank, self.physics_steps, before, after,
                                       self.actions, self.failure_context, history=list(self._fault_history),
                                       model_fields=model_fields, native_model=self.sim.mj_model,
                                       state_writes=list(getattr(self, '_state_write_events', ())))
            raise FloatingPointError(f"Non-finite robot state after policy step; fault receipt: {receipt}")
        return state

    def validate_rollout(self, distributed=None):
        """Hard safety gate before returns/optimizer, including every rank."""
        from holomotion.src.env.mjlab.diagnostics import collective_safety_check
        audit = self.capacity_diagnostics
        flags = [(audit.hard_overflow_flags() != 0).any(), audit.sticky_numeric_overflow.any(),
                 self.finite_diagnostics.failed]
        try:
            collective_safety_check(flags, distributed=distributed)
        except FloatingPointError:
            original = self.diagnostic_profile
            self.diagnostic_profile = 'debug'
            try:
                output = getattr(self, 'failure_output', None)
                if output is not None and self.finite_diagnostics.failed.item():
                    import json
                    from pathlib import Path
                    evidence = self.finite_diagnostics.failure_evidence()
                    evidence.update(rank=self.failure_rank, rollout_end_physics_step=self.physics_steps)
                    destination = Path(output) / f'rank_{self.failure_rank:04d}_first_sampled_nonfinite.json'
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_text(json.dumps(evidence, indent=2) + '\n')
                # Capacity reporting raises on the overflowing rank. Persist
                # its first sampled fields before that exception can mask them.
                self._check_capacity()
                if output is not None and self.finite_diagnostics.failed.item():
                    from holomotion.src.env.mjlab.diagnostics import save_failure
                    current = {name: getattr(self.sim.data, name) for name in ('qpos', 'qvel', 'qacc_warmstart', 'ctrl')}
                    fields = {name: getattr(self.sim.model, name) for name in self.sim._expanded_fields}
                    save_failure(output, self.failure_rank, self.physics_steps, current, current,
                        self.actions, self.failure_context, model_fields=fields, native_model=self.sim.mj_model,
                        forced_env_ids=torch.arange(self.num_envs, device=self.device),
                        failure_cause={'kind': 'sticky nonfinite rollout', 'historical_fault_world_not_localized': True})
            finally:
                self.diagnostic_profile = original
            raise
