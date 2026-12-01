"""Versioned, training-only G1 numerical-failure containment.

These deliberately generous anomaly limits are engineering admission rules,
not universal mechanical speed limits or a correction to MuJoCo dynamics.
Healthy worlds use the original physics, controls and time step unchanged.
"""

from __future__ import annotations
import json
import math
import time
from pathlib import Path

import torch

REPAIR_CLASS = "physics_sample_guard_v1"


class PhysicalSanity:
    def __init__(self, joint_speed, joint_ranges, *, device="cpu"):
        speed = torch.as_tensor(
            joint_speed, dtype=torch.float32, device=device
        )
        ranges = torch.as_tensor(
            joint_ranges, dtype=torch.float32, device=device
        )
        if (
            speed.shape != (29,)
            or ranges.shape != (29, 2)
            or not torch.isfinite(speed).all()
            or not (speed > 0).all()
        ):
            raise ValueError("Expected G1 actuator speeds and 29 joint ranges")
        self.joint_speed = 16 * speed
        self.joint_low = ranges[:, 0] - 2 * math.pi
        self.joint_high = ranges[:, 1] + 2 * math.pi
        self.linear_speed = 100.0
        self.angular_speed = 16 * float(speed.max())
        self.device = torch.device(device)

    @classmethod
    def from_model(cls, model, device):
        from .unitree import joint_parameters

        ranges = []
        for qadr in range(7, 36):
            joint = next(
                i for i in range(model.njnt) if model.jnt_qposadr[i] == qadr
            )
            if not model.jnt_limited[joint]:
                raise ValueError("Guard requires limited G1 hinges")
            ranges.append(model.jnt_range[joint].tolist())
        return cls(joint_parameters()["X2"], ranges, device=device)

    def native_reasons(self, qpos, qvel):
        finite = torch.isfinite(qpos).all(-1) & torch.isfinite(qvel).all(-1)
        quaternion = qpos[..., 3:7].square().sum(-1)
        bad_quat = (quaternion < 0.5) | (quaternion > 1.5)
        bad_position = (
            (qpos[..., 7:] < self.joint_low)
            | (qpos[..., 7:] > self.joint_high)
        ).any(-1)
        bad_linear = (qvel[..., :3].abs() > self.linear_speed).any(-1)
        bad_angular = qvel[..., 3:6].square().sum(-1) > self.angular_speed**2
        bad_joint = (qvel[..., 6:].abs() > self.joint_speed).any(-1)
        return (
            (~finite).to(torch.int32)
            + bad_quat.to(torch.int32) * 2
            + bad_position.to(torch.int32) * 4
            + bad_linear.to(torch.int32) * 8
            + bad_angular.to(torch.int32) * 16
            + bad_joint.to(torch.int32) * 32
        )

    def flat_valid(self, state):
        if state.shape[-1] != 71:
            raise ValueError("Flat state dimension differs")
        # World-frame angular velocity is rotated in stored states. Its norm
        # provides a frame-invariant check with the same conservative bound.
        finite = torch.isfinite(state).all(-1)
        norm = state[..., 3:7].square().sum(-1)
        return (
            finite
            & (norm >= 0.5)
            & (norm <= 1.5)
            & (state[..., 7:10].abs() <= self.linear_speed).all(-1)
            & (state[..., 10:13].square().sum(-1) <= self.angular_speed**2)
            & (state[..., 13:42] >= self.joint_low).all(-1)
            & (state[..., 13:42] <= self.joint_high).all(-1)
            & (state[..., 42:71].abs() <= self.joint_speed).all(-1)
        )

    def metadata(self):
        return dict(
            repair_class=REPAIR_CLASS,
            joint_velocity_abs_rad_s=self.joint_speed.cpu().tolist(),
            root_linear_component_abs_m_s=self.linear_speed,
            root_angular_norm_rad_s=self.angular_speed,
            joint_position_margin_rad=2 * math.pi,
            quaternion_norm_squared=[0.5, 1.5],
            rationale="16x pinned actuator X2 no-load speeds; 100m/s root translation; joint limits plus one revolution. Conservative numerical-anomaly admission, not a universal mechanical bound.",
            replay="Reject invalid s or s1, actions/context/reward; retain valid terminals and episode boundaries",
            normalization="Exclude invalid transitions; preserve finite restored statistics with an explicit audit",
        )


class NativePhysicsGuard:
    """Device-only detection/containment between canonical physics substeps."""

    def __init__(self, backend, *, output=None):
        self.backend = backend
        self.policy = PhysicalSanity.from_model(
            backend.cpu_model, backend.device
        )
        self.output = None if output is None else Path(output)
        N = backend.N
        dev = backend.device
        self.invalid = torch.zeros(N, dtype=torch.bool, device=dev)
        self.reason = torch.zeros(N, dtype=torch.int32, device=dev)
        self.first_substep = torch.full(
            (N,), -1, dtype=torch.int32, device=dev
        )
        self.first_phase = torch.full_like(self.first_substep, -1)
        self.initialization_events = 0
        self.total_events = 0
        self.control_events = 0
        self.run_id = time.time_ns()
        self.pre = {
            name: torch.empty_like(value)
            for name, value in self.fields().items()
        }
        self.first_before = {
            name: torch.empty_like(value)
            for name, value in self.fields().items()
        }
        self.first_after = {
            name: torch.empty_like(value)
            for name, value in self.fields().items()
        }
        safe = torch.zeros_like(backend.qpos)
        safe[:, 2] = 1.0
        safe[:, 3] = 1.0
        safe[:, 7:] = backend.default_q
        self.safe_qpos = safe
        # Views retain the existing captured storage; no device-to-host test is
        # needed on the healthy path. Keep reset_data and admission criteria.
        from .physics_sanity_kernels import (
            clear_control,
            copy_pre,
            detect_worlds,
            park_worlds,
            record_float,
            record_int,
        )

        wp = backend.wp_module
        self._new_event = torch.zeros_like(self.invalid)
        self._needs_quarantine = torch.zeros(1, dtype=torch.int32, device=dev)
        self._needs_quarantine_wp = wp.from_torch(self._needs_quarantine)
        self._conditional_quarantine = wp.is_conditional_graph_supported()
        self._fused_norms = (
            backend.N >= 128
            and torch.__version__.split("+")[0] == "2.9.1"
            and torch.version.cuda == "12.8"
        )
        self._quaternion_norm = torch.empty(
            backend.N, device=dev, dtype=torch.float32
        )
        self._angular_norm = torch.empty(
            backend.N, device=dev, dtype=torch.float32
        )

        self._record_fields = []
        for name, value in self.fields().items():
            kernel = record_int if value.ndim == 1 else record_float
            self._record_fields.append(
                (
                    kernel,
                    tuple(value.shape),
                    [
                        wp.from_torch(self._new_event),
                        wp.from_torch(self.pre[name]),
                        wp.from_torch(value),
                        wp.from_torch(self.first_before[name]),
                        wp.from_torch(self.first_after[name]),
                    ],
                )
            )
        values = self.fields()
        self._pre_kernel = copy_pre
        self._pre_inputs = [
            wp.from_torch(t)
            for t in (
                *values.values(),
                *self.pre.values(),
            )
        ]
        self._pre_dim = (
            backend.N,
            max(t.shape[-1] for t in values.values() if t.ndim == 2),
        )
        self._detect_kernel = detect_worlds
        self._detect_inputs = [
            wp.from_torch(t)
            for t in (
                backend.qpos,
                backend.qvel,
                backend.ctrl,
                backend.position_target,
                values["qacc"],
                values["qacc_warmstart"],
                values["qfrc_actuator"],
                values["qfrc_constraint"],
                values["overflow"],
                self.policy.joint_low,
                self.policy.joint_high,
                self.policy.joint_speed,
            )
        ]
        self._detect_outputs = [
            wp.from_torch(t)
            for t in (
                self.invalid,
                self.reason,
                self.first_substep,
                self.first_phase,
                self._new_event,
                self._needs_quarantine,
            )
        ]
        limits = (
            backend.mjw_module.OverflowType.ITERATIONS
            | backend.mjw_module.OverflowType.LS_ITERATIONS
        )
        self._clear_kernel = clear_control
        self._clear_inputs = self._detect_outputs[:4] + [
            self._needs_quarantine_wp
        ]
        self._capacity_mask = int(
            backend.mjw_module.OverflowType.ALL & ~limits
        )
        self._park_kernel = park_worlds
        self._park_inputs = [
            wp.from_torch(t)
            for t in (
                self.invalid,
                self.safe_qpos,
                backend.default_q,
                backend.qpos,
                backend.qvel,
                backend.ctrl,
                backend.position_target,
                values["qfrc_actuator"],
                values["qfrc_constraint"],
            )
        ]
        self._park_dim = (
            backend.N,
            max(
                t.shape[-1]
                for t in (
                    backend.qpos,
                    backend.qvel,
                    backend.ctrl,
                    backend.position_target,
                    values["qfrc_actuator"],
                    values["qfrc_constraint"],
                )
            ),
        )

    def fields(self):
        b = self.backend
        values = dict(
            overflow=b.wp_module.to_torch(b.data.overflow),
            qpos=b.qpos,
            qvel=b.qvel,
            ctrl=b.ctrl,
            position_target=b.position_target,
        )
        for name in (
            "qacc",
            "qacc_warmstart",
            "qfrc_actuator",
            "qfrc_constraint",
        ):
            values[name] = b.wp_module.to_torch(getattr(b.data, name))
        return values

    def begin_control(self):
        b = self.backend
        wp = b.wp_module
        stream = (
            wp.get_stream(b.device)
            if torch.cuda.is_current_stream_capturing()
            else wp.stream_from_torch(torch.cuda.current_stream(b.device))
        )
        wp.launch(
            self._clear_kernel,
            dim=b.N,
            inputs=self._clear_inputs,
            stream=stream,
        )

    def _detect(self, index, phase):
        b = self.backend
        # Preserve Torch's exact reduction ordering at threshold boundaries.
        # Fused norms use the pinned Torch tree without FMA contraction.
        if self._fused_norms:
            quaternion, angular = self._quaternion_norm, self._angular_norm
        else:
            quaternion = b.qpos[..., 3:7].square().sum(-1)
            angular = b.qvel[..., 3:6].square().sum(-1)
        wp = b.wp_module
        stream = wp.get_stream(b.device)
        wp.launch(
            self._detect_kernel,
            dim=b.N,
            inputs=self._detect_inputs
            + [
                wp.from_torch(quaternion),
                wp.from_torch(angular),
                int(self._fused_norms),
                self.policy.linear_speed,
                self.policy.angular_speed**2,
                self._capacity_mask,
                index,
                phase,
            ]
            + self._detect_outputs,
            stream=stream,
        )
        if (
            self._conditional_quarantine
            and torch.cuda.is_current_stream_capturing()
        ):
            wp.capture_if(
                self._needs_quarantine_wp,
                on_true=self._record_and_quarantine,
                stream=stream,
            )
        else:
            # Eager/older-CUDA paths retain unconditional masked native reset.
            self._record_and_quarantine()

    def _record_and_quarantine(self):
        b = self.backend
        stream = b.wp_module.get_stream(b.device)
        for kernel, dim, inputs in self._record_fields:
            b.wp_module.launch(kernel, dim=dim, inputs=inputs, stream=stream)
        self._quarantine()

    def before_substep(self, index):
        wp = self.backend.wp_module
        wp.launch(
            self._pre_kernel,
            dim=self._pre_dim,
            inputs=self._pre_inputs,
            stream=wp.get_stream(self.backend.device),
        )
        self._detect(index, 0)

    def after_actuator(self, index):
        self._detect(index, 1)

    def after_substep(self, index):
        self._detect(index, 2)

    def _quarantine(self):
        b = self.backend
        mask = self.invalid
        b.mjw_module.reset_data(b.model, b.data, b.wp_module.from_torch(mask))
        b.wp_module.launch(
            self._park_kernel,
            dim=self._park_dim,
            inputs=self._park_inputs,
            stream=b.wp_module.get_stream(b.device),
        )

    def persist(
        self, *, frame, episode_step, action, context, stage="collection"
    ):
        ids = self.invalid.nonzero().flatten()
        if not len(ids):
            return 0
        if stage == "collection":
            self.total_events += len(ids)
        elif stage == "initialization":
            self.initialization_events += len(ids)
        else:
            raise ValueError("Unknown physics evidence stage")
        self.control_events += 1
        if self.output is None:
            raise RuntimeError(
                "Physics protection requires a persistent evidence destination"
            )
        self.output.mkdir(parents=True, exist_ok=True)
        b = self.backend
        packet = dict(
            format=REPAIR_CLASS,
            stage=stage,
            world_ids=ids.cpu(),
            reason_bits=self.reason[ids].cpu(),
            substep=self.first_substep[ids].cpu(),
            phase=self.first_phase[ids].cpu(),
            before={k: v[ids].cpu() for k, v in self.first_before.items()},
            after={k: v[ids].cpu() for k, v in self.first_after.items()},
            reference_frame=frame[ids].cpu(),
            episode_step=episode_step[ids].cpu(),
            action=action[ids].cpu(),
            context=context[ids].cpu(),
            policy=self.policy.metadata(),
            initial_frame=None
            if b._initial_frame is None
            else b._initial_frame[ids].cpu(),
            initial_qpos=None
            if b._initial_qpos is None
            else b._initial_qpos[ids].cpu(),
            initial_qvel=None
            if b._initial_qvel is None
            else b._initial_qvel[ids].cpu(),
            scope="First observed per-world anomaly. Quarantine placeholders are never valid training targets. Not a complete solver checkpoint.",
        )
        path = (
            self.output / f"event_{self.run_id}_{self.control_events:07d}.pt"
        )
        temporary = path.with_suffix(".pt.tmp")
        torch.save(packet, temporary)
        temporary.replace(path)
        status = dict(
            repair_class=REPAIR_CLASS,
            invalid_world_transitions=self.total_events,
            initialization_world_anomalies=self.initialization_events,
            controls_with_quarantine=self.control_events,
            last_event=path.name,
        )
        tmp = self.output / "status.json.tmp"
        tmp.write_text(json.dumps(status, indent=2) + "\n")
        tmp.replace(self.output / "status.json")
        return len(ids)

    def summary(self):
        return dict(
            repair_class=REPAIR_CLASS,
            invalid_world_transitions=self.total_events,
            initialization_world_anomalies=self.initialization_events,
            controls_with_quarantine=self.control_events,
            execution=dict(
                implementation="conditional_guard_v3",
                conditional_quarantine_supported=self._conditional_quarantine,
                conditional_quarantine_active=bool(
                    self._conditional_quarantine
                    and getattr(self.backend, "graph", None) is not None
                ),
                fused_pinned_norms=self._fused_norms,
            ),
            policy=self.policy.metadata(),
        )
