# Project HoloMotion
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.


"""Adapters for the unchanged official HumanTracker evaluator."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import re


class ArrayReferenceCommand:
    """Native reference API over one immutable clip; clamp only future lookahead."""

    def __init__(
        self,
        arrays,
        body_names,
        mask,
        device,
        *,
        reference_tail_policy="zero_invalid",
    ):
        import torch
        from holomotion.src.env.mjlab.components.reference import (
            Hdf5ReferenceCommand,
        )

        self.arrays = {k: v.to(device) for k, v in arrays.items()}
        self.body_names, self.device = tuple(body_names), torch.device(device)
        self.link_mask = mask.to(device)
        self._is_evaluating = True
        self.fps, self.n_future_frames, self.frame = 50.0, 5, 0
        if reference_tail_policy not in ("zero_invalid", "hold_last_valid"):
            raise ValueError("Unknown reference tail policy")
        self.reference_tail_policy = reference_tail_policy
        self._native_state = Hdf5ReferenceCommand.state
        self._native_kinematics = Hdf5ReferenceCommand.kinematics

    def gather(self, key, offsets, prefix="ref_"):
        import torch

        index = self.frame + torch.as_tensor(
            offsets, device=self.device, dtype=torch.long
        )
        length = len(self.arrays[prefix + key])
        valid = (
            ((index >= 0) & (index < length))
            if self.reference_tail_policy == "zero_invalid"
            else torch.ones_like(index, dtype=torch.bool)
        )
        return self.arrays[prefix + key][index.clamp(0, length - 1)][
            None
        ], valid[None]

    def kinematics(self):
        return self._native_kinematics(self)

    def state(self, **kwargs):
        return self._native_state(self, **kwargs)


class PolicyBridge:
    """Pure policy/history/PD bridge; the canonical runner alone advances physics."""

    def __init__(
        self,
        *,
        actor,
        contract,
        atomic_observer,
        source_names,
        official_names,
        default,
        scale,
        kp,
        kd,
        clip_actions,
        flow_steps,
        seed=0,
        teacher=False,
    ):
        import numpy as np

        if teacher:
            raise ValueError(
                "Teacher must use the unchanged canonical ONNX runtime and parity gate"
            )
        self.actor, self.contract, self.atomic_observer = (
            actor,
            contract,
            atomic_observer,
        )
        self.source_names, self.official_names = (
            tuple(source_names),
            tuple(official_names),
        )
        if set(source_names) != set(official_names) or len(source_names) != 29:
            raise ValueError(
                "The exact 29 named policy/controller joints must match"
            )
        self.to_official = [self.source_names.index(n) for n in official_names]
        self.default, self.scale = np.asarray(default), np.asarray(scale)
        self.kp, self.kd = np.asarray(kp), np.asarray(kd)
        if any(
            x.shape != (29,)
            for x in (self.default, self.scale, self.kp, self.kd)
        ):
            raise ValueError(
                "PD/action metadata must contain every source-order joint"
            )
        self.clip_actions, self.flow_steps, self.seed = (
            float(clip_actions),
            int(flow_steps),
            int(seed),
        )
        self.teacher, self.num_actions = bool(teacher), 29
        self.state_processor = SimpleNamespace(
            root_pos_w=np.zeros(3),
            root_quat_w=np.array([1.0, 0.0, 0.0, 0.0]),
            root_lin_vel_w=np.zeros(3),
            root_ang_vel_b=np.zeros(3),
            joint_pos=np.zeros(29),
            joint_vel=np.zeros(29),
            joint_torque=np.zeros(29),
            low_state_tick=0,
        )
        self.state_dict = {
            "action": np.zeros(29, dtype=np.float32),
            "paused": False,
        }
        self.total_inference_cnt = 0
        self.reset()

    def reset(self):
        import numpy as np

        self.counter, self.history = 0, None
        self.source_actions = np.zeros(29, dtype=np.float32)
        self.state_dict["action"] = np.zeros(29, dtype=np.float32)
        if self.actor is not None and hasattr(self.actor, "reset_kv_cache"):
            self.actor.reset_kv_cache(1, next(self.actor.parameters()).device)
        if hasattr(self.atomic_observer, "reset"):
            self.atomic_observer.reset()

    def step(self):
        import numpy as np
        import torch
        from holomotion.src.env.mjlab.components.observation_snapshot import native_actor_inputs_from_snapshot

        atomic = self.atomic_observer(
            self.state_processor, self.source_actions, self.counter
        )
        if self.actor is None:
            raise RuntimeError(
                "Policy weights were not initialized on the allocated node"
            )
        env = SimpleNamespace(
            num_envs=1,
            lifecycle=SimpleNamespace(last_snapshot={"atomic": atomic}),
        )
        proprio, commands = native_actor_inputs_from_snapshot(
            env, self.contract
        )
        self.last_proprio, self.last_commands = proprio, commands
        self.history = (
            proprio[:, None]
            .expand(-1, self.contract.history_steps, -1)
            .clone()
            if self.history is None
            else torch.cat((self.history[:, 1:], proprio[:, None]), 1)
        )
        if self.teacher:
            from tensordict import TensorDict

            observation = self.atomic_observer.teacher_observation(atomic)
            action = self.actor(
                TensorDict(observation, batch_size=[1], device=proprio.device),
                mode="inference",
                update_obs_norm=False,
            )["actions"]
        else:
            generator = torch.Generator(device=proprio.device).manual_seed(
                self.seed + self.counter * 1009
            )
            noise = torch.randn(
                1,
                self.contract.horizon,
                self.contract.token_dim,
                device=proprio.device,
                generator=generator,
            )
            self.last_noise = noise
            action = (
                self.actor.sample_action(
                    self.history, commands, steps=self.flow_steps, noise=noise
                )
                if hasattr(self.actor, "sample_action")
                else self.actor.sample(
                    self.history, commands, steps=self.flow_steps, noise=noise
                )[:, 0, self.contract.state_dim :]
            )
        if action.shape != (1, 29) or not bool(torch.isfinite(action).all()):
            raise FloatingPointError("Nonfinite or malformed policy action")
        self.last_unclipped_action = action
        self.source_actions = (
            action[0]
            .clamp(-self.clip_actions, self.clip_actions)
            .detach()
            .cpu()
            .numpy()
        )
        self.state_dict["action"] = self.source_actions[
            self.to_official
        ].copy()
        self.counter += 1
        target = (self.default + self.scale * self.source_actions)[
            self.to_official
        ]
        return (
            target,
            np.zeros(29),
            np.zeros(29),
            self.kp[self.to_official],
            self.kd[self.to_official],
        )


class NativeAtomicObserver:
    """Original source FK/observation packing, with canonical world-frame sync."""

    def __init__(
        self,
        saved,
        reference,
        official_names,
        contract,
        mode,
        device,
        public_root,
        *,
        actor_only=False,
        reference_tail_policy="zero_invalid",
    ):
        import numpy as np
        import torch
        import mujoco
        from omegaconf import OmegaConf
        from holomotion.src.data.reference.dataset import (
            Hdf5RootDofDataset,
            _CpuFKTransform,
            _WorldFrameNormalizeTransform,
        )
        from holomotion.src.core.kinematics.link_fk import SharedLinkFK
        from holomotion.src.core.kinematics.mujoco_fk import TorchMujocoFK
        from holomotion.src.env.mjlab.components.observations import (
            LinkObservationRuntime,
            AtomicObservationHistory,
        )
        from holomotion.src.data.rollout.windows import MODES

        self.saved, self.device, self.contract = (
            saved,
            torch.device(device),
            contract,
        )
        self.actor_only = actor_only
        self.source_names = tuple(saved.robot.dof_names)
        self.official_to_source = [
            list(official_names).index(n) for n in self.source_names
        ]
        q = np.asarray(reference["qpos"])
        arrays = dict(
            ref_root_pos=torch.tensor(q[:, :3], dtype=torch.float32),
            ref_root_rot=torch.tensor(q[:, [4, 5, 6, 3]], dtype=torch.float32),
            ref_dof_pos=torch.tensor(
                q[:, 7:][:, self.official_to_source], dtype=torch.float32
            ),
        )
        fk_path = Path(public_root) / saved.robot.asset.urdf_file
        fk = SharedLinkFK(
            str(fk_path), device=device, joint_names=self.source_names
        )
        reference_fk = _CpuFKTransform(str(fk_path))
        fk_names = tuple(reference_fk._fk.dof_names)
        if set(fk_names) != set(self.source_names):
            raise ValueError("Reference/source named joint sets differ")
        arrays["ref_dof_pos"] = torch.tensor(
            q[:, 7:][:, [list(official_names).index(n) for n in fk_names]],
            dtype=torch.float32,
        )
        reference_fk(arrays, 50.0)
        to_source = [fk_names.index(n) for n in self.source_names]
        arrays["ref_dof_pos"] = arrays["ref_dof_pos"][:, to_source]
        arrays["ref_dof_vel"] = arrays["ref_dof_vel"][:, to_source]
        if tuple(reference_fk._fk.body_names) != tuple(fk.body_names):
            raise ValueError("Native measured/reference FK body orders differ")
        self.offset = arrays["ref_rg_pos"][0, 0].clone()
        self.offset[2] = 0
        x, y, z, w = arrays["ref_rb_rot"][0, 0].unbind()
        yaw = torch.atan2(2 * (w * z + x * y), w * w + x * x - y * y - z * z)
        self.heading_inv = torch.stack(
            (torch.cos(-yaw / 2), yaw * 0, yaw * 0, torch.sin(-yaw / 2))
        ).to(device)
        self.offset = self.offset.to(device)
        _WorldFrameNormalizeTransform()(arrays)
        Hdf5RootDofDataset._derive_root_state_tensors(arrays)
        mask = torch.zeros(1, 14)
        mask[:, MODES[mode]] = 1
        self.command = ArrayReferenceCommand(
            arrays,
            fk.body_names,
            mask,
            device,
            reference_tail_policy=reference_tail_policy,
        )
        self.body_names = tuple(saved.robot.body_names)
        self.default = torch.tensor(
            [
                saved.robot.init_state.default_joint_angles[n]
                for n in self.source_names
            ],
            device=device,
        )
        self.observation = LinkObservationRuntime(
            command=self.command,
            fk=fk,
            joint_names=self.source_names,
            body_names=self.body_names,
            default_joint_pos=self.default,
            config=OmegaConf.to_container(
                saved.link_observation, resolve=True
            ),
        )
        group = saved.obs.obs_groups.unified
        items = list(group.atomic_obs_list) + list(
            group.get("additional_atomic_obs_list", [])
        )
        self.history_specs = {
            name: OmegaConf.to_container(value, resolve=True)
            for item in items
            for name, value in item.items()
        }
        if not actor_only:
            source_model = mujoco.MjModel.from_xml_path(
                str(Path(public_root) / saved.robot.asset.assetFileName)
            )
            self.state_fk = TorchMujocoFK(source_model, self.source_names).to(
                device
            )
            self.body_ids = self.state_fk.indices(self.body_names)
        self.reset()

    def reset(self):
        from holomotion.src.env.mjlab.components.observations import (
            AtomicObservationHistory,
        )

        self.teacher_history = AtomicObservationHistory(self.history_specs)

    def __call__(self, state, actions, step):
        import torch
        from holomotion.src.core.math.quaternion_wxyz import quat_multiply
        from holomotion.src.core.math.quaternion_wxyz import quat_rotate
        from holomotion.src.env.mjlab.components.state import RobotState

        tensor = lambda x: torch.as_tensor(
            x, device=self.device, dtype=torch.float32
        )[None]
        quat = quat_multiply(self.heading_inv[None], tensor(state.root_quat_w))
        root = quat_rotate(
            self.heading_inv[None], tensor(state.root_pos_w) - self.offset
        )
        linear = quat_rotate(
            self.heading_inv[None], tensor(state.root_lin_vel_w)
        )
        angular = quat_rotate(quat, tensor(state.root_ang_vel_b))
        joints = tensor(state.joint_pos)[:, self.official_to_source]
        velocity = tensor(state.joint_vel)[:, self.official_to_source]
        if self.actor_only:
            robot = RobotState(
                joints,
                velocity,
                root,
                quat,
                linear,
                angular,
                None,
                None,
                None,
                None,
                torch.zeros_like(root),
            )
        else:
            value = torch.cat(
                (root, quat, linear, angular, joints, velocity), -1
            )
            pos, rot, lin, ang = self.state_fk(value, return_velocities=True)
            robot = RobotState(
                joints,
                velocity,
                root,
                quat,
                linear,
                angular,
                pos[:, self.body_ids],
                rot[:, self.body_ids],
                lin[:, self.body_ids],
                ang[:, self.body_ids],
                torch.zeros_like(root),
            )
        if not 0 <= int(step) < len(self.command.arrays["ref_root_pos"]):
            raise RuntimeError(
                "Policy requested beyond the complete reference endpoint"
            )
        self.command.frame = int(step)
        if self.actor_only:
            return self.observation.snapshot(
                robot,
                tensor(actions),
                corruption_enabled=False,
                actor_only=True,
            )["atomic"]
        return self.observation.snapshot(
            robot, tensor(actions), corruption_enabled=False
        )["atomic"]

    def teacher_observation(self, atomic):
        return {"unified": self.teacher_history.append(atomic)}


def source_pd(saved):
    """Reuse the same named native position actuators and task action contract."""
    import numpy as np
    from holomotion.src.env.mjlab.components.actuators import (
        native_g1_actuator_parameters,
    )

    names = tuple(saved.robot.dof_names)
    kp = {}
    kd = {}
    for cfg in native_g1_actuator_parameters(names):
        for name in cfg["target_names_expr"]:
            kp[name] = float(cfg["stiffness"])
            kd[name] = float(cfg["damping"])
    default = [
        float(saved.robot.init_state.default_joint_angles[n]) for n in names
    ]
    scale = []
    for name in names:
        values = [
            float(v)
            for pattern, v in saved.robot.actuators.action_scale.items()
            if re.fullmatch(pattern, name)
        ]
        if len(values) != 1:
            raise ValueError("Action scale must match exactly once: " + name)
        scale.append(values[0])
    return dict(
        default=np.asarray(default),
        scale=np.asarray(scale),
        kp=np.asarray([kp[n] for n in names]),
        kd=np.asarray([kd[n] for n in names]),
    )


def mode_link_names(link_names, mode):
    from holomotion.src.data.rollout.windows import MODES

    if mode not in ("VR-3", "VR-5", "WholeBody-14") or len(link_names) != 14:
        raise ValueError(
            "Use the existing named command modes and full14 schema"
        )
    return [link_names[i] for i in MODES[mode]]


def validate_mlp_command_mask(bridge):
    import torch

    expected = bridge.atomic_observer.command.link_mask.to(
        bridge.last_commands.device
    )
    actual = bridge.last_commands[..., 126:140]
    if not torch.equal(actual, expected[:, None].expand_as(actual)):
        raise ValueError(
            "MLP actual command mask differs from requested native mode"
        )
    hidden = (expected == 0)[:, None, :, None].expand(
        1, bridge.contract.command_frames, 14, 9
    )
    values = bridge.last_commands[..., :126].reshape(
        1, bridge.contract.command_frames, 14, 9
    )
    if bool((values[hidden] != 0).any()):
        raise ValueError("Hidden MLP reference links leaked into command")
    active = [
        n
        for n, m in zip(bridge.contract.link_names, expected[0].tolist())
        if m
    ]
    return dict(
        active_link_names=active,
        active_link_count=len(active),
        hidden_reference_values_zero=True,
    )


def validate_teacher_command_mask(policy, mode, *, packed=False):
    import numpy as np
    from holomotion.src.data.rollout.windows import MODES

    a = policy.native.obs_builder.link_adapter
    names = list(a.link_names)
    active = mode_link_names(names, mode)
    expected = np.zeros(14, dtype=np.float32)
    expected[MODES[mode]] = 1
    raw = a.requested_mask.detach().cpu().numpy()
    if raw.shape != (1, 14) or not np.array_equal(raw[0], expected):
        raise ValueError(
            "Teacher native requested mask differs from selected named mode"
        )
    if policy.num_actions != 29 or len(policy.native.dof_names_onnx) != 29:
        raise ValueError("Sparse control must preserve all29 actuator targets")
    if packed:
        atomic = a.atomic
        if not np.array_equal(
            np.asarray(atomic["actor_link_link_mask"]).reshape(-1), expected
        ):
            raise ValueError(
                "Teacher packed command still uses another control mode"
            )
        for key in (
            "actor_link_target_pos",
            "actor_link_position_error",
            "actor_link_target_rot6d",
            "actor_link_rotation_error6d",
        ):
            if key in atomic:
                values = np.asarray(atomic[key]).reshape(
                    len(a.offsets), 14, -1
                )
                if not np.all(values[:, expected == 0, :] == 0):
                    raise ValueError(
                        "Hidden Teacher reference features leaked: " + key
                    )
    return dict(
        command_mode=mode,
        active_link_names=active,
        active_link_count=len(active),
        command_interface_links=14,
        actuators=29,
        hidden_reference_values_zero=bool(packed),
    )


def teacher_mode_factory(mode):
    from humantracker.eval.backends import holomotion_native

    if mode == "WholeBody-14":
        return holomotion_native._runtime_factory

    def factory(context, motion_path):
        import torch
        from humantracker.eval.backends.native_scene import validate_full14

        if context["policy"] is None:
            policy = holomotion_native.HoloMotionRuntime(
                context["args"], context["joint_names"]
            )
            validate_full14(
                context, policy
            )  # retain original schema/action/scene check before selecting sparse inputs
            context["policy"] = policy
        policy = context["policy"]
        policy.set_motion(motion_path)
        a = policy.native.obs_builder.link_adapter
        from holomotion.src.core.representation.link_observation.control_mask import resolve_control_links

        _, mask = resolve_control_links(
            a.link_names,
            mask_mode="custom",
            active_link_names=mode_link_names(a.link_names, mode),
        )
        a.requested_mask.copy_(
            torch.as_tensor(
                mask,
                dtype=a.requested_mask.dtype,
                device=a.requested_mask.device,
            )[None]
        )
        validate_teacher_command_mask(policy, mode)
        return policy

    return factory
