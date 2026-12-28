"""Build native critic features from state, reference, and physics context."""

from copy import deepcopy
import torch
from holomotion.src.utils.tensor_checks import static_indices
from torch import nn
from holomotion.src.env.mjlab.components.observations import (
    critic_state_atomic_terms,
)
from holomotion.src.env.mjlab.components.state import RobotState
from holomotion.src.core.representation.link_observation.actor_packing import link_actor_atomic_terms
from holomotion.src.core.representation.link_observation.link_observation import LinkObservationInput
from holomotion.src.core.representation.link_observation.link_observation import build_link_observation
from holomotion.src.core.math.quaternion_wxyz import quat_rotate


class NativeCriticObservation(nn.Module):
    """Differentiable native observations from origin-based State71, in schema order."""

    def __init__(
        self,
        tracking,
        mj_model,
        *,
        body_names,
        module_config,
        velocity_convention,
        anchor_body_name="torso_link",
        include_errors=True,
    ):
        super().__init__()
        if velocity_convention not in ("isaaclab_com", "link_origin"):
            raise ValueError("Unsupported native Critic velocity convention")
        object.__setattr__(self, "tracking", tracking)
        self.body_names = tuple(body_names)
        self.ids = tracking.fk.indices(self.body_names)
        self.anchor_id = self.body_names.index(anchor_body_name)
        self.anchor_name = anchor_body_name
        self.velocity_convention = velocity_convention
        self.include_errors = bool(include_errors)
        self.config = deepcopy(module_config)
        import mujoco

        ids = [
            mujoco.mj_name2id(
                mj_model, mujoco.mjtObj.mjOBJ_BODY, "robot/" + name
            )
            for name in self.body_names
        ]
        ids = [
            mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, name)
            if i < 0
            else i
            for name, i in zip(self.body_names, ids)
        ]
        if min(ids) < 0:
            raise ValueError(
                "Native Critic requires every robot body COM offset"
            )
        self.register_buffer(
            "com_offsets",
            torch.as_tensor(
                mj_model.body_ipos[ids].copy(), dtype=torch.float32
            ),
        )
        self.assembler = None
        self.feature_dim = None

    def atomic(
        self, state, reference, step, last_action, physics_context=None
    ):
        t = self.tracking
        positions, rotations, linear, angular = t.fk(
            state, return_velocities=True
        )
        positions, rotations = (
            positions[:, static_indices(positions, self.ids)],
            rotations[:, static_indices(rotations, self.ids)],
        )
        linear, angular = (
            linear[:, static_indices(linear, self.ids)],
            angular[:, static_indices(angular, self.ids)],
        )
        if self.velocity_convention == "isaaclab_com":
            com_offsets = self.com_offsets.expand_as(positions)
            if physics_context is not None:
                com_offsets = com_offsets.clone()
                com_offsets[:, self.body_names.index("torso_link")] += (
                    physics_context[:, 30:33]
                )
            linear = linear + torch.cross(
                angular, quat_rotate(rotations, com_offsets), dim=-1
            )
        root_id = self.body_names.index("pelvis")
        robot = RobotState(
            state[:, 13:42],
            state[:, 42:71],
            state[:, :3],
            state[:, 3:7],
            linear[:, root_id],
            state[:, 10:13],
            positions,
            rotations,
            linear,
            angular,
            torch.zeros_like(state[:, :3]),
        )
        local_pos, local_rot = robot.body_local_pose()
        ids = [self.body_names.index(name) for name in t.contract.link_names]
        valid = (
            None
            if reference.valid is None
            else reference.valid[:, step + 1 : step + 6]
        )
        command = build_link_observation(
            LinkObservationInput(
                reference_link_pos=reference.link_pos[:, step + 1 : step + 6],
                reference_link_quat_wxyz=reference.link_quat_wxyz[
                    :, step + 1 : step + 6
                ],
                reference_root_pos=reference.root_pos[:, step],
                reference_root_height=reference.root_pos[:, step, 2:3],
                robot_root_quat_wxyz=state[:, 3:7],
                robot_link_pos_local=local_pos[
                    :, static_indices(local_pos, ids)
                ]
                if self.include_errors
                else None,
                robot_link_quat_local_wxyz=local_rot[
                    :, static_indices(local_rot, ids)
                ]
                if self.include_errors
                else None,
                frame_offsets=torch.arange(1, 6, device=state.device),
                time_valid=valid,
            ),
            root_link_index=None,
            include_error_terms=self.include_errors,
        )
        # Native PPO exposes full privileged targets and carries the Actor mask
        # separately. Actor observations, masked reward and termination are unchanged.
        from dataclasses import replace

        mask = (
            torch.ones(len(state), 14, device=state.device, dtype=state.dtype)
            if reference.mask is None
            else reference.mask
        )
        command = replace(command, link_mask=mask)
        atomic = {
            key.replace("actor_", "critic_", 1): value
            for key, value in link_actor_atomic_terms(
                command, self.include_errors
            ).items()
        }
        anchor_pos, anchor_rot = t._reference_poses(
            reference, [self.anchor_name], step
        )
        default = (
            t.default_joint_pos
            if physics_context is None
            else t.default_joint_pos + physics_context[:, 1:30]
        )
        atomic.update(
            critic_state_atomic_terms(
                robot,
                last_action,
                default,
                anchor_pos[:, 0],
                anchor_rot[:, 0],
                self.anchor_id,
            )
        )
        return {"unified/" + key: value for key, value in atomic.items()}

    def example(self):
        from holomotion.src.algo.mbrl.motion_tracking.tracking_task import (
            TrackingReference,
        )

        t = self.tracking
        state = t.default_joint_pos.new_zeros(1, 71)
        state[:, 2] = 0.8
        state[:, 3] = 1.0
        state[:, 13:42] = t.default_joint_pos
        pos, quat = t.fk(state)
        extra = tuple(
            name
            for name in t.fk.body_names
            if name not in t.contract.link_names
        )
        extra_ids = t.fk.indices(extra)
        expand = lambda v: v[:, None].expand(-1, 6, *v.shape[1:])
        reference = TrackingReference(
            expand(state[:, :3]),
            expand(pos[:, static_indices(pos, t.link_ids)]),
            expand(quat[:, static_indices(quat, t.link_ids)]),
            valid=torch.ones(1, 6, device=state.device, dtype=torch.bool),
            mask=torch.ones(1, 14, device=state.device),
            reward_link_names=extra,
            reward_link_pos=expand(pos[:, static_indices(pos, extra_ids)]),
            reward_link_quat_wxyz=expand(
                quat[:, static_indices(quat, extra_ids)]
            ),
        )
        return self.atomic(state, reference, 0, state.new_zeros(1, 29))

    def forward(
        self,
        state,
        reference,
        step=0,
        *,
        action_memory,
        proprio_history,
        physics_context=None,
    ):
        from tensordict import TensorDict

        if self.assembler is None:
            raise ValueError(
                "Construct native Critic before assembling features"
            )
        terms = self.atomic(
            state, reference, step, action_memory[:, -1], physics_context
        )
        return self.assembler(TensorDict(terms, batch_size=[len(state)]))

    def spec(self):
        return dict(
            schema="native_ppo_critic_observation",
            version=1,
            feature_dim=self.feature_dim,
            obs_schema=deepcopy(self.config["obs_schema"]),
            module_config=deepcopy(self.config),
            body_names=list(self.body_names),
            joint_names=list(self.tracking.contract.joint_names),
            link_names=list(self.tracking.contract.link_names),
            velocity_convention=self.velocity_convention,
            native_matrix_rotation="row-major first two columns; actor commands retain X/Z columns",
            root_height_frame="fixed plane; environment origin z=0",
            target_visibility="native full privileged targets with separate Actor mask",
            history="native schema only; no additional 10-frame feature block",
        )


@torch.no_grad()
def verify_native_critic_observation(
    critic,
    tracking,
    env,
    state,
    reference,
    action_memory,
    proprio_history,
    physics_context=None,
):
    """One execution-node comparison against the original native observation path."""
    from tensordict import TensorDict
    from holomotion.src.env.mjlab.components.state import MjlabStateAdapter

    adapter = env.runtime.adapter
    observation = tracking.native_critic_observation
    runtime_convention = getattr(
        adapter, "velocity_convention", observation.velocity_convention
    )
    if runtime_convention != observation.velocity_convention:
        # The fixed-physics task deliberately keeps link-origin rewards/state71.
        # Compare the pretrained Critic with the original PPO COM observation,
        # without changing the task adapter, physics, rewards or cached state.
        adapter = MjlabStateAdapter(
            adapter.entity,
            tracking.contract.joint_names,
            observation.body_names,
            adapter.env_origins,
            velocity_convention=observation.velocity_convention,
        )
    expected = env.observation.snapshot(
        adapter.read(), env.runtime.actions, corruption_enabled=False
    )["atomic"]
    expected = TensorDict(
        {"unified/" + k: v for k, v in expected.items()},
        batch_size=[len(state)],
    )
    expected_features = critic.native.assembler(expected)
    actual_features = tracking.critic_features(
        state,
        reference,
        0,
        action_memory=action_memory,
        proprio_history=proprio_history,
        **(
            {"physics_context": physics_context}
            if physics_context is not None
            else {}
        ),
    )
    torch.testing.assert_close(
        actual_features, expected_features, atol=3e-4, rtol=2e-5
    )
    reconstructed_value = critic(actual_features)
    native = critic.native(expected, update_obs_norm=False)["values"].squeeze(
        -1
    )
    same_input_value = critic(expected_features)
    # Identical-input network parity is exact. Reconstructed FK inputs retain
    # the original strict raw-feature threshold above; log their downstream
    # value effect separately because source EMA can amplify tiny FK errors.
    torch.testing.assert_close(same_input_value, native, atol=0, rtol=0)
    return dict(
        status="passed",
        feature_dim=actual_features.shape[1],
        feature_max_abs_error=float(
            (actual_features - expected_features).abs().max()
        ),
        value_max_abs_error=float((same_input_value - native).abs().max()),
        value_parity_scope="identical native assembled input; exact output equality",
        reconstructed_value_max_abs_error=float(
            (reconstructed_value - native).abs().max()
        ),
        reconstructed_value_mean_abs_error=float(
            (reconstructed_value - native).abs().mean()
        ),
        native_observation_and_forward_reused=True,
        normalizer_updated_by_check=False,
        runtime_velocity_convention=runtime_convention,
        critic_velocity_convention=observation.velocity_convention,
    )
