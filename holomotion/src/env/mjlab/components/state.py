"""Named, batched state contract for the mjlab training path.

Positions use metres, velocities use m/s and rad/s, and quaternions are WXYZ.
Read only after mjlab forward/step: its derived link poses are not updated by
write_root_state alone. Poses always use link origins. The explicit velocity
convention selects legacy link-origin or IsaacLab-compatible COM linear speed.
Angular velocities are world-frame for either convention.
"""

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from holomotion.src.core.representation.link_observation.link_observation import quat_apply_wxyz
from holomotion.src.core.representation.link_observation.link_observation import quat_conjugate_wxyz
from holomotion.src.core.representation.link_observation.link_observation import quat_multiply_wxyz


def name_indices(
    available: Sequence[str], requested: Sequence[str], device="cpu"
) -> torch.Tensor:
    """Resolve exact names, rejecting ambiguity and absent required elements."""
    available, requested = tuple(available), tuple(requested)
    if len(set(available)) != len(available):
        raise ValueError("Duplicate names in simulator entity")
    if len(set(requested)) != len(requested):
        raise ValueError("Duplicate names in requested contract")
    missing = set(requested) - set(available)
    if missing:
        raise ValueError(f"Required names absent from entity: {sorted(missing)}")
    lookup = {name: index for index, name in enumerate(available)}
    return torch.tensor(
        [lookup[name] for name in requested], dtype=torch.long, device=device
    )


@dataclass(frozen=True)
class RobotState:
    """Holo-order state; link poses and adapter-selected linear velocities.

    Reference states retain the original HDF5/FK velocity targets. In the
    isaaclab_com profile measured robot speeds match the original Isaac API;
    this deliberately preserves its reward targets rather than redesigning them.
    """

    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    root_pos_w: torch.Tensor
    root_quat_wxyz: torch.Tensor
    root_lin_vel_w: torch.Tensor
    root_ang_vel_w: torch.Tensor
    body_pos_w: torch.Tensor
    body_quat_wxyz: torch.Tensor
    body_lin_vel_w: torch.Tensor
    body_ang_vel_w: torch.Tensor
    env_origins: torch.Tensor

    @property
    def root_pos_env(self):
        return self.root_pos_w - self.env_origins

    @property
    def root_ang_vel_local(self):
        return quat_apply_wxyz(
            quat_conjugate_wxyz(self.root_quat_wxyz), self.root_ang_vel_w
        )

    @property
    def projected_gravity(self):
        gravity = torch.zeros_like(self.root_pos_w)
        gravity[..., 2] = -1.0
        return quat_apply_wxyz(
            quat_conjugate_wxyz(self.root_quat_wxyz), gravity
        )

    def body_local_pose(self):
        """Return link poses in the actual pelvis frame, with no COM offset."""
        inverse = quat_conjugate_wxyz(self.root_quat_wxyz)[:, None]
        return (
            quat_apply_wxyz(inverse, self.body_pos_w - self.root_pos_w[:, None]),
            quat_multiply_wxyz(inverse, self.body_quat_wxyz),
        )


class MjlabStateAdapter:
    """Map real mjlab EntityData by name without host copies in the step loop."""

    def __init__(self, entity: Any, joint_names, body_names, env_origins, *,
                 velocity_convention="link_origin"):
        self.entity = entity
        if velocity_convention not in ("link_origin", "isaaclab_com"):
            raise ValueError('Unknown linear velocity convention')
        self.velocity_convention = velocity_convention
        device = env_origins.device
        self.joint_ids = name_indices(entity.joint_names, joint_names, device)
        self.body_ids = name_indices(entity.body_names, body_names, device)
        if entity.body_names[0] != "pelvis":
            raise ValueError("Holo G1 root link must be pelvis")
        self.env_origins = env_origins

    def read(self) -> RobotState:
        data = self.entity.data
        use_com = self.velocity_convention == "isaaclab_com"
        return RobotState(
            joint_pos=data.joint_pos.index_select(1, self.joint_ids),
            joint_vel=data.joint_vel.index_select(1, self.joint_ids),
            root_pos_w=data.root_link_pos_w,
            root_quat_wxyz=data.root_link_quat_w,
            root_lin_vel_w=data.root_com_lin_vel_w if use_com else data.root_link_lin_vel_w,
            root_ang_vel_w=data.root_link_ang_vel_w,
            body_pos_w=data.body_link_pos_w.index_select(1, self.body_ids),
            body_quat_wxyz=data.body_link_quat_w.index_select(1, self.body_ids),
            body_lin_vel_w=(data.body_com_lin_vel_w if use_com else
                            data.body_link_lin_vel_w).index_select(1, self.body_ids),
            body_ang_vel_w=data.body_link_ang_vel_w.index_select(1, self.body_ids),
            env_origins=self.env_origins,
        )

    def root_link_pose_from_qpos(self, env_ids=None):
        """Current free-root xyz/WXYZ, including writes not yet forwarded."""
        data = self.entity.data
        qpos = getattr(data.data.qpos, '_tensor', data.data.qpos)
        if env_ids is not None:
            qpos = qpos.index_select(0, env_ids)
        return qpos.index_select(1, data.indexing.free_joint_q_adr)

    def root_link_velocity_from_qpos_qvel(self, env_ids=None):
        """Current free-root LINK twist, safe before any derived-state refresh.

        This is the inverse of real mjlab EntityData.write_root_velocity:
        qvel translation is world-frame; rotation is body-frame. It is NOT a
        COM twist and must not read stale cvel/subtree_com after a state write.
        """
        data = self.entity.data
        qpos = getattr(data.data.qpos, '_tensor', data.data.qpos)
        qvel = getattr(data.data.qvel, '_tensor', data.data.qvel)
        if env_ids is not None:
            qpos = qpos.index_select(0, env_ids)
            qvel = qvel.index_select(0, env_ids)
        quat = qpos.index_select(1, data.indexing.free_joint_q_adr[3:7])
        velocity = qvel.index_select(1, data.indexing.free_joint_v_adr)
        return torch.cat((velocity[:, :3], quat_apply_wxyz(quat, velocity[:, 3:])), dim=-1)

    def root_velocity_from_qpos_qvel(self, env_ids=None):
        """Current root twist in the configured convention, without derived reads.

        COM translation is v_link + omega_world cross R_link * COM_offset.
        Use the current qpos orientation and per-world randomized body_ipos,
        never xquat/xipos/cvel left over from before reset or a previous kick.
        """
        velocity = self.root_link_velocity_from_qpos_qvel(env_ids)
        if self.velocity_convention == "isaaclab_com":
            data = self.entity.data
            offset = data.model.body_ipos[:, data.indexing.root_body_id]
            if env_ids is not None:
                offset = offset.index_select(0, env_ids)
            quat = self.root_link_pose_from_qpos(env_ids)[:, 3:7]
            offset_w = quat_apply_wxyz(quat, offset)
            velocity[:, :3] += torch.cross(velocity[:, 3:], offset_w, dim=-1)
        return velocity

    def write_root_velocity(self, velocity, env_ids):
        """Write world twist at the selected point using current qpos orientation."""
        if self.velocity_convention == "isaaclab_com":
            self.entity.write_root_com_velocity_to_sim(velocity, env_ids=env_ids)
        else:
            self.entity.write_root_link_velocity_to_sim(velocity, env_ids=env_ids)

    def write_reset(self, root_state_env, joint_pos, joint_vel, env_ids):
        """Write selected rows, adding each selected environment origin once.

        root_state_env is [selected,13]: link xyz/WXYZ and world twist at the
        configured velocity point. The Isaac profile matches write_root_state:
        write link pose FIRST, then COM twist converted with that new pose.
        The caller resets managers/history and calls sim.forward afterwards.
        """
        root_state = root_state_env.clone()
        quat = root_state[:, 3:7]
        norm = quat.norm(dim=-1)
        if not torch.isfinite(quat).all() or (norm < 1e-6).any() or ((norm - 1).abs() > 1e-3).any():
            raise ValueError('Reset requires finite unit WXYZ quaternion; no silent component reorder or normalization')
        root_state[:, :3] += self.env_origins[env_ids]
        self.entity.write_root_link_pose_to_sim(root_state[:, :7], env_ids=env_ids)
        self.write_root_velocity(root_state[:, 7:], env_ids)
        self.entity.write_joint_state_to_sim(
            joint_pos, joint_vel, joint_ids=self.joint_ids, env_ids=env_ids
        )


def position_targets(actions, default_joint_pos, action_scale, clip_actions=100.0):
    """Holo action contract: clip normalized actions, scale, then add default."""
    if actions.ndim != 2 or actions.shape[-1] != 29:
        raise ValueError("Expected G1 actions [environments,29]")
    clipped = actions.clamp(-clip_actions, clip_actions)
    return clipped, default_joint_pos + action_scale * clipped
