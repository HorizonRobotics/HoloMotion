"""Named differentiable tracking objectives and soft continuation weights.

Each term returns its original raw score. Weighting and time scaling are
applied once by the task, in the same sorted reward order as before.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING
import math
import torch
from holomotion.src.utils.tensor_checks import (
    require_tensor,
    static_indices,
    static_tensor,
)
from holomotion.src.core.math.quaternion_wxyz import quat_conjugate
from holomotion.src.core.math.quaternion_wxyz import quat_multiply
from holomotion.src.core.math.quaternion_wxyz import quat_rotate
from holomotion.src.core.math.quaternion_wxyz import unit_quaternion


if TYPE_CHECKING:
    from .tracking_task import DifferentiableTracking, TrackingReference


@dataclass
class RewardContext:
    task: DifferentiableTracking
    state: torch.Tensor
    reference: TrackingReference
    step: int
    names: list[str]
    actual_lin_all: torch.Tensor | None
    actual_ang_all: torch.Tensor | None
    actual: torch.Tensor
    actual_quat: torch.Tensor
    target: torch.Tensor
    target_quat: torch.Tensor
    root_quat: torch.Tensor
    ref_quat: torch.Tensor
    features: torch.Tensor
    action: torch.Tensor | None
    previous_action: torch.Tensor | None
    contact_probabilities: torch.Tensor | None


@dataclass
class RewardTerm:
    name: str
    params: dict
    std: float
    requested: list[str] | tuple[str, ...]
    ids: list[int]
    weights: torch.Tensor


def prepare_reward_context(
    task,
    state,
    reference,
    step,
    *,
    action=None,
    previous_action=None,
    contact_probabilities=None,
):
    actual_lin_all = actual_ang_all = None
    velocity_terms = task._active_reward_names() & {
        "global_keybodylink_lin_vel_tracking_l2_exp",
        "global_keybodylink_ang_vel_tracking_l2_exp",
    }
    if velocity_terms:
        (actual_all, actual_quat_all, actual_lin_all, actual_ang_all) = (
            task.fk(state, return_velocities=True)
        )
        poses = (
            actual_all,
            actual_quat_all,
            reference.link_pos[:, step],
            reference.link_quat_wxyz[:, step],
        )
    else:
        poses = task._poses(state, reference, step)
    (actual_all, actual_quat_all, target_main, target_quat_main) = poses
    actual = actual_all[:, static_indices(actual_all, task.link_ids)]
    actual_quat = actual_quat_all[
        :, static_indices(actual_quat_all, task.link_ids)
    ]
    names = list(task.contract.link_names)
    (target, target_quat) = (target_main, target_quat_main)
    if reference.reward_link_names:
        names += list(reference.reward_link_names)
        actual = torch.cat(
            (
                actual,
                actual_all[
                    :,
                    static_indices(
                        actual_all,
                        task.fk.indices(reference.reward_link_names),
                    ),
                ],
            ),
            1,
        )
        actual_quat = torch.cat(
            (
                actual_quat,
                actual_quat_all[
                    :,
                    static_indices(
                        actual_quat_all,
                        task.fk.indices(reference.reward_link_names),
                    ),
                ],
            ),
            1,
        )
        target = torch.cat((target, reference.reward_link_pos[:, step]), 1)
        target_quat = torch.cat(
            (target_quat, reference.reward_link_quat_wxyz[:, step]), 1
        )
    root_quat = state[:, 3:7]
    ref_quat = (
        static_tensor(target_main, [1.0, 0.0, 0.0, 0.0]).expand_as(root_quat)
        if task.root_index is None
        else target_quat_main[:, task.root_index]
    )
    features = task.termination_features(state, reference, step, poses=poses)
    return RewardContext(
        task=task,
        state=state,
        reference=reference,
        step=step,
        names=names,
        actual_lin_all=actual_lin_all,
        actual_ang_all=actual_ang_all,
        actual=actual,
        actual_quat=actual_quat,
        target=target,
        target_quat=target_quat,
        root_quat=root_quat,
        ref_quat=ref_quat,
        features=features,
        action=action,
        previous_action=previous_action,
        contact_probabilities=contact_probabilities,
    )


def compute_survival(task, features):
    """Height/tilt continuation weight used by imagined rollouts."""
    height_margin = (1 - features[:, 2]) * task.root_height_threshold
    tilt_margin = (1 - features[:, 1]) * task.tilt_threshold
    survival = torch.ones_like(height_margin)
    if task.height_termination_enabled:
        survival = survival * torch.sigmoid(height_margin / 0.02)
    if task.tilt_termination_enabled:
        survival = survival * torch.sigmoid(tilt_margin / 0.04)
    return survival


def link_velocity_tracking(ctx, term):
    field = (
        "link_lin_vel_world"
        if term.name == "global_keybodylink_lin_vel_tracking_l2_exp"
        else "link_ang_vel_world"
    )
    predicted = (
        ctx.actual_lin_all
        if field == "link_lin_vel_world"
        else ctx.actual_ang_all
    )
    expected = ctx.task._reference_velocity(
        ctx.reference, field, term.requested, ctx.step
    )
    (error, active) = ctx.task._masked_mean(
        (
            expected
            - predicted[
                :,
                static_indices(predicted, ctx.task.fk.indices(term.requested)),
            ]
        )
        .square()
        .sum(-1),
        term.weights,
    )
    return torch.where(
        active, torch.exp(-error / term.std**2), torch.zeros_like(error)
    )


def root_velocity_tracking(ctx, term):
    field = (
        "root_lin_vel_world"
        if term.name == "root_lin_vel_tracking_rel_ratio_exp"
        else "root_ang_vel_world"
    )
    predicted = (
        ctx.state[:, 7:10]
        if field == "root_lin_vel_world"
        else ctx.state[:, 10:13]
    )
    expected = ctx.task._reference_velocity(
        ctx.reference, field, ("pelvis",), ctx.step
    )[:, 0]
    predicted = quat_rotate(quat_conjugate(ctx.root_quat), predicted)
    expected = quat_rotate(quat_conjugate(ctx.ref_quat), expected)
    active = (
        ctx.task.control_point_weights(ctx.reference, ["pelvis"])[:, 0] > 0
    )
    error = (
        (predicted - expected).norm(dim=-1)
        / (expected.norm(dim=-1) + float(term.params["eps"]))
    ).square()
    return torch.where(
        active, torch.exp(-error / term.std**2), torch.zeros_like(error)
    )


def undesired_contacts(ctx, term):
    expected_shape = (ctx.state.shape[0], len(ctx.task.contact_body_names))
    if (
        not isinstance(ctx.contact_probabilities, torch.Tensor)
        or ctx.contact_probabilities.shape != expected_shape
    ):
        raise ValueError(
            "Native contact expected reward requires per-body probabilities "
            + str(expected_shape)
        )
    require_tensor(
        torch.isfinite(ctx.contact_probabilities).all(),
        "Contact probabilities must be finite in [0,1]",
    )
    require_tensor(
        (
            (ctx.contact_probabilities >= 0) & (ctx.contact_probabilities <= 1)
        ).all(),
        "Contact probabilities must be finite in [0,1]",
    )
    return ctx.contact_probabilities.sum(-1)


def joint_position_limits(ctx, term):
    return (
        (ctx.task.joint_limits[:, 0] - ctx.state[:, 13:42]).clamp_min(0)
        + (ctx.state[:, 13:42] - ctx.task.joint_limits[:, 1]).clamp_min(0)
    ).sum(-1)


def global_position_tracking(ctx, term):
    (error, active) = ctx.task._masked_mean(
        (
            ctx.target[:, static_indices(ctx.target, term.ids)]
            - ctx.actual[:, static_indices(ctx.actual, term.ids)]
        )
        .square()
        .sum(-1),
        term.weights,
    )
    return torch.where(
        active, torch.exp(-error / term.std**2), torch.zeros_like(error)
    )


def root_relative_position_tracking(ctx, term):
    local = quat_rotate(
        quat_conjugate(ctx.root_quat)[:, None].expand(-1, len(term.ids), -1),
        ctx.actual[:, static_indices(ctx.actual, term.ids)]
        - ctx.state[:, None, :3],
    )
    ref = quat_rotate(
        quat_conjugate(ctx.ref_quat)[:, None].expand(-1, len(term.ids), -1),
        ctx.target[:, static_indices(ctx.target, term.ids)]
        - ctx.reference.root_pos[:, ctx.step, None],
    )
    (error, active) = ctx.task._masked_mean(
        (ref - local).square().sum(-1), term.weights
    )
    return torch.where(
        active, torch.exp(-error / term.std**2), torch.zeros_like(error)
    )


def body_rotation_tracking(ctx, term):
    """Quaternion angle error; preserve the finite derivative at identity."""
    (qa, qt) = (
        ctx.actual_quat[:, static_indices(ctx.actual_quat, term.ids)],
        ctx.target_quat[:, static_indices(ctx.target_quat, term.ids)],
    )
    if term.name.startswith("root_rel"):
        qa = quat_multiply(quat_conjugate(ctx.root_quat)[:, None], qa)
        qt = quat_multiply(quat_conjugate(ctx.ref_quat)[:, None], qt)
    relative = unit_quaternion(quat_multiply(quat_conjugate(qt), qa))
    angle = 2 * torch.atan2(
        relative[..., 1:].square().sum(-1).clamp_min(1e-16).sqrt(),
        relative[..., 0].abs().clamp_min(1e-08),
    )
    (error, active) = ctx.task._masked_mean(angle.square(), term.weights)
    return torch.where(
        active, torch.exp(-error / term.std**2), torch.zeros_like(error)
    )


def root_xy_tracking(ctx, term):
    active = (
        ctx.task.control_point_weights(ctx.reference, ["pelvis"])[:, 0] > 0
    )
    error = (
        (ctx.reference.root_pos[:, ctx.step, :2] - ctx.state[:, :2])
        .square()
        .sum(-1)
    )
    return torch.where(
        active, torch.exp(-error / term.std**2), torch.zeros_like(error)
    )


def root_height_tracking(ctx, term):
    active = (
        ctx.task.control_point_weights(ctx.reference, ["pelvis"])[:, 0] > 0
    )
    error = (ctx.reference.root_pos[:, ctx.step, 2] - ctx.state[:, 2]).square()
    return torch.where(
        active, torch.exp(-error / term.std**2), torch.zeros_like(error)
    )


def anchor_height_tracking(ctx, term):
    index = ctx.names.index(term.params.get("anchor_body_name", "pelvis"))
    active = (
        ctx.task.control_point_weights(
            ctx.reference, [term.params.get("anchor_body_name", "pelvis")]
        )[:, 0]
        > 0
    )
    error = (ctx.target[:, index, 2] - ctx.actual[:, index, 2]).square()
    return torch.where(
        active, torch.exp(-error / term.std**2), torch.zeros_like(error)
    )


def local_point_tracking(ctx, term):
    ids = [ctx.names.index(body) for body in term.params["reward_point_body"]]
    offsets = static_tensor(ctx.state, term.params["reward_point_body_offset"])
    weights = static_tensor(
        ctx.state, term.params.get("point_weights", [1.0] * len(ids))
    )
    if offsets.shape != (len(ids), 3) or weights.shape != (len(ids),):
        raise ValueError("Local reward-point offsets/weights invalid")
    require_tensor(
        (weights >= 0).all() & (weights.sum() > 0),
        "Local reward-point offsets/weights invalid",
    )
    local = ctx.actual[:, static_indices(ctx.actual, ids)] + quat_rotate(
        ctx.actual_quat[:, static_indices(ctx.actual_quat, ids)],
        offsets.expand(ctx.state.shape[0], -1, -1),
    )
    ref = ctx.target[:, static_indices(ctx.target, ids)] + quat_rotate(
        ctx.target_quat[:, static_indices(ctx.target_quat, ids)],
        offsets.expand(ctx.state.shape[0], -1, -1),
    )
    local = quat_rotate(
        quat_conjugate(ctx.root_quat)[:, None].expand(-1, len(ids), -1),
        local - ctx.state[:, None, :3],
    )
    ref = quat_rotate(
        quat_conjugate(ctx.ref_quat)[:, None].expand(-1, len(ids), -1),
        ref - ctx.reference.root_pos[:, ctx.step, None],
    )
    weights = weights * ctx.task.control_point_weights(
        ctx.reference, term.params["reward_point_body"]
    )
    (error, active) = ctx.task._masked_mean(
        (local - ref).square().sum(-1), weights
    )
    return torch.where(
        active, torch.exp(-error / term.std**2), torch.zeros_like(error)
    )


def action_rate_penalty(ctx, term):
    if ctx.action is None or ctx.previous_action is None:
        raise ValueError(
            "Action-rate reward requires current and previous issued actions"
        )
    return (ctx.action - ctx.previous_action).square().sum(-1)


def alive_reward(ctx, term):
    return (~(ctx.features > 1).any(-1)).to(ctx.state)


REWARD_FUNCTIONS = {
    "global_keybodylink_lin_vel_tracking_l2_exp": link_velocity_tracking,
    "global_keybodylink_ang_vel_tracking_l2_exp": link_velocity_tracking,
    "root_lin_vel_tracking_rel_ratio_exp": root_velocity_tracking,
    "root_ang_vel_tracking_rel_ratio_exp": root_velocity_tracking,
    "undesired_contacts": undesired_contacts,
    "joint_pos_limits": joint_position_limits,
    "global_keybodylink_pos_tracking_l2_exp": global_position_tracking,
    "root_rel_keybodylink_pos_tracking_l2_exp": root_relative_position_tracking,
    "root_rel_keybodylink_rot_tracking_l2_exp": body_rotation_tracking,
    "global_body_rotation_tracking_exp": body_rotation_tracking,
    "root_pos_xy_tracking_exp": root_xy_tracking,
    "root_pos_rel_z_tracking_exp": root_height_tracking,
    "anchor_height_tracking_exp": anchor_height_tracking,
    "local_reward_point_body_pos_tracking_exp": local_point_tracking,
    "action_rate_l2": action_rate_penalty,
    "is_alive": alive_reward,
}


def compute_reward_terms(ctx, included):
    """Evaluate only enabled terms; keep masks and validation dynamic."""
    terms = {}
    for name in included:
        spec = ctx.task.reward_specs[name]
        params = spec.get("params", {})
        std = float(params.get("std", 1.0))
        if not math.isfinite(std) or std <= 0:
            raise ValueError(f"Invalid reward std: {name}")
        requested = params.get(
            "keybody_names",
            params.get("body_names", ctx.task.contract.link_names),
        )
        ids = [ctx.names.index(body) for body in requested]
        weights = ctx.task.control_point_weights(ctx.reference, requested)
        term = RewardTerm(name, params, std, requested, ids, weights)
        terms[name] = REWARD_FUNCTIONS[name](ctx, term)
    if not terms:
        raise ValueError("No supported differentiable reward terms configured")
    return terms
