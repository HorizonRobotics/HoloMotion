"""MBRL collection adapter for saved-native and masked tracking objectives.

Capture a consistent pre-reset state and optional contact labels, while
preserving the native step, reward, termination and reset ordering.
"""
from __future__ import annotations

import hashlib
import json

import torch

from holomotion.src.env.mjlab.motion_tracking import TrackingLifecycle
from holomotion.src.env.mjlab.components.rewards import tracking_reward_terms, _exp, _local_vectors
from holomotion.src.env.mjlab.components.state import name_indices
from holomotion.src.core.rewards.tracking import quaternion_angle_error_wxyz
from holomotion.src.core.representation.link_observation.link_observation import quat_apply_wxyz
from holomotion.src.core.representation.link_observation.link_observation import quat_conjugate_wxyz
from holomotion.src.core.representation.link_observation.link_observation import quat_multiply_wxyz

POINT_REWARDS = frozenset(("global_keybodylink_pos_tracking_l2_exp", "root_rel_keybodylink_pos_tracking_l2_exp",
    "root_rel_keybodylink_rot_tracking_l2_exp", "global_body_rotation_tracking_exp",
    "global_keybodylink_lin_vel_tracking_l2_exp", "global_keybodylink_ang_vel_tracking_l2_exp"))
SCALAR_REWARDS = frozenset(("root_pos_xy_tracking_exp", "root_pos_rel_z_tracking_exp", "anchor_height_tracking_exp",
    "root_lin_vel_tracking_rel_ratio_exp", "root_ang_vel_tracking_rel_ratio_exp"))
LOCAL_REWARD = "local_reward_point_body_pos_tracking_exp"


def control_weights(control_names, mask, requested, *, strict=True):
    if mask.ndim != 2 or mask.shape[1] != len(control_names):
        raise ValueError("Control mask must be [environments, Actor control links]")
    if not bool(torch.isfinite(mask).all() & ((mask == 0) | (mask == 1)).all()):
        raise ValueError("Control mask must contain finite binary values")
    missing = set(requested) - set(control_names)
    if strict and missing:
        raise ValueError("Point body has no exact Actor mask binding: " + str(sorted(missing)))
    lookup = {name: index for index, name in enumerate(control_names)}
    return torch.stack([mask[:, lookup[name]] if name in lookup else torch.zeros_like(mask[:, 0]) for name in requested], -1)


def masked_exp(error, weights, std):
    denominator = weights.sum(-1)
    selected = torch.where(weights > 0, error, torch.zeros_like(error))
    value = _exp((selected * weights).sum(-1) / denominator.clamp_min(1e-12), std)
    return torch.where(denominator > 0, value, torch.zeros_like(value))


def masked_tracking_reward_terms(robot, reference, *, control_names, control_mask, **kwargs):
    """Native mathematics with active-point means; regularizers are unchanged."""
    specs, body_names = kwargs["specs"], kwargs["body_names"]
    # Calculate regularizers once using their original native implementation.
    regular = {name: spec for name, spec in specs.items()
               if name not in POINT_REWARDS | SCALAR_REWARDS | {LOCAL_REWARD}}
    result = tracking_reward_terms(robot, reference, **{**kwargs, "specs": regular})
    mask = control_mask.to(robot.joint_pos)
    for name, spec in specs.items():
        if name.startswith("_") or float(spec.get("weight", 0)) == 0 or name in result:
            continue
        p, std = dict(spec.get("params", {})), spec.get("params", {}).get("std", 1.0)
        if name in POINT_REWARDS:
            names = tuple(p.get("keybody_names", p.get("body_names", body_names)))
            ids = name_indices(body_names, names, robot.joint_pos.device)
            weights = control_weights(control_names, mask, names)
            if name == "global_keybodylink_pos_tracking_l2_exp":
                error = (reference.body_pos_w[:, ids] - robot.body_pos_w[:, ids]).square().sum(-1)
            elif name == "root_rel_keybodylink_pos_tracking_l2_exp":
                actual = _local_vectors(robot.root_quat_wxyz[:, None], robot.body_pos_w[:, ids] - robot.root_pos_w[:, None])
                target = _local_vectors(reference.root_quat_wxyz[:, None], reference.body_pos_w[:, ids] - reference.root_pos_w[:, None])
                error = (actual - target).square().sum(-1)
            elif name == "root_rel_keybodylink_rot_tracking_l2_exp":
                actual = quat_multiply_wxyz(quat_conjugate_wxyz(robot.root_quat_wxyz)[:, None], robot.body_quat_wxyz[:, ids])
                target = quat_multiply_wxyz(quat_conjugate_wxyz(reference.root_quat_wxyz)[:, None], reference.body_quat_wxyz[:, ids])
                error = quaternion_angle_error_wxyz(target, actual).square()
            elif name == "global_body_rotation_tracking_exp":
                error = quaternion_angle_error_wxyz(reference.body_quat_wxyz[:, ids], robot.body_quat_wxyz[:, ids]).square()
            else:
                field = "body_lin_vel_w" if name == "global_keybodylink_lin_vel_tracking_l2_exp" else "body_ang_vel_w"
                error = (getattr(reference, field)[:, ids] - getattr(robot, field)[:, ids]).square().sum(-1)
            result[name] = masked_exp(error, weights, std)
        elif name == LOCAL_REWARD:
            names = tuple(p["reward_point_body"])
            ids = name_indices(body_names, names, robot.joint_pos.device)
            offsets = robot.joint_pos.new_tensor(p["reward_point_body_offset"])
            point_weights = robot.joint_pos.new_tensor(p.get("point_weights", [1.] * len(names)))
            if offsets.shape != (len(names), 3) or point_weights.shape != (len(names),) or not torch.isfinite(offsets).all() or not torch.isfinite(point_weights).all() or (point_weights < 0).any() or point_weights.sum() <= 0:
                raise ValueError("Local5 requires finite offsets and nonnegative positive-sum point weights")
            weights = control_weights(control_names, mask, names, strict=False) * point_weights
            actual = robot.body_pos_w[:, ids] + quat_apply_wxyz(robot.body_quat_wxyz[:, ids], offsets)
            target = reference.body_pos_w[:, ids] + quat_apply_wxyz(reference.body_quat_wxyz[:, ids], offsets)
            actual = _local_vectors(robot.root_quat_wxyz[:, None], actual - robot.root_pos_w[:, None])
            target = _local_vectors(reference.root_quat_wxyz[:, None], target - reference.root_pos_w[:, None])
            result[name] = masked_exp((actual - target).square().sum(-1), weights, std)
        elif name in SCALAR_REWARDS:
            selected = p.get("anchor_body_name", "pelvis") if name == "anchor_height_tracking_exp" else "pelvis"
            visible = control_weights(control_names, mask, [selected])[:, 0] > 0
            if name == "root_pos_xy_tracking_exp":
                error = (reference.root_pos_w[:, :2] - robot.root_pos_w[:, :2]).square().sum(-1)
            elif name == "root_pos_rel_z_tracking_exp":
                error = (reference.root_pos_w[:, 2] - robot.root_pos_w[:, 2]).square()
            elif name == "anchor_height_tracking_exp":
                index = name_indices(body_names, [selected], robot.joint_pos.device)[0]
                error = (reference.body_pos_w[:, index, 2] - robot.body_pos_w[:, index, 2]).square()
            else:
                field = "root_lin_vel_w" if name == "root_lin_vel_tracking_rel_ratio_exp" else "root_ang_vel_w"
                actual = _local_vectors(robot.root_quat_wxyz, getattr(robot, field))
                target = _local_vectors(reference.root_quat_wxyz, getattr(reference, field))
                error = ((actual - target).norm(dim=-1) / (target.norm(dim=-1) + p["eps"])).square()
            result[name] = torch.where(visible, _exp(error, std), torch.zeros_like(error))
        else:
            raise ValueError("Unsupported masked reward: " + name)
    return result




def capture_mbrl_primary_state71(runtime, robot):
    """Capture one consistent qpos/qvel instant before automatic reset.

    Merged forward scheduling deliberately leaves derived xpos/xquat/cvel one
    substep behind here. Only this replay snapshot reads primary buffers;
    the native reward, termination, refresh and reset ordering stay unchanged.
    """
    pose = runtime.adapter.root_link_pose_from_qpos()
    twist = runtime.adapter.root_link_velocity_from_qpos_qvel()
    return torch.cat((pose[:, :3] - robot.env_origins, pose[:, 3:7], twist,
                      robot.joint_pos, robot.joint_vel), -1).clone()


def active_reward_mask_coverage(specs, control_names):
    result = {}
    for name, spec in specs.items():
        if name.startswith("_") or float(spec.get("weight", 0)) == 0:
            continue
        params = spec.get("params", {})
        if name in POINT_REWARDS:
            rule = "masked_active_point_mean"
            bodies = list(params.get("keybody_names", params.get("body_names", control_names)))
        elif name == LOCAL_REWARD:
            rule, bodies = "masked_weighted_intersection_empty_zero", list(params["reward_point_body"])
        elif name in SCALAR_REWARDS:
            bodies = [params.get("anchor_body_name", "pelvis") if name == "anchor_height_tracking_exp" else "pelvis"]
            rule = "anchor_body_visible" if name == "anchor_height_tracking_exp" else "pelvis_visible"
        elif name in ("action_rate_l2", "joint_pos_limits", "undesired_contacts"):
            rule, bodies = "generic_regularizer_unchanged", []
        elif name == "is_alive":
            rule, bodies = "native_survival_from_masked_world_and_preserved_global_safety", []
        else:
            rule, bodies = "unsupported", []
        result[name] = dict(handling=rule, body_names=bodies, weight=float(spec["weight"]))
    return result


def configure_mbrl_control_points(cfg, control_names):
    """Configure the masked tracking objective with exact Actor names, never aliases."""
    from omegaconf import open_dict
    names = list(control_names)
    if len(names) != 14 or len(set(names)) != 14:
        raise ValueError("Masked tracking requires the source Actor's 14 unique links")
    with open_dict(cfg):
        for target in (cfg, cfg.env.config):
            rewards = target.get("rewards")
            if rewards is not None:
                for name in POINT_REWARDS:
                    if name in rewards and float(rewards[name].get("weight", 0)) != 0:
                        rewards[name].setdefault("params", {})["keybody_names"] = names
            terms = target.get("terminations")
            if terms is not None and "global_keybodylink_pos_far" in terms:
                terms.global_keybodylink_pos_far.params.keybody_names = names
    return dict(control_link_names=names, point_reward="active-point mean",
        local5="point_weights normalized over exact-name active intersection; empty intersection gives zero",
        world_termination="maximum position error over active points", mask_anchor_terminations=False,
        anchor_terminations="native height/tilt unchanged", regularizers="original full-body native semantics")


class MBRLTrackingLifecycle(TrackingLifecycle):
    """Instance adapter preserving the inherited step's refresh/reset ordering."""
    def __init__(self, original, control_names, *, objective='actor_masked', contact_prediction_enabled=False):
        if not isinstance(original, TrackingLifecycle) or hasattr(original, "reward_calculator"):
            raise ValueError("The mask adapter requires a native lifecycle without an existing reward hook")
        self.__dict__.update(original.__dict__)
        if objective not in ('actor_masked','saved_native'):
            raise ValueError('Unknown tracking objective')
        if type(contact_prediction_enabled) is not bool:
            raise ValueError('contact_prediction_enabled must be boolean')
        self.objective = objective
        self.contact_prediction_enabled = contact_prediction_enabled
        self.control_names = tuple(control_names)
        self.reward_calculator = self._calculate_rewards
        self.mask_anchor_terminations = False
        self.active_reward_mask_coverage = (active_reward_mask_coverage(self.reward_specs, self.control_names)
            if self.objective == 'actor_masked' else {name:dict(handling='unchanged_saved_native',
                weight=float(spec.get('weight',0))) for name,spec in self.reward_specs.items()})
        unsupported = [name for name, value in self.active_reward_mask_coverage.items() if value["handling"] == "unsupported"]
        if unsupported:
            raise ValueError("Unsupported active reward mask handling: " + str(unsupported))
        for name in self.control_names:
            if name not in self.body_names:
                raise ValueError("Actor control body missing from native robot: " + name)
        for name, spec in self.reward_specs.items():
            if self.objective == 'actor_masked' and name in POINT_REWARDS and float(spec.get("weight", 0)):
                requested = spec.get("params", {}).get("keybody_names", spec.get("params", {}).get("body_names", self.body_names))
                if set(requested) - set(self.control_names):
                    raise ValueError("Point reward has unbound control body: " + name)
        if self.objective == 'actor_masked' and self.world_position_body_ids is not None:
            requested = self.termination_specs["global_keybodylink_pos_far"]["params"]["keybody_names"]
            if set(requested) - set(self.control_names):
                raise ValueError("World-position termination has an unbound control body")

    def _calculate_rewards(self, robot, reference, **kwargs):
        contact_spec = self.reward_specs.get('undesired_contacts', {})
        if self.contact_prediction_enabled and float(contact_spec.get('weight', 0)):
            history = kwargs['contact_force_history']
            ids = kwargs['undesired_contact_ids']
            selected = history[:, :, ids]
            if not bool(torch.isfinite(selected).all()):
                raise FloatingPointError('Nonfinite native force history cannot supervise contact prediction')
            threshold = float(contact_spec.get('params', {}).get('threshold', 1.))
            self.last_contact_labels = (selected.norm(dim=-1).amax(dim=1) > threshold).to(robot.joint_pos).clone()
            self.contact_label_history_length = int(history.shape[1])
        # Called by the native lifecycle before terminal buffers are copied or reset.
        self.last_pre_reset_state71 = capture_mbrl_primary_state71(self.runtime, robot)
        if self.objective == 'saved_native':
            return tracking_reward_terms(robot, reference, **kwargs)
        return masked_tracking_reward_terms(robot, reference, control_names=self.control_names,
            control_mask=self.command.link_mask, **kwargs)

    def terminations(self, robot, reference):
        # Reuse native height/tilt, timeout, joint-velocity and their diagnostics.
        terminated, timeouts, values = super().terminations(robot, reference)
        if self.objective == 'saved_native':
            return terminated, timeouts, values
        if "global_keybodylink_pos_far" in values:
            positions = self.termination_body_positions(robot)
            spec = self.termination_specs["global_keybodylink_pos_far"]["params"]
            names = tuple(spec["keybody_names"])
            weights = control_weights(self.control_names, self.command.link_mask, names)
            error = (positions[:, self.world_position_body_ids] - reference.body_pos_w[:, self.world_position_body_ids]).norm(dim=-1)
            maximum = torch.where(weights > 0, error, torch.zeros_like(error)).amax(-1)
            values["global_keybodylink_pos_far"] = maximum > float(spec["threshold"])
            self.last_termination_inputs["masked_world_max_error"] = maximum
        terminated = torch.zeros_like(terminated)
        for name, value in values.items():
            if not self.termination_specs[name].get("time_out", False):
                terminated |= value
        return terminated, timeouts, values


def install_mbrl_tracking_lifecycle(env, control_names, *, objective='actor_masked', contact_prediction_enabled=False):
    env.lifecycle = MBRLTrackingLifecycle(env.lifecycle, control_names, objective=objective,
        contact_prediction_enabled=contact_prediction_enabled)
    # Historical receipt tag is retained for objective-hash compatibility.
    receipt = dict(adapter="SuperMimicMaskedLifecycle", control_link_names=list(control_names),
        reward_scaling="native weighted_reward multiplies policy_dt exactly once",
        mask_lookup="exact Actor body names; no pitch/roll alias", mask_anchor_terminations=False,
        point_reward="active-point mean", local5="weighted active intersection; empty=0",
        world_termination="active-point maximum", regularizers="unchanged native full-body terms",
        active_reward_handling=env.lifecycle.active_reward_mask_coverage)
    receipt['objective'] = objective
    receipt['contact_prediction_enabled'] = contact_prediction_enabled
    if objective == 'saved_native':
        receipt.update(point_reward='unchanged native full point definition',local5='unchanged native weighting',
            world_termination='unchanged native training condition; separate from evaluation SR',
            mask_lookup='Actor input masks do not redefine saved rewards or training termination')
    receipt["objective_sha256"] = hashlib.sha256(json.dumps(dict(reward_specs=env.lifecycle.reward_specs,
        termination_specs=env.lifecycle.termination_specs, semantics=receipt), sort_keys=True).encode()).hexdigest()
    return receipt
