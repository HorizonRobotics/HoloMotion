# Project HoloMotion
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Enabled Holo startup/interval DR on native mjlab model fields.

Adapted from isaaclab_components/isaaclab_domain_rand.py without engine imports.
Mass changes scale principal inertia as in Isaac Lab's default mass randomizer.
Material buckets retain dynamic friction as MuJoCo sliding friction. Separate
static friction and coefficient-of-restitution are backend differences, not
custom solver laws. No claim of PhysX contact equivalence is made.
"""

import re

import torch
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields


def uniform(shape, bounds, device):
    low, high = map(float, bounds)
    if not low <= high:
        raise ValueError("Reversed randomization bounds")
    return torch.rand(shape, device=device) * (high - low) + low


def selected_names(names, patterns):
    patterns = [patterns] if isinstance(patterns, str) else patterns
    result = [i for i, name in enumerate(names)
              if any(re.fullmatch(pattern, name) for pattern in patterns)]
    if not result:
        raise ValueError(f"DR selector matches no names: {patterns}")
    return result


@requires_model_fields("body_mass", "body_inertia", "body_ipos", "geom_friction",
                       "actuator_gainprm", "actuator_biasprm",
                       recompute=RecomputeLevel.set_const)
def _startup_fields():
    """Use mjlab's dependency declaration including derived per-world fields."""


class DomainRandomization:
    def __init__(self, runtime, config):
        self.runtime = runtime
        self.config = config
        self.device = runtime.device
        self.num_envs = runtime.num_envs
        self.applied = []
        self.push_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        supported = {"default_dof_pos_bias", "rigid_body_com", "randomize_mass", "wrist_load",
                     "rigid_body_material", "randomize_actuator_gains", "push_by_setting_velocity"}
        for name, term in config.items():
            if isinstance(term, dict) and "mode" in term and name not in supported:
                raise ValueError(f"Unmapped DR event: {name}")
        self._startup()
        push = config.get("push_by_setting_velocity")
        self.push = push
        if push:
            if push["mode"] != "interval":
                raise ValueError("Push requires interval mode")
            self.push_remaining = uniform((self.num_envs,), push["interval_range_s"], self.device)
            if (self.push_remaining <= 0).any():
                raise ValueError("Push interval must be positive")

    def _params(self, name):
        term = self.config.get(name)
        if term is None:
            return None
        if term["mode"] != "startup":
            raise ValueError(f"{name} requires startup mode")
        self.applied.append(name)
        return term["params"]

    def _randomize_mass(self, mass):
        """Apply the shared additive mass and proportional inertia randomizer."""
        rt = self.runtime
        local = selected_names(rt.robot.body_names, mass["body_names"])
        ids = rt.robot.indexing.body_ids[local].long()
        baseline = rt.sim.get_default_field("body_mass")[ids]
        if "mass_scale_range" in mass:
            names = tuple(rt.robot.body_names[i] for i in local)
            target = baseline[None] * uniform((self.num_envs, len(ids)), mass["mass_scale_range"], self.device)
            additive = [names.index(name) for name in mass.get("additive_body_names", [])]
            if additive:
                target[:, additive] = baseline[additive] + uniform((self.num_envs, len(additive)), mass["mass_range"], self.device)
            self.measured_mass_body_ids = ids
            self.measured_mass_body_names = names
        else:
            target = baseline[None] + uniform((self.num_envs, len(ids)), mass["mass_range"], self.device)
        if (target <= 0).any():
            raise ValueError("Randomized body mass must be positive")
        rt.sim.model.body_mass[:, ids] = target
        rt.sim.model.body_inertia[:, ids] = (
            rt.sim.get_default_field("body_inertia")[ids][None]
            * (target / baseline)[..., None])

    def _startup(self):
        rt = self.runtime
        wrist = self.config.get("wrist_load")
        wrist_enabled = bool(wrist and wrist.get("enabled", False))
        physical = wrist_enabled or any(self.config.get(n) for n in (
            "randomize_mass", "rigid_body_com", "rigid_body_material"))
        if physical or self.config.get("randomize_actuator_gains"):
            # Expanding derived constants is essential: otherwise recomputation
            # aliases worlds and silently destroys per-environment independence.
            rt.sim.expand_model_fields(_startup_fields.model_fields)
        mass = self._params("randomize_mass")
        if mass:
            self._randomize_mass(mass)
        wrist = self.config.get("wrist_load")
        if wrist and wrist.get("enabled", False):
            wrist_mass = self._params("wrist_load")
            if float(wrist_mass["mass_range"][0]) < 0:
                raise ValueError("Wrist load must use nonnegative additive mass (kg)")
            self._randomize_mass(wrist_mass)
        com = self._params("rigid_body_com")
        if com:
            local = selected_names(rt.robot.body_names, com["body_names"])
            ids = rt.robot.indexing.body_ids[local].long()
            target = rt.sim.get_default_field("body_ipos")[ids][None].expand(self.num_envs, -1, -1).clone()
            for i, axis in enumerate(("x", "y", "z")):
                target[..., i] += uniform(target.shape[:2], com["com_range"].get(axis, (0, 0)), self.device)
            rt.sim.model.body_ipos[:, ids] = target
        material = self._params("rigid_body_material")
        if material:
            local = selected_names(rt.robot.body_names, material["body_names"])
            body_ids = rt.robot.indexing.body_ids[local].long()
            geom_bodies = torch.as_tensor(rt.sim.mj_model.geom_bodyid, device=self.device)
            geom_ids = torch.where(torch.isin(geom_bodies, body_ids))[0]
            buckets = int(material["num_buckets"])
            if buckets < 1 or not len(geom_ids):
                raise ValueError("Material DR requires buckets and collision geoms")
            dynamic = uniform((buckets,), material["dynamic_friction_range"], self.device)
            choices = torch.randint(buckets, (self.num_envs, len(geom_ids)), device=self.device)
            shared_bodies = material.get("shared_friction_body_names", ())
            shared_geom_ids = None
            if shared_bodies:
                local_shared = selected_names(rt.robot.body_names, shared_bodies)
                shared_body_ids = rt.robot.indexing.body_ids[local_shared].long()
                columns = torch.where(torch.isin(geom_bodies[geom_ids], shared_body_ids))[0]
                if not len(columns):
                    raise ValueError("Shared friction selector matches no randomized geoms")
                if not torch.isin(shared_body_ids, geom_bodies[geom_ids[columns]]).all():
                    raise ValueError("Shared friction requires geoms for every selected body")
                # Reuse the first selected draw. No extra RNG draws, and all
                # non-foot draws plus subsequent DR streams stay unchanged.
                shared_choices = choices[:, columns[:1]].clone()
                choices[:, columns] = shared_choices.expand(-1, len(columns))
                shared_geom_ids = geom_ids[columns]
            rt.sim.model.geom_friction[:, geom_ids, 0] = dynamic[choices]
            if shared_geom_ids is not None:
                actual = rt.sim.model.geom_friction[:, shared_geom_ids, 0]
                spread = actual.amax(-1) - actual.amin(-1)
                if not torch.isfinite(actual).all() or (spread != 0).any():
                    raise RuntimeError("Shared foot friction did not reach the native model")
                self.shared_friction_receipt = {
                    "body_names": [rt.robot.body_names[i] for i in local_shared],
                    "geom_count": len(shared_geom_ids),
                    "independent_environments": self.num_envs,
                    "shared_within_environment": True,
                    "max_within_environment_spread": float(spread.max().cpu()),
                    "sampled_min": float(actual.min().cpu()),
                    "sampled_max": float(actual.max().cpu()),
                    "configured_range": list(material["dynamic_friction_range"]),
                    "num_buckets": buckets,
                    "nonselected_geoms_unchanged": True,
                    "extra_random_draws": 0,
                    "mode": "startup",
                }
            self.material_mapping = {
                "sliding_friction": "dynamic_friction_range", "num_buckets": buckets,
                "static_friction": "native contact model; no independent static coefficient",
                "restitution": "native solref/solimp; coefficient range not representable exactly"}
        bias = self._params("default_dof_pos_bias")
        if bias:
            if bias["operation"] != "add" or bias["distribution"] != "uniform":
                raise ValueError("Only composed additive uniform pose bias is supported")
            ids = selected_names(rt.robot.joint_names, bias["joint_names"])
            # Action defaults are in Holo order; translate native selected IDs.
            mask = torch.isin(rt.adapter.joint_ids, torch.tensor(ids, device=self.device))
            rt.default[:, mask] += uniform((self.num_envs, int(mask.sum())), bias["pos_distribution_params"], self.device)
        gains = self._params("randomize_actuator_gains")
        if gains:
            if gains["operation"] != "scale" or gains["distribution"] != "uniform":
                raise ValueError("Only composed uniform gain scaling is supported")
            if gains.get("body_names", ".*") != ".*":
                raise ValueError("Gain DR currently requires all Holo motor groups")
            for motor in rt.robot.actuators:
                shape = (self.num_envs, len(motor.target_names))
                kp = uniform(shape, gains["stiffness_distribution_params"], self.device)
                kd = uniform(shape, gains["damping_distribution_params"], self.device)
                ids = motor.ctrl_ids
                default_gain = rt.sim.get_default_field("actuator_gainprm")
                default_bias = rt.sim.get_default_field("actuator_biasprm")
                rt.sim.model.actuator_gainprm[:, ids, 0] = default_gain[ids, 0] * kp
                rt.sim.model.actuator_biasprm[:, ids, 1] = default_bias[ids, 1] * kp
                rt.sim.model.actuator_biasprm[:, ids, 2] = default_bias[ids, 2] * kd
        if physical:
            rt.sim.recompute_constants(RecomputeLevel.set_const)
            rt.sim.forward()

    def reset(self, env_ids):
        """Episode reset resamples selected timers; clip realignment does not."""
        if self.push is not None:
            self.push_remaining[env_ids] = uniform(
                (len(env_ids),), self.push["interval_range_s"], self.device)

    def advance(self, dt):
        """Interval events after reward/reset/command and before observation.

        Matches the baseline ManagerBasedRLEnv ordering. A kick affects the
        returned observation and the next action, not the preceding reward.
        """
        if self.push is None:
            return torch.empty(0, dtype=torch.long, device=self.device)
        self.push_remaining -= dt
        ids = torch.where(self.push_remaining <= 0)[0]
        if ids.numel():
            trace_before = self.runtime.trace_state_write('begin', ids)
            # Always read current primary state: reset/clip realignment or an
            # earlier event may have written qpos/qvel without a forward yet.
            velocity = self.runtime.adapter.root_velocity_from_qpos_qvel(ids)
            ranges = self.push["params"]["velocity_range"]
            offsets = torch.stack([uniform((len(ids),), ranges.get(axis, (0, 0)), self.device)
                                   for axis in ("x", "y", "z", "roll", "pitch", "yaw")], -1)
            self.runtime.adapter.write_root_velocity(velocity + offsets, ids)
            self.push_remaining[ids] = uniform((len(ids),), self.push["interval_range_s"], self.device)
            self.push_count[ids] += 1
            self.runtime.forward_schedule.request(velocity_only=True)
            self.runtime.trace_state_write('interval_push', ids, trace_before)
        return ids
