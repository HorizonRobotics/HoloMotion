"""Shared fixed-plane physics profile for Model-Based RL collection and evaluation.

The native task consumes both the composed root and env.config. Resolve first,
then write both copies so interpolation aliases cannot retain randomization.
Actor/teacher weights are never accessed by this module.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

PROFILE_NAME = "supermimic_fixed_plane_g1_v1"


def _plain(config):
    from omegaconf import OmegaConf
    return OmegaConf.to_container(config, resolve=True) if OmegaConf.is_config(config) else deepcopy(config)


def _zeros(value):
    if isinstance(value, dict):
        return {key: _zeros(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_zeros(item) for item in value]
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return 0.0
    return value


def apply_fixed_physics_profile(config):
    """Apply in place and return a JSON receipt; retain G1 control/reward/termination."""
    from omegaconf import OmegaConf
    cfg = _plain(config)
    child = cfg.setdefault("env", {}).setdefault("config", {})
    root_dr = cfg.get("domain_rand", child.get("domain_rand", {}))
    axes = ("x", "y", "z", "roll", "pitch", "yaw")
    # Event entries are removed, rather than setting enabled=False: native DR
    # executes nonempty startup/interval mappings without checking that flag.
    dr = {"action_delay": {"enabled": False, "min_delay": 0, "max_delay": 0},
          "erfi": {"enabled": False},
          "motion_init_perturb": {
              "root_pose_perturb_range": {axis: [0.0, 0.0] for axis in axes},
              "root_vel_perturb_range": {axis: [0.0, 0.0] for axis in axes},
              "dof_pos_perturb_range": [0.0, 0.0],
              "dof_vel_perturb_range": [0.0, 0.0]},
          "obs_noise": _zeros(root_dr.get("obs_noise", {}))}
    terrain = deepcopy(cfg.get("terrain", child.get("terrain", {})))
    terrain.update(terrain_type="plane", random_spawn=False, random_spawn_margin=0.0)
    # Native runtime reads dynamic_friction even for plane terrain.
    if "dynamic_friction" not in terrain:
        raise ValueError("Saved task must explicitly supply fixed terrain dynamic_friction")
    for target in (cfg, child):
        target["domain_rand"] = deepcopy(dr)
        target["terrain"] = deepcopy(terrain)
        link = target.get("link_observation")
        if link is not None:
            link["proprio_noise"] = _zeros(link.get("proprio_noise", {}))
            link["command_noise"] = {"enabled": False}
        extensions = target.get("tracking_extensions")
        if extensions is not None:
            extensions["command_noise"] = {"enabled": False}
        motion = target.get("robot", {}).get("motion")
        if motion is not None:
            motion["sampling_strategy"] = "uniform"
            motion["failure_replay"] = {"enabled": False}
            if "source_adaptive" in motion:
                motion["source_adaptive"]["enabled"] = False
    # The B5 link-origin correction is part of the State71 contract.
    cfg.setdefault("mjlab", {})["velocity_convention"] = "link_origin"
    def disable_corruption(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "enable_corruption":
                    value[key] = False
                else:
                    disable_corruption(item)
        elif isinstance(value, list):
            for item in value:
                disable_corruption(item)
    disable_corruption(cfg)
    if OmegaConf.is_config(config):
        from omegaconf import open_dict
        with open_dict(config):
            config.clear()
            config.merge_with(cfg)
    else:
        config.clear()
        config.update(cfg)
    return fixed_physics_receipt(config)


def fixed_physics_receipt(config, runtime=None):
    """Describe effective physics and stable hashes, independent of rank/env count."""
    cfg = _plain(config)
    child = cfg.get("env", {}).get("config", {})
    if cfg.get("domain_rand") != child.get("domain_rand") or cfg.get("terrain") != child.get("terrain"):
        raise ValueError("Root/env.config fixed-physics settings disagree")
    dr = cfg["domain_rand"]
    if any(isinstance(term, dict) and "mode" in term for term in dr.values()):
        raise ValueError("Fixed physics still contains a startup/interval event")
    if dr["action_delay"].get("enabled") or dr["action_delay"].get("max_delay") != 0:
        raise ValueError("Fixed physics must disable all action delay")
    if cfg["terrain"].get("terrain_type") != "plane" or cfg["terrain"].get("random_spawn"):
        raise ValueError("Fixed physics requires a deterministic plane")
    link = cfg.get("link_observation", {})
    relevant = dict(profile=PROFILE_NAME, domain_rand=dr,
        terrain={key: cfg["terrain"].get(key) for key in
                 ("terrain_type", "dynamic_friction", "static_friction", "restitution", "random_spawn")},
        robot={key: cfg.get("robot", {}).get(key) for key in ("asset", "actuators", "init_state", "dof_names")},
        simulation=child.get("simulation"), normalization=child.get("normalization"),
        mujoco=cfg.get("mjlab", {}), rewards=cfg.get("rewards"), terminations=cfg.get("terminations"),
        proprio_noise=link.get("proprio_noise"), command_noise=link.get("command_noise"),
        extension_command_noise=child.get("tracking_extensions", {}).get("command_noise"),
        reference_sampling="AMASS-only uniform; S2 disabled")
    # Capacity, diagnostics and file paths do not affect physical parameters.
    relevant["mujoco"] = {key: value for key, value in relevant["mujoco"].items()
        if key in ("mujoco_solver", "velocity_convention", "simple_collision", "unitree_collision_excludes", "foot_friction_priority", "initialization_velocity_guard")}
    canonical = json.dumps(relevant, sort_keys=True, separators=(",", ":"), allow_nan=False)
    result = {"profile": PROFILE_NAME, "effective": relevant,
              "config_sha256": hashlib.sha256(canonical.encode()).hexdigest()}
    if runtime is not None:
        randomization = runtime.domain_randomization
        applied = [] if randomization is None else list(randomization.applied)
        if applied or (randomization is not None and randomization.push is not None):
            raise ValueError("Native runtime applied randomization under fixed physics")
        result.update(native_model_fields(runtime), native_dr_applied=applied,
                      context_dim=0, fixed_physics_asserted=True)
    return result


def restore_saved_observation_noise(config, saved):
    """Restore only the source task's sensor/command noise, not physical events."""
    from omegaconf import OmegaConf, open_dict
    source=_plain(saved);target=_plain(config)
    for data,original in [(target,source),(target['env']['config'],source['env']['config'])]:
        data.setdefault('domain_rand',{})['obs_noise']=deepcopy(original.get('domain_rand',{}).get('obs_noise',{}))
        for section,keys in [('link_observation',('proprio_noise','command_noise')),('tracking_extensions',('command_noise',))]:
            # An absent env.config section inherits the complete root section.
            # Creating a noise-only child would shadow masks/link names/schema.
            if section not in data:
                continue
            for key in keys:
                values=original.get(section,source.get(section,{}))
                if key in values:data.setdefault(section,{})[key]=deepcopy(values[key])
    if OmegaConf.is_config(config):
        with open_dict(config):config.clear();config.merge_with(target)
    else:config.clear();config.update(target)
    return dict(source='saved native observation settings',physical_events_modified=False,
        proprio_noise=target.get('link_observation',{}).get('proprio_noise'),
        command_noise=target.get('link_observation',{}).get('command_noise'))


def native_model_fields(runtime):
    import numpy as np
    digest=hashlib.sha256()
    for name in ("body_mass","body_inertia","body_ipos","body_iquat","geom_friction",
                 "geom_solref","geom_solimp","actuator_gainprm","actuator_biasprm",
                 "dof_damping","dof_frictionloss","jnt_stiffness"):
        digest.update(name.encode())
        digest.update(np.asarray(getattr(runtime.sim.mj_model,name)).tobytes())
    return dict(model_physics_sha256=digest.hexdigest(),
                policy_dt=float(runtime.policy_dt),action_clip=float(runtime.clip_actions))


def shared_friction_training_receipt(config, runtime):
    """Keep fixed-profile checks intact; admit only the explicit material event."""
    import torch
    cfg=_plain(config)
    material=cfg["domain_rand"].get("rigid_body_material")
    if (not material or material!=cfg["env"]["config"]["domain_rand"].get("rigid_body_material")
            or material.get("mode")!="startup"):
        raise ValueError("Shared friction training requires matching explicit native material configuration")
    clean=deepcopy(cfg)
    for target in (clean,clean["env"]["config"]):del target["domain_rand"]["rigid_body_material"]
    receipt=fixed_physics_receipt(clean)
    randomization=runtime.domain_randomization
    if set(randomization.applied)!={"rigid_body_material"} or randomization.push is not None:
        raise ValueError("Only the requested material randomization is admitted")
    shared=getattr(randomization,"shared_friction_receipt",None)
    if not shared or shared["max_within_environment_spread"]!=0:
        raise ValueError("Native shared foot friction readback is missing or invalid")
    from holomotion.src.algo.mbrl.collection.physics_context import bind_shared_foot_friction
    effective=bind_shared_foot_friction(runtime)
    receipt["profile"]="native_plane_shared_foot_material"
    receipt["effective"]["profile"]=receipt["profile"]
    receipt["effective"]["domain_rand"]=cfg["domain_rand"]
    canonical=json.dumps(receipt["effective"],sort_keys=True,separators=(",",":"),allow_nan=False)
    receipt["config_sha256"]=hashlib.sha256(canonical.encode()).hexdigest()
    friction=torch.as_tensor(runtime.sim.model.geom_friction).detach().cpu().contiguous().numpy()
    receipt.update(native_model_fields(runtime),native_dr_applied=list(randomization.applied),
                   context_dim=33,fixed_physics_asserted=False,shared_foot_friction=shared,
                   effective_foot_friction=effective,
                   sampled_geom_friction_sha256=hashlib.sha256(friction.tobytes()).hexdigest())
    return receipt


COLLECTION_EVENTS = {"rigid_body_com", "default_dof_pos_bias", "randomize_actuator_gains",
                     "push_by_setting_velocity"}


def apply_collection_randomization(config, options):
    """Opt-in collection dynamics only; retain policy, reward and reset contracts."""
    from omegaconf import OmegaConf, open_dict
    if options is None:
        return {"applied": False}
    required = {"events", "action_delay", "terrain"}
    optional = {"body_mass_randomization", "reset_perturbation"}
    if not isinstance(options, dict) or not required <= options.keys() <= required | optional:
        raise ValueError("Collection randomization needs explicit events, action_delay and terrain")
    for name in optional:
        setting = options.get(name, {"enabled": False})
        if not isinstance(setting, dict) or type(setting.get("enabled")) is not bool:
            raise ValueError("Invalid DR toggle: " + name)
    mass = options.get("body_mass_randomization", {"enabled": False})
    reset = options.get("reset_perturbation", {"enabled": False})
    events = options["events"]
    required_events = COLLECTION_EVENTS - {"push_by_setting_velocity"}
    if not isinstance(events, dict) or not required_events <= events.keys() <= COLLECTION_EVENTS:
        raise ValueError("Collection adaptation requires COM, zero and PD; push is optional")
    for name, event in events.items():
        mode = "interval" if name == "push_by_setting_velocity" else "startup"
        if event.get("mode") != mode or not isinstance(event.get("params"), dict):
            raise ValueError("Invalid collection event: " + name)
    if events["rigid_body_com"]["params"].get("body_names") not in ("torso_link", ["torso_link"]):
        raise ValueError("The measured collection context encodes torso COM only")
    delay = options["action_delay"]
    if (set(delay) != {"enabled", "min_delay", "max_delay"} or delay["enabled"] is not True
            or type(delay["min_delay"]) is not int or type(delay["max_delay"]) is not int
            or not 0 <= delay["min_delay"] <= delay["max_delay"]):
        raise ValueError("Invalid explicit physics-substep action delay")
    terrain = options["terrain"]
    if terrain.get("terrain_type") != "plane" or terrain.get("generator"):
        raise ValueError("Collection dynamics adaptation currently admits plane terrain only")
    cfg = _plain(config)
    for target in (cfg, cfg["env"]["config"]):
        target["domain_rand"].pop("push_by_setting_velocity", None)
        target["domain_rand"].update(deepcopy(events))
        target["domain_rand"].pop("randomize_mass", None)
        if mass["enabled"]:
            target["domain_rand"]["randomize_mass"] = {
                "mode": "startup", "params": {
                    "body_names": ".*",
                    "mass_scale_range": deepcopy(mass["mass_scale_range"]),
                    "additive_body_names": deepcopy(mass.get("additive_body_names", ["pelvis", "torso_link"] if "pelvis_torso_additive_kg" in mass else [])),
                    "mass_range": deepcopy(mass.get("pelvis_torso_additive_kg", [0.0, 0.0])),
                }}
        if reset["enabled"]:
            target["domain_rand"]["motion_init_perturb"] = deepcopy(reset["params"])
        target["domain_rand"]["action_delay"] = deepcopy(delay)
        target["terrain"] = deepcopy(terrain)
    if OmegaConf.is_config(config):
        with open_dict(config):
            config.clear(); config.merge_with(cfg)
    else:
        config.clear(); config.update(cfg)
    return {"applied": True, "events": sorted(events), "terrain": "plane",
            "terrain_curriculum": False, "action_delay_unit": "physics substep",
            "world_model_base_context_dimension": 122,
            "body_mass_randomization": mass["enabled"], "reset_perturbation": reset["enabled"],
            "external_kicks": "pre-kick target and dynamics sequence boundary"}


def collection_randomization_receipt(config, runtime, options):
    """Read actual sampled model fields; never label randomized dynamics fixed."""
    import numpy as np
    import torch
    cfg = _plain(config)
    if cfg["domain_rand"] != cfg["env"]["config"]["domain_rand"] or cfg["terrain"] != cfg["env"]["config"]["terrain"]:
        raise ValueError("Root/child randomized physics settings disagree")
    dr = runtime.domain_randomization
    expected = COLLECTION_EVENTS - {"push_by_setting_velocity"} | {"rigid_body_material"}
    if options.get("body_mass_randomization", {}).get("enabled", False):
        expected.add("randomize_mass")
    if set(dr.applied) != expected or dr.push != options["events"].get("push_by_setting_velocity"):
        raise ValueError("Actual randomized native events do not match the requested profile")
    if cfg["terrain"]["terrain_type"] != "plane" or int(runtime.sim.mj_model.nhfield) != 0:
        raise ValueError("Collection repair requires plane terrain without heightfields")
    shared = getattr(dr, "shared_friction_receipt", None)
    if not shared or shared["max_within_environment_spread"] != 0:
        raise ValueError("Shared foot friction readback is missing")
    from holomotion.src.algo.mbrl.collection.dynamics_context import measured_mass_names
    mass_body_names = measured_mass_names(runtime)
    if ("randomize_mass" in expected) != bool(mass_body_names):
        raise ValueError("Mass randomization and measured body coverage disagree")
    encoded_events = ["randomize_actuator_gains"]
    if mass_body_names:
        encoded_events.append("randomize_mass")
    runtime.mbrl_collection_randomization = {
        "encoded_events": encoded_events, "heightfield": False,
        "context_schema": "measured_collection_context122_v1"}
    from holomotion.src.algo.mbrl.collection.physics_context import bind_shared_foot_friction
    friction = bind_shared_foot_friction(runtime)
    from holomotion.src.algo.mbrl.collection.dynamics_context import MeasuredCollectionContext
    context_receipt = MeasuredCollectionContext(runtime).receipt()
    runtime.mbrl_collection_randomization["context_schema"] = context_receipt["schema"]
    def stats(value):
        value = torch.as_tensor(value).detach()
        if not torch.isfinite(value).all():
            raise ValueError("Nonfinite randomized native parameter")
        return {"min": float(value.min().cpu()), "max": float(value.max().cpu())}
    model = runtime.sim.model
    base = runtime.sim.get_default_field
    torso = int(runtime.robot.indexing.body_ids[list(runtime.robot.body_names).index("torso_link")])
    com = torch.as_tensor(model.body_ipos)[:, torso] - torch.as_tensor(base("body_ipos"))[torso]
    gain = torch.as_tensor(model.actuator_gainprm)[..., 0]
    gain_base = torch.as_tensor(base("actuator_gainprm"))[..., 0]
    active = gain_base != 0
    damping = torch.as_tensor(model.actuator_biasprm)[..., 2]
    damping_base = torch.as_tensor(base("actuator_biasprm"))[..., 2]
    damp_active = damping_base != 0
    relevant = {"profile": "native_collection_dr_flat_adapted_v2", "domain_rand": cfg["domain_rand"],
                "terrain": cfg["terrain"], "context_dim": context_receipt["dimension"],
                "context": context_receipt,
                "reference_sampling": "unchanged training configuration"}
    receipt = {"profile": relevant["profile"], "effective": relevant,
               "config_sha256": hashlib.sha256(json.dumps(relevant, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
               "native_dr_applied": list(dr.applied), "fixed_physics_asserted": False,
               "context_dim": context_receipt["dimension"], "shared_foot_friction": shared, "effective_foot_friction": friction,
               "default_offset_rad": stats(runtime.default-runtime.nominal_default),
               "torso_com_offset_m": {axis: stats(com[:, i]) for i, axis in enumerate(("x", "y", "z"))},
               "kp_multiplier": stats(gain[:, active]/gain_base[active]),
               "kd_multiplier": stats(damping[:, damp_active]/damping_base[damp_active]),
               "action_delay_physics_steps": stats(runtime.delay.lags),
               "push_interval_seconds": list(dr.push["interval_range_s"]) if dr.push else None,
               "push_velocity_ranges": dr.push["params"]["velocity_range"] if dr.push else None,
               "terrain_heightfields": int(runtime.sim.mj_model.nhfield), "terrain_curriculum": False}
    receipt.update(native_model_fields(runtime))
    return receipt
