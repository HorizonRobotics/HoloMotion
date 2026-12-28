"""Explicit Model-Based RL task overrides, applied after the saved task profile."""
from copy import deepcopy
import math


def apply_training_task_overrides(config, overrides):
    from omegaconf import OmegaConf, open_dict
    if not overrides:
        return dict(applied=False)
    allowed={"reference_mirror","remove_reward_terms","termination_thresholds",
             "rigid_body_material","foot_friction_priority","remove_termination_terms",
             "body_name_replacements","failure_next_frame"}
    if not isinstance(overrides,dict) or set(overrides)-allowed:
        raise ValueError("Unknown native training task override")
    cfg=OmegaConf.to_container(config,resolve=True) if OmegaConf.is_config(config) else deepcopy(config)
    targets=(cfg,cfg["env"]["config"])
    mirror=overrides.get("reference_mirror")
    if mirror is not None:
        p=mirror.get("probability")
        if (set(mirror)!={"enabled","probability"} or type(mirror["enabled"])is not bool
                or isinstance(p,bool) or not isinstance(p,(int,float)) or not math.isfinite(p) or not 0<=p<=1):
            raise ValueError("Invalid reference mirror configuration")
        for target in targets:target["robot"]["motion"]["reference_mirror"]=deepcopy(mirror)
    removed=overrides.get("remove_reward_terms",[])
    if len(set(removed))!=len(removed):
        raise ValueError("Duplicate removed reward term")
    removed_terminations = overrides.get("remove_termination_terms", [])
    if len(set(removed_terminations)) != len(removed_terminations) or 'time_out' in removed_terminations:
        raise ValueError("Termination removals must be unique and preserve episode timeout")
    replacements = overrides.get("body_name_replacements", {})
    if (not isinstance(replacements, dict) or
            any(not isinstance(k, str) or not k or not isinstance(v, str) or not v
                for k, v in replacements.items())):
        raise ValueError("Body name replacements must map nonempty body names")
    for target in targets:
        for name in removed_terminations:
            if name not in target["terminations"]:
                raise ValueError("Removed termination is absent: " + name)
            del target["terminations"][name]
        # Only task reward/termination points change; Actor and asset names stay fixed.
        groups = [target["rewards"], target["terminations"],
                  target.get("tracking_extensions", {}).get("rewards", {})]
        for group in groups:
            for term in group.values():
                if not isinstance(term, dict):
                    continue
                for key in ("keybody_names", "body_names"):
                    params = term.get("params", {})
                    if key in params:
                        params[key] = [replacements.get(n, n) for n in params[key]]
        for name in removed:
            if name not in target["rewards"]:
                raise ValueError("Removed reward is absent in saved native task: "+name)
            del target["rewards"][name]
        for name,value in overrides.get("termination_thresholds",{}).items():
            if name not in target["terminations"] or isinstance(value,bool) or not math.isfinite(value) or value<=0:
                raise ValueError("Invalid explicit termination threshold")
            target["terminations"][name]["params"]["threshold"]=value
        material=overrides.get("rigid_body_material")
        if material is not None:
            if material.get("mode")!="startup":
                raise ValueError("Material override requires native startup sampling")
            target["domain_rand"]["rigid_body_material"]=deepcopy(material)
    if "failure_next_frame" in overrides:
        enabled = overrides["failure_next_frame"]
        if type(enabled) is not bool:
            raise ValueError("failure_next_frame must be boolean")
        cfg.setdefault("mjlab", {}).setdefault("reference_tracking", {})["failure_next_frame"] = enabled
    if "foot_friction_priority" in overrides:
        priority=overrides["foot_friction_priority"]
        if type(priority)is not int or priority<0:
            raise ValueError("Foot friction priority must be a nonnegative integer")
        cfg.setdefault("mjlab",{})["foot_friction_priority"]=priority
    if OmegaConf.is_config(config):
        with open_dict(config):config.clear();config.merge_with(cfg)
    else:config.clear();config.update(cfg)
    return dict(applied=True,overrides=deepcopy(overrides))

def assert_training_core_coverage(tracking, reference, overrides=None):
    """Use the same explicit reward contract at startup and for real replay."""
    removed = set((overrides or {}).get("remove_reward_terms", ()))
    return tracking.assert_core_coverage(
        reference, excluded_required_terms=removed & tracking.native_core_rewards
    )
