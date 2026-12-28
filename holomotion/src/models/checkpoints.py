"""Construct actors and restore their strict checkpoint state."""
from __future__ import annotations
import hashlib
from pathlib import Path
from omegaconf import OmegaConf
from holomotion.src.models.layers.assembly import TensorDictAssembler
from holomotion.src.models.policies.ppo.factory import select_actor_wrapper_class
from holomotion.src.core.representation.link_observation.actor_packing import link_actor_layout


def file_sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def construct_checkpoint_actor(config, example):
    """Construct the saved actor without Isaac, critic or optimizer."""
    from holomotion.src.utils.import_targets import resolve_config_targets
    config = resolve_config_targets(config)
    algo = config.algo.config
    actor_cfg = OmegaConf.to_container(algo.module_dict.actor, resolve=True)
    # The actor wrapper is selected by the saved config.  This keeps parity
    # model-agnostic while preserving strict checkpoint loading.
    actor_wrapper_cls = select_actor_wrapper_class(actor_cfg)
    for key, default in [
        ("noise_std_type", "log"),
        ("min_sigma", 0.1),
        ("max_sigma", 1.5),
        ("fix_sigma", False),
    ]:
        actor_cfg[key] = algo.get(key, default)
    for key in [
        "aux_state_pred",
        "aux_router_command_recon",
        "aux_router_future_recon",
        "aux_router_switch_penalty",
        "moe_load_balance",
        "inactive_expert_margin_to_topk",
        "selected_expert_margin_to_unselected",
    ]:
        value = algo.get(key, {})
        actor_cfg[key] = (
            OmegaConf.to_container(value, resolve=True)
            if OmegaConf.is_config(value)
            else dict(value)
        )
    if actor_cfg["aux_router_command_recon"].get(
        "enabled", False
    ) or actor_cfg["aux_router_future_recon"].get("enabled", False):
        raise ValueError(
            "Additional reconstruction-head schemas need a dedicated "
            "parity adapter"
        )
    schema = actor_cfg["obs_schema"]
    link_config = config.get(
        "link_observation",
        {"link_names": list(range(14)), "frame_offsets": [1, 2]},
    )
    layout = link_actor_layout(link_config, schema)
    actor_cfg["input_dim_override"] = layout["actor_dim"]
    if bool(actor_cfg.get("use_future_cross_attn", False)):
        if "flattened_obs" not in schema or "flattened_obs_fut" not in schema:
            raise ValueError("ActorRef requires saved state and future observation schemas")
        state_dim = int(TensorDictAssembler(
            {"flattened_obs": schema["flattened_obs"]}, output_mode="flat"
        ).infer_output_dim(example))
        future = TensorDictAssembler(
            {"flattened_obs_fut": schema["flattened_obs_fut"]}, output_mode="seq"
        )
        actor_cfg.update(state_obs_dim=state_dim,
                         future_token_dim=int(future.infer_output_dim(example)),
                         future_seq_len=int(future.seq_len),
                         input_dim_override=state_dim)
    actor = actor_wrapper_cls(
        obs_schema=schema,
        module_config_dict=actor_cfg,
        num_actions=29,
        init_noise_std=float(algo.init_noise_std),
        obs_example=example,
    )
    if actor.flat_obs_dim != layout["actor_dim"]:
        raise ValueError(
            "Constructed actor dimensions disagree with saved schema"
        )
    return actor


def load_actor_strict(actor, actor_directory):
    """Strictly load actor and normalizer weights, never optimizer state."""
    from accelerate.utils import load_state_dict

    directory = Path(actor_directory).resolve(strict=True)
    path = next(
        (
            directory / name
            for name in ["model.safetensors", "pytorch_model.bin"]
            if (directory / name).is_file()
        ),
        None,
    )
    if path is None:
        raise FileNotFoundError(
            "Expected the current single-file Accelerate actor checkpoint"
        )
    state = load_state_dict(str(path))
    state = {
        key.removeprefix("_orig_mod."): value for key, value in state.items()
    }
    actor.load_state_dict(state, strict=True)
    if actor.obs_norm_enabled:
        required_normalizers = (
            ["state_obs_normalizer._mean", "future_obs_normalizer._mean"]
            if hasattr(actor, "state_obs_normalizer")
            else ["obs_normalizer._mean"]
        )
        missing = [key for key in required_normalizers if key not in state]
        if missing:
            raise ValueError(
                "Saved actor is missing enabled normalizer state: "
                + ", ".join(missing)
            )
    return {
        "actor_file": str(path),
        "actor_sha256": file_sha256(path),
        "strict_actor_state": True,
        "normalizer_restored": bool(actor.obs_norm_enabled),
    }
