"""Prepare MBRL collection settings and verify the constructed simulator.

The runner owns simulator lifetime and training order. This module owns task
configuration, randomization, tracking semantics, and their startup receipts.
"""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace


@dataclass
class CollectionSetup:
    config: object
    link_names: list
    mask_semantics: dict
    tracking_objective: str
    num_envs: int
    reference_count: int


def resolve_native_mesh_dir(mesh_dir):
    """Resolve saved relative mesh paths from the shipped Holo public root.

    The closed-loop launcher changes cwd to this root. This module entry keeps
    caller cwd intact and makes the same asset lookup explicit instead.
    """
    if not mesh_dir:
        return None
    path = Path(mesh_dir).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[5] / path
    return str(path.resolve())


def prepare_collection_config(saved, recipe, views, spec, *, rank, world,
                              rank_output, seed, write_json, mask_flags):
    """Compose the saved task and explicit run settings before construction."""
    from omegaconf import OmegaConf, open_dict
    from holomotion.src.algo.distillation.mjlab_rollout import make_environment_config
    from holomotion.src.algo.mbrl.collection.mjlab import restore_explicit_reference_sampling
    from holomotion.src.algo.mbrl.collection.physics_profile import apply_fixed_physics_profile

    dataset = recipe["dataset"]
    args = SimpleNamespace(split="train", num_envs=int(spec.get("num_envs", 256)),
        cache_clips=int(spec.get("cache_clips", 512)), max_reference_clips=int(spec.get("max_reference_clips", 0)))
    global_source_inventory = (bool(dataset.get("source_probabilities"))
        and dataset.get("sampling_strategy", "uniform") in {"uniform", "source_adaptive"})
    cfg, keys = make_environment_config(saved, recipe, views, args, rank, world, rank_output,
        reference_inventory="global" if global_source_inventory else "rank_shard")
    apply_fixed_physics_profile(cfg)
    from holomotion.src.algo.mbrl.collection.physics_profile import apply_collection_randomization
    restore_explicit_reference_sampling(cfg, dataset)
    from holomotion.src.algo.mbrl.collection.training_task_overrides import apply_training_task_overrides
    task_override_receipt = apply_training_task_overrides(cfg, spec.get('training_task_overrides'))
    write_json(rank_output / 'training_task_overrides.json', task_override_receipt)
    collection_dr = spec.get('collection_randomization')
    if collection_dr is not None and not spec.get('wm_collection_dynamics_adaptation', False):
        raise ValueError('Collection DR requires measured dynamics adaptation; unencoded PD/delay are rejected')
    collection_dr_config = apply_collection_randomization(cfg, collection_dr)
    write_json(rank_output / 'collection_randomization.json', collection_dr_config)
    from holomotion.src.data.reference.sampling.failure_guidance import configure_failure_guidance
    configure_failure_guidance(cfg, spec)
    if spec.get('observation_noise_source', 'none') == 'saved_native':
        from holomotion.src.algo.mbrl.collection.physics_profile import restore_saved_observation_noise
        restore_saved_observation_noise(cfg, saved)
    from holomotion.src.algo.mbrl.collection.native_tracking_adapter import configure_mbrl_control_points
    tracking_objective = spec.get('tracking_objective', 'actor_masked')
    if tracking_objective not in ('actor_masked', 'saved_native'):
        raise ValueError('tracking_objective must be actor_masked or saved_native')
    mask_semantics = (dict(objective='saved_native', configured_reward_body_points='unchanged saved native')
        if tracking_objective == 'saved_native' else
        configure_mbrl_control_points(cfg, tuple(cfg.link_observation.link_names)))
    mask_semantics.update(mask_flags)
    from holomotion.src.env.mjlab.components.sparse_goals import configure_native_spatial_modes
    configure_native_spatial_modes(cfg, spec.get("spatial_mode_weights"))
    links = list(cfg.link_observation.link_names)
    with open_dict(cfg):
        cfg.mjlab.mesh_dir = resolve_native_mesh_dir(cfg.mjlab.get("mesh_dir"))
        cfg.env.config.seed = seed
    OmegaConf.save(cfg, rank_output / "fixed_collection_task.yaml")
    return CollectionSetup(cfg, links, mask_semantics, tracking_objective,
                           args.num_envs, len(keys))


def configure_collection_runtime(env, setup, spec, *, rank, rank_output,
                                 output, write_json):
    """Install tracking readback and publish verified physical settings.

    The caller retains the environment and closes it if any check fails.
    """
    from holomotion.src.algo.mbrl.config import contact_prediction_requested
    from holomotion.src.algo.mbrl.collection.mjlab import configure_mbrl_task_state_readback
    from holomotion.src.algo.mbrl.collection.native_tracking_adapter import install_mbrl_tracking_lifecycle
    from holomotion.src.algo.mbrl.collection.physics_profile import (
        collection_randomization_receipt, fixed_physics_receipt,
    )

    cfg, mask_semantics = setup.config, setup.mask_semantics
    tracking_objective = setup.tracking_objective
    collection_dr = spec.get("collection_randomization")
    mask_semantics.update(install_mbrl_tracking_lifecycle(env, tuple(cfg.link_observation.link_names),
        objective=tracking_objective, contact_prediction_enabled=contact_prediction_requested(spec)))
    mask_semantics['task_state_readback']=configure_mbrl_task_state_readback(env.runtime,spec)
    write_json(rank_output / "masked_tracking_objective.json", mask_semantics)
    if collection_dr is not None:
        receipt = collection_randomization_receipt(cfg, env.runtime, collection_dr)
    elif spec.get('training_task_overrides', {}).get('rigid_body_material'):
        from holomotion.src.algo.mbrl.collection.physics_profile import shared_friction_training_receipt
        receipt = shared_friction_training_receipt(cfg, env.runtime)
    else:
        receipt = fixed_physics_receipt(cfg, env.runtime)
    write_json(rank_output / "fixed_physics_profile.json", receipt)
    if rank == 0:
        write_json(output / "fixed_physics_profile.json", receipt)
    return receipt
