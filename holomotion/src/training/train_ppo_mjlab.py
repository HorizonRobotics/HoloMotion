# Project HoloMotion
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""HoloMotion training entry with the MJLab physics backend.

Run under one external torchrun launcher. This entry never spawns ranks and
never invokes Unitree's launcher, Isaac Sim, or the frozen formal evaluator.
"""

import json
import os
import time
from pathlib import Path

import hydra
from omegaconf import OmegaConf, open_dict

from holomotion.src.utils.config import setup_hydra_resolvers
from holomotion.src.env.mjlab.distributed import validate_distributed_config








setup_hydra_resolvers()


@hydra.main(version_base="1.2", config_path="../../config",
            config_name="training/motion_tracking/ppo/mjlab")
def main(cfg):
    from holomotion.src.utils.import_targets import resolve_config_targets
    cfg = resolve_config_targets(cfg)
    native = cfg.get("mjlab", {})
    distributed_config = validate_distributed_config(native)
    dry_run = bool(native.get("dry_run", False))
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    run_id = os.environ.get("HOLOMOTION_RUN_ID")
    if not dry_run and (world != distributed_config["total_gpus"] or local_world != distributed_config["gpus_per_worker"]):
        raise ValueError("torchrun process counts must match total_gpus and gpus_per_worker")
    if not dry_run and (not 0 <= rank < world or int(os.environ.get('LOCAL_RANK', '-1')) != rank % distributed_config["gpus_per_worker"]
                       or int(os.environ.get('GROUP_RANK', '0')) != rank // distributed_config["gpus_per_worker"]):
        raise ValueError('Global rank, local CUDA rank and node rank disagree')
    if not dry_run and not run_id:
        raise ValueError("Set a common fresh HOLOMOTION_RUN_ID in the parent launcher")
    with open_dict(cfg):
        cfg.num_processes = distributed_config["total_gpus"]
        cfg.process_id = rank
        cfg.main_process = rank == 0
        if run_id:
            cfg.timestamp = run_id
    OmegaConf.resolve(cfg)
    log_dir = Path(cfg.experiment_dir).resolve()
    if dry_run:
        print(json.dumps({"kind": "config_distributed_only", "distributed_config": distributed_config,
            "entry": "holomotion.src.training.train_ppo_mjlab", "spawned_processes": 0,
            "num_envs_per_rank": int(cfg.num_envs), "output": str(log_dir),
            "source_count": len(cfg.robot.motion.source_sampling.probabilities),
            "mode_count": len(cfg.link_observation.mask.mode_candidates),
            "actor_type": cfg.algo.config.module_dict.actor.type,
            "aux_state_pred": bool(cfg.algo.config.aux_state_pred.enabled),
            "gpu_runtime_verified": False, "data_access_verified": False}))
        return
    startup_started = time.perf_counter()
    import torch
    from holomotion.src.algo.ppo.ppo_tf_mjlab import MjlabPPOTF
    from holomotion.src.deploy.export.mjlab import export_mjlab_checkpoint

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires intended GPU resources; CPU checks use the separate bounded smoke")
    if cfg.checkpoint is None and log_dir.exists() and any(log_dir.glob("model_*.pt")):
        raise FileExistsError("Fresh training cannot overwrite an existing checkpoint directory")
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f'startup_rank_{rank:04d}.json').write_text(json.dumps({
        'rank': rank, 'setup_complete': False}, indent=2) + '\n')
    if rank == 0:
        OmegaConf.save(cfg, log_dir / "composed_mjlab.yaml")
        (log_dir / "distributed_config.json").write_text(json.dumps(distributed_config, indent=2) + "\n")
    learner = MjlabPPOTF(env_config=OmegaConf.create({"composed": OmegaConf.to_container(cfg),
        "config": OmegaConf.to_container(cfg.env.config), "mesh_dir": native.get("mesh_dir")}),
        config=cfg.algo.config, log_dir=str(log_dir), export_callback=export_mjlab_checkpoint)
    if not dry_run:  # Save metadata after the learner has initialized.
        (log_dir / f'startup_rank_{rank:04d}.json').write_text(json.dumps({
            'rank': rank, 'local_rank': int(os.environ['LOCAL_RANK']),
            'setup_complete': True,
            'node_rank': int(os.environ.get('GROUP_RANK', '0')), 'world_size': world,
            'source_sha256': os.environ.get('HOLOMOTION_PACKAGE_SOURCE_SHA256'),
            'diagnostic_profile': str(native.get('diagnostic_profile', 'production')),
            'compilation': learner.compilation_audit(),
            'torch_peak_allocated_bytes_after_setup': torch.cuda.max_memory_allocated(learner.device),
            'torch_peak_reserved_bytes_after_setup': torch.cuda.max_memory_reserved(learner.device),
            'setup_wall_s': time.perf_counter() - startup_started,
            'num_envs_per_rank': int(cfg.num_envs), 'first_rollout_jit_included': False}, indent=2) + '\n')
    try:
        if cfg.checkpoint:
            learner.load(str(cfg.checkpoint))
        learner.learn()
    finally:
        learner.env.close()


if __name__ == "__main__":
    main()
