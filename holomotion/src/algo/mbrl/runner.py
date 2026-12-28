"""Model-Based RL with MuJoCo/Warp replay.

CLI: holomotion.src.training.train_mbrl, under external torchrun. Only that process loads the
source EMA checkpoint. Development tests use synthetic states exclusively.
No NPZ episode scan, teacher inference, PPO, deployment or job submission.
"""
from __future__ import annotations
from holomotion.src.env.mjlab.task_config import environment_config_source, load_environment_config

from holomotion.src.algo.mbrl.policy.critic_normalization import fit_critic_normalizer
from holomotion.src.algo.mbrl.policy.native_critic_training import load_native_critic_checkpoint
from holomotion.src.algo.mbrl.policy.native_critic_training import update_native_critic_normalizer
from holomotion.src.algo.mbrl.world_model.normalization import fit_world_model_normalizers

from contextlib import nullcontext
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import time
import traceback

import torch

from holomotion.src.models.policies.flow.dit import validate_flow_steps
from holomotion.src.models.policies.flow.dit import verify_flow_sampling_readback
from holomotion.src.algo.mbrl.config import (
    build_mbrl_config,
    build_world_model_config,
    contact_prediction_requested,
    imagined_contact_mode_for_spec,
    resolve_run_spec,
    validate_masked_optimization_spec,
)
from holomotion.src.algo.mbrl.optimizers import (
    MBRLLearningRateSchedule,
    build_world_model_optimizer,
    validate_resume_schedule,
)
from holomotion.src.algo.mbrl.collection.mjlab import (
    NativeCollector,
    collection_steps_for_cycle,
    source_sampler_receipt,
)
from holomotion.src.algo.mbrl.collection.replay import GPUSequenceReplay
from holomotion.src.algo.mbrl.runtime.rollout_batching import (
    verify_rollout_batching, select_verified_rollout_execution,
)
from holomotion.src.algo.mbrl.checkpoints import (
    source_checkpoint_digest, save_actor, restore_learning_state, checkpoint_due,
)
from holomotion.src.algo.mbrl.world_model.training import (
    fit_world_model,
    validate_world_model_for_cycle,
    validation_spec_for_cycle,
)

# Legacy helper imports used by the outer launchers and existing consumers.
from holomotion.src.algo.mbrl.collection.mjlab import (
    CollectionActionNoise as CollectionActionNoise,
    collection_action_noise as collection_action_noise,
    collection_statistics_from_ppo as collection_statistics_from_ppo,
    real_state71 as real_state71,
)
from holomotion.src.env.mjlab.components.observation_snapshot import native_actor_inputs_from_snapshot
from holomotion.src.algo.mbrl.world_model.training import (
    _sequence_loss as _sequence_loss,
    validate_world_model as validate_world_model,
    world_model_validation_due as world_model_validation_due,
)
from holomotion.src.utils.runtime_inputs import require_new_output
from holomotion.src.utils.runtime_inputs import reserve_output
from holomotion.src.utils.runtime_inputs import verify_input_file
from holomotion.src.algo.mbrl.collection.training_task_overrides import assert_training_core_coverage
from holomotion.src.algo.mbrl.collection.setup import (
    prepare_collection_config, configure_collection_runtime,
)
from holomotion.src.models.world_model import DifferentiableWorldModel
from holomotion.src.algo.mbrl.world_model.input_diagnostics import WorldModelInputDiagnostics
from holomotion.src.algo.mbrl.runtime.reporting import (
    RuntimeReporter,
    build_metric_row as build_metric_row,
    compact_training_metrics,
)


def gpu_resource_metrics(device, *, enabled=False, cuda=None):
    """Read allocator/device counters only; never reset peaks, sync, or draw RNG.

    PyTorch high-water marks are since the last allocator peak reset, and are
    not whole-device peaks. mem_get_info is a current device-wide snapshot.
    """
    if not enabled:
        return None
    device = torch.device(device)
    if device.type != 'cuda':
        return dict(executed=False, reason='non_cuda_device', device=str(device))
    cuda = torch.cuda if cuda is None else cuda
    free, total = cuda.mem_get_info(device)
    return dict(executed=True, device=str(device), units='bytes',
        torch_allocated_bytes=int(cuda.memory_allocated(device)),
        torch_reserved_bytes=int(cuda.memory_reserved(device)),
        torch_peak_allocated_bytes=int(cuda.max_memory_allocated(device)),
        torch_peak_reserved_bytes=int(cuda.max_memory_reserved(device)),
        device_free_bytes=int(free), device_total_bytes=int(total),
        peak_scope='PyTorch allocator since last peak reset; not whole-device peak',
        peak_counters_reset=False, explicit_cuda_synchronize=False)


def resource_metrics_policy(spec):
    """At most one resource sample per Actor-report cycle, with a finite cap."""
    enabled = spec.get('resource_metrics_enabled', False)
    maximum = spec.get('resource_metrics_max_samples', 8)
    if type(enabled) is not bool or type(maximum) is not int or maximum < 0:
        raise ValueError('Resource metrics require a boolean enable flag and a nonnegative integer sample cap')
    return enabled, maximum


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def sample_actor_update(replay, batch_size, horizon, accumulation_steps=1):
    """Independent replay anchors per microbatch; the default draws only once."""
    if accumulation_steps == 1:
        return replay.sample(batch_size, horizon, actor=True)
    return tuple(replay.sample(batch_size, horizon, actor=True) for _ in range(accumulation_steps))


def imagined_actor_inputs_needed(config, budgets):
    """Pure native Critic calibration must not require survivor Actor anchors."""
    return config.critic_fit_source != 'native_replay' or any(int(value) > 0 for value in budgets)


def native_critic_update_kwargs(replay, trainer, spec):
    """Disabled default touches no RNG, pool, validation or sampler."""
    if trainer.config.critic_fit_source != 'native_replay':
        return {}
    count = spec.get('native_critic_batch_size', int(spec.get('actor_batch_size', 64))*trainer.config.actor_accumulation_steps)
    nstep = spec.get('native_critic_nstep', 64)
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in (count, nstep)):
        raise ValueError('Native Critic batch size and nstep must be positive integers')
    generator = getattr(replay, '_native_critic_generator', None)
    if generator is None:
        seed = int(spec.get('seed', 20261101))+int(os.environ.get('RANK', 0))*100003+1729
        generator = replay._native_critic_generator = torch.Generator(device=replay.device).manual_seed(seed)
    error, batch = None, None
    try:
        batch = replay.sample_native_critic(count, nstep, generator=generator)
    except ValueError as exc:
        error = exc
    ready = torch.tensor(int(error is None), device=replay.device, dtype=torch.int32)
    distributed = torch.distributed
    if distributed.is_available() and distributed.is_initialized():
        distributed.all_reduce(ready, op=distributed.ReduceOp.MIN)
    if not int(ready):
        raise ValueError('Native Critic unavailable on at least one rank in the latest collection') from error
    return dict(native_critic_batch=batch)


def history_snapshot_due(spec, cycle, total_cycles):
    every = spec.get("history_snapshot_every", 1)
    if type(every) is not int or every < 1:
        raise ValueError("history_snapshot_every must be a positive integer")
    return (cycle == 1 or cycle == total_cycles or cycle % every == 0
        or checkpoint_due(cycle, total_cycles, every=spec.get("checkpoint_every", 1)))


def progress_report_due(now, last, interval, *, force=False):
    if isinstance(interval, bool) or not isinstance(interval, (int, float)) or not math.isfinite(interval) or interval < 0:
        raise ValueError("progress_interval_seconds must be finite and nonnegative")
    return force or now-last >= interval


def world_model_input_observer(model, spec):
    enabled=spec.get('world_model_input_diagnostics',False)
    if type(enabled) is not bool:raise ValueError('world_model_input_diagnostics must be boolean')
    return WorldModelInputDiagnostics(model) if enabled else None


def report_world_model_inputs(observer, receipt, path, *, cycle, stage, update):
    summary=observer.report()
    receipt['imagination_reports'].append(dict(cycle=cycle,stage=stage,update=update,**summary))
    if len(receipt['imagination_reports'])>64:
        receipt['imagination_reports'].pop(0)
        receipt['imagination_reports_dropped']=receipt.get('imagination_reports_dropped',0)+1
    write_json(path,receipt)
    return summary


def flow_solver_configuration(spec, trainer, collector, *, require_sampled=False):
    """Read both actual call arguments and the completed production sampler."""
    requested = validate_flow_steps(spec.get('flow_steps', 8))
    training = validate_flow_steps(trainer.config.flow_steps)
    raw_collection = getattr(collector, 'flow_steps', None)
    if raw_collection is None and require_sampled:
        raise ValueError('Collector has no actual flow_steps readback')
    collection = requested if raw_collection is None else validate_flow_steps(raw_collection)
    if (requested, training, collection) != (requested, requested, requested):
        raise ValueError(f'Flow configuration mismatch: spec={requested}, trainer={training}, collector={collection}')
    actual = verify_flow_sampling_readback(getattr(collector, 'actor', None), collection, require=require_sampled)
    return dict(schema='flow_solver_configuration_v1', requested_steps=requested,
        trainer_steps=training, collector_steps=None if raw_collection is None else collection, actual_sampler=actual,
        sampled_and_verified=actual is not None, contains_network_weights=False)


def preflight_run(recipe, spec, output):
    """Check configured files and pins without starting CUDA or opening models."""
    from holomotion.src.algo.mbrl.policy.actor_initialization import (
        actor_initialization_mode,
    )

    _, spec = resolve_run_spec(recipe, spec)
    require_new_output(Path(output))
    mode = actor_initialization_mode(spec)
    dataset = recipe["dataset"]
    inputs = {"environment_config": environment_config_source(recipe)}
    for split in ("train", "val"):
        key = f"{split}_manifest"
        inputs[key] = verify_input_file(key, dataset[key],
            expected_sha256=dataset.get(f"{key}_sha256"))
    if mode == "checkpoint_ema":
        inputs["source_checkpoint"] = verify_input_file("source_checkpoint", spec["source_checkpoint"],
            expected_bytes=spec.get("source_checkpoint_bytes"), expected_sha256=spec.get("source_checkpoint_sha256"))
    if spec.get("critic_backend") == "native_ppo":
        inputs["critic_source_checkpoint"] = verify_input_file("critic_source_checkpoint", spec["critic_source_checkpoint"],
            expected_bytes=spec.get("critic_source_checkpoint_bytes"), expected_sha256=spec.get("critic_source_checkpoint_sha256"))
    if spec.get("resume_checkpoint"):
        inputs["resume_checkpoint"] = verify_input_file("resume_checkpoint", spec["resume_checkpoint"],
            expected_bytes=spec.get("resume_checkpoint_bytes"))
    return dict(status="preflight_passed", files=inputs, output=str(output),
        shards_verified=False, gpu_runtime_verified=False)


def run(recipe, spec, output):
    architecture, spec = resolve_run_spec(recipe, spec)
    from omegaconf import OmegaConf
    from holomotion.src.env.mjlab.motion_tracking import MjlabTrackingEnv
    from holomotion.src.utils.config import setup_hydra_resolvers
    from holomotion.src.data.rollout.reference_selection import prepare_source_views
    from holomotion.src.algo.distillation.trainer import load_student
    from holomotion.src.algo.mbrl.motion_tracking.tracking_task import DifferentiableTracking
    from holomotion.src.algo.mbrl.policy.trainer import MBRLTrainer

    setup_hydra_resolvers()
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        raise RuntimeError("Real native collection requires CUDA; use synthetic tests in development")
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    distributed = torch.distributed
    if int(spec.get("expected_world_size", world)) != world:
        raise ValueError("Model-Based RL GPU world size differs from expected_world_size")
    if world > 1 and not distributed.is_initialized():
        distributed.init_process_group("nccl")
    torch.set_num_threads(int(spec.get("cpu_threads", 1)))
    seed = int(spec.get("seed", 20261101))
    # Identical actor/WM/critic initialization across ranks, rank-local replay RNG follows later.
    torch.manual_seed(seed)
    output = Path(output)
    try:
        reserve_output(output, distributed=distributed, rank=rank, world=world)
    except BaseException:
        if world > 1 and distributed.is_initialized():
            distributed.destroy_process_group()
        raise
    rank_output = output / f"rank_{rank:04d}"
    rank_output.mkdir()
    write_json(rank_output / "resolved_optimization.json", spec)
    started = time.monotonic()
    deadline = started + float(spec.get("max_seconds", 12600))
    phase, env, actor_counter = "prepare_inputs", None, 0
    from holomotion.src.algo.mbrl.policy.actor_initialization import (
        actor_initialization_mode,
        initialize_scratch_actor,
    )
    initialization_mode = actor_initialization_mode(spec)
    source = None if initialization_mode == "scratch" else str(spec["source_checkpoint"])
    history = []
    recorder = RuntimeReporter(rank_output, output, rank,
        progress_interval=spec.get("progress_interval_seconds",0.),
        extra_diagnostics=spec.get("extra_diagnostics_enabled",False))
    current_cycle = 0
    progress_interval = spec.get("progress_interval_seconds", 0.)
    progress_report_due(0., 0., progress_interval)
    history_snapshot_due(spec, 1, int(spec.get("cycles", 1)))
    validation_spec_for_cycle(spec, 1, int(spec.get("cycles", 1)))
    progress_write_seconds = 0.
    resource_enabled, resource_maximum = resource_metrics_policy(spec)
    resource_cycles = set()

    def record_metrics(metric_stage, **values):
        metadata=dict(stage=metric_stage, rank=rank, cycle=current_cycle,
            actor_updates=actor_counter, seconds=time.monotonic()-started)
        recorder.record(metadata, values)

    def report(progress_stage, *, force=False, **values):
        nonlocal phase, progress_write_seconds
        phase=progress_stage
        metadata=dict(status="running", stage=progress_stage, rank=rank, world_size=world,
            seconds=time.monotonic()-started, actor_updates=actor_counter)
        if (resource_enabled and progress_stage == 'optimize_actor_critic'
                and current_cycle not in resource_cycles and len(resource_cycles) < resource_maximum):
            resources = gpu_resource_metrics(device, enabled=True)
            resource_cycles.add(current_cycle)
            record_metrics('gpu_resources', **resources)
            values['gpu_resources'] = resources
        recorder.progress(metadata, values, force=force)
        progress_write_seconds=recorder.progress_write_seconds

    try:
        kernel_probe = spec.get('moe_kernel_probe', False)
        if type(kernel_probe) is not bool:
            raise ValueError('moe_kernel_probe must be boolean')
        if kernel_probe:
            if architecture not in ('moe_flow', 'sparse_moe_flow'):
                raise ValueError('MoE kernel probe requires the MoE Actor')
            from holomotion.src.algo.mbrl.runtime.moe_kernel_probe import verify_grouped_mm
            report('moe_kernel_probe')
            write_json(rank_output / 'moe_kernel_probe.json', verify_grouped_mm(device))
        mask_flags = validate_masked_optimization_spec(spec)
        dataset = recipe["dataset"]
        saved, saved_file = load_environment_config(recipe)
        OmegaConf.resolve(saved)
        if dataset.get("source_probabilities"):
            from holomotion.src.data.rollout.reference_selection import dataset_source_probabilities
            # One global metadata view gives every rank identical window IDs and
            # adaptive identity; only sampling seeds and work differ by rank.
            shared_views = output / "reference_views"
            if rank == 0:
                views = prepare_source_views(dataset["train_manifest"], dataset["val_manifest"],
                    shared_views,
                    source_probabilities=dataset_source_probabilities(dataset, split="train"),
                    validation_source_probabilities=dataset_source_probabilities(dataset, split="val"))
            if world > 1:
                distributed.barrier()
            if rank != 0:
                views = json.loads((shared_views / "selection.json").read_text())
        else:
            if dataset["source_id"] != "baseline_amass":
                raise ValueError("An explicit source set is required for non-AMASS Model-Based RL references")
            views = prepare_source_views(dataset["train_manifest"], dataset["val_manifest"],
                rank_output / "reference_views", source_id="baseline_amass")
        for split in ("train", "val"):
            expected = recipe["dataset"].get(split + "_manifest_sha256")
            if expected and views["splits"][split]["input_manifest_sha256"] != expected:
                raise ValueError("Pinned original reference manifest changed")
        setup = prepare_collection_config(saved, recipe, views, spec,
            rank=rank, world=world, rank_output=rank_output, seed=seed,
            write_json=write_json, mask_flags=mask_flags)
        cfg, links, mask_semantics = setup.config, setup.link_names, setup.mask_semantics
        tracking_objective = setup.tracking_objective
        report("construct_native_environment", assigned_reference_clips=setup.reference_count,
               num_envs=setup.num_envs, resolved_mesh_dir=cfg.mjlab.get("mesh_dir"))
        env = MjlabTrackingEnv(cfg, device=str(device), rank=rank, world_size=world,
                               mesh_dir=cfg.mjlab.get("mesh_dir"))
        receipt = configure_collection_runtime(env, setup, spec, rank=rank,
            rank_output=rank_output, output=output, write_json=write_json)
        if initialization_mode == "scratch":
            report("initialize_scratch_actor")
            actor, initialization = initialize_scratch_actor(recipe, spec, device=device,
                joint_names=cfg.robot.dof_names, link_names=links)
            verified_source_sha256 = None
            write_json(rank_output / "initialization_receipt.json", initialization)
        else:
            report("load_source_ema", source_checkpoint=source)
            expected_bytes = spec.get("source_checkpoint_bytes")
            if expected_bytes is not None and Path(source).stat().st_size != int(expected_bytes):
                raise ValueError("Source checkpoint object size differs from pinned metadata")
            # This production call follows the CUDA guard; CPU tests use only
            # their own synthetic files. An unknown source can be attested once in
            # a short run, then pinned by expected SHA in the formal run.
            verified_source_sha256 = source_checkpoint_digest(source,
                expected=spec.get('source_checkpoint_sha256'),
                attest=spec.get('attest_source_checkpoint_sha256', False))
            actor, payload = load_student(source, device=str(device), use_ema=True)
            if int(payload["step"]) != int(spec["required_initial_step"]):
                raise ValueError("Source checkpoint step differs from the required initial step")
            initialization = dict(source_checkpoint=source, parent_training_step=int(payload["step"]),
                weight_source="ema_state_dict", normalizers_preserved=True, optimizer="new SuperMimic Adam",
                actor_lr=float(spec.get("actor_lr", 1e-5)), new_counter=0,
                source_checkpoint_bytes=Path(source).stat().st_size, source_checkpoint_sha256=verified_source_sha256)
            write_json(rank_output / "initialization_receipt.json", initialization)
            del payload
        sparse_actor = getattr(getattr(actor, "config", None), "architecture", None) == "sparse_moe_flow"
        checkpoint_prior = spec.get("checkpoint_prior_encoder", False)
        if type(checkpoint_prior) is not bool or (checkpoint_prior and not sparse_actor):
            raise ValueError("Prior recomputation requires a Sparse MoE Flow Actor")
        if sparse_actor:
            train_prior = spec["train_prior_encoder"]
            if type(train_prior) is not bool:
                raise ValueError("train_prior_encoder must be boolean")
            actor.posterior.requires_grad_(False)
            actor.prior.requires_grad_(train_prior)
            actor.prior.checkpoint_activations = checkpoint_prior
            write_json(rank_output / "sparse_actor_configuration.json", dict(
                prior_layers=actor.prior.transformer.num_layers, conditioning="prior",
                checkpoint_prior_encoder=checkpoint_prior, train_prior_encoder=train_prior,
                target_profile_probabilities=spec["sparse_target_profile_probabilities"]))
        checkpoint_embedding = spec.get('checkpoint_actor_obs_embed', False)
        if type(checkpoint_embedding) is not bool:
            raise ValueError('checkpoint_actor_obs_embed must be boolean')
        if checkpoint_embedding:
            from holomotion.src.models.policies.flow.moe_flow.actor import MoEFlowTracker
            if not isinstance(actor, MoEFlowTracker):
                raise ValueError('Input-embedding recomputation requires the MoE Flow Actor')
            if tuple(type(layer) for layer in actor.backbone.obs_embed) != (torch.nn.Linear, torch.nn.SiLU, torch.nn.Linear):
                raise ValueError('Input embedding must remain deterministic Linear/SiLU/Linear')
            actor.backbone.checkpoint_obs_embed = True
        reuse_router = spec.get('reuse_flow_router_encoding', False)
        if type(reuse_router) is not bool:
            raise ValueError('reuse_flow_router_encoding must be boolean')
        if reuse_router:
            from holomotion.src.models.policies.flow.moe_flow.actor import MoEFlowTracker
            if not isinstance(actor, MoEFlowTracker):
                raise ValueError('Flow router encoding reuse requires the MoE Flow Actor')
            actor.reuse_flow_router_encoding = True
        expert_backend = spec.get('expert_gemm_backend', 'torch')
        if expert_backend not in ('torch', 'cublas_fp32'):
            raise ValueError('Unknown expert GEMM backend')
        if expert_backend != 'torch':
            from holomotion.src.models.layers.ops.fp32_grouped_mm import configure_expert_backend
            write_json(rank_output / 'expert_gemm_backend.json', configure_expert_backend(actor, expert_backend))
        if tuple(actor.contract.joint_names) != tuple(cfg.robot.dof_names) or tuple(actor.contract.link_names) != tuple(links):
            raise ValueError("Source actor joint/link order differs from native tracking task")
        mask_semantics["verified_actor_contract"] = True
        mask_semantics["control_point_source"] = "actor_contract"
        write_json(rank_output / "masked_tracking_objective.json", mask_semantics)
        if abs(env.runtime.policy_dt - 1 / actor.contract.policy_hz) > 1e-8:
            raise ValueError("Native policy rate differs from source actor contract")
        tracking = DifferentiableTracking(env.runtime.sim.mj_model, actor.contract,
            (env.runtime.nominal_default[0] if spec.get('wm_collection_dynamics_adaptation', False) else env.runtime.default[0]),
            reward_specs=env.lifecycle.reward_specs, joint_limits=env.lifecycle.joint_limits,
            contact_body_names=tuple(env.lifecycle.body_names[int(i)] for i in env.lifecycle.contact_ids.tolist())
                if float(env.lifecycle.reward_specs.get('undesired_contacts', {}).get('weight', 0)) else (),
            termination_specs=env.lifecycle.termination_specs, mask_anchor_terminations=False, joint_names=tuple(cfg.robot.dof_names),
            critic_vector_frame=spec.get('critic_vector_frame', 'world'),
            imagined_contact_mode=imagined_contact_mode_for_spec(spec),
            reward_masking=tracking_objective != 'saved_native').to(device)
        if spec.get('observation_noise_source', 'none') == 'saved_native':
            tracking.configure_actor_observation_noise(OmegaConf.to_container(cfg.link_observation, resolve=True))
        native_critic = None
        if spec.get('critic_backend', 'independent') == 'native_ppo':
            from holomotion.src.algo.mbrl.motion_tracking.critic_observation import NativeCriticObservation
            from holomotion.src.models.critics.native import NativeCriticAdapter
            if tuple(actor.contract.link_names) != tuple(saved.link_observation.link_names):
                raise ValueError('Pretrained native Critic requires the exact saved link order')
            module_config = OmegaConf.to_container(saved.algo.config.module_dict.critic, resolve=True)
            native_observation = NativeCriticObservation(tracking, env.runtime.sim.mj_model,
                body_names=tuple(saved.robot.body_names), module_config=module_config,
                velocity_convention=str(saved.mjlab.velocity_convention),
                anchor_body_name=env.observation.body_names[env.observation.anchor_id],
                include_errors=bool(saved.link_observation.get('include_error_terms', True))).to(device)
            tracking.native_critic_observation = native_observation
            native_critic = NativeCriticAdapter(native_observation).to(device)
            critic_file = verify_input_file("critic_source_checkpoint", spec["critic_source_checkpoint"],
                expected_bytes=spec["critic_source_checkpoint_bytes"], expected_sha256=spec.get("critic_source_checkpoint_sha256"))
            path = Path(critic_file["path"])
            critic_initialization = load_native_critic_checkpoint(native_critic,path)
            critic_initialization.update(source_checkpoint=str(path), source_checkpoint_sha256=critic_file["verified_sha256"],
                actor_initialization_unchanged=True,
                feature_spec=tracking.critic_feature_spec(), optimizer='new Adam; source PPO optimizer not resumed')
            write_json(rank_output / 'critic_initialization.json', critic_initialization)
        elif spec.get('critic_backend', 'independent') != 'independent':
            raise ValueError('Unsupported Critic backend')
        from holomotion.src.algo.mbrl.collection.dynamics_context import measured_mass_names
        world_model = DifferentiableWorldModel(build_world_model_config(
            spec, contact_body_names=tracking.contact_body_names,
            simulation_decimation=env.runtime.decimation,
            collection_mass_body_names=measured_mass_names(env.runtime))).to(device)
        if spec.get('wm_collection_dynamics_adaptation', False):
            world_model.configure_collection_actuation(env.runtime.nominal_default[0], env.runtime.action_scale)
        if spec.get('fused_rotation_execution', False):
            from holomotion.src.algo.mbrl.runtime.rotation_execution import configure_rotation_execution
            write_json(rank_output / 'rotation_execution.json', configure_rotation_execution(world_model))
        wm_optimizer = build_world_model_optimizer(world_model, spec)
        trainer = MBRLTrainer(actor, world_model, tracking,
            config=build_mbrl_config(spec, clip_actions=env.runtime.clip_actions), critic=native_critic, distributed=distributed)
        if spec.get('optimizer_backend') == 'official_muon_adam':
            write_json(rank_output / 'optimizer_configuration.json', dict(
                actor=trainer.actor_optimizer.partition,
                critic=None if trainer.critic_optimizer is None else trainer.critic_optimizer.partition,
                world_model=wm_optimizer.partition))
            initialization['optimizer'] = 'new official Muon+Adam partition'
            write_json(rank_output / 'initialization_receipt.json', initialization)
        if sparse_actor:
            from holomotion.src.core.representation.sparse_goals import localization_noise_level
            trainer.sparse_localization_noise_m = localization_noise_level(spec["sparse_localization_noise_m"])
        from holomotion.src.utils.actor_ema import actor_ema_from_spec
        actor_ema = actor_ema_from_spec(actor, spec)
        if actor_ema is not None:
            write_json(rank_output / "actor_ema_configuration.json", actor_ema.metadata())
        continuation = None
        resume_path = spec.get('resume_checkpoint')
        if resume_path:
            report('restore_learning_state', checkpoint=resume_path)
            if spec.get('resume_checkpoint_bytes') is not None and Path(resume_path).stat().st_size != int(spec['resume_checkpoint_bytes']):
                raise ValueError('Continuation object size differs from pinned metadata')
            resume_payload = torch.load(resume_path, map_location=device, weights_only=False)
            continuation = restore_learning_state(resume_payload, actor, trainer, world_model, wm_optimizer,
                source=source, spec=spec, receipt=receipt)
            actor_counter = trainer.updates
            continuation['checkpoint'] = str(resume_path)
            write_json(rank_output / 'continuation_receipt.json', continuation)
            initialization.update(optimizer='restored SuperMimic Adam', new_counter=actor_counter,
                                  continuation=continuation, weight_source='continuation online Actor')
            write_json(rank_output / 'initialization_receipt.json', initialization)
            if actor_ema is not None:
                actor_ema.restore(resume_payload)
            elif resume_payload.get("actor_ema", {}).get("enabled"):
                raise ValueError("Model-Based RL continuation must retain its Actor EMA configuration")
            guidance = getattr(env.command, 'failure_guidance', None)
            if guidance is not None:
                if 'failure_guidance' not in resume_payload:
                    raise ValueError('Continuation failure guidance state is missing')
                guidance.load_state_dict(resume_payload['failure_guidance'])
            elif 'failure_guidance' in resume_payload:
                raise ValueError('Continuation must retain its failure guidance configuration')
            low_return_state = resume_payload.get('low_return_sampling')
            if bool(low_return_state) != bool(spec.get('low_return_sampling', {}).get('enabled', False)):
                raise ValueError('Continuation must retain its low-return sampling configuration')
            del resume_payload
        trainer.learning_rate_schedule = MBRLLearningRateSchedule.from_spec(
            spec, trainer.actor_optimizer, trainer.critic_optimizer, wm_optimizer)
        lr_schedule = trainer.learning_rate_schedule
        if lr_schedule is not None:
            write_json(rank_output / 'learning_rate_schedule.json',
                       lr_schedule.state_dict(trainer.updates))
            lr_schedule.apply(trainer.updates)
        profile_updates = spec.get('profile_updates', 0)
        if type(profile_updates) is not int or profile_updates < 0:
            raise ValueError('profile_updates must be a nonnegative integer')
        trainer.profile_updates = trainer.updates + profile_updates
        defer_checks = spec.get('defer_rollout_tensor_checks', False)
        if type(defer_checks) is not bool:
            raise ValueError('defer_rollout_tensor_checks must be boolean')
        trainer.defer_rollout_tensor_checks = defer_checks
        for flag in ('verify_cuda_graph_rollout', 'enable_cuda_graph_rollout'):
            if type(spec.get(flag, False)) is not bool:
                raise ValueError(flag + ' must be boolean')
        if spec.get('enable_cuda_graph_rollout', False) and spec.get('verify_cuda_graph_rollout') is not True:
            raise ValueError('CUDA graph execution requires its full accumulated GPU gate')
        auto_select_execution = spec.get('auto_select_rollout_execution', False)
        if type(auto_select_execution) is not bool:
            raise ValueError('auto_select_rollout_execution must be boolean')
        if auto_select_execution and spec.get('verify_batched_rollout_values') is not True:
            raise ValueError('Automatic execution selection requires the numerical probe')
        if auto_select_execution and int(spec.get('critic_warmup_updates', 0)) != 0:
            raise ValueError('Select execution before any Critic-only warmup updates')
        execution_selection = None
        normalizer_diagnostics = spec.get("critic_normalizer_diagnostics", False)
        if type(normalizer_diagnostics) is not bool:
            raise ValueError("critic_normalizer_diagnostics must be boolean")
        if normalizer_diagnostics and (trainer.critic is None or trainer.config.critic_input_normalization != "replay_frozen"):
            raise ValueError("Critic normalizer diagnostics require enabled replay_frozen Critic")
        input_observer=world_model_input_observer(world_model,spec)
        input_receipt=None
        if world > 1:
            for tensor in world_model.state_dict().values():
                distributed.broadcast(tensor, src=0)
        reward_names = tuple(tracking.required_reference_link_names())
        per_rank = math.ceil(int(spec.get("collect_transitions", 100000)) / world)
        cycles = int(spec.get("cycles", 3))
        if cycles < 1:
            raise ValueError("At least one fresh real-physics cycle is required")
        capacity = math.ceil(int(spec.get("replay_capacity_transitions_per_rank", per_rank * cycles)) / env.num_envs)
        replay = GPUSequenceReplay(max(capacity, int(spec.get("wm_horizon", 4)) + 2), env.num_envs, device, reward_names,
            world_model.config.contact_body_names,
            actor_anchor_sampling=spec.get("actor_anchor_sampling", "survivor_window"),
            reference_storage=spec.get("replay_reference_storage", "dense"),
            proprio_storage=spec.get("replay_proprio_storage", "dense"))
        if (replay.reference_store is not None or replay.proprio_storage == "indexed_frames") and spec.get("archive_replay", False):
            raise ValueError("Indexed replay requires archive_replay=false")
        collector = NativeCollector(env, actor if actor_ema is None else actor_ema.model, tracking, replay, spec, report)
        low_return_sampler = collector.low_return_sampler
        if low_return_sampler is not None:
            if resume_path:
                low_return_sampler.load_state_dict(low_return_state)
            write_json(rank_output / 'low_return_sampling_configuration.json', low_return_sampler.receipt())
        failure_guidance = getattr(env.command, 'failure_guidance', None)
        if failure_guidance is not None:
            write_json(rank_output / 'failure_guidance_configuration.json', failure_guidance.receipt())
        sampler_diagnostics = spec.get('source_sampler_diagnostics_enabled', False)
        if type(sampler_diagnostics) is not bool:
            raise ValueError('source_sampler_diagnostics_enabled must be boolean')
        if sampler_diagnostics:
            if not env.cache.adaptive_sampling_enabled:
                raise ValueError('Adaptive diagnostics require actual adaptive sampling')
            def report_source_sampler():
                receipt = source_sampler_receipt(env.cache, motion_config=cfg.robot.motion)
                write_json(rank_output / 'source_sampling_latest.json', receipt)
                first = rank_output / 'source_sampling_first_update.json'
                if receipt['version'] > 0 and not first.exists():
                    write_json(first, receipt)
                record_metrics('source_sampler', **receipt)
            collector.source_sampler_report = report_source_sampler
            write_json(rank_output / 'source_sampling_initial.json', source_sampler_receipt(env.cache, motion_config=cfg.robot.motion))
        if collector.physics_context is not None:
            write_json(rank_output / 'physics_context.json', collector.physics_context.receipt())
        if native_critic is not None:
            collector.native_critic = native_critic
            collector.native_critic_parity_path = rank_output / "native_critic_parity.json"
        write_json(rank_output / 'flow_solver_configuration.json', flow_solver_configuration(spec, trainer, collector))
        prediction_enabled = contact_prediction_requested(spec)
        expected_alignment = ('native14_exact_contact_expected' if prediction_enabled
                              else 'native14_contact_omitted')
        alignment = spec.get('reward_alignment', expected_alignment)
        if alignment != expected_alignment:
            raise ValueError('Configured reward_alignment disagrees with imagined contact mode: ' + expected_alignment)
        reward_coverage = assert_training_core_coverage(
            tracking, collector.reference(), spec.get('training_task_overrides'))
        intentional = set(reward_coverage['intentional_imagined_omissions'])
        if intentional - ({'undesired_contacts'} if not prediction_enabled else set()):
            raise ValueError('Unexpected intentional imagined reward omission')
        unexpected = set(reward_coverage['omitted']) - intentional
        if unexpected:
            raise ValueError('Native reward coverage rejected unapproved omitted terms: ' + str(sorted(unexpected)))
        if prediction_enabled and tracking.contact_body_names and world_model.config.contact_body_names != tracking.contact_body_names:
            raise ValueError('Native/contact-head body mapping mismatch')
        reward_coverage['contact_prediction_enabled'] = prediction_enabled
        reward_coverage['contact_supervision'] = dict(enabled=prediction_enabled,
            labels_collected=prediction_enabled and bool(world_model.config.contact_body_names))
        if prediction_enabled and world_model.contact_head is not None:
            reward_coverage['contact_supervision'].update(
                body_names=list(tracking.contact_body_names),
                history_length=int(env.runtime.contact_force_history(env.lifecycle.body_names).shape[1]),
                threshold=float(env.lifecycle.reward_specs.get('undesired_contacts', {}).get('params', {}).get('threshold', 1.)),
                labels='native max over actual force history per body, threshold then bool',
                source='real training transitions only; no heldout prior fitting',
                loss='unweighted binary cross entropy', contact_loss_weight=world_model.config.contact_loss_weight)
        reward_upper_bound = tracking.reward_upper_bound()
        reward_coverage['expected_reward_value_upper_bound'] = (reward_upper_bound / (1 - trainer.config.gamma)
            if reward_upper_bound is not None and trainer.config.gamma < 1 else None)
        reward_coverage["critic_feature_spec"] = trainer.critic_feature_spec()
        reward_coverage["actor_anchor_sampling"] = replay.actor_anchor_sampling
        reward_coverage["critic_input_normalization_config"] = dict(
            mode=trainer.config.critic_input_normalization,
            minimum_scale=trainer.config.critic_normalizer_minimum_scale,
            fit_source="initial_real_training_replay", frozen=True, block_diagnostics_enabled=normalizer_diagnostics)
        write_json(rank_output / "differentiable_reward_coverage.json", reward_coverage)
        if rank == 0:
            write_json(output / "differentiable_reward_coverage.json", reward_coverage)
        torch.manual_seed(seed + rank)
        budgets = spec.get("actor_updates_per_cycle")
        if budgets is None:
            total = int(spec.get("actor_updates", 1000))
            budgets = [total // cycles + int(index < total % cycles) for index in range(cycles)]
        if len(budgets) != cycles or min(map(int, budgets)) < 0:
            raise ValueError("Actor update budgets must match cycle count")
        last_checked_validation_cycle = None
        for cycle in range(cycles):
            current_cycle = cycle + 1
            progress_before_cycle = progress_write_seconds
            snapshot_now = history_snapshot_due(spec, current_cycle, cycles)
            checkpoint_now = checkpoint_due(current_cycle, cycles, every=spec.get('checkpoint_every', 1))
            report("collect", cycle=current_cycle, cycles=cycles, actor_anchor_sampling=replay.actor_anchor_sampling)
            collection_start = replay.total_steps
            native_start = collection_start if trainer.config.critic_fit_source == 'native_replay' else None
            vector_steps = collection_steps_for_cycle(spec, cycle, world, env.num_envs)
            collection = collector.collect(vector_steps * env.num_envs, deadline)
            collection.update(vector_steps_requested=vector_steps, update_to_data_ratio=spec.get("update_to_data_ratio"),
                              replay_warmup=cycle == 0 and spec.get("update_to_data_ratio") is not None)
            solver_receipt = flow_solver_configuration(spec, trainer, collector, require_sampled=device.type == 'cuda')
            if snapshot_now:
                write_json(rank_output / 'flow_solver_configuration.json', solver_receipt)
            if native_start is not None:
                replay.mark_native_collection(native_start, actor_updates=trainer.updates,
                    action_noise_std=0. if collector.action_noise is None else collector.action_noise.std, flow_steps=collector.flow_steps,
                    clip_actions=env.runtime.clip_actions, source_actor_checkpoint=source)
                write_json(rank_output / 'native_critic_collection.json', replay.native_collection)
                collection['native_critic_collection'] = replay.native_collection
            if native_critic is not None:
                update_native_critic_normalizer(native_critic,None, distributed, synchronize=True)
                if snapshot_now:
                    write_json(rank_output / 'critic_normalizer.json', native_critic.normalization_spec())
            if failure_guidance is not None and (cycle == 0 or checkpoint_now):
                write_json(rank_output / 'failure_guidance_latest.json', failure_guidance.receipt())
            if low_return_sampler is not None and (cycle == 0 or checkpoint_now):
                write_json(rank_output / 'low_return_sampling_latest.json', low_return_sampler.receipt())
            record_metrics("real_collection", **collection)
            if spec.get("archive_replay", False):
                replay.archive(rank_output / f"replay_cycle_{cycle + 1:02d}.pt")
            reference_normalizers = world_model.config.reference_semantics
            if reference_normalizers or (cycle == 0 and continuation is None):
                inputs = replay.normalizer_inputs(start_step=collection_start if reference_normalizers else None)
                fit_world_model_normalizers(world_model,*inputs, distributed=distributed,
                    **({"contact_labels": replay.normalizer_contact_labels()} if world_model.contact_head is not None else {}))
                if input_observer is not None:
                    input_receipt = input_observer.receipt(inputs, actor=actor, distributed=distributed)
                    write_json(rank_output/'world_model_input_diagnostics.json',input_receipt)
                del inputs
            wm_updates = int(spec.get("wm_warmup_updates", 5000) if cycle == 0 and continuation is None else spec.get("wm_cycle_updates", 1000))
            lr_metrics = lr_schedule.apply(trainer.updates) if lr_schedule is not None else {}
            if lr_metrics:
                record_metrics("learning_rate", **lr_metrics)
            wm_metrics = fit_world_model(world_model, wm_optimizer, replay, wm_updates, spec, report, deadline, distributed, record_metrics)
            wm_metrics.update(lr_metrics)
            validation = validate_world_model_for_cycle(world_model, replay, spec,
                current_cycle, cycles, distributed, tracking=tracking)
            if validation['executed']:
                last_checked_validation_cycle = current_cycle
            validation['last_checked_cycle'] = last_checked_validation_cycle
            record_metrics("world_model_validation_timing", validation_seconds=validation["validation_seconds"],
                           physical_validation_executed=validation["physical_validation_executed"],
                           validation_batches=int(spec.get("wm_validation_batches", 8)))
            if validation['executed']:
                diagnostic_path=recorder.diagnostic_file(
                    f"world_model_validation_cycle_{cycle + 1:02d}.json", validation,
                    requested=validation['physical_validation_executed'])
                if diagnostic_path is not None:
                    validation['diagnostic_file']=diagnostic_path
                write_json(rank_output / f"world_model_validation_cycle_{cycle + 1:02d}.json",
                    compact_training_metrics(validation))
                report("world_model_validation", cycle=cycle + 1, force=validation['passed'] is False, **validation)
            if validation["passed"] is False:
                raise RuntimeError("world_model_replay_validation_not_improved: actor optimization stopped before this cycle")
            # Validate the replay's independent reward/termination reference,
            # retaining the source BC Actor's original link order unchanged.
            if imagined_actor_inputs_needed(trainer.config, budgets):
                assert_training_core_coverage(tracking,
                    replay.sample(1, int(spec.get("horizon", 4)), actor=True)["reference"],
                    spec.get('training_task_overrides'))
            if cycle == 0 and imagined_actor_inputs_needed(trainer.config, budgets) and (
                trainer.config.validation_every > 0):
                trainer.set_validation_batch(replay.sample(int(spec.get("actor_validation_batch_size", 16)),
                    int(spec.get("horizon", 4)), heldout=True, actor=True))
            if cycle == 0 and trainer.critic is not None and spec.get("critic_input_normalization", "none") == "replay_frozen":
                total_samples = int(spec.get("critic_normalizer_samples", 4096))
                if total_samples < 1:
                    raise ValueError("Critic normalizer sample count must be positive")
                local_samples = total_samples // world + int(rank < total_samples % world)
                normalizer_generator = torch.Generator(device=device).manual_seed(seed+rank+3571)
                def real_critic_features():
                    for real in replay.critic_normalizer_batches(int(spec.get("critic_normalizer_batch_size", 512)),
                            sample_count=local_samples, generator=normalizer_generator):
                        with torch.no_grad():
                            yield tracking.critic_features(real["initial_state"], real["reference"], 0,
                                action_memory=real["initial_history"], proprio_history=real["proprio_history"],
                                **({"physics_context":real["contexts"][:,0]} if spec.get("wm_collection_dynamics_adaptation",False) else {}))
                normalizer = fit_critic_normalizer(trainer.critic,real_critic_features(), distributed,
                    **({"feature_spec": trainer.critic_feature_spec()} if normalizer_diagnostics else {}))
                normalizer.update(feature_spec=trainer.critic_feature_spec(), fit_source="initial_real_training_replay",
                                  heldout_used=False, frozen_after_initial_fit=True,
                                  samples_global_requested=total_samples, samples_local_requested=local_samples,
                                  sampling="private seeded RNG, real train pre-states, with replacement")
                write_json(rank_output / "critic_normalizer.json", normalizer)
                report("fit_critic_normalizer", critic_normalizer=normalizer)
            warmup = spec.get("critic_warmup_updates", 0) if cycle == 0 else 0
            if type(warmup) is not int or warmup < 0 or (warmup and trainer.critic is None):
                raise ValueError("Critic warmup requires enabled Critic and nonnegative update count")
            last_warmup = {}
            last_warmup_log = 0.
            for warmup_update in range(warmup):
                if time.monotonic() > deadline:
                    raise TimeoutError("Model-Based RL wall time limit reached in Critic-only warmup")
                warm_batch = (None if trainer.config.critic_fit_source == 'native_replay' else
                    sample_actor_update(replay, int(spec.get("actor_batch_size", 64)),
                        int(spec.get("horizon", 4)), trainer.config.actor_accumulation_steps))
                native_kwargs = native_critic_update_kwargs(replay, trainer, spec)
                if input_observer is None:
                    last_warmup = trainer.update(warm_batch, update_actor=False, **native_kwargs)
                else:
                    with input_observer.capture():
                        last_warmup = trainer.update(warm_batch, update_actor=False, **native_kwargs)
                record_metrics("fit_critic_warmup", warmup_update=warmup_update+1, **last_warmup)
                if time.monotonic()-last_warmup_log >= 20 or warmup_update+1 == warmup:
                    if input_observer is not None:
                        last_warmup['world_model_input_diagnostics']=report_world_model_inputs(input_observer,input_receipt,
                            rank_output/'world_model_input_diagnostics.json',cycle=current_cycle,stage='critic_warmup_imagination',update=warmup_update+1)
                    report("fit_critic_warmup", warmup_update=warmup_update+1, warmup_target=warmup, **last_warmup)
                    last_warmup_log = time.monotonic()
            actor.train()
            if int(budgets[cycle]) > 0:
                report("begin_actor_update", cycle=cycle + 1, cycle_target_updates=int(budgets[cycle]))
            last_log, actor_metrics = 0.0, {}
            for update in range(int(budgets[cycle])):
                if time.monotonic() > deadline:
                    raise TimeoutError("Model-Based RL wall time limit reached optimizing actor")
                profile_outer = trainer.updates < trainer.profile_updates
                if profile_outer and device.type == 'cuda':
                    torch.cuda.synchronize(device)
                batch_started = time.monotonic()
                batch = sample_actor_update(replay, int(spec.get("actor_batch_size", 64)),
                    int(spec.get("horizon", 4)), trainer.config.actor_accumulation_steps)
                if profile_outer and device.type == 'cuda':
                    torch.cuda.synchronize(device)
                batch_prepare_seconds = time.monotonic()-batch_started
                if cycle == 0 and update == 0 and spec.get('verify_expert_backend', False):
                    from holomotion.src.algo.mbrl.runtime.moe_kernel_probe import verify_expert_backend
                    report('verify_expert_backend', cycle=current_cycle)
                    write_json(rank_output / 'expert_backend_acceptance.json', verify_expert_backend(trainer, batch))
                if cycle == 0 and update == 0 and spec.get('verify_rotation_execution', False):
                    from holomotion.src.algo.mbrl.runtime.rotation_execution import verify_rotation_rollout
                    report('verify_rotation_execution', cycle=current_cycle)
                    write_json(rank_output / 'wm_rotation_acceptance.json', world_model._rotation_execution.fit_proof)
                    write_json(rank_output / 'rotation_execution_acceptance.json', verify_rotation_rollout(trainer, batch))
                if cycle == 0 and update == 0 and spec.get('verify_tracking_batching', False):
                    from holomotion.src.algo.mbrl.motion_tracking.imagination_batch import verify_tracking_batching
                    report('verify_tracking_batching', cycle=current_cycle)
                    write_json(rank_output / 'tracking_batch_acceptance.json', verify_tracking_batching(trainer, batch))
                if cycle == 0 and update == 0 and spec.get('verify_batched_rollout_values', False):
                    path_checks = []
                    def record_probe_path(event, **values):
                        if event == 'checked':
                            path_checks.append(values)
                            write_json(rank_output / 'rollout_execution_path_checks.json', dict(paths=path_checks))
                        report('rollout_execution_probe', cycle=current_cycle, probe_stage=event, **values)
                    if auto_select_execution:
                        execution_selection = select_verified_rollout_execution(trainer, batch,
                            seed=seed + rank, progress=record_probe_path)
                        write_json(rank_output / 'rollout_execution_selection.json', execution_selection)
                        parity = execution_selection['strict_probe']
                        if parity is None:
                            parity = dict(passed=False, selected_path_passed=True,
                                selected_mode=execution_selection['selected_mode'], actor_optimizer_steps=0,
                                rejected_candidate_error=execution_selection['rejected_candidate_error'])
                        record_metrics('rollout_execution_selection', **execution_selection)
                    else:
                        parity = verify_rollout_batching(trainer, batch, seed=seed + rank, progress=record_probe_path)
                    write_json(rank_output / 'rollout_batching_parity.json', parity)
                    record_metrics('rollout_batching_parity', **parity)
                if cycle == 0 and update == 0 and spec.get('verify_cuda_graph_rollout', False):
                    from holomotion.src.algo.mbrl.runtime.rollout_cuda_graph import verify_accumulated_rollout_graph
                    graph_events = []
                    def record_graph_probe(stage, **values):
                        graph_events.append(dict(stage=stage, **values))
                        write_json(rank_output / 'cuda_graph_rollout_probe_events.json', dict(events=graph_events))
                        report('cuda_graph_rollout_probe', cycle=current_cycle, probe_stage=stage)
                    graph, graph_proof = verify_accumulated_rollout_graph(trainer, batch,
                        seed=seed + rank, progress=record_graph_probe)
                    write_json(rank_output / 'cuda_graph_rollout_probe.json', graph_proof)
                    if trainer.distributed.is_available() and trainer.distributed.is_initialized():
                        trainer.distributed.barrier()
                    if spec.get('enable_cuda_graph_rollout', False):
                        if not graph_proof['measured_replay_faster']:
                            raise RuntimeError('CUDA graph did not improve complete-accumulation timing')
                        trainer._rollout_graph = graph
                if cycle == 0 and update == 0 and spec.get('verify_actor_batching', False):
                    from holomotion.src.algo.mbrl.runtime.batch_execution import verify_actor_batching
                    batching_events = []
                    def record_batching_probe(stage, **values):
                        batching_events.append(dict(stage=stage, **values))
                        write_json(rank_output / 'actor_batching_probe_events.json', dict(events=batching_events))
                        report('actor_batching_probe', cycle=current_cycle, probe_stage=stage)
                    batching_proof = verify_actor_batching(trainer, batch,
                        reference_size=spec['reference_actor_microbatch_size'], seed=seed+rank,
                        progress=record_batching_probe,
                        update_error_budget=spec.get('actor_batching_update_error_budget'))
                    write_json(rank_output / 'actor_batching_probe.json', batching_proof)
                    if not batching_proof['passed'] and not batching_proof['bounded_update_trial_passed']:
                        raise RuntimeError('Batching numerical validation failed')
                    if world > 1:
                        distributed.barrier()
                    if not batching_proof['measured_candidate_faster']:
                        raise RuntimeError('Larger microbatch did not improve full accumulation timing')
                compile_cycle = spec.get('compile_actor_forward_at_cycle')
                if compile_cycle is not None and (type(compile_cycle) is not int or not 1 <= compile_cycle <= cycles):
                    raise ValueError('compile_actor_forward_at_cycle must select one configured cycle')
                if current_cycle == compile_cycle and update == 0:
                    from holomotion.src.algo.mbrl.runtime.actor_compile import verify_actor_forward_compile
                    compile_events = []
                    def record_compile_probe(stage, **values):
                        compile_events.append(dict(stage=stage, **values))
                        write_json(rank_output / 'actor_forward_compile_events.json', dict(events=compile_events))
                        report('actor_forward_compile_probe', cycle=current_cycle, probe_stage=stage)
                    compile_proof = verify_actor_forward_compile(trainer, batch, seed=seed + rank,
                                                                progress=record_compile_probe)
                    write_json(rank_output / 'actor_forward_compile_probe.json', compile_proof)
                    if world > 1:
                        distributed.barrier()
                    if not compile_proof['measured_compile_faster']:
                        raise RuntimeError('Standard Actor compile did not improve complete-accumulation timing')
                    trainer.actor_forward_execution = 'torch_compile_inductor'
                if cycle == 0 and update == 0 and spec.get('verify_deferred_eager_checks', False):
                    if not trainer.defer_rollout_tensor_checks:
                        raise ValueError('Deferred-check verification requires its execution option')
                    from holomotion.src.algo.mbrl.runtime.eager_checks import verify_deferred_eager_checks
                    probe_events=[]
                    def record_check_probe(stage, **values):
                        probe_events.append(dict(stage=stage, **values))
                        write_json(rank_output/'deferred_eager_check_events.json',dict(events=probe_events))
                        report('deferred_eager_check_probe',probe_stage=stage)
                    proof=verify_deferred_eager_checks(trainer,batch,seed=seed+rank,progress=record_check_probe)
                    accepted=torch.tensor(int(proof['passed'] and proof['measured_candidate_faster']),
                        device=device,dtype=torch.int32)
                    if world>1:
                        distributed.all_reduce(accepted,op=distributed.ReduceOp.MIN)
                    proof['all_ranks_accepted']=bool(accepted)
                    write_json(rank_output/'deferred_eager_check_proof.json',proof)
                    if not proof['all_ranks_accepted']:
                        raise RuntimeError('Deferred eager checks failed strict numerical or timing validation')
                update_kwargs = native_critic_update_kwargs(replay, trainer, spec)
                update_kwargs['force_validation'] = ((cycle == 0 and update == 0)
                    or (cycle == cycles - 1 and update == int(budgets[cycle]) - 1))
                lr_metrics = lr_schedule.apply(trainer.updates) if lr_schedule is not None else {}
                with (actor_ema.actor_update_context() if actor_ema is not None else nullcontext()):
                    if input_observer is None:
                        actor_metrics = trainer.update(batch, **update_kwargs)
                    else:
                        with input_observer.capture():
                            actor_metrics = trainer.update(batch, **update_kwargs)
                if actor_ema is not None and actor_ema.last_memory_report is not None:
                    write_json(rank_output / 'actor_ema_memory_latest.json', actor_ema.last_memory_report)
                    record_metrics('actor_ema_memory', **actor_ema.last_memory_report)
                    actor_ema.last_memory_report = None
                actor_metrics.update(lr_metrics)
                if not all(math.isfinite(float(value)) for value in actor_metrics.values() if isinstance(value, (int, float))):
                    raise FloatingPointError("Non-finite Model-Based RL Actor/Critic metrics")
                if profile_outer:
                    actor_metrics['profile_actor_batch_prepare_seconds'] = batch_prepare_seconds
                actor_metrics['actor_forward_execution'] = getattr(trainer, 'actor_forward_execution', 'eager')
                if actor_ema is not None and actor_metrics.get("actor_updated", False):
                    actor_ema.update(actor)
                actor_counter += 1
                ema_acceptance_updates = spec.get('actor_ema_acceptance_updates', 0)
                if (actor_ema is not None and actor_metrics.get('actor_updated', False)
                        and ema_acceptance_updates > 0 and actor_ema.updates == ema_acceptance_updates):
                    write_json(rank_output / 'actor_ema_memory_ACCEPTED.json', dict(
                        status='passed', rank=rank, world_size=world, actor_updates=trainer.updates,
                        ema_updates=actor_ema.updates, offload_during_update=actor_ema.offload_during_update,
                        memory_observation=actor_ema.memory_observation, training_budget_unchanged=True))
                record_metrics("optimize_actor_critic", cycle_update=update + 1, **actor_metrics)
                if time.monotonic() - last_log >= 20 or update + 1 == int(budgets[cycle]):
                    if input_observer is not None:
                        actor_metrics['world_model_input_diagnostics']=report_world_model_inputs(input_observer,input_receipt,
                            rank_output/'world_model_input_diagnostics.json',cycle=current_cycle,stage='actor_critic_imagination',update=actor_counter)
                    report("optimize_actor_critic", cycle=cycle + 1, cycle_update=update + 1,
                           cycle_target_updates=int(budgets[cycle]), **actor_metrics)
                    last_log = time.monotonic()
            cycle_metrics = dict(cycle=cycle + 1, elapsed_seconds=time.monotonic() - started,
                                 collection=collection, world_model_training=wm_metrics,
                                 world_model_validation=validation, actor=actor_metrics, actor_updates=actor_counter,
                                 critic_warmup=last_warmup, critic_only_updates=trainer.critic_only_updates)
            history.append(compact_training_metrics(cycle_metrics))
            reporting_started = time.monotonic()
            if snapshot_now:
                write_json(rank_output / "cycle_statistics.json", history)
            history_write_seconds = time.monotonic()-reporting_started
            checkpoint_started = time.monotonic()
            if checkpoint_now:
                if world > 1:
                    distributed.barrier()
                if rank == 0:
                    save_actor(output / f"model_{actor_counter:06d}.pt", actor, trainer, world_model, wm_optimizer,
                               source, actor_counter, spec, receipt, actor_ema=actor_ema, failure_guidance=failure_guidance, low_return_sampler=low_return_sampler)
                if world > 1:
                    distributed.barrier()
            record_metrics('cycle_reporting_timing', history_snapshot_written=snapshot_now,
                history_write_seconds=history_write_seconds,
                progress_write_seconds=progress_write_seconds-progress_before_cycle,
                checkpoint_saved=checkpoint_now and rank==0,
                checkpoint_wait_seconds=time.monotonic()-checkpoint_started)
        final = str(output / f"model_{actor_counter:06d}.pt")
        completed = dict(status="completed", rank=rank, world_size=world, final_checkpoint=final, checkpoint=final,
            source_checkpoint=source, source_checkpoint_sha256=verified_source_sha256, parent_training_step=int(spec.get("required_initial_step", 0 if spec.get("actor_initialization") == "scratch" else 100000)),
            actor_updates=actor_counter, critic_only_updates=trainer.critic_only_updates, continuation=continuation,
            execution_selection=execution_selection,
            runtime_execution={key: getattr(trainer.config, key) for key in
                ('batched_rollout_values', 'batch_tracking_computations', 'critic_feature_chunk_steps', 'defer_critic_features', 'reuse_rollout_fk', 'compile_rollout_fk', 'depth_rollout_fk')},
            actor_anchor_sampling=replay.actor_anchor_sampling,
            training_mode="critic_only" if actor_counter == 0 and trainer.critic_only_updates else "actor_critic",
            critic_normalization=None if trainer.critic is None else trainer.critic.normalization_spec(),
            collected_transitions_per_rank=collector.total_collected,
            cycles=history, wm_validation=history[-1]["world_model_validation"], reward_coverage=reward_coverage,
            masked_tracking_objective=mask_semantics, fixed_physics=receipt, seconds=time.monotonic() - started,
            world_model_validation_passed=True,
            world_model_validation_checks=sum(r['world_model_validation'].get('executed',True) for r in history),
            world_model_validation_skipped=sum(r['world_model_validation'].get('executed') is False for r in history),
            reporting_policy=dict(extra_diagnostics_enabled=spec.get('extra_diagnostics_enabled',False),
                history_snapshot_every=spec.get('history_snapshot_every',1),
                progress_interval_seconds=spec.get('progress_interval_seconds',0.)),
            deferred_rollout_tensor_checks=trainer.defer_rollout_tensor_checks,
            closed_loop_improvement="not assessed; outer baseline/after evaluation required")
        write_json(rank_output / "COMPLETE.json", completed)
        if rank == 0:
            write_json(output / "COMPLETE.json", completed)
        return completed
    except BaseException as error:
        forensic_path = None
        if "replay" in locals() and replay.total_steps >= int(spec.get("wm_horizon", 4)):
            try:
                small = replay.sample(4, int(spec.get("wm_horizon", 4)))
                forensic_path = str(rank_output / "failure_batch.pt")
                torch.save({key: value.detach().cpu() for key, value in small.items() if isinstance(value, torch.Tensor)}, forensic_path)
            except BaseException:
                forensic_path = None
        failure = dict(status="failed", phase=phase, rank=rank, actor_updates=actor_counter,
            error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc(),
            source_checkpoint=source, seconds=time.monotonic() - started, cycles=history,
            actor_optimization_stopped=True, success_claimed=False, forensic_batch=forensic_path)
        write_json(rank_output / "FAILED.json", failure)
        if rank == 0:
            write_json(output / "FAILED.json", failure)
        raise
    finally:
        recorder.close()
        if env is not None:
            env.close()
        if world > 1 and distributed.is_initialized():
            distributed.destroy_process_group()
