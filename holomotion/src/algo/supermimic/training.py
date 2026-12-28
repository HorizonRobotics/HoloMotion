"""Own SuperMimic collection, update scheduling, evaluation and checkpoints.

The command-line entrypoint delegates here; algorithm code never imports a
training script. The reference recipe and its update clock remain unchanged.
"""

import json
import math
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from contextlib import ExitStack
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

from holomotion.src.utils.artifacts import atomic_json, fingerprint


def _startup_progress(output, launched, stage, **details):
    event = dict(
        phase="startup_progress", stage=stage,
        elapsed_s=time.monotonic() - launched, **details,
    )
    print(json.dumps(event), flush=True)
    atomic_json(output / "startup_progress.json", event)


def run(args, *, launched=None, distributed=None):
    from holomotion.src.algo.supermimic.config import validate_critic_k2_fma_backend
    validate_critic_k2_fma_backend(args, os.environ)
    from holomotion.src.algo.supermimic.runtime.training_clock import TrainingClock

    clock = TrainingClock(launched=launched)
    with ExitStack() as lifecycle, clock.compiler_callbacks(
        args.compile and (
            args.training_hours is not None
            or args.policy_snapshot_active_minutes > 0
        )
    ):
        result = _run(
            args, launched=clock.launched, clock=clock, lifecycle=lifecycle, distributed=distributed
        )
        body_finished = time.monotonic()
    if getattr(args, "reference_storage", "eager") == "async":
        result["reference_shutdown_wall_s"] = time.monotonic() - body_finished
        result["process_wall_s"] = time.monotonic() - clock.launched
    return result


def _run(args, *, launched, clock, lifecycle, distributed=None):
    from importlib.metadata import version

    import mujoco
    import torch
    import warp as wp

    from holomotion.src.algo.supermimic.runtime.reproducibility import capture_repeatability_state, configure, isolated_rng, iteration_due, keep_training

    environment_domains = None
    if args.benchmark_plants is not None:
        from holomotion.src.env.reference_tracking.plant_allocation import PlantAllocation
        environment_domains = PlantAllocation.read(args.benchmark_plants, args.num_envs).environment_domains
    runtime_seed = args.seed if distributed is None else distributed.seed(args.seed)
    reproducibility = configure(args if distributed is None else replace(args, seed=runtime_seed))

    from holomotion.src.algo.supermimic.runtime.backends import evaluator_class
    from holomotion.src.algo.supermimic.runtime.buffer import ReplayBuffer
    from holomotion.src.algo.supermimic.runtime.cache_pressure import PhysicsCachePressure
    from holomotion.src.algo.supermimic.runtime.checkpoint import capture_learning_state, load_model_weights, restore_learning_state, validate_checkpoint
    from holomotion.src.algo.supermimic.runtime.diagnostics import dynamics_diagnostics
    from holomotion.src.algo.supermimic.runtime.schedule import ScheduleConfig, UpdateSchedule

    pressure = PhysicsCachePressure(
        torch, args.device, args.release_phase_cache
    )
    evaluator_type = evaluator_class(args)
    from holomotion.src.algo.supermimic.models import networks
    from holomotion.src.algo.supermimic.learner.learner import ReferenceLearner
    from holomotion.src.algo.supermimic.runtime.monitoring import EpisodeMonitor, TrainingRewardArea
    from holomotion.src.env.reference_tracking.mdp import (
        normalize_xi,
        unflatten_state,
    )

    repository = Path(__file__).resolve().parents[4]
    source_paths = [
        repository / "holomotion/src/core/robot/unitree_actuator_parameters.py",
        repository / "holomotion/scripts/training/holomotion_1_5_runner.py",
        Path(__file__),
        *sorted((repository / "holomotion/src/algo/supermimic").rglob("*")),
        *sorted(
            (repository / "holomotion/src/env/reference_tracking").rglob("*")
        ),
        *sorted(
            (
                repository / "holomotion/src/evaluation/reference_tracking"
            ).rglob("*")
        ),
        repository
        / "holomotion/scripts/training/prepare_supermimic_lafan1.py",
        repository / "holomotion/src/utils/artifacts.py",
        repository / "holomotion/src/models/layers/attention.py",
        repository / "holomotion/src/models/layers/moe_layers.py",
        repository / "holomotion/src/models/layers/ops/routing.py",
        repository / "holomotion/src/models/policies/ppo/moe.py",
        repository / "holomotion/src/data/reference/cache.py",
        repository / "holomotion/src/data/reference/dataset.py",
        repository / "holomotion/src/data/reference/types.py",
        repository / "holomotion/src/data/reference/window_sampling.py",
        *(
            [repository / "holomotion/src/data/reference/h5_manifest.py",
             repository / "holomotion/src/utils/background_io.py"]
            if getattr(args, "reference_storage", "eager") == "async" else []
        ),
        repository / "holomotion/src/core/kinematics/reference_fk.py",
        *(
            [repository / "holomotion/src/utils/spare_resources.py"]
            if getattr(args, "reference_startup_overlap", None) is not None
            else []
        ),
    ]
    if args.actor_input == "original_moe":
        source_paths += [
            repository
            / "holomotion/src/core/kinematics/reference_motion.py",
            repository / "holoretarget/schema.py",
        ]
    source_paths = [
        path
        for path in source_paths
        if path.is_file() and "__pycache__" not in path.parts
    ]
    source_hashes = {
        str(path.relative_to(repository)): fingerprint(path)
        for path in source_paths
    }
    for path in source_paths:
        target = args.output / "source_snapshot" / path.relative_to(repository)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    torch.set_num_threads(8)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
    launched = time.monotonic() if launched is None else launched
    print("building reference model", flush=True)
    from holomotion.src.algo.supermimic.runtime.backends import backend_class
    from holomotion.src.env.reference_tracking.task import (
        load_task,
        standard_evaluation_mdp,
    )

    resumed = None
    resume_reference = None
    supply = None
    reference_factory = None
    startup = None
    serial_startup = None
    resource_gate = None
    from holomotion.src.algo.supermimic.runtime.progress_report import ProgressReport

    progress_report = ProgressReport(
        args.output, os.environ.get("HOLOMOTION_ASYNC_PROGRESS") == "1"
    )
    lifecycle.callback(progress_report.close)
    reference_audit_cursor = 0

    def flush_reference_audit():
        nonlocal reference_audit_cursor
        events = supply.audit_events_since(reference_audit_cursor)
        if events:
            with (args.output / "reference_events.jsonl").open("a") as stream:
                for event in events:
                    stream.write(json.dumps(event) + "\n")
            reference_audit_cursor += len(events)

    def close_reference():
        try:
            if sys.exc_info()[0] is not None:
                flush_reference_audit()
                atomic_json(
                    args.output / "reference_failure_context.json",
                    supply.audit_state(),
                )
        finally:
            supply.close()

    if getattr(args, "reference_storage", "eager") == "async":
        if os.environ.get("HOLOMOTION_XMIMIC_JAX") != "1":
            raise ValueError(
                "Async supply currently requires the C8 JAX learner"
            )
        from holomotion.src.algo.supermimic.reference.async_reference import AsyncCompactReferences
        from holomotion.src.env.reference_tracking.robot import G1_JOINT_NAMES
        from holomotion.src.data.reference.dataset import Hdf5RootDofDataset

        if args.resume is not None:
            from holomotion.src.algo.supermimic.reference.async_checkpoint import validate_learning_closure

            resumed = torch.load(args.resume, map_location="cpu", weights_only=False, mmap=True)
            resume_reference = validate_learning_closure(resumed)

        if getattr(args, "reference_startup_overlap", None) == "off":
            serial_startup = dict(
                mode="off", background_resource_control=False,
                reference_execution="Original parent reference construction",
                child_execution="None; no serialization or adoption added",
            )
        if getattr(args, "reference_startup_overlap", None) == "on":
            from holomotion.src.algo.supermimic.reference.reference_capacity import available_reference_memory
            from holomotion.src.algo.supermimic.reference.startup_reference import ReferenceStartup
            from holomotion.src.utils.spare_resources import (
                SpareResourceGate,
            )

            startup_gate = SpareResourceGate(
                args.reference_workers + 1,
                memory_reserve_bytes=available_reference_memory(args.device)[
                    "cpu_reserve_bytes"
                ],
            )
            startup_gate.set_phase("compile")
            resource_gate = startup_gate
            clock.background_resource_gate = resource_gate
            if resume_reference is None:
                startup = ReferenceStartup(args, startup_gate)
                lifecycle.callback(startup.close)

        def reference_factory(kin, model, device):
            nonlocal supply
            reference_started = time.monotonic()
            source_index = initial_batch = None
            if startup is not None:
                dataset, source_index, initial_batch = startup.result()
            else:
                dataset = Hdf5RootDofDataset(
                    str(args.manifest), max_frame_length=2**31 - 1,
                    min_window_length=44,
                    fk_robot_file_path=str(args.robot_urdf),
                    expected_dof_names=G1_JOINT_NAMES,
                )
            dataset_finished = time.monotonic()
            capacity = args.reference_bank_frames
            supply = AsyncCompactReferences(
                dataset, kin, device, bank_frames=capacity, tracking_recipe=args.tracking_recipe,
                stationary_compact=getattr(args, "reference_stationary_compact", False),
                return_sampler_mixture=getattr(args, "return_sampler_mixture", "global"),
                cache_clips=args.reference_cache_clips,
                num_envs=args.num_envs, buffer_steps=args.buffer_steps,
                gamma=args.gamma, goal_stride=args.goal_stride,
                horizon=args.horizon, future_frames=args.goal_frames,
                seed=runtime_seed, mixed_actuators=args.actuator_model == "mixed",
                environment_domains=environment_domains,
                num_workers=args.reference_workers,
                publication=args.reference_publication,
                page_preparation=args.reference_page_preparation,
                ram_reuse=args.reference_ram_reuse,
                read_ahead=getattr(args, "reference_read_ahead", "memory"),
                source_index=source_index,
                initial_prepared_batch=initial_batch,
                resume_state=resume_reference,
                resource_gate=resource_gate,
            )
            if args.reference_compact and not getattr(args, "reference_stationary_compact", False):
                supply.motion.bind_official_fk(model)
            lifecycle.callback(close_reference)
            if resume_reference is not None:
                from holomotion.src.algo.supermimic.reference.async_checkpoint import release_reference_payload

                release_reference_payload(resume_reference)
            if startup is not None:
                startup.bootstrap = None
            if serial_startup is not None:
                serial_startup.update(
                    reference_start_monotonic_s=reference_started,
                    dataset_wall_s=dataset_finished - reference_started,
                    reference_ready_monotonic_s=time.monotonic(),
                    reference_construction_wall_s=(
                        time.monotonic() - reference_started
                    ),
                )
            return supply.motion

    _startup_progress(args.output, launched, "preparing_physics_and_references")
    model, motion, mdp = load_task(
        robot_urdf=args.robot_urdf,
        manifest=args.manifest,
        output=args.output,
        device=args.device,
        profile=args.profile,
        actor_input=args.actor_input,
        actor_future_frames=args.goal_frames,
        goal_stride=getattr(args, "goal_stride", 1),
        tracking_recipe=args.tracking_recipe,
        soft_termination_mode=args.soft_termination_mode,
        terminate_height=args.terminate_height,
        terminate_tilt=args.terminate_tilt,
        actuator_model=args.actuator_model,
        reference_config=args,
        reference_factory=reference_factory,
        before_reference=startup.before_reference if startup else None,
    )
    motion.actor_clip_clamp = args.reference_actor_clip_clamp
    if serial_startup is not None:
        from holomotion.src.algo.supermimic.reference.startup_reference import precompile_physics

        serial_startup["physics_precompile"] = precompile_physics(
            model, args.device, args.num_envs,
        )
        serial_startup["reference_and_precompile_wall_s"] = (
            time.monotonic() - serial_startup["reference_start_monotonic_s"]
        )
    if startup is not None:
        startup.timeline["reference_and_precompile_wall_s"] = (
            time.monotonic() - startup.timeline["load_launch_monotonic_s"]
        )
    evaluation_mdp = standard_evaluation_mdp(mdp)
    if supply is None:
        print(
            f"loaded {len(motion.names)} complete motions / {motion.num_frames} frames",
            flush=True,
        )
    else:
        print(json.dumps(dict(
            phase="first_reference_ready", source=supply.source.summary(),
            coverage=supply.coverage(),
        )), flush=True)
    metadata = json.loads(args.manifest.read_text())
    shards = [
        (args.manifest.parent / value["file"]).resolve()
        for value in metadata["hdf5_shards"]
    ]
    robot_meshes = sorted(
        {
            (args.robot_urdf.parent / mesh.get("filename")).resolve()
            for mesh in ET.parse(args.robot_urdf).getroot().findall(".//mesh")
        }
    )
    specification = dict(
        scope="SuperMimic compact-policy motion tracking",
        # Omit the inactive Muon flag from baseline recipes.
        arguments={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if key != "muon_scope" or value != "none"
            if supply is not None or key not in {
                "reference_storage", "reference_bank_frames",
                "reference_cache_clips", "reference_workers",
            }
            if key != "evaluation_manifest" or value is not None
            if getattr(args, "reset_ground_guard", False) or key not in {
                "reset_ground_guard", "reset_velocity_guard",
                "reset_ground_max_penetration",
            }
        },
        source_sha256=source_hashes,
        input_sha256={
            str(path): fingerprint(path)
            for path in (
                args.manifest,
                args.robot_urdf,
                *(shards if supply is None and not args.reference_compact else ()),
                *([args.evaluation_manifest] if args.evaluation_manifest else []),
                *robot_meshes,
            )
        },
        reference_input_identity=(
            "Pinned manifest and immutable producer inventory; full-shard hashing deferred"
            if args.reference_compact or supply is not None else "Full input byte hashes"
        ),
        generated_model_sha256=fingerprint(args.output / "g1.xml"),
        runtime=dict(
            python=sys.version,
            executable=sys.executable,
            torch=str(torch.__version__),
            mujoco=mujoco.__version__,
            warp=wp.__version__,
            mujoco_warp=version("mujoco-warp")
            if args.physics_backend == "mujoco_warp"
            else None,
            torch_cuda=torch.version.cuda,
            cuda_allocator_backend=torch.cuda.memory.get_allocator_backend(),
            phase_cache_release_enabled=args.release_phase_cache,
            compiler_cache_environment={
                name: os.environ.get(name)
                for name in ("TORCHINDUCTOR_CACHE_DIR", "WARP_CACHE_PATH")
            },
            gpu=torch.cuda.get_device_name(args.device),
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            gpu_uuid=str(
                getattr(
                    torch.cuda.get_device_properties(args.device),
                    "uuid",
                    "unknown",
                )
            ),
        ),
        physics=dict(
            actuator_model=args.actuator_model,
            actuator_update_period_s=0.005
            if args.actuator_model in ("unitree", "mixed")
            else None,
            actuator_delay_steps=0,
            actuator_erfi_enabled=False,
            timestep=float(model.opt.timestep),
            control_substeps=4,
            solver_iterations=int(model.opt.iterations),
            solver_line_search_iterations=int(model.opt.ls_iterations),
            contact_buffer_per_world=128,
            constraint_buffer_per_world=args.physics_constraint_capacity,
            self_collisions=(
                args.physics_backend == "isaac_physx"
                or args.profile == "paper"
            ),
        ),
        termination=dict(
            training=dict(
                height=args.terminate_height, tilt=args.terminate_tilt
            ),
            imagination=dict(
                height=args.terminate_height, tilt=args.terminate_tilt
            ),
            evaluation=dict(height=True, tilt=True),
            height_threshold_m=mdp.cfg.term_height,
            gravity_z_difference_threshold=mdp.cfg.term_tilt,
            evaluation_protocol="Fixed original native full-clip benchmark",
        ),
        data=dict(
            clips=len(motion.names),
            names=motion.names,
            frames=motion.num_frames,
            duration_hours=float((motion.clip_len - 1).sum() / 50 / 3600),
        ),
        actor_observation_dim=mdp.obs_dim,
        actor_input=args.actor_input,
        actor_token_dim=mdp.obs_dim
        if args.actor_input != "supermimic"
        else mdp.obs_dim + 73 * args.goal_frames,
        goal_dim=73 * args.goal_frames,
        actor_current_feature_dim=(134 if args.actor_input == "original_moe" else 93 if args.actor_input in ("supermimic", "sm823_style") else 99),
        actor_future_feature_dim=(mdp.obs_dim - (93 if args.actor_input == "sm823_style" else 99) if args.actor_input not in ("original_moe", "supermimic") else (47 if args.actor_input == "original_moe" else 73) * args.goal_frames),
        task_reference_goal_dim=73 * args.goal_frames,
        goal_sampling=dict(
            frames=args.goal_frames,
            stride=getattr(args, "goal_stride", 1),
            first_offset=1,
            last_offset=1
            + (args.goal_frames - 1) * getattr(args, "goal_stride", 1),
            control_interval_s=0.02,
        ),
        attribution=dict(
            reference="https://github.com/zita-ch/supermimic_vibed/tree/a1508d42c9d1699a52e8233ab16d08c488441ab9",
            cross_check="https://github.com/CuboiLeo/SuperMimic-Reproduced/tree/d9be385b3eeb13a638fb33fb200d3bfd9be9839f",
            paper="https://arxiv.org/pdf/2610.28480",
        ),
        training_cuda_graph=dict(
            world_loss=args.training_cuda_graph,
            transition_labels=args.training_cuda_graph,
            physics=args.capture_graph,
        ),
        world_ablation=dict(
            normalization=args.wm_normalization,
            normalization_calibration="First warmup_steps physical collections, then freeze before any model optimizer event"
            if args.wm_normalization == "frozen"
            else "Online running statistics",
            calibration_vector_steps=args.warmup_steps
            if args.wm_normalization == "frozen"
            else None,
            loss_reduction=args.wm_loss_reduction,
            window_sampling=args.wm_window_sampling,
            context=args.wm_context,
            world_context_dim=model.ngeom * 3 + 32
            if args.wm_context == "expanded"
            else 34 if args.actuator_model == "mixed" else 33,
            expanded_context_does_not_change_physics=True,
            replay_context="Compact physical variables; actuator mode reconstructed from fixed environment index when mixed",
        ),
        declared_choices=dict(
            goal_encoding="Pinned Vibed 73 reference-only values per future frame; paper does not fully specify this encoding",
            termination="Analytic smooth height/tilt survival following Vibed; hard physical labels are retained",
            friction="Sampled at reset; actual per-world values enter the model",
            com="Actual torso COM offset sampled once per world",
            bin_updates="Mean of simultaneous returns per bin before its EMA update",
            lr_clock="Completed world optimizer events, following the pinned Vibed iteration convention",
            hardware="Measured local GPU; paper H100 wall-clock is a comparison target, not equivalent compute",
        ),
        reference_target=dict(
            dataset="LAFAN1 40 full clips, about 2.45 hours",
            normalized_return=0.82,
            reported_gpu="H100",
            reported_hours=1.2,
        ),
        promotion_accepted=False,
        reproducibility=reproducibility,
    )
    if supply is not None:
        specification["reference_supply"] = supply.state_dict()
        specification["reference_input_identity_scope"] = (
            "Manifest and complete ordered source index; payload SHA256 is "
            "recorded per prepared bank, without prereading all motion shards"
        )
    if args.actuator_model == "mixed":
        specification["physics"]["actuator_assignment"] = dict(
            implicit_pd="even environment IDs", unitree="odd environment IDs",
            world_model_context="binary mode reconstructed from fixed replay environment ID",
            policy_receives_actuator_mode=False,
            complete_clip_evaluation="separate 40-clip evaluation for each actuator",
        )
    if startup is not None:
        specification["reference_startup"] = startup.report()
    elif serial_startup is not None:
        specification["reference_startup"] = serial_startup
    atomic_json(args.output / "specification.json", specification)
    _startup_progress(args.output, launched, "creating_simulation")
    env = backend_class(args)(
        model,
        motion,
        mdp,
        args.num_envs,
        device=args.device,
        gamma=args.gamma,
        njmax=args.physics_constraint_capacity,
        capture_graph=args.capture_graph,
    )
    if args.benchmark_plants is not None:
        specification["physics"] = env.metadata()
        specification["reference_model_sha256"] = specification.pop("generated_model_sha256")
    if getattr(args, "physics_sanity_v1", False):
        specification["physics_protection"] = (
            env.physics_protection.policy.metadata()
        )
        specification["training_recipe_class"] = "physics_sample_guard_v1"
    if getattr(args, "return_sampler", "legacy") == "official":
        from holomotion.src.algo.supermimic.reference.official_return_sampler import OfficialReturnSampler, ReturnSamplerConfig

        env.reset_sampler = (
            supply.sampler if supply is not None else OfficialReturnSampler(
                ReturnSamplerConfig(gamma=args.gamma, mixture=getattr(args, "return_sampler_mixture", "global")),
                getattr(motion, "return_sampler_bins", motion.num_bins),
                motion.num_frames, args.num_envs, mdp.max_step_reward,
                device=args.device,
                frame_to_bin=getattr(
                    motion, "return_sampler_frame_bin", motion.frame_bin
                ),
                frame_to_bin_is_immutable=bool(getattr(motion, "compact_reference", False)),
            )
        )
        specification["reset_sampling"] = env.reset_sampler.summary()
        atomic_json(args.output / "specification.json", specification)
    if args.training_cuda_graph:
        env.enable_transition_graph()
    if args.benchmark_plants is not None:
        specification["reproducibility"]["physics"] = env.metadata()
    elif args.deterministic:
        specification["reproducibility"]["physics"] = env.canonical.metadata()
        specification["physics"]["training_integrator"] = args.training_physics_integrator
        specification["physics"]["training_substeps"] = args.training_physics_substeps
        specification["physics"]["evaluation_integrator"] = "implicitfast"
        atomic_json(args.output / "specification.json", specification)
    if args.preflight_only:
        transitions = []
        for _ in range(args.warmup_steps):
            transitions.append(
                env.step(torch.zeros(args.num_envs, 29, device=args.device))
            )
        torch.save(
            dict(
                transitions=transitions,
                context=env.xi,
                friction=env._friction,
                body_ipos=env._com,
            ),
            args.output / "transitions.pt",
        )
        return dict(
            scope="Physical execution preflight only; no policy learning or quality claim",
            collected_transitions=args.warmup_steps * args.num_envs,
            physics_status=env.status_summary(),
            elapsed_s=time.monotonic() - launched,
            specification=specification,
        )
    protection = (
        env.physics_protection.policy
        if getattr(env, "physics_protection", None) is not None else None
    )
    buffer = (
        supply.replay if supply is not None else ReplayBuffer(
            args.buffer_steps, args.num_envs, args.device,
            mixed_actuators=args.actuator_model == "mixed",
            environment_domains=environment_domains,
            protection=protection,
            sonic_height=args.tracking_recipe in ("sonic_release_no_contact", "sonic_v11_no_contact"),
                heft=args.tracking_recipe == "heft_finetune_no_contact",
        )
    )
    if supply is not None and protection is not None:
        # The bank owner already holds this replay object. Attach protection
        # before the first collection rather than replace the owner's buffer.
        buffer.enable_protection(protection)
    if getattr(args, "wm_prediction", "state_delta") == "velocity_integrator":
        from holomotion.src.env.reference_tracking.motion import CONTROL_DT

        mdp.control_substeps = specification["physics"]["control_substeps"]
        mdp.control_dt = float(model.opt.timestep) * mdp.control_substeps
        if abs(mdp.control_dt - CONTROL_DT) > 1e-10:
            raise ValueError(
                "World-model integration and native control periods differ"
            )
        specification["world_model_integration"] = dict(
            mode=args.wm_prediction, dt=mdp.control_dt,
            control_substeps=mdp.control_substeps,
            substep_coeff=(mdp.control_substeps + 1) / (2 * mdp.control_substeps),
            prediction_dim=35, loss_statistics_dim=70,
            root_linear_velocity="free-joint origin, world frame",
        )
    _startup_progress(args.output, launched, "creating_learner")
    if os.environ.get("HOLOMOTION_XMIMIC_JAX") == "1":
        from holomotion.src.algo.supermimic.jax.jax_learner import JaxNativeLearner

        learner = JaxNativeLearner(args, motion, mdp, buffer)
        learner.clock = clock
        learner.distributed = distributed
        clock.backend_compile_measurement = (
            "Torch callbacks and explicit JAX AOT lower/compile; "
            "physics compilation remains included. No updates are replayed."
        )
        specification["jax_backend"] = learner.metadata()
    else:
        learner = ReferenceLearner(args, motion, mdp, buffer)
    if distributed is not None:
        distributed.broadcast_models(learner)
        specification['data_parallel'] = distributed.metadata(args)
    if getattr(args, "physics_sanity_v1", False):
        from holomotion.src.algo.supermimic.runtime.sample_protection import enable_norm_protection

        enable_norm_protection(learner)
    schedule = UpdateSchedule(
        ScheduleConfig(
            physical_envs=args.num_envs,
            actor_batch_size=args.pi_batch,
            imagination_horizon=args.horizon,
            world_batch_size=args.wm_batch,
            world_window_length=args.wm_window,
            world_batches_per_update=args.wm_batches,
            actor_updates_per_vector_step=args.utd,
            world_updates_per_vector_step=args.utd,
            warmup_vector_steps=args.warmup_steps,
            world_only_updates=args.world_only_updates,
        )
    )
    specification["schedule"] = asdict(schedule.config)
    specification["steady_sample_ratios"] = schedule.ratios()
    specification["parameters"] = {
        name: sum(p.numel() for p in module.parameters())
        for name, module in (
            ("world", learner.wm),
            ("actor", learner.pi),
            ("critic", learner.critic),
        )
    }
    muon_scope = getattr(args, "muon_scope", "none")
    if muon_scope != "none":
        specification["muon"] = {
            name: optimizer.metadata()
            for name, optimizer, scopes in (
                ("world", learner.opt_wm, ("public", "world")),
                ("actor_initial", learner.opt_pi, ("public", "actor")),
                ("critic", learner.opt_v, ("critic",)),
            )
            if muon_scope in scopes and hasattr(optimizer, "metadata")
        }
    atomic_json(args.output / "specification.json", specification)
    continuation_origin = 0
    if args.warmstart_models is not None:
        warm = torch.load(args.warmstart_models, map_location="cpu", weights_only=False)
        if validate_checkpoint(warm, specification):
            raise ValueError("Model-only warm start must use a shared-only actor")
        load_model_weights(warm, learner)
        specification["warmstart_models"] = dict(
            checkpoint_sha256=fingerprint(args.warmstart_models),
            parent_vector_steps=warm["schedule"]["vector_steps"],
            restored="actor, world, critic parameters and normalization buffers",
            reset="optimizers, replay, curriculum, RNG, physical episodes and schedule",
        )
        del warm
        atomic_json(args.output / "specification.json", specification)
    if args.resume is not None:
        if resumed is None:
            resumed = torch.load(args.resume, map_location="cpu", weights_only=False)
        migrating = validate_checkpoint(resumed, specification)
        if args.frozen_moe or args.continue_shared:
            continuation_origin = resumed["specification"].get(
                "continuation_origin", resumed["schedule"]["vector_steps"]
            )
            specification["continuation_origin"] = continuation_origin
        specification["resume"] = dict(
            checkpoint_sha256=fingerprint(args.resume),
            exact_training_resume=False,
            semantics="Learning state restored; physical episodes and histories reset",
            parent_vector_steps=resumed["schedule"]["vector_steps"],
            actor_migrated_from_shared=migrating,
            actor_optimizer=("restored by parameter name for shared actor; fresh for new experts" if args.train_shared_moe else "fresh for new experts") if migrating else "restored",
            frozen_actor=args.frozen_moe and not args.train_shared_moe,
            frozen_observation_norm=args.frozen_moe or args.continue_shared,
        )
        atomic_json(args.output / "specification.json", specification)
    previous_training_wall = (
        0.0 if resumed is None else resumed["training_wall_s"]
    )
    clock.configure(
        max_hours=args.max_hours, training_hours=args.training_hours, resumed=resumed
    )
    active_budget = args.training_hours is not None
    stage3 = getattr(args, "stage3_bank", None) is not None
    stage2_active_ramp = args.stage2_entmax_active_ramp or stage3
    if stage2_active_ramp:
        from holomotion.src.algo.supermimic.models.stage2_entmax import ACTIVE_DENSE_FRACTION, ACTIVE_HARD_TOP2_FRACTION, active_training_ramp, set_routing_progress

        if stage3:
            from holomotion.src.algo.supermimic.models.stage3 import DENSE_FRACTION, HARD_FRACTION, active_ramp
            active_training_ramp = active_ramp
            ACTIVE_DENSE_FRACTION = DENSE_FRACTION
            ACTIVE_HARD_TOP2_FRACTION = HARD_FRACTION
            if args.stage3_residual_gate != "off":
                from functools import partial
                from holomotion.src.algo.supermimic.models.stage3 import residual_gate_ramp

                active_training_ramp = partial(residual_gate_ramp, mode=args.stage3_residual_gate)
                if args.stage3_residual_gate == "warmstart":
                    ACTIVE_DENSE_FRACTION = ACTIVE_HARD_TOP2_FRACTION = 0.0
        specification["stage3_active_ramp" if stage3 else "stage2_entmax_active_ramp"] = dict(
            clock="active_training",
            target_seconds=clock.target,
            dense_until_fraction=ACTIVE_DENSE_FRACTION,
            hard_top2_from_fraction=ACTIVE_HARD_TOP2_FRACTION,
        )
    evaluations = []
    evaluation_wall = 0.0
    evaluator = None
    evaluation_models = None
    evaluation_motion = motion
    external_evaluation = getattr(args, "evaluation_manifest", None)
    if external_evaluation is not None:
        evaluation_motion = None
    if not args.skip_evaluation and args.physics_backend != "isaac_physx":
        # In mixed training the same policy must be scored separately on both
        # original actuator contracts. Construct only one GPU evaluator at a
        # time so neither a second simulation nor graph stays resident.
        if args.actuator_model == "mixed":
            from holomotion.src.env.reference_tracking.model import build_model
            with clock.phase("evaluation_setup"), isolated_rng(args.device):
                evaluation_models = {
                    name: build_model(
                        args.robot_urdf,
                        args.output / "evaluation_models" / name / "g1.xml",
                        self_collisions=args.profile == "paper",
                        actuator_model=name,
                    )
                    for name in ("unitree", "implicit_pd")
                }
            evaluator = True  # Availability marker; GPU evaluator is lazy.
        else:
            with clock.phase("evaluation_setup"), isolated_rng(args.device):
                evaluator = (
                    True if external_evaluation is not None
                    else evaluator_type(
                        model,
                        motion,
                        evaluation_mdp,
                        device=args.device,
                        history_length=args.hist,
                        future_frames=args.goal_frames,
                        capture_graph=args.capture_graph,
                    )
                )

    specification["budget"] = dict(
        clock="active_training" if active_budget else "legacy_wall",
        training_hours=args.training_hours,
        target_active_training_s=clock.target,
        stopping_iteration_fixed=args.budget_mode == "steps",
        compare_wall_runs_at="Matching iteration checkpoints; final iterations may differ",
        compile_exclusion="Observed Torch compilation callbacks only",
    )
    atomic_json(args.output / "specification.json", specification)

    def training_wall():
        return (
            previous_training_wall
            + time.monotonic()
            - launched
            - evaluation_wall
        )

    budget_wall = clock.training_seconds if active_budget else training_wall
    budget_target = clock.target if active_budget else args.max_hours * 3600

    @clock.phase("evaluation")
    def evaluate(label):
        nonlocal evaluation_wall
        nonlocal evaluation_mdp, evaluation_motion
        import gc

        if evaluation_motion is None:
            before = time.monotonic()
            with isolated_rng(args.device):
                _, evaluation_motion, eval_mdp = load_task(
                    robot_urdf=args.robot_urdf, manifest=external_evaluation,
                    output=args.output / "evaluation_reference",
                    device=args.device, profile=args.profile,
                    actor_input=args.actor_input,
                    actor_future_frames=args.goal_frames,
                    goal_stride=args.goal_stride,
                    soft_termination_mode=args.soft_termination_mode,
                    terminate_height=True, terminate_tilt=True,
                    actuator_model=args.actuator_model,
                )
                evaluation_mdp = standard_evaluation_mdp(eval_mdp)
            eval_meta = json.loads(external_evaluation.read_text())
            specification["evaluation_input_sha256"] = {
                str(p): fingerprint(p) for p in (
                    external_evaluation,
                    *(external_evaluation.parent / r["file"]
                      for r in eval_meta["hdf5_shards"]),
                )
            }
            atomic_json(args.output / "specification.json", specification)
            evaluation_wall += time.monotonic() - before
        modes = tuple(evaluation_models) if evaluation_models is not None else (None,)
        paired = getattr(args, "policy_eval_ema_paired", False)
        weights = ("pi", "pi_ema") if paired else (None,)
        for mode, weight_kind in (
            (mode, weight) for mode in modes for weight in weights
        ):
            before = time.monotonic()
            training_before = training_wall()
            scored_label = f"{label}_{mode}" if mode is not None else label
            if paired and weight_kind == "pi_ema":
                scored_label += "_ema"
            progress = lambda value: print(
                json.dumps(dict(phase="evaluation", label=scored_label, **value)),
                flush=True,
            )
            rollout_state = getattr(learner.pi, "_rollout", None)
            instance = evaluator
            try:
                with isolated_rng(args.device):
                    if mode is not None or instance is True:
                        instance = evaluator_type(
                            evaluation_models[mode]
                            if mode is not None else model,
                            evaluation_motion, evaluation_mdp,
                            device=args.device, history_length=args.hist,
                            future_frames=args.goal_frames,
                            capture_graph=args.capture_graph,
                        )
                    if learner.policy_ema is None or weight_kind == "pi":
                        result = instance.evaluate(learner.pi, progress=progress)
                        result["policy_weights"] = "pi"
                    else:
                        policy = learner.policy_ema.evaluation_policy(learner.pi)
                        result = instance.evaluate(policy, progress=progress)
                        result["policy_weights"] = "pi_ema"
                        del policy
                    trace_path = args.output / f"rollout_{scored_label}.pt"
                    torch.save(instance.last_trace, trace_path)
                    result.update(rollout_file=trace_path.name,
                                  rollout_sha256=fingerprint(trace_path))
            finally:
                if hasattr(learner.pi, "_rollout"):
                    learner.pi._rollout = rollout_state
                if mode is not None or evaluator is True:
                    del instance
                    gc.collect()
                    torch.cuda.empty_cache()
            result.update(
                label=scored_label, actuator_model=mode or args.actuator_model,
                goal_sampling=specification["goal_sampling"],
                training_wall_s=training_before,
                active_training_s=clock.training_seconds(),
                world_updates=schedule.world_updates,
                actor_updates=schedule.actor_updates,
                vector_steps=schedule.vector_steps,
            )
            evaluations.append(result)
            evaluation_wall += time.monotonic() - before
            atomic_json(args.output / f"evaluation_{scored_label}.json", result)
            print(json.dumps(dict(phase="evaluation_complete", label=scored_label,
                                  normalized_return=result["normalized_return"],
                                  failed_clips=result["failed_clips"],
                                  evaluated_clips=result["evaluated_clips"])), flush=True)

    @clock.phase("checkpoint")
    def save(label):
        progress_report.flush()
        if supply is not None:
            flush_reference_audit()
        with isolated_rng(args.device):
            diagnostic = dynamics_diagnostics(
                learner, seed=args.seed + 997, horizon=args.wm_window
            )
        diagnostic.update(
            vector_steps=schedule.vector_steps,
            world_updates=schedule.world_updates,
        )
        atomic_json(args.output / f"world_diagnostic_{label}.json", diagnostic)
        restartable_supply = (
            supply if supply is not None and supply.publication == "pages"
            and supply.ram_reuse == "off" else None
        )
        bundle = capture_learning_state(
            learner, buffer, schedule, env, reference_supply=restartable_supply
        )
        if supply is not None:
            bundle["reference_supply"] = supply.state_dict(final=True)
            bundle["reference_resume_available"] = restartable_supply is not None
        if args.deterministic:
            bundle["repeatability_state"] = capture_repeatability_state(
                env, learner.pi, history
            )
        bundle.update(
            scope="Learning state with replay; physical episodes reset on resume",
            specification=specification,
            training_wall_s=training_wall(),
            active_training_s=clock.training_seconds(),
            timing=clock.report(),
            monitor=vars(episode_monitor).copy(),
            training_reward_points=reward_area.points,
            training_reward_iteration_points=iteration_reward_points,
        )
        if stage2_active_ramp:
            scale, entmax_progress = active_training_ramp(bundle["active_training_s"] / clock.target)
            bundle["routed_expert_output_scale"] = scale
            bundle["stage2_entmax_progress"] = entmax_progress
        path = args.output / f"checkpoint_{label}.pt"
        temporary = path.with_suffix(".pt.tmp")
        torch.save(bundle, temporary)
        temporary.replace(path)
        checkpoint_sha256 = fingerprint(path)
        if supply is not None or getattr(args, "checkpoint_evaluation_hook", None):
            from holomotion.src.algo.supermimic.runtime.policy_export import export_policy

            export_policy(path, bundle, args, checkpoint_sha256)
        atomic_json(
            args.output / "latest_checkpoint.json",
            dict(
                path=path.name,
                sha256=checkpoint_sha256,
                vector_steps=schedule.vector_steps,
                actor_updates=schedule.actor_updates,
                training_wall_s=training_wall(),
            ),
        )
        return path

    history = torch.zeros(
        args.num_envs, args.hist, mdp.obs_dim, device=args.device
    )
    episode_monitor = EpisodeMonitor()
    reward_area = (
        TrainingRewardArea(
            horizon_seconds=clock.target, tail_seconds=min(300.0, clock.target)
        )
        if active_budget
        else TrainingRewardArea()
    )
    iteration_reward_points = []

    def enter_routed_stage():
        learner.enter_routed_stage()
        if muon_scope in ("public", "actor"):
            specification["muon"]["actor_routed"] = learner.opt_pi.metadata()
            atomic_json(args.output / "specification.json", specification)

    if resumed is not None:
        # Checkpoint at the boundary can be saved before the stage switch.
        routed_checkpoint = any(".shared_experts." in key for key in resumed["pi"])
        if args.shared_stage_steps and routed_checkpoint:
            if resumed["schedule"]["vector_steps"] < args.shared_stage_steps:
                raise ValueError("Routed checkpoint precedes stage boundary")
            enter_routed_stage()
        elif args.shared_stage_steps and resumed["schedule"]["vector_steps"] > args.shared_stage_steps:
            raise ValueError("Shared checkpoint exceeds stage boundary")
        restore_learning_state(
            resumed, learner, buffer, schedule, env,
            migrate_shared=migrating, reference_supply=supply,
        )
        resume_reference = None
        if getattr(args, "physics_sanity_v1", False):
            from holomotion.src.algo.supermimic.runtime.sample_protection import audit_norms

            specification["protected_learning_state"] = dict(
                repair_class="physics_sample_guard_v1",
                replay=buffer.protection_audit,
                normalization=audit_norms(learner),
                source_checkpoint_sha256=specification["resume"][
                    "checkpoint_sha256"
                ],
                statistical_scope="Protected continuation; do not pool with unchanged history-only runs",
            )
            atomic_json(
                args.output / "protected_resume_audit.json",
                specification["protected_learning_state"],
            )
            atomic_json(args.output / "specification.json", specification)
        vars(episode_monitor).update(resumed["monitor"])
        for point in resumed["training_reward_points"]:
            reward_area.observe(*point)
        iteration_reward_points.extend(
            resumed.get("training_reward_iteration_points", [])
        )
        del resumed
    policy_progress = None
    active_snapshots = args.policy_snapshot_active_minutes > 0
    if active_snapshots or args.policy_snapshot_minutes > 0:
        from holomotion.src.algo.supermimic.runtime.policy_progress import PolicyProgressSnapshots

        policy_progress = PolicyProgressSnapshots(
            args.output,
            learner.pi,
            specification,
            schedule,
            training_wall,
            args.policy_snapshot_active_minutes
            if active_snapshots
            else args.policy_snapshot_minutes,
            None if active_snapshots else args.max_hours * 3600,
            active_clock=clock.training_seconds if active_snapshots else None,
            ema_parameters=(lambda: learner.policy_ema.shadow)
            if learner.policy_ema is not None
            else None,
        )
        if active_snapshots:
            with clock.phase("policy_snapshot"):
                policy_progress.initial()
        else:
            policy_progress.initial()
    if evaluator is not None and os.environ.get("HOLOMOTION_FINAL_EVAL_ONLY") != "1":
        if args.physics_backend != "isaac_physx":
            evaluate("resumed" if args.resume is not None else "initial")
    _startup_progress(args.output, launched, "saving_start_checkpoint")
    save("resumed" if args.resume is not None else "initial")
    if hasattr(learner.pi, "begin_rollout"):
        learner.pi.begin_rollout()
    metrics = []
    next_checkpoint = (
        (math.floor(budget_wall() / (args.checkpoint_minutes * 60)) + 1)
        * args.checkpoint_minutes
        * 60
    )
    next_evaluation = (
        (math.floor(budget_wall() / (args.evaluate_minutes * 60)) + 1)
        * args.evaluate_minutes
        * 60
    )
    recent = []
    print(
        json.dumps(
            dict(
                phase="training_clock_started",
                budget_clock="active_training"
                if active_budget
                else "legacy_wall",
                target_active_training_s=clock.target,
                startup_timing=clock.report(),
            )
        ),
        flush=True,
    )
    process_origin = os.environ.get("HOLOMOTION_BUDGET_ORIGIN_MONOTONIC")

    def startup_training_budget():
        if process_origin is None:
            return None
        phases = clock.report()["phase_wall_s"]
        excluded = sum(phases.get(name, 0.0) for name in ("checkpoint", "evaluation", "evaluation_setup"))
        return time.monotonic() - float(process_origin) - excluded

    resource_window = None
    first_process_step = schedule.vector_steps + 1
    common_active_seconds = 0.0
    while keep_training(args, schedule, 0.0 if active_budget else training_wall()):
        if active_budget:
            local_active_seconds = clock.training_seconds()
            common_active_seconds = (
                local_active_seconds if distributed is None
                else distributed.common_seconds(local_active_seconds)
            )
            if common_active_seconds >= clock.target:
                break
        if process_origin is not None and startup_training_budget() >= 3600:
            break
        if (args.shared_stage_steps and schedule.vector_steps >= args.shared_stage_steps
            and not hasattr(learner.pi.net.layers[0], "shared_experts")):
            enter_routed_stage()
            print(json.dumps(dict(phase="routed_stage", vector_steps=schedule.vector_steps)), flush=True)
        clock.set_phase("training")
        if active_budget:
            active_seconds = (
                common_active_seconds if distributed is not None
                else clock.training_seconds() if schedule.vector_steps else 0.0
            )
            active_training_progress = active_seconds / clock.target
        if stage2_active_ramp:
            expert_scale, entmax_progress = active_training_ramp(active_training_progress)
            previous_mode = getattr(learner, "_stage2_route_mode", None)
            set_routing_progress(learner, entmax_progress)
            learner.pi.set_routed_expert_output_scale(expert_scale)
            stage2_layer = learner.pi.net.layers[0]
            stage2_layer.stage2_measure_routing = (schedule.vector_steps + 1) % args.log_steps == 0
            if previous_mode != learner._stage2_route_mode:
                print(json.dumps(dict(phase="stage3_entmax_route" if stage3 else "stage2_entmax_route",
                                      vector_steps=schedule.vector_steps,
                                      active_training_s=active_seconds,
                                      mode=learner._stage2_route_mode,
                                      alpha=1 + entmax_progress,
                                      routed_expert_output_scale=expert_scale)), flush=True)
        collection_start = time.monotonic()
        with torch.no_grad():
            observation = mdp.add_noise(
                mdp.obs(env.state(), env.a_prev, env.xi, env.f)
            )
            fresh = env.ep_step == 0
            history = torch.where(
                fresh[:, None, None],
                observation[:, None].expand_as(history),
                torch.cat((history[:, 1:], observation[:, None]), 1),
            )
            goal = motion.goal(env.f, args.goal_frames)
            update_actor_norm = not (
                args.frozen_parent_policy is not None or args.frozen_moe or args.continue_shared
                or args.warmstart_models is not None or stage3
                or (args.shared_stage_steps and schedule.vector_steps >= args.shared_stage_steps)
            )
            protected = getattr(args, "physics_sanity_v1", False)
            actor_norm_before = None
            if (
                protected
                and update_actor_norm
                and args.normalization_timing == "before_action"
            ):
                from holomotion.src.algo.supermimic.runtime.sample_protection import snapshot_norm

                actor_norm_before = (
                    snapshot_norm(learner.pi.obs_norm),
                    snapshot_norm(learner.pi.goal_norm),
                )
            if update_actor_norm and args.normalization_timing == "before_action":
                learner.pi.obs_norm.update(observation)
                learner.pi.goal_norm.update(goal)
            action = (
                learner.pi.rollout_action(observation, goal, fresh)
                if hasattr(learner.pi, "rollout_action")
                else learner.pi(history, goal)
            )
            executed = (
                action + args.action_noise * torch.randn_like(action)
            ).clamp(-20, 20)
            pressure.before_launch()
            transition = env.step(executed)
            episode_monitor.add(transition)
            admitted = buffer.add(transition)
            if supply is None and hasattr(motion, "record_visits"):
                motion.record_visits(transition["f"])
            if supply is not None:
                supply.record_visits(transition["f"] if admitted is None else transition["f"][admitted])
            state, next_state = (
                unflatten_state(transition["s"]),
                unflatten_state(transition["s1"]),
            )
            if protected:
                from holomotion.src.algo.supermimic.runtime.sample_protection import update_valid_norms, restore_norm

                valid = admitted
                norm_updates = [
                    (
                        learner.wm.in_norm,
                        learner.wm.inputs(
                            state,
                            transition["a"],
                            normalize_xi(
                                buffer.physical_context(transition["xi"])
                            ),
                        ),
                    ),
                    (
                        learner.wm.out_norm,
                        learner.wm.targets(state, next_state),
                    ),
                ]
                if actor_norm_before is not None and not bool(valid.all()):
                    restore_norm(learner.pi.obs_norm, actor_norm_before[0])
                    restore_norm(learner.pi.goal_norm, actor_norm_before[1])
                    norm_updates.extend(
                        [
                            (learner.pi.obs_norm, observation),
                            (learner.pi.goal_norm, goal),
                        ]
                    )
                if update_actor_norm and args.normalization_timing == "after_collection":
                    norm_updates.extend(
                        [
                            (learner.pi.obs_norm, observation),
                            (learner.pi.goal_norm, goal),
                        ]
                    )
                if distributed is None:
                    update_valid_norms(norm_updates, valid)
                else:
                    distributed.update_norms(norm_updates, valid)
            else:
                learner.wm.in_norm.update(
                    learner.wm.inputs(
                        state,
                        transition["a"],
                        normalize_xi(
                            buffer.physical_context(transition["xi"])
                        ),
                    )
                )
                learner.wm.out_norm.update(
                    learner.wm.targets(state, next_state)
                )
            if (
                update_actor_norm
                and args.normalization_timing == "after_collection"
            ):
                if not protected:
                    learner.pi.obs_norm.update(observation)
                    learner.pi.goal_norm.update(goal)
            mean_reward = float(transition["r"].mean())
        reward_area.observe(budget_wall(), mean_reward)
        world_events, actor_events = schedule.advance()
        if schedule.vector_steps == first_process_step:
            _startup_progress(
                args.output, launched, "first_collection_complete",
                vector_step=schedule.vector_steps,
            )
        if (
            args.wm_normalization == "frozen"
            and schedule.vector_steps == args.warmup_steps
        ):
            learner.wm.in_norm.freeze()
            learner.wm.out_norm.freeze()
            print(
                json.dumps(
                    dict(
                        phase="world_normalization_frozen",
                        vector_steps=schedule.vector_steps,
                        calibration_transitions=int(learner.wm.in_norm.count),
                        input_floor=0.01,
                        output_floor=learner.ERR_FLOOR.tolist(),
                    )
                ),
                flush=True,
            )
        iteration_reward_points.append([schedule.vector_steps, mean_reward])
        rate = args.lr * (
            0.03
            + 0.97
            * 0.5
            * (
                1
                + math.cos(
                    math.pi
                    * min(schedule.world_updates / args.lr_decay_updates, 1.0)
                )
            )
        )
        if getattr(args, "optimization_schedule", "baseline") == "blink_lr":
            from holomotion.src.algo.supermimic.learner.learning_rate_schedule import blink_learning_rate

            if active_budget:
                rate = blink_learning_rate(active_training_progress, 1.0, args.lr)
            else:
                rate = blink_learning_rate(
                    schedule.vector_steps, args.max_vector_steps, args.lr
                )
        if getattr(args, "optimization_schedule", "baseline") == "constant":
            rate = args.lr
        learner.set_learning_rate(rate)
        event = dict(
            vector_step=schedule.vector_steps,
            real_mean_step_reward=mean_reward,
            learning_rate=rate,
            collection_seconds=time.monotonic() - collection_start,
        )
        if stage2_active_ramp:
            event["entmax_schedule_progress"] = entmax_progress
            event["routed_expert_output_scale"] = expert_scale
            if stage2_layer.stage2_measure_routing:
                event.update({key: float(value) for key, value in stage2_layer.stage2_stats.items()})
        for _ in range(world_events):
            update_start = time.monotonic()
            values = [learner.wm_update() for _ in range(args.wm_batches)]
            if supply is not None:
                supply.note_update("world")
            event["world_mean_window_loss"] = float(
                torch.stack([value[0] for value in values]).mean()
            )
            event["world_last_step_delta_normalized_mse"] = float(
                torch.stack([value[1] for value in values]).mean()
            )
            event["world_gradient_norm"] = float(
                learner.last_world_gradient_norm
            )
            event["world_update_seconds"] = time.monotonic() - update_start
            schedule.complete_world()
            if schedule.world_updates == 1:
                print(
                    json.dumps(
                        dict(
                            phase="first_world_update_complete",
                            vector_step=schedule.vector_steps,
                            torch_allocated_bytes=torch.cuda.memory_allocated(
                                args.device
                            ),
                            torch_reserved_bytes=torch.cuda.memory_reserved(
                                args.device
                            ),
                        )
                    ),
                    flush=True,
                )
        for _ in range(actor_events):
            update_start = time.monotonic()
            loss, value_loss, imagined, gradient, survival = (
                learner.policy_update()
            )
            if supply is not None:
                supply.note_update("actor")
            event.update(
                actor_loss=float(loss),
                critic_loss=float(value_loss),
                imagined_mean_normalized_return=float(imagined),
                actor_gradient_norm=float(gradient),
                imagined_survival=float(survival),
            )
            if args.value_upper_bound and not args.no_critic:
                event["value_upper_bound"] = learner._value_upper_bound
                event.update({
                    "value_bound_" + key: float(value)
                    for key, value in learner.last_value_bound_stats.items()
                })
            event["actor_update_seconds"] = time.monotonic() - update_start
            schedule.complete_actor()
            if schedule.actor_updates == 1:
                if distributed is not None:
                    distributed.assert_synced(learner)
                    print(json.dumps(dict(phase="stage1_rank_parity", passed=True,
                                          **distributed.metadata(args))), flush=True)
                print(
                    json.dumps(
                        dict(
                            phase="first_actor_update_complete",
                            vector_step=schedule.vector_steps,
                            actor_loss=float(loss),
                            actor_gradient_norm=float(gradient),
                            torch_allocated_bytes=torch.cuda.memory_allocated(
                                args.device
                            ),
                            torch_reserved_bytes=torch.cuda.memory_reserved(
                                args.device
                            ),
                        )
                    ),
                    flush=True,
                )
        recent.append(event)
        if schedule.vector_steps % args.log_steps == 0:
            if resource_gate is not None:
                phase_times = clock.report()["phase_wall_s"]
                current_window = (
                    schedule.vector_steps, schedule.world_updates,
                    schedule.actor_updates, clock.training_seconds(),
                    phase_times.get("compilation", 0.0),
                )
                if resource_window is not None:
                    delta = tuple(a - b for a, b in zip(
                        current_window, resource_window, strict=True
                    ))
                    if resource_window[0] >= args.warmup_steps:
                        routed_steps = (
                            max(
                                0, current_window[0] - max(
                                    resource_window[0], args.shared_stage_steps
                                ),
                            )
                            if args.shared_stage_steps else 0
                        )
                        resource_gate.observe_foreground(
                            (*delta[:3], routed_steps),
                            delta[3], compilation_s=delta[4],
                        )
                resource_window = current_window
            summary = dict(
                phase="training",
                observation_monotonic_s=time.monotonic(),
                startup_training_budget_s=startup_training_budget(),
                vector_steps=schedule.vector_steps,
                world_updates=schedule.world_updates,
                actor_updates=schedule.actor_updates,
                training_wall_s=training_wall(),
                active_training_s=clock.training_seconds(),
                budget_elapsed_s=budget_wall(),
                timing=clock.report(),
                sample_counts=schedule.ratios(),
                mean={
                    key: sum(value[key] for value in recent if key in value)
                    / sum(key in value for value in recent)
                    for key in sorted(
                        {key for value in recent for key in value}
                    )
                    if key != "vector_step"
                },
                peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(
                    args.device
                ),
            )
            summary.update(
                torch_allocated_bytes=torch.cuda.memory_allocated(args.device),
                torch_reserved_bytes=torch.cuda.memory_reserved(args.device),
                warp_mempool_used_bytes=wp.get_mempool_used_mem_current(
                    args.device
                ),
            )
            summary["cache_pressure"] = pressure.summary()
            for name in ("reset_guard", "reset_velocity_guard"):
                guard = getattr(env, name, None)
                if guard is not None:
                    summary[name] = guard.summary()
            if supply is not None:
                summary["reference_supply"] = supply.state_dict(detailed=False)
            summary["physics_status"] = env.status_summary(
                include_world_bits=False
            )
            summary["training_monitor"] = episode_monitor.summary(
                vector_steps=schedule.vector_steps,
                training_seconds=budget_wall(),
            )
            summary["training_reward_area"] = reward_area.summary(
                summary["budget_elapsed_s"]
            )
            metrics.append(summary)
            recent = []
            with clock.phase("reporting"):
                if supply is not None:
                    flush_reference_audit()
                progress_report.write(summary)
        if policy_progress is not None:
            with clock.phase("policy_snapshot"):
                policy_progress.due()
        elapsed = budget_wall()
        if supply is not None:
            supply.tick(env.f, execution_leases=learner._execution_leases)
        if args.budget_mode == "steps" or args.checkpoint_steps > 0:
            checkpoint_due = (schedule.vector_steps >= args.checkpoint_start_step and iteration_due(
                schedule.vector_steps - continuation_origin, args.checkpoint_steps
            ))
        else:
            checkpoint_due = elapsed >= next_checkpoint
        if args.budget_mode == "steps" or args.evaluate_steps > 0:
            scheduled_evaluation = (schedule.vector_steps >= args.evaluate_start_step and iteration_due(
                schedule.vector_steps - continuation_origin, args.evaluate_steps
            ))
        else:
            scheduled_evaluation = elapsed >= next_evaluation
        evaluation_due = (
            args.physics_backend != "isaac_physx"
            and evaluator is not None
            and scheduled_evaluation
            and not ((args.frozen_moe or args.continue_shared or args.warmstart_models is not None)
                     and args.budget_mode == "steps"
                     and schedule.vector_steps >= args.max_vector_steps)
        )
        if checkpoint_due or evaluation_due:
            checkpoint_path = save(f"step_{schedule.vector_steps:07d}")
        if checkpoint_due and getattr(args, "checkpoint_evaluation_hook", None):
            from holomotion.src.algo.supermimic.runtime.checkpoint_evaluation import run_checkpoint_evaluation
            with clock.phase("evaluation"), isolated_rng(args.device):
                torch.cuda.synchronize(args.device)
                hook_started = time.monotonic()
                run_checkpoint_evaluation(args.checkpoint_evaluation_hook, checkpoint_path,
                                          schedule.vector_steps, args.output)
                evaluation_wall += time.monotonic() - hook_started
        if checkpoint_due:
            next_checkpoint += args.checkpoint_minutes * 60
        if evaluation_due:
            evaluate(f"step_{schedule.vector_steps:07d}")
            next_evaluation += args.evaluate_minutes * 60
    if distributed is not None:
        distributed.assert_synced(learner)
        print(json.dumps(dict(phase="stage1_final_rank_parity", passed=True,
                              **distributed.metadata(args))), flush=True)
    startup_training_budget_end = startup_training_budget()
    clock.set_phase("finalization")
    if supply is None and hasattr(motion, "coverage"):
        atomic_json(args.output / "reference_coverage.json", motion.coverage())
    if resource_gate is not None:
        atomic_json(args.output / "reference_resource_windows.json",
                    resource_gate.foreground_windows())
    if policy_progress is not None:
        if active_snapshots:
            with clock.phase("policy_snapshot"):
                policy_progress.final()
        else:
            policy_progress.final()
    training_budget_end_wall = training_wall()
    training_budget_end = budget_wall()
    training_reward_area = reward_area.summary(training_budget_end)
    training_reward_area["clock"] = (
        "active_training" if active_budget else "legacy_wall"
    )
    if active_budget:
        training_reward_area["metric"] = (
            "real_training_reward_active_time_area_v1"
        )
    atomic_json(
        args.output / "training_reward_area.json", training_reward_area
    )
    atomic_json(
        args.output / "training_reward_curve.json",
        dict(
            columns=[
                "active_training_s" if active_budget else "training_wall_s",
                "real_mean_step_reward",
            ],
            budget_clock="active_training" if active_budget else "legacy_wall",
            points=reward_area.points,
            summary=training_reward_area,
        ),
    )
    atomic_json(
        args.output / "training_reward_iteration_curve.json",
        dict(
            columns=["vector_steps", "real_mean_step_reward"],
            points=iteration_reward_points,
            budget_mode=args.budget_mode,
            physical_envs=args.num_envs,
            updates=schedule.state_dict(),
            mean_step_reward=(
                math.fsum(point[1] for point in iteration_reward_points)
                / max(1, len(iteration_reward_points))
            ),
        ),
    )
    save("final")
    if evaluator is not None and (
        not evaluations
        or evaluations[-1]["vector_steps"] != schedule.vector_steps
    ):
        evaluate("final")
    if evaluations:
        if evaluation_models is not None:
            final_rows = [
                r for r in evaluations
                if r["vector_steps"] == schedule.vector_steps
            ]
            if getattr(args, "policy_eval_ema_paired", False):
                from holomotion.src.algo.supermimic.learner.policy_ema import paired_evaluation_summary

                paired_result = paired_evaluation_summary(
                    final_rows, tuple(evaluation_models),
                    decay=args.policy_eval_ema_decay,
                )
                atomic_json(
                    args.output / "evaluation_final_paired.json",
                    paired_result,
                )
                last_results = paired_result["weights"]["pi"]
            else:
                last_results = {
                    r["actuator_model"]: r for r in final_rows
                }
            if set(last_results) != set(evaluation_models):
                raise RuntimeError("Both actuator evaluations must complete")
            atomic_json(args.output / "evaluation_final.json", dict(
                final_policy_evaluation=True, actuator_results=last_results))
        else:
            atomic_json(
                args.output / "evaluation_final.json",
                dict(evaluations[-1], final_policy_evaluation=True),
            )
    changed = [
        name
        for name, digest in source_hashes.items()
        if fingerprint(repository / name) != digest
    ]
    if changed:
        raise RuntimeError(f"Source changed during the experiment: {changed}")
    reported_training_wall = training_wall()
    return dict(
        scope="Bounded reference-method training; reproduction quality requires the complete-clip evaluations",
        specification=specification,
        reference_supply=(
            supply.state_dict(final=True) if supply is not None else None
        ),
        clock=schedule.state_dict(),
        sample_counts=schedule.ratios(),
        reset_sampling=(env.reset_sampler.summary()
                        if getattr(env, "reset_sampler", None) is not None
                        else dict(mode="legacy")),
        world_statistics=dict(
            input_count=float(learner.wm.in_norm.count),
            output_count=float(learner.wm.out_norm.count),
            frozen=bool(learner.wm.in_norm.frozen)
            if args.wm_normalization == "frozen"
            else False,
        ),
        training_wall_s=reported_training_wall,
        training_budget_end_wall_s=training_budget_end_wall,
        training_reward_area=training_reward_area,
        post_training_finalization_wall_s=(
            reported_training_wall - training_budget_end_wall
        ),
        active_training_s=clock.training_seconds(),
        startup_training_budget_s=startup_training_budget_end,
        budget_clock="active_training" if active_budget else "legacy_wall",
        budget_elapsed_s=training_budget_end,
        **({} if distributed is None else dict(
            common_active_training_s=common_active_seconds,
            global_collected_real_transitions=schedule.config.physical_envs * distributed.size * schedule.vector_steps,
        )),
        budget_target_s=budget_target,
        budget_overrun_s=max(0.0, training_budget_end - budget_target),
        budget_check_boundary="Completed vector step and scheduled updates",
        timing=clock.report(),
        evaluation_wall_s=evaluation_wall,
        resumed_from=specification.get("resume"),
        physical_episode_restart=bool(args.resume is not None),
        process_wall_s=time.monotonic() - launched,
        cache_pressure=pressure.summary(),
        evaluations=evaluations,
        metrics=metrics,
        promotion_accepted=False,
        paper_reference_target_observed=None if args.actuator_model == "mixed" else bool(
            evaluations
            and evaluations[-1]["evaluated_clips"] == 40
            and evaluations[-1]["normalized_return"] >= 0.82
        ),
        physics_status=env.status_summary(),
        reset_guards={
            name: getattr(env, name).summary()
            for name in ("reset_guard", "reset_velocity_guard")
            if getattr(env, name, None) is not None
        },
        peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(
            args.device
        ),
    )


def execute(args, *, distributed=None):
    if getattr(args, "stage1_data_parallel", None) is not None and distributed is None:
        raise ValueError("Stage 1 data parallelism must be launched through the distributed entry")
    operation = run if distributed is None else partial(run, distributed=distributed)
    if args.physics_backend == "isaac_physx":
        from holomotion.src.algo.supermimic.runtime.runtime import execute_isaac

        return execute_isaac(args)
    if getattr(args, "benchmark_plants", None) is not None:
        from holomotion.src.utils.warp_cache import (
            benchmark_cache_defaults, training_cache,
        )
        with training_cache(defaults=benchmark_cache_defaults(args.device)):
            return execute_local(args, operation=operation)
    return execute_local(args, operation=operation)


def execute_local(args, *, completion=None, operation=run):
    from holomotion.src.algo.supermimic.config import validate_critic_k2_fma_backend
    validate_critic_k2_fma_backend(args, os.environ)
    launched = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(
        args.output / "run_status.json",
        dict(completed=False, phase="starting"),
    )

    notified = False

    def notify(succeeded):
        nonlocal notified
        if completion is not None and not notified:
            completion.send(dict(succeeded=succeeded))
            notified = True

    def record_failure(error):
        import traceback

        if hasattr(error, "physics_diagnostic"):
            import torch

            torch.save(
                error.physics_diagnostic, args.output / "physics_failure.pt"
            )
        (args.output / "error.txt").write_text(traceback.format_exc())
        atomic_json(
            args.output / "run_status.json",
            dict(completed=False, phase="failed"),
        )

    try:
        from holomotion.src.algo.supermimic.runtime.runtime import physics_runtime

        _startup_progress(args.output, launched, "initializing_runtime")
        with physics_runtime(args):
            try:
                report = operation(args, launched=launched)
                atomic_json(args.output / "report.json", report)
                atomic_json(
                    args.output / "run_status.json",
                    dict(completed=True, phase="finished"),
                )
            except BaseException as error:
                # Persist failure before Kit shutdown can terminate its process.
                record_failure(error)
                notify(False)
                raise
            notify(True)
        return report
    except BaseException as error:
        record_failure(error)
        notify(False)
        raise
