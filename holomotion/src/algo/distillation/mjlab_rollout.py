"""Teacher BC and continuous-takeover DAgger on the saved MJLab task.

Run this entry on the allocated GPU node. It loads the teacher in place;
no model downloader, critic, optimizer or PPO training is constructed.
"""
from __future__ import annotations
from holomotion.src.utils.import_targets import load_saved_config

from holomotion.src.utils.config_io import load_config

import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from holomotion.src.core.representation.trajectory_contract import TrajectoryContract
from holomotion.src.data.rollout.windows import write_episode
from holomotion.src.data.rollout.labels import reference_locomotion_labels
from holomotion.src.utils.runtime_inputs import require_new_output
from holomotion.src.utils.runtime_inputs import verify_input_file
from holomotion.src.data.rollout.collection_runtime import EpisodeWriter
from holomotion.src.data.rollout.collection_runtime import numpy_batch
from holomotion.src.data.rollout.collection_runtime import resolve_collector_device
from holomotion.src.data.rollout.reference_selection import prepare_source_views
from holomotion.src.data.rollout.reference_selection import dataset_source_probabilities
from holomotion.src.data.rollout.reference_selection import collector_reference_keys


def numpy(value):
    return value.detach().cpu().numpy().copy()


def physical_frame(env, contract, *, as_tensors=False):
    """Record link-origin twist and teacher-order joints before action execution."""
    from holomotion.src.core.math.rotations import quaternion_to_matrix
    from holomotion.src.core.representation.link_observation.link_observation import quat_apply_wxyz
    from holomotion.src.core.representation.link_observation.link_observation import quat_conjugate_wxyz
    def rot6d(quat):
        matrix = quaternion_to_matrix(quat)
        return torch.cat((matrix[..., :, 0], matrix[..., :, 2]), -1)
    robot = env.runtime.adapter.read()
    ids = [list(env.lifecycle.body_names).index(name) for name in contract.link_names]
    origin = robot.env_origins
    root = robot.root_pos_w - origin
    links = torch.cat((robot.body_pos_w[:, ids] - origin[:, None],
                       rot6d(robot.body_quat_wxyz[:, ids])), -1).flatten(1)
    twist = env.runtime.adapter.root_link_velocity_from_qpos_qvel()
    local_angular = quat_apply_wxyz(quat_conjugate_wxyz(robot.root_quat_wxyz), twist[:, 3:])
    state = torch.cat((root, rot6d(robot.root_quat_wxyz), twist,
                       robot.joint_pos, robot.joint_vel, links), -1)
    values = dict(state=state,
                  qpos=torch.cat((root, robot.root_quat_wxyz, robot.joint_pos), -1),
                  qvel=torch.cat((twist[:, :3], local_angular, robot.joint_vel), -1))
    return values if as_tensors else {name: numpy(value) for name, value in values.items()}


def cache_annotations(env, allowed_sources):
    """Annotate cached references; IDs originate from the filtered manifest."""
    allowed_sources = {allowed_sources} if isinstance(allowed_sources, str) else set(allowed_sources)
    batch = env.cache.current_batch
    result = []
    for index, key in enumerate(batch.raw_motion_keys):
        metadata = env.dataset.clips[key].get("metadata", {})
        source_id = metadata.get("source_id")
        if source_id not in allowed_sources:
            raise ValueError("An unrequested source reached the native collection cache")
        length = int(batch.lengths[index])
        arrays = {name: numpy(batch.tensors[name][index, :length])
                  for name in ("ref_dof_pos", "ref_root_pos", "ref_root_rot", "ref_rg_pos")}
        eligible, annotations = reference_locomotion_labels(
            arrays, list(env.composed.robot.dof_names), list(env.observation.fk.body_names), source_id)
        result.append(dict(motion_key=batch.motion_keys[index], raw_motion_key=key,
                           source_id=source_id,
                           origin_motion_family_id=metadata["imitation_family_id"],
                           split=metadata["imitation_split"],
                           eligible=eligible, label_annotations=annotations))
    return result


def make_environment_config(saved, recipe, views, args, rank, world, output, *, reference_inventory="rank_shard"):
    """Preserve the saved task, with explicit data and allocation overrides."""
    from omegaconf import OmegaConf, open_dict
    cfg = OmegaConf.create(OmegaConf.to_container(saved, resolve=True))
    selected = json.loads(Path(views["splits"][args.split]["manifest"]).read_text())
    if reference_inventory not in {"rank_shard", "global"}:
        raise ValueError("Unknown reference inventory scope")
    global_source = reference_inventory == "global"
    if global_source:
        if (args.split != "train" or recipe["dataset"].get("sampling_strategy", "uniform") not in {"uniform", "source_adaptive"}
                or not recipe["dataset"].get("source_probabilities")):
            raise ValueError("Global inventory is for source-prior Model-Based RL training")
        # Ranks distribute sampling work, not inventory. A rare source may have
        # fewer clips than ranks; the original source_fixed sampler draws from
        # the same complete pool with each rank's existing independent seed.
        keys = sorted(selected["clips"])
        if args.max_reference_clips:
            keys = keys[:args.max_reference_clips]
    else:
        adaptive_train = args.split == "train" and recipe["dataset"].get("sampling_strategy") == "source_adaptive"
        keys = collector_reference_keys(
            selected["clips"], rank=rank, world=world,
            source_probabilities=dataset_source_probabilities(recipe["dataset"]) if adaptive_train else None,
            max_reference_clips=args.max_reference_clips,
        )
    with open_dict(cfg):
        cfg.num_envs = cfg.env.config.num_envs = args.num_envs
        cfg.experiment_dir = str(output / "native")
        cfg.env.config.seed = int(saved.env.config.seed)
        if recipe.get("collection", {}).get("unloaded_robot", False):
            # Load the original checkpoint on the stock G1. Keep its training
            # config for Actor construction and alter only the rollout environment.
            for domain_rand in (cfg.domain_rand, cfg.env.config.domain_rand):
                domain_rand.pop("payload_mass_com", None)
                domain_rand.pop("wrist_load", None)
        native_runtime = recipe.get("native_runtime", {})
        if set(native_runtime) - {"epa_horizon_face_bound"}:
            raise ValueError("Unsupported native collection allocation override")
        if "epa_horizon_face_bound" in native_runtime:
            enabled = native_runtime["epa_horizon_face_bound"]
            if type(enabled) is not bool:
                raise ValueError("epa_horizon_face_bound must be boolean")
            cfg.mjlab.setdefault("native_capacity", {})
            cfg.mjlab.native_capacity.epa_horizon_face_bound = enabled
        for motion in (cfg.robot.motion, cfg.env.config.robot.motion):
            motion.train_hdf5_roots = [views["splits"][args.split]["manifest"]]
            motion.val_hdf5_roots = None
            motion.handpicked_motion_names = None if global_source and not args.max_reference_clips else keys
            motion.excluded_motion_names = None
            separate_validation = args.split == "val" and recipe["dataset"].get("validation_source_ids") is not None
            motion.sampling_strategy = "uniform" if separate_validation else recipe["dataset"].get("sampling_strategy", "uniform")
            # Nonempty priors enable source_fixed even when strategy says uniform.
            motion.source_sampling.probabilities = {} if separate_validation else dataset_source_probabilities(recipe["dataset"])
            if separate_validation:
                # Uniform validation has no source quotas to charge replays to.
                # Preserve replay triggers/probability/retries and training budgets.
                motion.failure_replay.count_against_source_budget = False
            if not separate_validation and recipe["dataset"].get("source_adaptive") is not None:
                motion.source_adaptive = deepcopy(recipe["dataset"]["source_adaptive"])
            motion.cache.max_num_clips = args.cache_clips
    Path(cfg.experiment_dir).mkdir(parents=True)
    return cfg, keys


def preflight_run(recipe, args):
    """Check collector handoff files and split without allocating a device."""
    require_new_output(Path(args.output) / args.split)
    teacher, dataset = recipe["teacher"], recipe["dataset"]
    files = {
        "saved_config": verify_input_file("saved_config", teacher["saved_config"],
                                        expected_sha256=teacher.get("expected_saved_config_sha256")),
        "teacher_actor": verify_input_file("teacher_actor", Path(teacher["actor_directory"]) / "model.safetensors",
                                         expected_bytes=teacher.get("expected_actor_bytes"),
                                         expected_sha256=teacher.get("expected_actor_sha256")),
    }
    for split in ("train", "val"):
        key = f"{split}_manifest"
        files[key] = verify_input_file(key, dataset[key], expected_sha256=dataset.get(f"{key}_sha256"))
    if args.stage == "dagger":
        if not args.student_checkpoint or args.dagger_round < 1:
            raise ValueError("DAgger requires a trained student and positive round")
        files["student_checkpoint"] = verify_input_file("student_checkpoint", args.student_checkpoint)
    return dict(status="preflight_passed", stage=args.stage, split=args.split, files=files,
                shards_verified=False, gpu_runtime_verified=False)


def collect(recipe, args):
    from omegaconf import OmegaConf
    from tensordict import TensorDict
    from holomotion.src.env.mjlab.motion_tracking import MjlabTrackingEnv
    from holomotion.src.models.checkpoints import construct_checkpoint_actor
    from holomotion.src.models.checkpoints import load_actor_strict
    from holomotion.src.utils.config import setup_hydra_resolvers
    setup_hydra_resolvers()
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if int(os.environ.get("LOCAL_WORLD_SIZE", world)) != world:
        raise ValueError("Collection requires all ranks on one node")
    if not torch.cuda.is_available():
        raise RuntimeError("Teacher collection runs only on allocated CUDA GPUs")
    if args.steps_per_rank < 1 or args.num_envs < 1 or args.cache_clips < 1:
        raise ValueError("Collection steps, environment count and cache size must be positive")
    processes_per_gpu=getattr(args,"collector_processes_per_gpu",1)
    physical_gpus=torch.cuda.device_count()
    physical_rank=resolve_collector_device(local_rank,world,int(os.environ.get("LOCAL_WORLD_SIZE",world)),physical_gpus,processes_per_gpu,recipe.get("distributed", {}).get("supported_first_trial_total_gpus"))
    device = torch.device(f"cuda:{physical_rank}")
    torch.cuda.set_device(device)
    output = Path(args.output) / args.split / f"rank_{rank:04d}"
    output.mkdir(parents=True, exist_ok=False)
    env = None
    catalog = None
    writer = EpisodeWriter(getattr(args, "writer_workers", 0), getattr(args, "writer_pending", 16))
    stage_seconds = {}
    timing = getattr(args, "collection_timing", False)
    loop_started = None
    def stamp(name, began):
        if timing:
            stage_seconds[name] = stage_seconds.get(name, 0.0) + time.monotonic() - began
    started = time.monotonic()
    accepted, failed, too_short, vector_steps = 0, 0, 0, 0
    accepted_by_source = {source: 0 for source in dataset_source_probabilities(recipe["dataset"], split=args.split)}
    phase = "prepare_inputs"
    try:
        config_path = Path(recipe["teacher"]["saved_config"])
        config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
        expected_config_hash = recipe["teacher"].get("expected_saved_config_sha256")
        if expected_config_hash and config_hash != expected_config_hash:
            raise ValueError("Teacher saved configuration differs from pinned source")
        saved = load_saved_config(config_path)
        OmegaConf.resolve(saved)
        views = prepare_source_views(recipe["dataset"]["train_manifest"],
            recipe["dataset"]["val_manifest"], output / "reference_views",
            source_probabilities=dataset_source_probabilities(recipe["dataset"]),
            validation_source_probabilities=dataset_source_probabilities(recipe["dataset"], split="val"))
        for split in ("train", "val"):
            expected = recipe["dataset"].get(split + "_manifest_sha256")
            if expected and views["splits"][split]["input_manifest_sha256"] != expected:
                raise ValueError("Original dataset manifest differs from the pinned release")
        actor_file = Path(recipe["teacher"]["actor_directory"]) / "model.safetensors"
        expected_bytes = recipe["teacher"].get("expected_actor_bytes")
        if expected_bytes is not None and actor_file.stat().st_size != expected_bytes:
            raise ValueError("Teacher object size differs from its submission descriptor")
        cfg, keys = make_environment_config(saved, recipe, views, args, rank, world, output)
        OmegaConf.save(cfg, output / "collection_task.yaml")
        env = MjlabTrackingEnv(cfg, device=str(device), rank=rank, world_size=world,
                               mesh_dir=cfg.mjlab.get("mesh_dir"))
        obs = env.reset_all()[0]
        contract = TrajectoryContract(joint_names=tuple(saved.robot.dof_names),
            link_names=tuple(saved.link_observation.link_names)).shortened(recipe["student"].get("horizon", 20))
        if abs(env.runtime.policy_dt - 1 / contract.policy_hz) > 1e-8:
            raise ValueError("Teacher control rate differs from the supervised contract")
        if contract.command_frames != len(saved.link_observation.frame_offsets):
            raise ValueError("Teacher future-frame count differs from the supervised contract")
        phase = "load_teacher"
        teacher = construct_checkpoint_actor(saved,
            TensorDict(obs, batch_size=[env.num_envs], device=device)).to(device)
        teacher_receipt = load_actor_strict(teacher, recipe["teacher"]["actor_directory"])
        expected_actor_hash = recipe["teacher"].get("expected_actor_sha256")
        if expected_actor_hash and teacher_receipt["actor_sha256"] != expected_actor_hash:
            raise ValueError("Teacher Actor differs from pinned source")
        teacher.eval().requires_grad_(False)
        teacher.reset_kv_cache(env.num_envs, device)
        controller = None
        if args.stage == "dagger":
            if not args.student_checkpoint or args.dagger_round < 1:
                raise ValueError("DAgger requires a trained student and positive round")
            from holomotion.src.algo.distillation.trainer import load_student
            from holomotion.src.algo.distillation.dagger import TakeoverDAgger
            student, payload = load_student(args.student_checkpoint, device=str(device), use_ema=True)
            expected_step = getattr(args, "student_step", None)
            if expected_step is not None and int(payload["step"]) != expected_step:
                raise ValueError("DAgger rollout student does not match the requested step")
            if student.contract != contract:
                raise ValueError("DAgger student and teacher contracts differ")
            sparse_recipe = recipe["student"].get("model", {}).get("architecture") == "sparse_moe_flow"
            if sparse_recipe != (payload["model"].get("architecture") == "sparse_moe_flow"):
                raise ValueError("DAgger checkpoint and collector condition schemas differ")
            controller = TakeoverDAgger(env.num_envs, contract, student,
                solver_steps=recipe["student"]["solver_steps"], seed=env.seed_value,
                teacher_future_steps=recipe.get("dagger", {}).get("teacher_future_steps", contract.horizon),
                student_conditioning=recipe.get("dagger", {}).get("student_conditioning", "posterior"),
                prefix_min=args.learner_prefix_min, prefix_max=args.learner_prefix_max,
                mode_weights={mode: 1.0 for mode in recipe["student"]["modes"]})
            del payload
        count = env.num_envs
        sparse = recipe["student"].get("model", {}).get("architecture") == "sparse_moe_flow"
        goal_plan = None
        if sparse:
            from holomotion.src.data.reference.temporal_goals import TemporalGoalPlan
            from holomotion.src.env.mjlab.components.sparse_goals import capture_goals
            goal_plan = TemporalGoalPlan(count, device=device, seed=env.seed_value + 29173,
                                         policy_hz=contract.policy_hz,
                                         localization_noise_m=recipe.get("collection", {}).get("localization_noise_m", 0.0),
                                         target_profile_probabilities=recipe["student"].get("target_profile_probabilities", [0.2, 0.6, 0.2]))
            if recipe.get("collection", {}).get("sparse_condition_schema") != goal_plan.schema:
                raise ValueError("Recipe model and collection goal origins differ")
        rows = [[] for _ in range(count)]
        episodes = [None] * count
        serial = np.zeros(count, np.int64)
        cached = cache_annotations(env, dataset_source_probabilities(recipe["dataset"], split=args.split))
        receipt = dict(backend="mjlab_mujoco_warp", teacher=teacher_receipt,
            epa_horizon_allocation=getattr(env.runtime, "epa_horizon_allocation", None),
            teacher_identity=recipe["teacher"], source_config_sha256=config_hash, source_selection=views,
            contract=asdict(contract), rank=rank, world_size=world,
            num_envs_per_rank=count, assigned_reference_clips=len(keys),
            physical_gpus=physical_gpus, collector_processes_per_gpu=processes_per_gpu, physical_device=str(device),
            stage=args.stage, source_sampling=cfg.robot.motion.sampling_strategy,
            source_probabilities=dict(cfg.robot.motion.source_sampling.probabilities),
            selected_source_ids=list(dataset_source_probabilities(recipe["dataset"], split=args.split)),
            inherited_reward_and_termination=True, no_PPO_or_critic_constructed=True)
        sparse_metadata = (dict(sparse_condition_schema=goal_plan.schema,
            sparse_localization_noise_m=goal_plan.localization_noise_m,
            sparse_profile_probabilities=list(goal_plan.profile_probabilities)) if sparse else {})
        receipt.update(sparse_metadata)
        (output / "runtime_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")

        catalog = (output / "episode_catalog.jsonl").open("xb", buffering=1 << 20)
        catalog_hash = hashlib.sha256()
        catalog_count = 0
        def catalog_write(value):
            raw = (json.dumps(value, separators=(",", ":")) + "\n").encode()
            catalog.write(raw)
            catalog_hash.update(raw)
        catalog_write(dict(schema="joint_sa_episode_catalog_v1", contract=asdict(contract)))
        def record_metadata(meta):
            nonlocal catalog_count
            catalog_write({k: v for k, v in meta.items() if k not in ("contract", "contract_sha256")})
            catalog_count += 1

        def flush(index, branch_complete=False):
            nonlocal accepted, failed, too_short
            records, info = rows[index], episodes[index]
            rows[index], episodes[index] = [], None
            if not records or info is None:
                return
            if controller is not None and not branch_complete:
                failed += 1
                return
            serial[index] += 1
            records[-1]["truncated"] = True
            fall = any(row["terminated"] for row in records)
            failed += int(fall)
            if len(records) < contract.history_steps + contract.horizon - 1:
                too_short += 1
                return
            metadata = {k: v for k, v in info.items() if k != "eligible"}
            metadata.update(episode_id=f"r{rank:04d}_e{index:05d}_{serial[index]:07d}",
                stage="dagger_teacher_takeover" if controller is not None else "teacher_bc",
                dagger_round=args.dagger_round, teacher_step=recipe["teacher"]["iteration"],
                teacher_sha256=teacher_receipt["actor_sha256"],
                backend="mjlab_mujoco_warp", training_eligible=not fall,
                supervision="consecutive_executed_teacher_states_and_actions",
                qpos_layout="root_env_xyz__root_wxyz__teacher_order_joints",
                qvel_layout="root_world_linear__root_local_angular__teacher_order_joint_velocity",
                pd_target_semantics="issued_position_target_before_backend_delay",
                post_state_valid_field=True)
            metadata.update(sparse_metadata)
            if controller is not None:
                metadata.update(branch_anchor_index=contract.history_steps - 1,
                    teacher_future_steps=controller.teacher_future_steps,
                    learner_mask_at_anchor=controller.modes[index],
                    state_restore="not used; teacher takeover ends each learner prefix")
            arrays = {name: np.stack([row[name] for row in records]) for name in records[0]}
            writer.write(output / "episodes", arrays, metadata, contract, split=info["split"], metadata_sink=record_metadata)
            if not fall:
                frames_accepted = controller.teacher_future_steps if controller is not None else len(records)
                accepted += frames_accepted
                accepted_by_source[info["source_id"]] += frames_accepted

        last_log = 0.0
        batched = getattr(args, "batch_state_transfers", False)
        gpu_inputs = getattr(args, "gpu_student_inputs", False)
        loop_started = time.monotonic()
        loop_started_unix = time.time() if timing else None
        with torch.inference_mode():
            while accepted < args.steps_per_rank:
                if time.monotonic() - started > args.max_seconds:
                    raise TimeoutError("Collector quota not reached before the wall limit")
                phase_started = time.monotonic() if timing else 0.0
                clips = numpy(env.command._clip_indices).tolist()
                frames = numpy(env.command._frame_indices).tolist()
                for index, clip in enumerate(clips):
                    if episodes[index] is None:
                        episodes[index] = {**cached[clip], "initial_reference_frame": frames[index]}
                atomic = env.lifecycle.last_snapshot["atomic"]
                proprio = torch.cat([atomic[name].reshape(count, -1) for name in (
                    "actor_projected_gravity", "actor_rel_robot_root_ang_vel", "actor_dof_pos",
                    "actor_dof_vel", "actor_last_action")], -1)
                phase = "teacher_forward"
                action = teacher(TensorDict(obs, batch_size=[count], device=device),
                                 mode="inference", update_obs_norm=False)["actions"]
                if not torch.isfinite(action).all():
                    raise FloatingPointError("Teacher action is nonfinite")
                current_tensors = None
                if batched or gpu_inputs or sparse:
                    current_tensors = dict(proprio=proprio, teacher_action=action,
                        command_values=torch.cat((atomic["actor_link_target_pos"].reshape(count, 5, 14, 3), atomic["actor_link_target_rot6d"].reshape(count, 5, 14, 6)), -1),
                        command_offsets=atomic["actor_link_time_offsets"].reshape(count, 5),
                        command_valid=atomic["actor_link_time_valid"].reshape(count, 5),
                        reference_height=atomic["actor_link_reference_height"].reshape(count),
                        **physical_frame(env, contract, as_tensors=True))
                    if sparse:
                        current_tensors.update(capture_goals(env, contract, goal_plan, current_tensors["qpos"], proprio))
                    current = numpy_batch(current_tensors) if batched else {name: numpy(value) for name, value in current_tensors.items()}
                else:
                    current = dict(proprio=numpy(proprio), teacher_action=numpy(action),
                        command_values=numpy(torch.cat((
                            atomic["actor_link_target_pos"].reshape(count, 5, 14, 3),
                            atomic["actor_link_target_rot6d"].reshape(count, 5, 14, 6)), -1)),
                        command_offsets=numpy(atomic["actor_link_time_offsets"]).reshape(count, 5),
                        command_valid=numpy(atomic["actor_link_time_valid"]).reshape(count, 5),
                        reference_height=numpy(atomic["actor_link_reference_height"]).reshape(count),
                        **physical_frame(env, contract))
                stamp("reference_teacher_snapshot", phase_started)
                phase_started = time.monotonic() if timing else 0.0
                if controller is not None:
                    eligible = [bool(cached[clip]["eligible"][
                        max(0, frame - contract.history_steps + 1):frame + contract.horizon].all())
                        for clip, frame in zip(clips, frames)]
                    action = torch.as_tensor(controller.plan(current, eligible, device_current=current_tensors if gpu_inputs else None), device=device)
                clipped = action.clamp(-env.runtime.clip_actions, env.runtime.clip_actions)
                executed = numpy(clipped)
                pd_target = numpy(env.runtime.default + env.runtime.action_scale * clipped)
                stamp("student_planning_and_action_record", phase_started)
                phase_started = time.monotonic() if timing else 0.0
                phase = "physics_step"
                obs, _, done_tensor, timeout_tensor, _ = env.step(action)
                if batched:
                    after = numpy_batch(dict(**physical_frame(env, contract, as_tensors=True),
                        clip_indices=env.command._clip_indices, frame_indices=env.command._frame_indices,
                        done=done_tensor, timeout=timeout_tensor))
                    after_clips = after.pop("clip_indices").tolist()
                    after_frames = after.pop("frame_indices").tolist()
                    done, timeout = after.pop("done").astype(bool), after.pop("timeout").astype(bool)
                else:
                    after = physical_frame(env, contract)
                    after_clips = numpy(env.command._clip_indices).tolist()
                    after_frames = numpy(env.command._frame_indices).tolist()
                    done, timeout = numpy(done_tensor).astype(bool), numpy(timeout_tensor).astype(bool)
                stamp("physics_and_post_snapshot", phase_started)
                phase_started = time.monotonic() if timing else 0.0
                reset, manual = [], []
                for index, (clip, frame) in enumerate(zip(clips, frames)):
                    boundary = after_clips[index] != clip or after_frames[index] != frame + 1
                    record = {k: v[index].copy() for k, v in current.items()}
                    record.update(executed_action=executed[index], pd_target=pd_target[index],
                        locomotion_eligible=bool(cached[clip]["eligible"][frame]),
                        terminated=bool(done[index] and not timeout[index]),
                        truncated=bool(timeout[index] or boundary),
                        post_qpos=after["qpos"][index], post_qvel=after["qvel"][index],
                        post_state_valid=bool(not done[index] and not boundary))
                    rows[index].append(record)
                    if controller is not None:
                        branch, ended = controller.append(index, record,
                            ended=bool(done[index] or boundary))
                        if branch is not None:
                            rows[index] = branch
                            flush(index, branch_complete=True)
                            manual.append(index)
                            reset.append(index)
                        elif ended:
                            flush(index)
                            reset.append(index)
                    elif done[index] or boundary or len(rows[index]) >= args.episode_steps:
                        flush(index)
                        if done[index] or boundary:
                            reset.append(index)
                if manual:
                    obs = env.lifecycle.reset(torch.tensor(manual, device=device))[0]
                if reset:
                    teacher.clear_env_cache(torch.tensor(reset, device=device))
                    if goal_plan is not None:
                        goal_plan.clear(reset)
                    if controller is not None:
                        controller.reset(reset)
                if env.command._swap_pending:
                    for index in range(count):
                        flush(index)
                    refreshed = env.lifecycle.rollout_barrier()
                    if refreshed is None:
                        raise RuntimeError("Pending reference cache was not refreshed")
                    obs = refreshed
                    teacher.reset_kv_cache(count, device)
                    if controller is not None:
                        controller.reset(range(count))
                    cached = cache_annotations(env, dataset_source_probabilities(recipe["dataset"], split=args.split))
                    if goal_plan is not None:
                        goal_plan.clear(range(count))
                stamp("branch_processing_reset_and_write", phase_started)
                vector_steps += 1
                if vector_steps % 32 == 0:
                    env.runtime.validate_rollout()
                if time.monotonic() - last_log >= 20:
                    report = dict(status="running", phase=phase, rank=rank,
                        accepted_steps=accepted, target_steps=args.steps_per_rank, accepted_steps_by_source=accepted_by_source,
                        failed_episodes=failed, too_short_episodes=too_short,
                        vector_steps=vector_steps, seconds=time.monotonic() - started)
                    if goal_plan is not None:
                        report["condition_profiles"] = goal_plan.profile_counts()
                    (output / "progress.json").write_text(json.dumps(report, indent=2) + "\n")
                    print(json.dumps(report), flush=True)
                    last_log = time.monotonic()
            env.runtime.validate_rollout()
            for index in range(count):
                flush(index)
        writer.close()
        catalog.flush()
        os.fsync(catalog.fileno())
        catalog.close()
        report = dict(metadata_index="episode_catalog.jsonl", metadata_index_sha256=catalog_hash.hexdigest(),
            metadata_episodes=catalog_count, status="completed", accepted_steps=accepted, accepted_steps_by_source=accepted_by_source, failed_episodes=failed,
            too_short_episodes=too_short, vector_steps=vector_steps,
            student_executed_steps=controller.total_student_steps if controller is not None else 0,
            seconds=time.monotonic() - started, rank=rank, world_size=world,
            convergence_assessed=False)
        if timing:
            report["collection_timing"] = dict(stage_seconds=stage_seconds,
                scope="Host wall segments; asynchronous CUDA work can be charged at the next readback; not pure GPU kernel attribution",
                loop_seconds=time.monotonic() - loop_started, loop_started_unix_seconds=loop_started_unix, loop_finished_unix_seconds=time.time())
        report["execution_options"] = dict(batch_state_transfers=batched, gpu_student_inputs=gpu_inputs,
            writer_workers=getattr(args, "writer_workers", 0), writer_max_pending=writer.max_pending)
        if goal_plan is not None:
            report["condition_profiles"] = goal_plan.profile_counts()
        if getattr(args, "resource_metrics", False):
            free, total = torch.cuda.mem_get_info(device)
            report["resource_metrics"] = dict(torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device), device_used_bytes=total-free,
                scope="PyTorch peak since process start; end-of-run whole-device snapshot, not whole-device peak")
        (output / "COMPLETE.json").write_text(json.dumps(report, indent=2) + "\n")
    except BaseException as error:
        (output / "FAILED.json").write_text(json.dumps(dict(phase=phase,
            error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc(),
            accepted_steps=accepted), indent=2) + "\n")
        raise
    finally:
        writer.close()
        if catalog is not None and not catalog.closed:
            catalog.close()
        if env is not None:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=["train", "val"], required=True)
    parser.add_argument("--stage", choices=["teacher_bc", "dagger"], default="teacher_bc")
    parser.add_argument("--steps-per-rank", type=int, required=True)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--cache-clips", type=int, default=128)
    parser.add_argument("--max-reference-clips", type=int, default=128)
    parser.add_argument("--episode-steps", type=int, default=500)
    parser.add_argument("--max-seconds", type=int, default=3600)
    parser.add_argument("--student-checkpoint")
    parser.add_argument("--student-step", type=int, help="Required local step of the DAgger student checkpoint")
    parser.add_argument("--dagger-round", type=int, default=0)
    parser.add_argument("--learner-prefix-min", type=int, default=2)
    parser.add_argument("--learner-prefix-max", type=int, default=10)
    parser.add_argument("--batch-state-transfers", action="store_true")
    parser.add_argument("--gpu-student-inputs", action="store_true")
    parser.add_argument("--collector-processes-per-gpu", type=int, choices=[1,2], default=1)
    parser.add_argument("--writer-workers", type=int, default=0)
    parser.add_argument("--writer-pending", type=int, default=16)
    parser.add_argument("--collection-timing", action="store_true")
    parser.add_argument("--resource-metrics", action="store_true")
    parser.add_argument("--preflight", action="store_true", help="Check local handoff files before collection")
    args = parser.parse_args()
    if args.episode_steps < 29 or args.max_reference_clips < 0:
        parser.error("Episode length must cover history/future; reference limit must be nonnegative")
    recipe = load_config(args.recipe)
    if args.preflight:
        print(json.dumps(preflight_run(recipe, args), indent=2))
        return
    collect(recipe, args)


if __name__ == "__main__":
    main()
