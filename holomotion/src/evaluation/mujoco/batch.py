# Project HoloMotion
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.



import os
from pathlib import Path
import shutil
import sys

import hydra
from loguru import logger
from omegaconf import OmegaConf
import ray
import torch
from tqdm import tqdm

from holomotion.src.evaluation.metrics import run_evaluation
from holomotion.src.evaluation.mujoco.configuration import (
    _resolve_eval_ckpt_paths,
    process_config,
    require_supported_model_type,
)
from holomotion.src.evaluation.mujoco.evaluator import (
    MujocoEvaluator,
    _coerce_config_bool,
)
from holomotion.src.evaluation.mujoco.reporting import (
    _build_eval_output_dir,
    _build_onnx_io_dump_dir,
    _write_total_macro_summary_table,
    write_onnx_io_dump_readme,
)

def _allocate_actor_counts(num_checkpoints: int, total_actors: int):
    if num_checkpoints <= 0:
        raise ValueError("num_checkpoints must be > 0")
    if total_actors <= 0:
        raise ValueError("total_actors must be > 0")
    base = total_actors // num_checkpoints
    rem = total_actors % num_checkpoints
    return [base + (1 if i < rem else 0) for i in range(num_checkpoints)]


def _ray_actors_per_gpu_backoff_candidates(requested: int) -> list[int]:
    if requested <= 0:
        raise ValueError("requested actors_per_gpu must be > 0")
    candidates = []
    value = int(requested)
    while value > 1:
        candidates.append(value)
        value = max(1, value // 2)
    candidates.append(1)
    return candidates


def _is_ray_eval_startup_oom_error(exc: BaseException) -> bool:
    message = f"{type(exc).__name__}: {exc}"
    oom_markers = (
        "BFCArena::AllocateRawInternal",
        "Failed to allocate memory",
        "CUDA out of memory",
        "OutOfMemoryError",
        "onnxruntime",
        "ONNXRuntimeError",
        "InferenceSession",
        "ActorDiedError",
    )
    return any(marker in message for marker in oom_markers)


def _create_ray_evaluator(config_dict, model_type):
    """Create the distributed, built-in HoloMotion evaluator."""
    from omegaconf import OmegaConf
    require_supported_model_type(model_type)
    return MujocoEvaluator(OmegaConf.create(config_dict))


def run_mujoco_sim2sim_eval(override_config: OmegaConf):
    os.chdir(hydra.utils.get_original_cwd())
    config = process_config(override_config)
    backend = config.get("evaluation_data", {}).get("backend", "npz")
    if backend not in ("npz", "hdf5_v2"):
        raise ValueError(
            "evaluation_data.backend must be npz or hdf5_v2; "
            "hdf5_v2 uses compact root/DOF shards"
        )
    if backend == "hdf5_v2":
        from holomotion.src.evaluation.mujoco.hdf5 import (
            run_hdf5_evaluation,
        )

        return run_hdf5_evaluation(config)
    is_eval_mode = False
    dataset_dir = config.get("motion_npz_dir", None)
    specific_file = config.get("motion_npz_path", None)
    calc_per_clip_metrics = bool(config.get("calc_per_clip_metrics", False))
    generate_report = bool(config.get("generate_report", False))
    dump_npzs_cfg = bool(config.get("dump_npzs", False))
    dump_onnx_io_npy = bool(config.get("dump_onnx_io_npy", False))
    dump_npzs = dump_npzs_cfg or calc_per_clip_metrics
    if calc_per_clip_metrics and not dump_npzs_cfg:
        logger.info(
            "calc_per_clip_metrics=true requires dumped NPZs; "
            "enabling dump_npzs automatically."
        )

    if (
        dataset_dir
        and os.path.isdir(str(dataset_dir))
        and (not specific_file or str(specific_file) == "")
    ):
        is_eval_mode = True

    if is_eval_mode:
        logger.info(f"Mode: EVALUATION on directory: {dataset_dir}")
        logger.remove()
        logger.add(sys.stderr, level="INFO")

        dataset_name = Path(dataset_dir).name
        ckpt_paths = _resolve_eval_ckpt_paths(config)
        logger.info(
            f"Resolved {len(ckpt_paths)} checkpoint(s) for evaluation."
        )
        for idx, ckpt_path in enumerate(ckpt_paths):
            logger.info(f"  [{idx}] {ckpt_path}")

        eval_targets = []
        for ckpt_path in ckpt_paths:
            output_dir = _build_eval_output_dir(ckpt_path, dataset_name)
            eval_targets.append(
                {
                    "ckpt_path": ckpt_path,
                    "output_dir": str(output_dir),
                }
            )

        if dump_npzs:
            for target in eval_targets:
                os.makedirs(target["output_dir"], exist_ok=True)
                if dump_onnx_io_npy:
                    write_onnx_io_dump_readme(
                        _build_onnx_io_dump_dir(target["output_dir"])
                    )

            files = sorted(
                [
                    os.path.join(root, name)
                    for root, _, filenames in os.walk(
                        dataset_dir, followlinks=True
                    )
                    for name in filenames
                    if name.endswith(".npz")
                ]
            )
            logger.info(
                f"Found {len(files)} files for dataset_dir={dataset_dir}. "
                f"Will evaluate {len(eval_targets)} checkpoint(s)."
            )

            if len(files) == 0:
                logger.warning(
                    f"No NPZ files found under dataset_dir={dataset_dir}"
                )

            requested_use_gpu = _coerce_config_bool(
                config.get("use_gpu", True), default=True
            )
            num_available_gpus = 0
            if requested_use_gpu and torch.cuda.is_available():
                num_available_gpus = int(torch.cuda.device_count())
            if requested_use_gpu and num_available_gpus == 0:
                logger.warning(
                    "use_gpu=true but no CUDA device is detected; "
                    "Ray actors will run on CPU."
                )
            if num_available_gpus > 0:
                logger.info(
                    f"Detected {num_available_gpus} CUDA device(s). "
                    "Using Ray for batch evaluation."
                )

            ray_actors_per_gpu = int(config.get("ray_actors_per_gpu", 4))
            if ray_actors_per_gpu <= 0:
                raise ValueError("ray_actors_per_gpu must be > 0")
            ray_multi_ckpt_mode = str(
                config.get("ray_multi_ckpt_mode", "split")
            )
            if ray_multi_ckpt_mode not in ("split", "per_checkpoint"):
                raise ValueError(
                    "ray_multi_ckpt_mode must be one of: "
                    "'split', 'per_checkpoint'"
                )

            success_count = 0
            total_jobs = len(files) * len(eval_targets)
            if total_jobs > 0:
                base_config_dict = OmegaConf.to_container(config, resolve=True)
                base_config_dict.setdefault(
                    "ray_evaluator_module",
                    "holomotion.src.evaluation.eval_mujoco_sim2sim",
                )
                from holomotion.src.evaluation.execution.ray_actor import (
                    RayEvaluatorActor,
                )

                auto_reduce_actors = _coerce_config_bool(
                    config.get("ray_auto_reduce_actors_per_gpu", True),
                    default=True,
                )
                startup_probe_timeout_s = float(
                    config.get("ray_actor_startup_probe_timeout_s", 300.0)
                )
                actor_attempts = (
                    _ray_actors_per_gpu_backoff_candidates(ray_actors_per_gpu)
                    if auto_reduce_actors
                    else [ray_actors_per_gpu]
                )
                last_error = None

                for attempt_idx, attempt_actors_per_gpu in enumerate(
                    actor_attempts
                ):
                    if attempt_idx > 0 and ray.is_initialized():
                        ray.shutdown()
                    if not ray.is_initialized():
                        ray.init()

                    if num_available_gpus > 0:
                        base_actor_count = (
                            num_available_gpus * attempt_actors_per_gpu
                        )
                        gpus_per_actor = 1.0 / attempt_actors_per_gpu
                        remote_actor = ray.remote(num_gpus=gpus_per_actor)(
                            RayEvaluatorActor
                        )
                    else:
                        base_actor_count = max(1, attempt_actors_per_gpu)
                        gpus_per_actor = 0.0
                        remote_actor = ray.remote(num_gpus=0)(
                            RayEvaluatorActor
                        )

                    if ray_multi_ckpt_mode == "per_checkpoint":
                        actor_counts = [
                            base_actor_count for _ in range(len(eval_targets))
                        ]
                    else:
                        actor_counts = _allocate_actor_counts(
                            len(eval_targets), base_actor_count
                        )
                        if min(actor_counts) <= 0:
                            raise ValueError(
                                "Not enough actor budget to assign at least one actor "
                                "per checkpoint in split mode. Reduce checkpoint count, "
                                "increase ray_actors_per_gpu, or switch to "
                                "ray_multi_ckpt_mode=per_checkpoint."
                            )

                    total_actor_count = sum(actor_counts)
                    logger.info(
                        f"Ray: {total_actor_count} persistent actors "
                        f"({attempt_actors_per_gpu} per GPU, "
                        f"{gpus_per_actor} GPU each)"
                    )
                    if attempt_actors_per_gpu != ray_actors_per_gpu:
                        logger.warning(
                            "Ray eval reduced actors_per_gpu from "
                            f"{ray_actors_per_gpu} to "
                            f"{attempt_actors_per_gpu} after startup OOM."
                        )
                    logger.info(
                        "Checkpoint actor allocation: "
                        + ", ".join(
                            [
                                f"{target['ckpt_path'].name}={actor_counts[idx]}"
                                for idx, target in enumerate(eval_targets)
                            ]
                        )
                    )

                    all_actors = []
                    pbar = None
                    try:
                        target_actors_by_checkpoint = []
                        for target_idx, target in enumerate(eval_targets):
                            target_config_dict = dict(base_config_dict)
                            target_config_dict["ckpt_onnx_path"] = str(
                                target["ckpt_path"]
                            )
                            target_actors = [
                                remote_actor.remote(
                                    target_config_dict, target["output_dir"]
                                )
                                for _ in range(actor_counts[target_idx])
                            ]
                            target_actors_by_checkpoint.append(target_actors)
                            all_actors.extend(target_actors)

                        # Force ONNXRuntime sessions to initialize before
                        # scheduling thousands of clip jobs. Large policies may
                        # require a lower actor count per GPU.
                        ray.get(
                            [actor.ready.remote() for actor in all_actors],
                            timeout=startup_probe_timeout_s,
                        )

                        refs = []
                        for target_idx, _target in enumerate(eval_targets):
                            target_actors = target_actors_by_checkpoint[
                                target_idx
                            ]
                            for file_idx, file_path in enumerate(files):
                                actor = target_actors[
                                    file_idx % len(target_actors)
                                ]
                                refs.append(actor.run_clip.remote(file_path))
                        local_success_count = 0
                        pbar = tqdm(
                            total=total_jobs,
                            desc="Batch Processing (all checkpoints)",
                            unit="job",
                            dynamic_ncols=True,
                        )
                        while refs:
                            done, refs = ray.wait(refs, num_returns=1)
                            for ref in done:
                                status = ray.get(ref)
                                if status == "success":
                                    local_success_count += 1
                                pbar.update(1)
                        success_count = local_success_count
                        if ray.is_initialized():
                            logger.info(
                                "Ray batch evaluation completed; shutting down "
                                "persistent evaluator actors before metrics "
                                "post-processing."
                            )
                            ray.shutdown()
                        break
                    except Exception as exc:
                        last_error = exc
                        if ray.is_initialized():
                            ray.shutdown()
                        can_retry = (
                            auto_reduce_actors
                            and attempt_idx < len(actor_attempts) - 1
                            and _is_ray_eval_startup_oom_error(exc)
                        )
                        if not can_retry:
                            raise
                        next_actors_per_gpu = actor_attempts[attempt_idx + 1]
                        logger.warning(
                            "Ray eval actor startup failed, reducing "
                            f"actors_per_gpu {attempt_actors_per_gpu} -> "
                            f"{next_actors_per_gpu}. Error: {exc}"
                        )
                    finally:
                        if pbar is not None:
                            pbar.close()
                else:
                    if last_error is not None:
                        raise last_error
            logger.info(
                f"Batch processing done. Success: {success_count}/{total_jobs}"
            )
        else:
            logger.info("Skipping NPZ dumping because dump_npzs=false.")

        job_log_env = os.environ.get("HOLOMOTION_JOB_LOG_DIR", "").strip()
        job_log_dir = Path(job_log_env) if job_log_env else None
        job_log_enabled = (
            job_log_dir is not None
            and job_log_dir.is_dir()
            and os.access(str(job_log_dir), os.W_OK)
        )
        if job_log_enabled:
            logger.info(
                "Detected writable job log directory. "
                f"Will copy summary TSVs to {job_log_dir}."
            )
        else:
            logger.info(
                "HOLOMOTION_JOB_LOG_DIR is unset or not writable. "
                "Skipping summary TSV export."
            )

        postprocess_targets = []
        for target in eval_targets:
            output_dir = target["output_dir"]
            output_dir_path = Path(output_dir)
            if not output_dir_path.is_dir():
                logger.warning(
                    f"Output directory does not exist, skipping post-processing: {output_dir}"
                )
                continue
            postprocess_targets.append(target)

        failure_pos_err_thresh_m = float(
            config.get("failure_pos_err_thresh_m", 0.25)
        )
        metric_calculation = str(config.get("metric_calculation", "per_clip"))
        dof_mode = str(config.get("dof_mode", "29"))

        ray_parallel_metrics = bool(
            config.get(
                "ray_parallel_metrics_postprocess",
                config.get("ray_parallel_metrics", True),
            )
        )
        metrics_threadpool_max_workers = config.get(
            "metrics_threadpool_max_workers", None
        )
        should_parallelize_metrics = (
            ray_parallel_metrics
            and len(postprocess_targets) > 1
            and (calc_per_clip_metrics or generate_report or job_log_enabled)
        )
        logger.info(
            "Metrics config: "
            f"ray_parallel_metrics_postprocess={ray_parallel_metrics}, "
            f"metrics_threadpool_max_workers={metrics_threadpool_max_workers}"
        )

        if should_parallelize_metrics:
            if not ray.is_initialized():
                ray.init()
            from holomotion.src.evaluation.reporting.ray_postprocess import (
                run_metrics_postprocess_job,
            )

            ray_metrics_num_cpus_cfg = config.get(
                "ray_metrics_postprocess_num_cpus",
                config.get("ray_metrics_num_cpus", None),
            )
            if ray_metrics_num_cpus_cfg is None:
                ray_metrics_num_cpus = 0.0
            else:
                ray_metrics_num_cpus = float(ray_metrics_num_cpus_cfg)
            if ray_metrics_num_cpus < 0.0:
                raise ValueError("ray_metrics_num_cpus must be >= 0")

            metric_refs = []
            for target in postprocess_targets:
                ckpt_path = target["ckpt_path"]
                metric_refs.append(
                    run_metrics_postprocess_job.options(
                        num_cpus=ray_metrics_num_cpus
                    ).remote(
                        output_dir=target["output_dir"],
                        dataset_name=dataset_name,
                        calc_per_clip_metrics=calc_per_clip_metrics,
                        failure_pos_err_thresh_m=failure_pos_err_thresh_m,
                        metric_calculation=metric_calculation,
                        dof_mode=dof_mode,
                        metrics_threadpool_max_workers=metrics_threadpool_max_workers,
                        generate_report=generate_report,
                        job_log_dir=str(job_log_dir)
                        if job_log_enabled
                        else None,
                        ckpt_stem=ckpt_path.stem,
                    )
                )

            pbar = tqdm(
                total=len(metric_refs),
                desc="Metrics post-processing (all checkpoints)",
                unit="ckpt",
                dynamic_ncols=True,
            )
            while metric_refs:
                done, metric_refs = ray.wait(metric_refs, num_returns=1)
                for ref in done:
                    result = ray.get(ref)
                    ckpt_stem = str(result.get("ckpt_stem", "")).strip()
                    if ckpt_stem == "":
                        ckpt_stem = "unknown"
                    if calc_per_clip_metrics:
                        logger.info(
                            f"Metric calculation finished for {ckpt_stem}."
                        )
                    report_path = str(result.get("report_path", "")).strip()
                    if report_path != "":
                        logger.info(
                            f"Generated metrics report for {ckpt_stem} at: {report_path}"
                        )
                    exported_tsv = str(
                        result.get("exported_summary_tsv", "")
                    ).strip()
                    if exported_tsv != "":
                        logger.info(f"Exported summary TSV to: {exported_tsv}")
                pbar.update(1)
            pbar.close()
        else:
            mean_process_5metrics = None
            if generate_report:
                from holomotion.src.evaluation.reporting import mean_metrics as mean_process_5metrics

            for target in postprocess_targets:
                output_dir = target["output_dir"]
                output_dir_path = Path(output_dir)
                ckpt_path = target["ckpt_path"]

                if calc_per_clip_metrics:
                    logger.info(
                        "Starting metric calculation for "
                        f"{ckpt_path.name}: {output_dir}"
                    )
                    run_evaluation(
                        npz_dir=output_dir,
                        dataset_suffix=dataset_name,
                        failure_pos_err_thresh_m=failure_pos_err_thresh_m,
                        metric_calculation=metric_calculation,
                        dof_mode=dof_mode,
                        threadpool_max_workers=metrics_threadpool_max_workers,
                    )
                    logger.info(
                        f"Metric calculation finished for {ckpt_path.name}."
                    )

                if generate_report:
                    report_path = mean_process_5metrics.generate_macro_mean_report_from_json_dir(
                        output_dir
                    )
                    logger.info(
                        f"Generated metrics report for {ckpt_path.name} at: {report_path}"
                    )

                if job_log_enabled:
                    sub_dataset_tsv = (
                        output_dir_path / "sub_dataset_macro_mean_metrics.tsv"
                    )
                    if sub_dataset_tsv.is_file():
                        export_name = f"{ckpt_path.stem}_sub_dataset_macro_mean_metrics.tsv"
                        export_path = job_log_dir / export_name
                        shutil.copy2(sub_dataset_tsv, export_path)
                        logger.info(f"Exported summary TSV to: {export_path}")
                    else:
                        logger.warning(
                            "Summary TSV not found (skip export): "
                            f"{sub_dataset_tsv}"
                        )

        _write_total_macro_summary_table(
            eval_targets,
            job_log_dir=job_log_dir if job_log_enabled else None,
        )

    else:
        require_supported_model_type(config.get("model_type", "holomotion"))
        evaluator = MujocoEvaluator(config)
        evaluator.setup()
        evaluator.run_simulation()
