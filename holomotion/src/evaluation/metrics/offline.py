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


"""Offline evaluation metrics."""

from zipfile import BadZipFile
from typing import Dict
from typing import List
from typing import Optional
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
import csv
from glob import glob
import json
from loguru import logger
import numpy as np
import os
import pandas as pd
from tabulate import tabulate
from tqdm import tqdm
from .constants import DEFAULT_ROOT_HEIGHT_THRESHOLD_M
from .tracking import root_height_success
from .metadata import (
    _extract_low_level_contact_dt,
    _extract_robot_control_dt,
    _parse_clip_len_from_name,
    _parse_metadata_entry,
    parse_ckpt_and_dataset_from_eval_dirname,
)
from .smoothness import (
    _compute_clip_torque_jump_summary,
    _safe_nanmean,
    _safe_nanmedian,
)
from .stability import (
    _compute_clip_stability_summary,
    _compute_clip_yaw_summary,
)
from .per_frame import _per_frame_metrics_from_npz


def offline_evaluate_dumped_npzs(
    npz_dir: str,
    output_json_path: str,
    failure_pos_err_thresh_m: float = DEFAULT_ROOT_HEIGHT_THRESHOLD_M,
    metric_calculation: str = "per_clip",
    dof_mode: str = "29",
    threadpool_max_workers: Optional[int] = None,
) -> Dict[str, dict]:
    """Evaluate dumped NPZs in `npz_dir` and write a JSON summary to `output_dir`.

    The function produces dataset-wide averages and per-clip averages across frames.
    """
    npz_dir_abs = Path(npz_dir).resolve()
    os.makedirs(npz_dir_abs, exist_ok=True)

    # Add file handler for logging to metric.log
    metric_log_path = npz_dir_abs / "metric.log"
    logger.add(
        str(metric_log_path),
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
        level="INFO",
    )

    logger.info(f"Input NPZ directory (absolute): {npz_dir_abs}")

    # Gather NPZ files
    files = sorted(glob(os.path.join(npz_dir_abs, "*.npz")))
    if len(files) == 0:
        raise FileNotFoundError(f"No NPZ files found in: {npz_dir_abs}")

    # Accumulate per-frame metrics
    frame_tables: List[pd.DataFrame] = []
    clip_meta: Dict[str, dict] = {}

    skipped_files_count = 0

    required_keys = [
        "ref_dof_pos",
        "ref_dof_vel",
        "ref_global_translation",
        "ref_global_rotation_quat",
        "ref_global_velocity",
        "ref_global_angular_velocity",
        "robot_dof_pos",
        "robot_dof_vel",
        "robot_global_translation",
        "robot_global_rotation_quat",
        "robot_global_velocity",
        "robot_global_angular_velocity",
    ]
    optional_keys = [
        "robot_dof_acc",
        "robot_dof_torque",
        "robot_low_level_dof_torque",
        "robot_low_level_torque_dt",
        "robot_low_level_foot_contact",
        "robot_low_level_foot_normal_force",
        "robot_low_level_foot_tangent_speed",
        "robot_low_level_contact_dt",
        "robot_action_rate",
        "robot_moe_expert_indices",
        "robot_moe_expert_logits",
    ]

    def _compute_metrics_from_file(fpath: str):
        try:
            with np.load(fpath, allow_pickle=True) as npz_data:
                # Extract arrays and metadata
                data = {k: npz_data[k] for k in required_keys}
                for k in optional_keys:
                    if k in npz_data.files:
                        data[k] = npz_data[k]

                metadata = _parse_metadata_entry(npz_data.get("metadata"))
                robot_control_dt = _extract_robot_control_dt(metadata, data)
                low_level_contact_dt = _extract_low_level_contact_dt(
                    metadata, data, robot_control_dt
                )

            motion_key = os.path.splitext(os.path.basename(fpath))[0]
            clip_len_from_name = _parse_clip_len_from_name(fpath)

            df_frames = _per_frame_metrics_from_npz(
                motion_key=motion_key,
                data=data,
                dof_mode=dof_mode,
                robot_control_dt=robot_control_dt,
            )
            chatter_summary = _compute_clip_torque_jump_summary(
                data=data, dof_mode=dof_mode, torque_dt=robot_control_dt
            )
            yaw_summary = _compute_clip_yaw_summary(data)
            stability_summary = _compute_clip_stability_summary(
                data=data,
                robot_control_dt=robot_control_dt,
                low_level_contact_dt=low_level_contact_dt,
            )

            # Clip-level success uses maximum root-height error over all frames.
            num_frames_clip = int(df_frames.shape[0])
            clip_length = int(
                metadata.get(
                    "clip_length", clip_len_from_name or num_frames_clip
                )
            )
            max_body_err = float(
                np.nanmax(df_frames["frame_max_body_pos_err"].to_numpy())
            )
            success = float(
                root_height_success(max_body_err, failure_pos_err_thresh_m)
            )
            clip_meta_entry = {
                "motion_key": motion_key,
                "num_frames": num_frames_clip,
                "clip_length": clip_length,
                "success": success,
                "max_body_pos_err": max_body_err,
                "failure_threshold_m": float(failure_pos_err_thresh_m),
                **chatter_summary,
                **yaw_summary,
                **stability_summary,
            }
            return fpath, df_frames, motion_key, clip_meta_entry, None
        except (ValueError, KeyError, BadZipFile, EOFError, OSError) as e:
            return fpath, None, None, None, e

    if threadpool_max_workers is None:
        max_workers = max(1, min(len(files), 24))
        requested_workers = None
    else:
        requested_workers = int(threadpool_max_workers)
        if requested_workers <= 0:
            raise ValueError("threadpool_max_workers must be > 0")
        max_workers = min(requested_workers, len(files))
        if max_workers <= 0:
            max_workers = 1
    logger.info(
        f"Metric ThreadPoolExecutor max_workers={max_workers} "
        f"(requested={requested_workers}, num_npz_files={len(files)})"
    )
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_compute_metrics_from_file, fpath): file_idx
            for file_idx, fpath in enumerate(files)
        }
        processed_results = [None] * len(files)
        for future in tqdm(
            as_completed(futures.keys()),
            total=len(files),
            desc="Compute metrics from NPZs",
        ):
            processed_results[futures[future]] = future.result()

    for result in processed_results:
        (
            fpath,
            df_frames,
            motion_key,
            clip_meta_entry,
            file_error,
        ) = result
        if file_error is not None:
            logger.warning(f"\nCaught an error while processing file: {fpath}")
            logger.warning(f"Error type: {type(file_error).__name__}")
            logger.warning(f"Error message: {file_error}")
            logger.warning("This file will be SKIPPED.")
            skipped_files_count += 1
            continue
        frame_tables.append(df_frames)
        clip_meta[motion_key] = clip_meta_entry

    if skipped_files_count > 0:
        logger.info(
            f"\nFinished processing. Skipped a total of {skipped_files_count} files due to errors."
        )

    # If all files were skipped, there's nothing to process further.
    if not frame_tables:
        logger.error(
            "No valid NPZ files could be processed. Aborting evaluation."
        )
        return {}

    # Concatenate per-frame metrics
    all_frames = pd.concat(frame_tables, ignore_index=True)

    # Per-clip averages
    frame_metric_cols = [
        "mpjpe_g",
        "mpjpe_l",
        "whole_body_joints_dist",
        "root_vel_error",
        "root_r_error",
        "root_p_error",
        "root_y_error",
        "root_quat_error",
        "root_ang_vel_error",
        "root_height_error",
        "mean_dof_vel",
        "mean_dof_acc",
        "mean_dof_torque",
        "mean_torque_jump_norm",
        "mean_torque_jump_ratio",
        "mean_action_rate",
    ]
    percentile_metric_cols = [
        "root_y_error",
        "root_quat_error",
        "root_ang_vel_error",
        "mean_torque_jump_norm",
        "mean_torque_jump_ratio",
    ]
    percentile_rename_map = {
        "root_y_error": "p95_root_y_error",
        "root_quat_error": "p95_root_quat_error",
        "root_ang_vel_error": "p95_root_ang_vel_error",
        "mean_torque_jump_norm": "p95_torque_jump_norm",
        "mean_torque_jump_ratio": "p95_torque_jump_ratio",
    }
    metric_cols = frame_metric_cols + list(percentile_rename_map.values())
    clip_only_metric_cols = [
        "torque_chatter_hf_ratio",
        "torque_jump_burst_max",
        "expert_switching_js_div",
        "torso_rp_hf_ratio",
        "torso_rp_angacc_p95",
        "foot_contact_toggle_rate",
        "foot_impact_force_p95",
        "stance_slip_speed_p95",
        "root_yaw_drift_error",
        "ref_root_yaw_range",
        "turning_motion_rate",
    ]
    metric_cols += clip_only_metric_cols
    # Metric display configuration: metric_key -> (display_name, unit)
    metric_display_map = {
        "mpjpe_g": ("Global Bodylink Mean Position Error", "mm"),
        "mpjpe_l": ("Local Bodylink Mean Position Error", "mm"),
        "whole_body_joints_dist": ("DOF Position Error", "rad"),
        "root_vel_error": ("Root Velocity Error", "m/s"),
        "root_r_error": ("Root Roll Error", "rad"),
        "root_p_error": ("Root Pitch Error", "rad"),
        "root_y_error": ("Root Yaw Error", "rad"),
        "p95_root_y_error": ("P95 Root Yaw Error", "rad"),
        "root_quat_error": ("Root Quaternion Error", "rad"),
        "p95_root_quat_error": ("P95 Root Quaternion Error", "rad"),
        "root_ang_vel_error": ("Root Angular Velocity Error", "rad/s"),
        "p95_root_ang_vel_error": (
            "P95 Root Angular Velocity Error",
            "rad/s",
        ),
        "root_yaw_drift_error": ("Root Yaw Drift Error", "rad"),
        "ref_root_yaw_range": ("Reference Root Yaw Range", "rad"),
        "turning_motion_rate": ("Turning Motion Rate", "ratio"),
        "turning_root_y_error": ("Turning Root Yaw Error", "rad"),
        "turning_p95_root_y_error": ("Turning P95 Root Yaw Error", "rad"),
        "turning_root_quat_error": ("Turning Root Quaternion Error", "rad"),
        "turning_p95_root_quat_error": (
            "Turning P95 Root Quaternion Error",
            "rad",
        ),
        "turning_root_ang_vel_error": (
            "Turning Root Angular Velocity Error",
            "rad/s",
        ),
        "turning_p95_root_ang_vel_error": (
            "Turning P95 Root Angular Velocity Error",
            "rad/s",
        ),
        "turning_root_yaw_drift_error": (
            "Turning Root Yaw Drift Error",
            "rad",
        ),
        "root_height_error": ("Root Height Error", "mm"),
        "mean_dof_vel": ("Mean DOF Velocity", "rad/s"),
        "mean_dof_acc": ("Mean DOF Acceleration", "rad/s^2"),
        "mean_dof_torque": ("Mean DOF Torque", "N*m"),
        "mean_torque_jump_norm": ("Mean Torque Jump Norm", "N*m/s"),
        "p95_torque_jump_norm": ("P95 Torque Jump Norm", "N*m/s"),
        "mean_torque_jump_ratio": ("Mean Torque Jump Ratio", "ratio"),
        "p95_torque_jump_ratio": ("P95 Torque Jump Ratio", "ratio"),
        "mean_action_rate": ("Mean Action Rate", "1/s"),
        "torque_chatter_hf_ratio": ("Torque Chatter HF Ratio", "ratio"),
        "torque_jump_burst_max": ("Torque Jump Burst Max", "ratio"),
        "expert_switching_js_div": ("Expert Switching JS Div", "bits"),
        "torso_rp_hf_ratio": ("Torso RP HF Ratio", "ratio"),
        "torso_rp_angacc_p95": ("Torso RP Angular Accel P95", "rad/s^2"),
        "foot_contact_toggle_rate": ("Foot Contact Toggle Rate", "1/s"),
        "foot_impact_force_p95": ("Foot Impact Force P95", "N"),
        "stance_slip_speed_p95": ("Stance Slip Speed P95", "m/s"),
    }

    per_clip_mean = (
        all_frames.groupby("motion_key")[frame_metric_cols]
        .mean(numeric_only=True)
        .reset_index()
    )
    per_clip_p95 = (
        all_frames.groupby("motion_key")[percentile_metric_cols]
        .quantile(0.95)
        .reset_index()
        .rename(columns=percentile_rename_map)
    )
    per_clip_summary = per_clip_mean.merge(
        per_clip_p95, on="motion_key", how="left"
    )
    for metric_key in (
        "mean_torque_jump_norm",
        "p95_torque_jump_norm",
        "mean_torque_jump_ratio",
        "p95_torque_jump_ratio",
    ):
        per_clip_summary[metric_key] = per_clip_summary["motion_key"].map(
            {mk: clip_meta[mk].get(metric_key, np.nan) for mk in clip_meta}
        )
    for metric_key in clip_only_metric_cols:
        per_clip_summary[metric_key] = per_clip_summary["motion_key"].map(
            {mk: clip_meta[mk].get(metric_key, np.nan) for mk in clip_meta}
        )

    # Merge with success flags
    per_clip_records = []
    for _, row in per_clip_summary.iterrows():
        mk = row["motion_key"]
        rec = {**row.to_dict(), **clip_meta.get(mk, {})}
        per_clip_records.append(rec)

    # Persist per-clip metrics as a tabular CSV for easier downstream analysis.
    per_clip_df = pd.DataFrame(per_clip_records)
    output_csv_path = str(npz_dir_abs / "per_clip_metrics.csv")
    per_clip_df.to_csv(output_csv_path, index=False)
    logger.info(f"Saved per-clip metrics CSV to: {output_csv_path}")

    dataset_means = {}
    dataset_medians = {}
    if metric_calculation == "per_frame":
        agg_source = all_frames
        agg_desc = "PER-FRAME"
    else:
        agg_source = per_clip_summary
        agg_desc = "PER-CLIP"
    for k in metric_cols:
        if k in agg_source.columns:
            arr = agg_source[k].to_numpy()
        else:
            arr = per_clip_summary[k].to_numpy()
        dataset_means[k] = _safe_nanmean(arr)
        dataset_medians[k] = _safe_nanmedian(arr)

    turning_mask = (
        per_clip_summary["turning_motion_rate"].fillna(0.0).to_numpy() >= 0.5
    )
    turning_metric_keys = [
        "root_y_error",
        "p95_root_y_error",
        "root_quat_error",
        "p95_root_quat_error",
        "root_ang_vel_error",
        "p95_root_ang_vel_error",
        "root_yaw_drift_error",
    ]
    for metric_key in turning_metric_keys:
        turning_key = f"turning_{metric_key}"
        if not np.any(turning_mask) or metric_key not in per_clip_summary:
            dataset_means[turning_key] = float("nan")
            dataset_medians[turning_key] = float("nan")
            continue
        arr = per_clip_summary.loc[turning_mask, metric_key].to_numpy()
        dataset_means[turning_key] = _safe_nanmean(arr)
        dataset_medians[turning_key] = _safe_nanmedian(arr)

    success_rate = float(
        np.mean([clip_meta[mk]["success"] for mk in clip_meta])
        if len(clip_meta) > 0
        else 0.0
    )
    dataset_means["success_rate"] = success_rate

    # Compose result and write
    result = {
        "dataset": {
            "calculation_mode": metric_calculation,
            "mean": dataset_means,
            "median": dataset_medians,
            "success_rate": success_rate,
        },
        "num_clips": int(len(clip_meta)),
        "per_clip": per_clip_records,
    }
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    # Conversion factors for unit conversion (assuming 50Hz)
    frame_rate_hz = 50.0
    unit_conversions = {
        "root_height_error": 1000.0,  # m to mm
        "root_vel_error": frame_rate_hz,  # m/frame to m/s
    }

    table_data = []
    # Iterate through metric_display_map to preserve order
    for key in metric_display_map.keys():
        if key not in dataset_means:
            continue

        val_mean = dataset_means[key]
        val_median = dataset_medians[key]
        display_name, unit = metric_display_map[key]

        # Apply unit conversion if needed
        if key in unit_conversions:
            factor = unit_conversions[key]
            val_mean = val_mean * factor
            val_median = val_median * factor

        def fmt(v):
            return f"{v:.4f}" if isinstance(v, float) else str(v)

        table_data.append([display_name, fmt(val_mean), fmt(val_median), unit])

    table_headers = ["Metric", "Mean", "Median", "Unit"]
    output_tsv_path = str(npz_dir_abs / "whole_dataset_metrics.tsv")
    with open(output_tsv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(table_headers)
        writer.writerows(table_data)
    logger.info(f"Saved whole-dataset metrics TSV to: {output_tsv_path}")

    table_str = tabulate(
        table_data,
        headers=table_headers,
        tablefmt="simple_outline",
        colalign=("left", "left", "left", "left"),
    )
    logger.info(
        "\n"
        + "=" * 80
        + f"\nDATASET-WISE METRICS ({agg_desc})\n"
        + "=" * 80
        + f"\n\n{table_str}\n"
        + "=" * 80
        + "\n"
    )

    return result


def run_evaluation(
    npz_dir: str,
    dataset_suffix: str,
    failure_pos_err_thresh_m: float = DEFAULT_ROOT_HEIGHT_THRESHOLD_M,
    metric_calculation: str = "per_clip",
    dof_mode: str = "29",
    threadpool_max_workers: Optional[int] = None,
):
    """
    Main function to run evaluation. It scans a root directory, runs evaluation
    for each found subdirectory, and generates a final summary report.

    Args:
        npz_dir (str): Top-level directory containing all model evaluation results (e.g., 'logs/test').
        output_dir (str): Directory to store all generated JSON files and logs.
        failure_pos_err_thresh_m (float): The position error threshold in meters to determine a failure.
    """
    root_path = Path(npz_dir)

    logger.info(f"Starting batch evaluation. Root directory: '{root_path}'")
    logger.info(
        f"Searching for directories matching pattern: '{dataset_suffix}'"
    )

    def has_npz_files(path: Path) -> bool:
        return path.is_dir() and any(path.glob("*.npz"))

    is_single_eval_dir = (
        root_path.is_dir()
        and (
            root_path.name.startswith("isaaclab_eval_output_")
            or root_path.name.startswith("mujoco_eval_output_")
        )
        and has_npz_files(root_path)
    )

    if is_single_eval_dir:
        output_path = root_path
    else:
        output_path = root_path / f"metrics_output_{dataset_suffix}"
    output_path.mkdir(parents=True, exist_ok=True)

    if is_single_eval_dir:
        logger.info(
            f"Detected '{root_path}' as a single evaluation directory. "
            "Running offline evaluation only for this directory."
        )
        model_name = root_path.parent.name

        ckpt_str, ds = parse_ckpt_and_dataset_from_eval_dirname(
            root_path.name, dataset_suffix
        )
        if ckpt_str is None:
            logger.warning(
                f"Could not parse checkpoint/dataset from directory name '{root_path.name}'. "
                "Using 'checkpoint_unknown' in output filename."
            )
            ckpt_str = "checkpoint_unknown"
            ds = dataset_suffix

        output_json_name = f"{model_name}_{ckpt_str}_{dof_mode}dof.json"
        output_json_path = output_path / output_json_name

        offline_evaluate_dumped_npzs(
            npz_dir=str(root_path),
            output_json_path=str(output_json_path),
            failure_pos_err_thresh_m=failure_pos_err_thresh_m,
            metric_calculation=metric_calculation,
            dof_mode=dof_mode,
            threadpool_max_workers=threadpool_max_workers,
        )
        logger.success(
            f"Finished single-directory evaluation: model='{model_name}', checkpoint={ckpt_str}"
        )
        return
    logger.info(
        f"Treating '{root_path}' as root directory for batch evaluation."
    )
    # Find all directories matching the evaluation output pattern.
    eval_dirs = sorted(
        p
        for p in root_path.glob(f"**/*eval_output_*_{dataset_suffix}")
        if p.is_dir()
    )
    if not eval_dirs:
        logger.error(
            f"No directories matching the pattern '{dataset_suffix}' found under '{root_path}'. "
            "Please check the path and pattern."
        )
        return

    all_results = []

    # Process each found evaluation directory.
    for eval_dir in tqdm(eval_dirs, desc="Overall Progress"):
        # Extract model name from the parent directory.
        model_name = eval_dir.parent.name
        # Parse the checkpoint number from the directory name.
        ckpt_str, ds = parse_ckpt_and_dataset_from_eval_dirname(
            eval_dir.name, dataset_suffix
        )
        if ckpt_str is None:
            logger.warning(
                f"Could not parse ckpt/dataset from '{eval_dir.name}'. Skipping."
            )
            continue

        checkpoint = int(ckpt_str)

        logger.info(
            f"\n--- Processing: model='{model_name}', dataset='{ds}', checkpoint={checkpoint} ---"
        )

        # Construct a unique output JSON filename.
        output_json_name = f"{model_name}_{checkpoint}.json"
        output_json_path = output_path / output_json_name

        # Call the evaluation function for the current directory.
        result = offline_evaluate_dumped_npzs(
            npz_dir=str(eval_dir),
            output_json_path=str(output_json_path),
            failure_pos_err_thresh_m=failure_pos_err_thresh_m,
            metric_calculation=metric_calculation,
            dof_mode=dof_mode,
            threadpool_max_workers=threadpool_max_workers,
        )

        if result and "dataset" in result:
            # Collect dataset-level average metrics for the final summary.
            flat_result = {
                "model": model_name,
                "checkpoint": checkpoint,
                **result["dataset"],
            }
            all_results.append(flat_result)
            logger.success(
                f"--- Finished processing: model='{model_name}', checkpoint={checkpoint} ---"
            )
        else:
            logger.error(
                f"--- Failed to process: model='{model_name}', checkpoint={checkpoint} ---"
            )

    if not all_results:
        logger.error(
            "No evaluations succeeded. Cannot generate a summary report."
        )
        return

    logger.info("\n" + "=" * 80)
    logger.info("Batch evaluation finished successfully.")
    logger.info(f"Total successful evaluations: {len(all_results)}")
    logger.info("=" * 80)
