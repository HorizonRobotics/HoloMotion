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


from __future__ import annotations

import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from torch.utils.data import Dataset

from holomotion.src.data.reference.types import MotionClipSample
from holomotion.src.data.reference.window_sampling import _normalize_root_list
from holomotion.src.data.reference.window_sampling import preview_sampling_from_cfg
from holomotion.src.data.reference.dataset import (
    Hdf5MotionDataset,
    Hdf5RootDofDataset,
)

def build_motion_datasets_from_cfg(
    motion_cfg: Mapping[str, Any],
    *,
    max_frame_length: int,
    min_window_length: int,
    world_frame_normalization: bool = True,
    handpicked_motion_names: Optional[List[str]] = None,
    excluded_motion_names: Optional[List[str]] = None,
    allowed_prefixes: Optional[Sequence[str]] = None,
) -> Tuple[
    Dataset[MotionClipSample],
    Optional[Dataset[MotionClipSample]],
    Dict[str, Any],
]:
    preview_sampling_from_cfg(motion_cfg=motion_cfg)
    backend = str(motion_cfg.get("backend", "hdf5")).lower()
    if backend in ("hdf5", "hdf5_simple"):
        train_roots = _normalize_root_list(
            motion_cfg.get("train_hdf5_roots", None)
        )
        if len(train_roots) == 0:
            hdf5_root = motion_cfg.get("hdf5_root", None)
            if not hdf5_root:
                raise ValueError(
                    "HDF5 backend requires train_hdf5_roots or hdf5_root"
                )
            train_roots = [str(hdf5_root)]
        manifest_paths = [
            os.path.join(str(root), "manifest.json") for root in train_roots
        ]
        train_dataset = Hdf5MotionDataset(
            manifest_path=manifest_paths
            if len(manifest_paths) > 1
            else manifest_paths[0],
            max_frame_length=max_frame_length,
            min_window_length=min_window_length,
            handpicked_motion_names=handpicked_motion_names,
            excluded_motion_names=excluded_motion_names,
            world_frame_normalization=world_frame_normalization,
            allowed_prefixes=allowed_prefixes,
        )

        val_roots = _normalize_root_list(
            motion_cfg.get("val_hdf5_roots", motion_cfg.get("val_hdf5_root"))
        )
        val_dataset = None
        if len(val_roots) > 0:
            val_manifest_paths = [
                os.path.join(str(root), "manifest.json") for root in val_roots
            ]
            val_dataset = Hdf5MotionDataset(
                manifest_path=val_manifest_paths
                if len(val_manifest_paths) > 1
                else val_manifest_paths[0],
                max_frame_length=max_frame_length,
                min_window_length=min_window_length,
                handpicked_motion_names=handpicked_motion_names,
                excluded_motion_names=excluded_motion_names,
                world_frame_normalization=world_frame_normalization,
                allowed_prefixes=allowed_prefixes,
            )
        return train_dataset, val_dataset, {}

    if backend == "hdf5_v2":
        fk_robot_file_path = motion_cfg.get("fk_robot_file_path")
        cache_cfg = motion_cfg.get("cache", {})
        allowed_prefixes = cache_cfg.get(
            "allowed_prefixes",
            ["ref_"],
        )
        train_roots = _normalize_root_list(
            motion_cfg.get("train_hdf5_roots", None)
        )
        if len(train_roots) == 0:
            hdf5_root = motion_cfg.get("hdf5_root", None)
            if not hdf5_root:
                raise ValueError(
                    "HDF5 v2 backend requires train_hdf5_roots or hdf5_root"
                )
            train_roots = [str(hdf5_root)]
        train_manifest_paths = [
            os.path.join(str(root), "manifest.json") for root in train_roots
        ]
        train_dataset = Hdf5RootDofDataset(
            manifest_path=train_manifest_paths
            if len(train_manifest_paths) > 1
            else train_manifest_paths[0],
            max_frame_length=max_frame_length,
            min_window_length=min_window_length,
            handpicked_motion_names=handpicked_motion_names,
            excluded_motion_names=excluded_motion_names,
            fk_robot_file_path=fk_robot_file_path,
            expected_dof_names=motion_cfg.get("dof_names"),
            allowed_prefixes=allowed_prefixes,
        )

        val_roots = _normalize_root_list(
            motion_cfg.get("val_hdf5_roots", motion_cfg.get("val_hdf5_root"))
        )
        val_dataset = None
        if len(val_roots) > 0:
            val_manifest_paths = [
                os.path.join(str(root), "manifest.json") for root in val_roots
            ]
            val_dataset = Hdf5RootDofDataset(
                manifest_path=val_manifest_paths
                if len(val_manifest_paths) > 1
                else val_manifest_paths[0],
                max_frame_length=max_frame_length,
                min_window_length=min_window_length,
                handpicked_motion_names=handpicked_motion_names,
                excluded_motion_names=excluded_motion_names,
                fk_robot_file_path=fk_robot_file_path,
                expected_dof_names=motion_cfg.get("dof_names"),
                allowed_prefixes=allowed_prefixes,
            )
        cache_kwargs = {
            "stage_on_swap_only": bool(
                motion_cfg.get("stage_on_swap_only", True)
            )
        }
        return train_dataset, val_dataset, cache_kwargs

    raise ValueError(f"Unsupported motion backend: {backend}")
