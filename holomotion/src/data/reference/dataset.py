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

from collections import OrderedDict
import copy
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
from loguru import logger
import numpy as np
import torch
import torch.multiprocessing as mp
from torch.utils.data import Dataset

from holomotion.src.core.kinematics.reference_fk import ReferenceFK
from holomotion.src.core.math import tensor_math as torch_utils
from holomotion.src.data.reference.augmentation.reference_mirror import (
    ReferenceWindowMirror,
)
from holomotion.src.data.reference.types import (
    MotionClipSample,
    MotionWindow,
)

Tensor = torch.Tensor

MANDATORY_DATASETS = {
    "dof_pos": "dof_pos",
    "dof_vel": "dof_vel",
    "rg_pos": "global_translation",
    "rb_rot": "global_rotation_quat",
    "body_vel": "global_velocity",
    "body_ang_vel": "global_angular_velocity",
}
from holomotion.src.data.reference.h5_manifest import iter_clips
from holomotion.src.data.reference.window_sampling import _manifest_dataset_id

class _WorldFrameNormalizeTransform:
    """Normalize motion tensors into a canonical z-up world frame in-place."""

    @staticmethod
    def _apply_prefix(
        arrays: Dict[str, Tensor],
        prefix: str,
        *,
        offset_xy: Tensor,
        q_flat_wxyz: Tensor,
        ref_rg_pos_shape: torch.Size,
        ref_rb_rot_shape: torch.Size,
    ) -> None:
        pos_key = f"{prefix}rg_pos"
        rot_key = f"{prefix}rb_rot"
        vel_key = f"{prefix}body_vel"
        ang_key = f"{prefix}body_ang_vel"
        if (
            pos_key not in arrays
            or rot_key not in arrays
            or vel_key not in arrays
            or ang_key not in arrays
        ):
            return

        pos = arrays[pos_key]
        rot = arrays[rot_key]
        vel = arrays[vel_key]
        ang = arrays[ang_key]
        if pos.shape != ref_rg_pos_shape or rot.shape != ref_rb_rot_shape:
            return

        # Center XY using canonical offset.
        pos[..., 0] -= offset_xy[0]
        pos[..., 1] -= offset_xy[1]

        # Rotate vectors using shared quaternion utilities (WXYZ convention).
        pos_flat = pos.reshape(-1, 3)
        vel_flat = vel.reshape(-1, 3)
        ang_flat = ang.reshape(-1, 3)
        pos[:] = torch_utils.quat_apply(q_flat_wxyz, pos_flat).reshape_as(pos)
        vel[:] = torch_utils.quat_apply(q_flat_wxyz, vel_flat).reshape_as(vel)
        ang[:] = torch_utils.quat_apply(q_flat_wxyz, ang_flat).reshape_as(ang)

        # Rotate orientations: q' = q_heading_inv * q.
        rot_flat_xyzw = rot.reshape(-1, 4)
        rot_flat_wxyz = torch_utils.xyzw_to_wxyz(rot_flat_xyzw)
        rot_out_wxyz = torch_utils.quat_mul(q_flat_wxyz, rot_flat_wxyz)
        rot[:] = torch_utils.wxyz_to_xyzw(rot_out_wxyz).reshape_as(rot)

    def __call__(self, arrays: Dict[str, Tensor]) -> None:
        if "ref_rg_pos" not in arrays or "ref_rb_rot" not in arrays:
            raise ValueError("ref_rg_pos and ref_rb_rot are required")
        if "ref_body_vel" not in arrays or "ref_body_ang_vel" not in arrays:
            raise ValueError("ref_body_vel and ref_body_ang_vel are required")

        rg_pos = arrays["ref_rg_pos"]
        rb_rot = arrays["ref_rb_rot"]

        # Root pose at frame 0, body 0 (XYZW quaternion, z-up).
        p_root0 = rg_pos[0, 0]  # [3]
        q_root0 = rb_rot[0, 0]  # [4]

        # Compute XY offset from root at frame 0 (will be applied in _apply_to_set).
        offset_xy = p_root0.clone()
        offset_xy[2] = 0.0

        # Extract yaw from q_root0 (XYZW) using z-up convention.
        x = q_root0[0]
        y = q_root0[1]
        z = q_root0[2]
        w = q_root0[3]
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = w * w + x * x - y * y - z * z
        yaw0 = torch.atan2(siny_cosp, cosy_cosp)

        # Quaternion for rotation around +Z by -yaw0 (remove initial heading).
        half = -0.5 * yaw0
        sin_half = torch.sin(half)
        cos_half = torch.cos(half)
        q_heading_inv = torch.stack(
            [
                torch.zeros_like(sin_half),
                torch.zeros_like(sin_half),
                sin_half,
                cos_half,
            ],
            dim=-1,
        )  # [4], XYZW

        t, b, _ = rg_pos.shape
        q_flat = q_heading_inv.view(1, 1, 4).expand(t, b, 4).reshape(-1, 4)
        q_flat_wxyz = torch_utils.xyzw_to_wxyz(q_flat)

        self._apply_prefix(
            arrays,
            "ref_",
            offset_xy=offset_xy,
            q_flat_wxyz=q_flat_wxyz,
            ref_rg_pos_shape=rg_pos.shape,
            ref_rb_rot_shape=rb_rot.shape,
        )


class _CpuFKTransform:
    """Compute FK on CPU and write ref_* tensors in-place."""

    def __init__(self, robot_file_path: str) -> None:
        self._fk = ReferenceFK(
            robot_file_path=str(robot_file_path), device=torch.device("cpu")
        )
        self._fk = self._fk.to(torch.device("cpu"))

    def __call__(
        self,
        arrays: Dict[str, Tensor],
        fps: float,
        prefix: str = "ref_",
    ) -> None:
        root_pos_key = f"{prefix}root_pos"
        root_rot_key = f"{prefix}root_rot"
        dof_pos_key = f"{prefix}dof_pos"
        if (
            root_pos_key not in arrays
            or root_rot_key not in arrays
            or dof_pos_key not in arrays
        ):
            raise KeyError(f"Missing {prefix}root_* or {prefix}dof_pos for FK")
        with torch.no_grad():
            fk_out = self._fk(
                root_pos=arrays[root_pos_key][None, ...],
                root_quat=arrays[root_rot_key][None, ...],
                dof_pos=arrays[dof_pos_key][None, ...],
                fps=float(fps),
                quat_format="xyzw",
            )
        arrays[f"{prefix}rg_pos"] = fk_out["global_translation"][0]
        arrays[f"{prefix}rb_rot"] = fk_out["global_rotation_quat"][0]
        arrays[f"{prefix}body_vel"] = fk_out["global_velocity"][0]
        arrays[f"{prefix}body_ang_vel"] = fk_out["global_angular_velocity"][0]
        arrays[f"{prefix}dof_vel"] = fk_out["dof_vel"][0]


class Hdf5RootDofDataset(Dataset[MotionClipSample]):
    """HDF5 dataset reading ref_root_* + ref_dof_pos only."""

    def __init__(
        self,
        manifest_path: str | Sequence[str],
        max_frame_length: int,
        min_window_length: int = 1,
        handpicked_motion_names: Optional[List[str]] = None,
        excluded_motion_names: Optional[List[str]] = None,
        fk_robot_file_path: Optional[str] = None,
        expected_dof_names: Optional[Sequence[str]] = None,
        allowed_prefixes: Optional[Sequence[str]] = None,
        reference_mirror: Optional[Mapping[str, Any]] = None,
        mirror_dof_sign_by_name: Optional[Mapping[str, float]] = None,
        mirror_seed: int = 0,
    ) -> None:
        super().__init__()
        self._file_handles: "OrderedDict[int, h5py.File]" = OrderedDict()
        if max_frame_length <= 0:
            raise ValueError("max_frame_length must be positive")
        if min_window_length <= 0:
            raise ValueError("min_window_length must be positive")

        self.max_frame_length = int(max_frame_length)
        self.min_window_length = int(min_window_length)
        self.handpicked_motion_names = (
            set(handpicked_motion_names)
            if handpicked_motion_names is not None
            else None
        )
        self.excluded_motion_names = (
            set(excluded_motion_names)
            if excluded_motion_names is not None
            else None
        )
        self._fk_robot_file_path = (
            str(fk_robot_file_path) if fk_robot_file_path is not None else ""
        )
        if not self._fk_robot_file_path:
            raise ValueError("fk_robot_file_path is required for hdf5_v2 FK")
        self._fk_transform = _CpuFKTransform(self._fk_robot_file_path)
        if expected_dof_names is not None:
            expected = [str(name) for name in expected_dof_names]
            actual = list(self._fk_transform._fk.dof_names)
            if actual != expected:
                raise ValueError(
                    "Reference FK URDF joint order does not match the motion "
                    f"DOF contract: expected={expected}, actual={actual}, "
                    f"urdf={self._fk_robot_file_path}"
                )
        self.reference_mirror = ReferenceWindowMirror(
            reference_mirror, joint_names=list(self._fk_transform._fk.dof_names),
            dof_sign_by_name=mirror_dof_sign_by_name, seed=mirror_seed)
        if self.reference_mirror.config.enabled:
            logger.info("Reference-window mirror enabled: probability={}, seed={}",
                        self.reference_mirror.config.probability, mirror_seed)
        self._world_frame_transform = _WorldFrameNormalizeTransform()
        if allowed_prefixes is None:
            self._allowed_prefixes = ("ref_",)
        else:
            self._allowed_prefixes = tuple(str(v) for v in allowed_prefixes)
        if "ref_" not in self._allowed_prefixes:
            raise ValueError(
                "Hdf5RootDofDataset requires 'ref_' in allowed_prefixes"
            )
        self._progress_counter: Optional[mp.Value] = None

        if isinstance(manifest_path, (str, os.PathLike)):
            manifest_paths: List[str] = [str(manifest_path)]
        else:
            manifest_paths = [str(p) for p in manifest_path]
        if len(manifest_paths) == 0:
            raise ValueError("At least one manifest_path must be provided")

        self.hdf5_root = os.path.dirname(manifest_paths[0])
        self._manifest_paths: List[str] = manifest_paths
        self._shard_paths: List[str] = []
        self.shards: List[Dict[str, Any]] = []
        self.clips: Dict[str, Dict[str, Any]] = {}

        for manifest_path in manifest_paths:
            if not os.path.exists(manifest_path):
                raise FileNotFoundError(
                    f"HDF5 manifest not found at {manifest_path}. "
                    "Please set robot.motion.hdf5_root/train_hdf5_roots "
                    "to the correct path."
                )
            with open(manifest_path, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)

            root = os.path.dirname(manifest_path)
            shards_local = list(manifest.get("hdf5_shards", []))
            clips_local = iter_clips(manifest, Path(root))
            dataset_id = _manifest_dataset_id(manifest, manifest_path)

            shard_offset = len(self.shards)
            for shard_meta in shards_local:
                self.shards.append(shard_meta)
                rel = shard_meta.get("file", None)
                if not isinstance(rel, str) or not rel:
                    raise ValueError(
                        f"Shard entry in manifest {manifest_path} is missing a valid 'file' field"
                    )
                self._shard_paths.append(os.path.join(root, rel))

            for key, meta in clips_local:
                if key in self.clips:
                    raise ValueError(
                        f"Duplicate motion clip key '{key}' found in multiple "
                        "manifests; clip keys must be globally unique."
                    )
                meta_global = dict(meta)
                meta_global["_dataset_id"] = dataset_id
                meta_global["shard"] = (
                    int(meta_global.get("shard", 0)) + shard_offset
                )
                self.clips[key] = meta_global

        if len(self.shards) == 0:
            raise ValueError(
                f"No HDF5 shards listed in manifests: {', '.join(manifest_paths)}"
            )

        self.windows: List[MotionWindow] = self._enumerate_windows()
        if len(self.windows) == 0:
            raise ValueError(
                "No motion windows satisfy the requested frame length constraints"
            )

        # Setting up hdf5 file handles management for bounded host-memory usage
        max_open_env = os.getenv("HOLOMOTION_HDF5_MAX_OPEN_SHARDS")
        if max_open_env is None:
            self._h5_max_open_files = 16
        else:
            self._h5_max_open_files = max(1, int(max_open_env))
        self._h5_access_counter = 0
        self._h5_cleanup_interval = int(
            1.0e6
        )  # clean h5 handles every 1 million samples

    def set_progress_counter(self, counter: Optional[mp.Value]) -> None:
        self._progress_counter = counter

    @staticmethod
    def _normalize_motion_key(value: Any) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        if isinstance(value, str):
            key = value
        else:
            key = str(value)
        if not key:
            return None
        return key

    def _build_motion_key_aliases(
        self, motion_key: str, meta: Mapping[str, Any]
    ) -> Tuple[str, ...]:
        aliases: List[str] = []

        def _add(value: Any) -> None:
            key = self._normalize_motion_key(value)
            if key is None:
                return
            if key in aliases:
                return
            aliases.append(key)

        _add(motion_key)
        if isinstance(meta, Mapping):
            _add(meta.get("motion_key"))
            metadata = meta.get("metadata")
            if isinstance(metadata, Mapping):
                _add(metadata.get("motion_key"))
                _add(metadata.get("raw_motion_key"))
        return tuple(aliases)

    def _enumerate_windows(self) -> List[MotionWindow]:
        windows: List[MotionWindow] = []
        for motion_key, meta in self.clips.items():
            aliases = self._build_motion_key_aliases(motion_key, meta)
            if self.handpicked_motion_names is not None and not any(
                alias in self.handpicked_motion_names for alias in aliases
            ):
                continue
            if self.excluded_motion_names is not None and any(
                alias in self.excluded_motion_names for alias in aliases
            ):
                continue

            shard_index = int(meta.get("shard", 0))
            start = int(meta.get("start", 0))
            length = int(meta.get("length", 0))

            if length <= 0:
                continue

            remaining = length
            offset = 0
            window_index = 0
            while remaining > 0:
                window_length = min(self.max_frame_length, remaining)
                if window_length >= self.min_window_length:
                    win_start = start + offset
                    unique_key = (
                        f"{motion_key}__start_{win_start}_len_{window_length}"
                    )
                    windows.append(
                        MotionWindow(
                            motion_key=unique_key,
                            shard_index=shard_index,
                            start=win_start,
                            length=window_length,
                            raw_motion_key=motion_key,
                            window_index=window_index,
                        )
                    )
                    window_index += 1
                offset += window_length
                remaining = max(0, length - offset)
        return windows

    def __len__(self) -> int:
        return len(self.windows)

    @staticmethod
    def _cast_motion_np(np_array: np.ndarray, name: str) -> Tensor:
        if np_array.dtype == np.float32:
            pass
        elif np_array.dtype.kind == "O":
            raise ValueError(f"{name} has object dtype")
        elif np.issubdtype(np_array.dtype, np.integer):
            logger.warning(
                "Casting {} from {} to float32.", name, np_array.dtype
            )
            np_array = np_array.astype(np.float32, copy=False)
        else:
            raise ValueError(
                f"{name} has dtype {np_array.dtype}, expected float32 or integer."
            )
        return torch.from_numpy(np_array).to(torch.float32)

    @staticmethod
    def _make_scalar_metadata_tensor(value: float, length: int) -> Tensor:
        return torch.full((int(length), 1), float(value), dtype=torch.float32)

    @staticmethod
    def _derive_root_state_tensors(
        arrays: Dict[str, Tensor],
        prefix: str = "ref_",
    ) -> None:
        rg_pos_key = f"{prefix}rg_pos"
        rb_rot_key = f"{prefix}rb_rot"
        body_vel_key = f"{prefix}body_vel"
        body_ang_vel_key = f"{prefix}body_ang_vel"
        if (
            rg_pos_key not in arrays
            or rb_rot_key not in arrays
            or body_vel_key not in arrays
            or body_ang_vel_key not in arrays
        ):
            return
        # Keep root-level tensors consistent with the FK-derived body tensors.
        arrays[f"{prefix}root_pos"] = arrays[rg_pos_key][:, 0, :]
        arrays[f"{prefix}root_rot"] = arrays[rb_rot_key][:, 0, :]
        arrays[f"{prefix}root_vel"] = arrays[body_vel_key][:, 0, :]
        arrays[f"{prefix}root_ang_vel"] = arrays[body_ang_vel_key][:, 0, :]

    def __getitem__(self, index: int) -> MotionClipSample:
        gate = getattr(self, "_background_resource_gate", None)
        if gate is None:
            return self._read_window(index)
        with gate.unit():
            return self._read_window(index)

    def _read_window(self, index: int) -> MotionClipSample:
        window = self.windows[index]
        shard_handle = self._get_shard_handle(window.shard_index)
        start, end = window.start, window.start + window.length
        arrays: Dict[str, Tensor] = {}

        for dataset_name in ("ref_root_pos", "ref_root_rot", "ref_dof_pos"):
            if dataset_name not in shard_handle:
                raise KeyError(
                    f"Missing mandatory dataset '{dataset_name}' in shard index "
                    f"{window.shard_index}"
                )
            np_array = np.asarray(shard_handle[dataset_name][start:end, ...])
            arrays[dataset_name] = self._cast_motion_np(np_array, dataset_name)

        if "frame_flag" in shard_handle:
            frame_flag_np = shard_handle["frame_flag"][start:end]
            if frame_flag_np.dtype.kind == "O":
                raise ValueError("frame_flag has object dtype")
            frame_flag = torch.from_numpy(frame_flag_np).to(torch.long)
        else:
            frame_flag = torch.ones(window.length, dtype=torch.long)
            if window.length > 1:
                frame_flag[0] = 0
                frame_flag[-1] = 2
            elif window.length == 1:
                frame_flag[0] = 2
        arrays["frame_flag"] = frame_flag

        clip_meta = self.clips.get(window.raw_motion_key, {})
        metadata = clip_meta.get("metadata", {})
        motion_fps_val = metadata.get(
            "motion_fps", clip_meta.get("motion_fps")
        )
        if motion_fps_val is None:
            raise ValueError(
                f"motion_fps missing for clip {window.raw_motion_key}"
            )
        motion_fps = float(motion_fps_val)
        if motion_fps <= 0.0:
            raise ValueError(
                f"Invalid motion_fps {motion_fps} for clip {window.raw_motion_key}"
            )
        arrays["motion_fps"] = self._make_scalar_metadata_tensor(
            motion_fps, window.length
        )
        mirror = getattr(self, "reference_mirror", None)
        mirror_applied = mirror.apply(arrays) if mirror is not None else None
        self._fk_transform(arrays, motion_fps)
        self._world_frame_transform(arrays)

        self._derive_root_state_tensors(arrays, prefix="ref_")

        read_mask = getattr(self, "_source_read_mask", None)
        if read_mask is not None:
            # Shared byte writes are idempotent; duplicate reads only store 1.
            read_mask[index] = 1
        if self._progress_counter is not None:
            with self._progress_counter.get_lock():
                self._progress_counter.value += 1

        return MotionClipSample(
            motion_key=window.motion_key,
            raw_motion_key=window.raw_motion_key,
            window_index=int(index),
            tensors=arrays,
            length=window.length,
            mirror_applied=mirror_applied,
        )

    def unaugmented_view(self):
        """Share immutable manifest/window metadata without augmenting validation."""
        result = copy.copy(self)
        result._file_handles = OrderedDict()
        result._progress_counter = None
        result._fk_transform = _CpuFKTransform(self._fk_robot_file_path)
        result.reference_mirror = ReferenceWindowMirror(
            None, joint_names=[], dof_sign_by_name=None, seed=0)
        return result

    def _get_shard_handle(self, shard_index: int) -> h5py.File:
        # periodically clean up the file handles
        self._h5_access_counter += 1
        if self._h5_access_counter >= self._h5_cleanup_interval:
            self.close()
            self._h5_access_counter = 0

        if shard_index in self._file_handles:
            handle = self._file_handles.pop(shard_index)
            if handle.id:
                self._file_handles[shard_index] = handle
                return handle

        if shard_index < 0 or shard_index >= len(self._shard_paths):
            raise IndexError(
                f"Shard index {shard_index} out of range for "
                f"{len(self._shard_paths)} available shards"
            )
        shard_path = self._shard_paths[shard_index]
        rdcc_nbytes_env = os.getenv("HOLOMOTION_HDF5_RDCC_NBYTES")
        if rdcc_nbytes_env is None:
            rdcc_nbytes = 4 * 1024 * 1024
        else:
            rdcc_nbytes = int(rdcc_nbytes_env)
        handle = h5py.File(
            shard_path,
            "r",
            libver="latest",
            swmr=True,
            rdcc_nbytes=rdcc_nbytes,
            rdcc_w0=0.75,
        )
        if (
            self._h5_max_open_files is not None
            and len(self._file_handles) >= self._h5_max_open_files
        ):
            old_index, old_handle = self._file_handles.popitem(last=False)
            old_handle.close()
        self._file_handles[shard_index] = handle
        return handle

    def __getstate__(self):
        # A caller may read the bootstrap clip before spawning workers.
        # HDF5 handles stay owned by the reading process, never by pickle.
        return dict(self.__dict__, _file_handles=OrderedDict())

    def close(self) -> None:
        logger.info("Clearing HDF5 file handles ...")
        for handle in self._file_handles.values():
            if handle.id:
                handle.close()
        self._file_handles.clear()

    def __del__(self) -> None:
        self.close()


class Hdf5MotionDataset(Dataset[MotionClipSample]):
    """Dataset that materializes fixed-length motion windows from HDF5 shards."""

    def __init__(
        self,
        manifest_path: str | Sequence[str],
        max_frame_length: int,
        min_window_length: int = 1,
        handpicked_motion_names: Optional[List[str]] = None,
        excluded_motion_names: Optional[List[str]] = None,
        world_frame_normalization: bool = True,
        allowed_prefixes: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__()
        if max_frame_length <= 0:
            raise ValueError("max_frame_length must be positive")

        self.max_frame_length = int(max_frame_length)
        self.min_window_length = int(min_window_length)
        self.handpicked_motion_names = (
            set(handpicked_motion_names)
            if handpicked_motion_names is not None
            else None
        )
        self.excluded_motion_names = (
            set(excluded_motion_names)
            if excluded_motion_names is not None
            else None
        )
        self._world_frame_transform = (
            _WorldFrameNormalizeTransform()
            if bool(world_frame_normalization)
            else None
        )
        self._allowed_prefixes: Tuple[str, ...] = ("ref_",)
        self._progress_counter: Optional[mp.Value] = None

        # Normalize manifest path(s) to a list for aggregation.
        if isinstance(manifest_path, (str, os.PathLike)):
            manifest_paths: List[str] = [str(manifest_path)]
        else:
            manifest_paths = [str(p) for p in manifest_path]
        if len(manifest_paths) == 0:
            raise ValueError("At least one manifest_path must be provided")

        # Aggregate shards and clips across one or many manifests into a single
        # logical dataset. Clip keys must be globally unique.
        self.hdf5_root = os.path.dirname(manifest_paths[0])
        self._manifest_paths: List[str] = manifest_paths
        self._shard_paths: List[str] = []
        self.shards: List[Dict[str, Any]] = []
        self.clips: Dict[str, Dict[str, Any]] = {}

        for manifest_path in manifest_paths:
            if not os.path.exists(manifest_path):
                raise FileNotFoundError(
                    f"HDF5 manifest not found at {manifest_path}. "
                    "Please set robot.motion.hdf5_root/train_hdf5_roots "
                    "to the correct path."
                )
            with open(manifest_path, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)

            root = os.path.dirname(manifest_path)
            shards_local = list(manifest.get("hdf5_shards", []))
            clips_local = iter_clips(manifest, Path(root))
            dataset_id = _manifest_dataset_id(manifest, manifest_path)

            shard_offset = len(self.shards)
            for shard_meta in shards_local:
                self.shards.append(shard_meta)
                rel = shard_meta.get("file", None)
                if not isinstance(rel, str) or not rel:
                    raise ValueError(
                        f"Shard entry in manifest {manifest_path} is missing a valid 'file' field"
                    )
                self._shard_paths.append(os.path.join(root, rel))

            for key, meta in clips_local:
                if key in self.clips:
                    raise ValueError(
                        f"Duplicate motion clip key '{key}' found in multiple "
                        "manifests; clip keys must be globally unique."
                    )
                meta_global = dict(meta)
                meta_global["_dataset_id"] = dataset_id
                meta_global["shard"] = (
                    int(meta_global.get("shard", 0)) + shard_offset
                )
                self.clips[key] = meta_global

        if len(self.shards) == 0:
            raise ValueError(
                f"No HDF5 shards listed in manifests: {', '.join(manifest_paths)}"
            )

        self.windows: List[MotionWindow] = self._enumerate_windows()
        if len(self.windows) == 0:
            raise ValueError(
                "No motion windows satisfy the requested frame length constraints"
            )

        # LRU cache of open HDF5 shard handles; size is bounded to avoid
        # unbounded host-memory usage from per-file raw chunk caches.
        self._file_handles: "OrderedDict[int, h5py.File]" = OrderedDict()
        max_open_env = os.getenv("HOLOMOTION_HDF5_MAX_OPEN_SHARDS")
        if max_open_env is None:
            self._max_open_files = 64
        else:
            self._max_open_files = max(1, int(max_open_env))

    def set_progress_counter(self, counter: Optional[mp.Value]) -> None:
        self._progress_counter = counter

    def _enumerate_windows(self) -> List[MotionWindow]:
        windows: List[MotionWindow] = []
        for motion_key, meta in self.clips.items():
            if (
                self.handpicked_motion_names is not None
                and motion_key not in self.handpicked_motion_names
            ):
                continue
            if (
                self.excluded_motion_names is not None
                and motion_key in self.excluded_motion_names
            ):
                continue

            shard_index = int(meta.get("shard", 0))
            start = int(meta.get("start", 0))
            length = int(meta.get("length", 0))

            if length <= 0:
                continue

            remaining = length
            offset = 0
            window_index = 0
            while remaining > 0:
                window_length = min(self.max_frame_length, remaining)
                if window_length >= self.min_window_length:
                    win_start = start + offset
                    unique_key = (
                        f"{motion_key}__start_{win_start}_len_{window_length}"
                    )
                    windows.append(
                        MotionWindow(
                            motion_key=unique_key,
                            shard_index=shard_index,
                            start=win_start,
                            length=window_length,
                            raw_motion_key=motion_key,
                            window_index=window_index,
                        )
                    )
                    window_index += 1
                offset += window_length
                remaining = max(0, length - offset)

        return windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> MotionClipSample:
        window = self.windows[index]
        shard_handle = self._get_shard_handle(window.shard_index)
        start, end = window.start, window.start + window.length

        arrays: Dict[str, Tensor] = {}

        # Mandatory reference source: ref_*
        for logical_name, dataset_name in MANDATORY_DATASETS.items():
            dname = f"ref_{dataset_name}"
            if dname not in shard_handle:
                raise KeyError(
                    f"Missing mandatory dataset '{dname}' in shard index {window.shard_index}"
                )
            np_array = shard_handle[dname][start:end]
            arrays[f"ref_{logical_name}"] = torch.from_numpy(np_array).to(
                torch.float32
            )

        if "frame_flag" in shard_handle:
            frame_flag_np = shard_handle["frame_flag"][start:end]
            frame_flag = torch.from_numpy(frame_flag_np).to(torch.long)
        else:
            frame_flag = torch.ones(window.length, dtype=torch.long)
            if window.length > 1:
                frame_flag[0] = 0
                frame_flag[-1] = 2
            elif window.length == 1:
                # Single-frame window: mark as both start and end (use 2 for end)
                frame_flag[0] = 2
        arrays["frame_flag"] = frame_flag

        if self._world_frame_transform is not None:
            self._world_frame_transform(arrays)

        # Derived root_* for ref_* (after normalization)
        arrays["ref_root_pos"] = arrays["ref_rg_pos"][:, 0, :]
        arrays["ref_root_rot"] = arrays["ref_rb_rot"][:, 0, :]
        arrays["ref_root_vel"] = arrays["ref_body_vel"][:, 0, :]
        arrays["ref_root_ang_vel"] = arrays["ref_body_ang_vel"][:, 0, :]

        if self._progress_counter is not None:
            with self._progress_counter.get_lock():
                self._progress_counter.value += 1

        return MotionClipSample(
            motion_key=window.motion_key,
            raw_motion_key=window.raw_motion_key,
            window_index=int(index),
            tensors=arrays,
            length=window.length,
        )

    def _get_shard_handle(self, shard_index: int) -> h5py.File:
        if shard_index in self._file_handles:
            handle = self._file_handles.pop(shard_index)
            if handle.id:
                # Mark as most recently used.
                self._file_handles[shard_index] = handle
                return handle

        if shard_index < 0 or shard_index >= len(self._shard_paths):
            raise IndexError(
                f"Shard index {shard_index} out of range for "
                f"{len(self._shard_paths)} available shards"
            )
        shard_path = self._shard_paths[shard_index]
        # Open with SWMR and a configurable raw chunk cache to speed up repeated reads.
        # The default cache size (in bytes) can be overridden via the
        # HOLOMOTION_HDF5_RDCC_NBYTES environment variable.
        rdcc_nbytes_env = os.getenv("HOLOMOTION_HDF5_RDCC_NBYTES")
        if rdcc_nbytes_env is None:
            rdcc_nbytes = 256 * 1024 * 1024  # 256MB default
        else:
            rdcc_nbytes = int(rdcc_nbytes_env)
        handle = h5py.File(
            shard_path,
            "r",
            libver="latest",
            swmr=True,
            rdcc_nbytes=rdcc_nbytes,
            rdcc_w0=0.75,
        )
        # Enforce LRU limit on the number of simultaneously open shard files.
        if (
            self._max_open_files is not None
            and len(self._file_handles) >= self._max_open_files
        ):
            old_index, old_handle = self._file_handles.popitem(last=False)
            old_handle.close()
        self._file_handles[shard_index] = handle
        return handle

    def __getstate__(self):
        return dict(self.__dict__, _file_handles=OrderedDict())

    def close(self) -> None:
        """Close all open HDF5 shard handles for this dataset."""
        for handle in self._file_handles.values():
            if handle.id:
                handle.close()
        self._file_handles.clear()
