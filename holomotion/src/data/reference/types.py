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

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

Tensor = torch.Tensor

@dataclass
class MotionWindow:
    """Metadata describing a contiguous motion window within an HDF5 shard."""

    motion_key: str  # unique per window
    shard_index: int
    start: int
    length: int
    raw_motion_key: str  # original clip key
    window_index: int


@dataclass
class MotionClipSample:
    """In-memory representation of a motion window.

    Attributes:
        motion_key: Unique window identifier (includes slice info).
        raw_motion_key: Original clip identifier from manifest.
        tensors: Mapping from tensor name to data tensor of shape
            ``[window_length, ...]`` (float32 unless specified otherwise).
        length: Number of valid frames contained in the sample (``<=``
            ``max_frame_length``).
    """

    motion_key: str
    raw_motion_key: str
    window_index: int
    tensors: Dict[str, Tensor]
    length: int
    mirror_applied: Optional[bool] = None


@dataclass
class ClipBatch:
    """Batch of motion clips ready for consumption by the environment.

    Attributes:
        tensors: Mapping from tensor name to tensor with shape
            ``[batch_size, max_frame_length, ...]`` placed on the staging
            device.
        lengths: Valid frame counts per clip ``[batch_size]``.
        motion_keys: List of motion keys corresponding to each clip.
        max_frame_length: Fixed length configured for the cache.
    """

    tensors: Dict[str, Tensor]
    lengths: Tensor
    motion_keys: List[str]
    raw_motion_keys: List[str]
    window_indices: Tensor
    max_frame_length: int
    mirror_flags: Optional[Tensor] = None
    # Present only for opt-in packed batches: [clips + 1] frame boundaries.
    frame_offsets: Optional[Tensor] = None

    def gather(self, name, clips, frames):
        if self.frame_offsets is not None:
            return self.tensors[name][self.frame_offsets[clips] + frames]
        return self.tensors[name][clips, frames]

    @staticmethod
    def collate_packed(samples: List[MotionClipSample]) -> "ClipBatch":
        """Concatenate complete clips without longest-clip padding."""
        if not samples:
            raise ValueError("Cannot pack an empty motion batch")
        names = set(samples[0].tensors)
        for sample in samples:
            if sample.length <= 0 or set(sample.tensors) != names:
                raise ValueError("Packed clips require matching tensor fields")
            if any(
                t.shape[0] != sample.length for t in sample.tensors.values()
            ):
                raise ValueError(
                    "Packed tensor length differs from clip metadata"
                )
        lengths = torch.tensor([s.length for s in samples], dtype=torch.long)
        return ClipBatch(
            tensors={
                name: torch.cat([s.tensors[name] for s in samples])
                for name in names
            },
            lengths=lengths,
            motion_keys=[s.motion_key for s in samples],
            raw_motion_keys=[s.raw_motion_key for s in samples],
            window_indices=torch.tensor(
                [s.window_index for s in samples], dtype=torch.long
            ),
            max_frame_length=int(lengths.max()),
            mirror_flags=(
                torch.tensor([bool(s.mirror_applied) for s in samples])
                if any(s.mirror_applied is not None for s in samples)
                else None
            ),
            frame_offsets=torch.cat(
                (torch.zeros(1, dtype=torch.long), lengths.cumsum(0))
            ),
        )

    @staticmethod
    def collate_fn(samples: List[MotionClipSample]) -> "ClipBatch":
        if len(samples) == 0:
            raise ValueError(
                "ClipBatch collate_fn received an empty sample list"
            )

        max_frame_length = max(
            sample.tensors["ref_dof_pos"].shape[0] for sample in samples
        )
        max_frame_length = int(max_frame_length)

        batched_tensors: Dict[str, Tensor] = {}
        lengths = torch.zeros(len(samples), dtype=torch.long)
        motion_keys = []
        raw_motion_keys = []
        window_indices = torch.zeros(len(samples), dtype=torch.long)

        for batch_idx, sample in enumerate(samples):
            lengths[batch_idx] = sample.length
            motion_keys.append(sample.motion_key)
            raw_motion_keys.append(sample.raw_motion_key)
            window_indices[batch_idx] = int(sample.window_index)

            for name, tensor in sample.tensors.items():
                if name not in batched_tensors:
                    pad_shape = (
                        len(samples),
                        max_frame_length,
                    ) + tensor.shape[1:]
                    batched_tensors[name] = torch.zeros(
                        pad_shape,
                        dtype=tensor.dtype,
                        device=tensor.device,
                    )

                target = batched_tensors[name]
                valid_frames = sample.length
                target[batch_idx, :valid_frames] = tensor

                if valid_frames < max_frame_length and valid_frames > 0:
                    target[batch_idx, valid_frames:] = tensor[valid_frames - 1]

        return ClipBatch(
            tensors=batched_tensors,
            lengths=lengths,
            motion_keys=motion_keys,
            raw_motion_keys=raw_motion_keys,
            window_indices=window_indices,
            max_frame_length=max_frame_length,
            mirror_flags=(torch.tensor([bool(s.mirror_applied) for s in samples])
                          if any(s.mirror_applied is not None for s in samples) else None),
        )
