"""Stable source-bin identity independent of transient reference cache slots.

Official value/count/effort arrays cover all eligible source bins.
A resident bank projects those persistent weights into its ready reset bins;
its frame map makes recorded physical returns update the same source bins after
reload. This reuses the official return equations rather than inventing cache
age/forgetting rules. The identity hashes metadata, not motion payload bytes.
"""

import hashlib
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from holomotion.src.env.reference_tracking.motion import BIN_FRAMES
from holomotion.src.data.reference.h5_manifest import resolve_dataset_group_masses


def sampled_coverage_from_bitmap(words, frame_prefix, bin_prefix):
    """Count actual physical visits, without equating one visit to a full clip.

    Run after training. Chunked expansion bounds temporary host storage; the
    persistent frame bitmap already follows global identity across eviction.
    """
    words = np.asarray(words).astype("<u4", copy=False).reshape(-1)
    frames = int(frame_prefix[-1])
    visited = []
    for start in range(0, len(words), 262144):
        bits = np.unpackbits(
            words[start:start + 262144].view(np.uint8), bitorder="little"
        )
        offsets = np.flatnonzero(bits) + start * 32
        if len(offsets):
            if offsets[-1] >= frames:
                raise ValueError("Visit bitmap contains out-of-source frames")
            visited.append(offsets)
    positions = np.concatenate(visited) if visited else np.empty(0, np.int64)
    clip_ids = np.searchsorted(frame_prefix, positions, side="right") - 1
    bins = bin_prefix[clip_ids] + np.minimum(
        (positions - frame_prefix[clip_ids]) // BIN_FRAMES,
        bin_prefix[clip_ids + 1] - bin_prefix[clip_ids] - 1,
    )
    clips = int(1 + np.count_nonzero(np.diff(clip_ids))) if len(clip_ids) else 0
    bin_count = int(1 + np.count_nonzero(np.diff(bins))) if len(bins) else 0
    return dict(
        sampled_unique_source_clips=clips,
        sampled_unique_source_bins=bin_count,
        sampled_unique_source_frames=len(positions),
        sampled_clip_fraction=clips / (len(frame_prefix) - 1),
        sampled_bin_fraction=bin_count / int(bin_prefix[-1]),
        sampled_frame_fraction=len(positions) / frames,
        sampled_scope=(
            "Actual physical reference frames consumed; a clip/bin counts only "
            "after at least one of its frames is consumed. Frame count is exact, "
            "not the lengths of partially sampled clips. Final post-training audit."
        ),
    )


class SourceReferenceBins:
    """Index full source clips without allocating per-source-frame lookup."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.prefix = np.empty(len(dataset.windows) + 1, dtype=np.int64)
        self.prefix[0] = 0
        self.frame_prefix = np.zeros_like(self.prefix)
        self.frames = 0
        self.max_clip_frames = 0
        self.dataset_groups = []
        for manifest in getattr(dataset, "_manifest_paths", ()):
            import json
            groups = json.loads(Path(manifest).read_text()).get("async_dataset_groups", [])
            if groups:
                if self.dataset_groups:
                    raise ValueError("Grouped async sources require one merged manifest")
                self.dataset_groups = resolve_dataset_group_masses(groups)
        self.group_ranges = []
        group_cursor = 0
        group_start = 0
        digest = hashlib.sha256(b"supermimic_source_reference_bins_v1")
        for manifest in getattr(dataset, "_manifest_paths", ()):
            manifest_digest = hashlib.sha256()
            with Path(manifest).open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    manifest_digest.update(chunk)
            digest.update(manifest_digest.digest())
        for i, window in enumerate(dataset.windows):
            if self.dataset_groups:
                while not window.raw_motion_key.startswith(self.dataset_groups[group_cursor]["clip_prefix"]):
                    if i == group_start or group_cursor + 1 == len(self.dataset_groups):
                        raise ValueError("Dataset group prefixes must partition source order")
                    self.group_ranges.append((group_start, i))
                    group_start, group_cursor = i, group_cursor + 1
            clip = dataset.clips[window.raw_motion_key]
            fps = clip.get("metadata", {}).get(
                "motion_fps", clip.get("motion_fps")
            )
            if fps != 50:
                raise ValueError("Source bins require 50-Hz clip metadata")
            if (
                window.length < 44
                or window.start != int(clip.get("start", 0))
                or window.length != int(clip["length"])
            ):
                raise ValueError("Source bins require full eligible clips")
            count = (window.length - 2) // BIN_FRAMES + 1
            self.prefix[i + 1] = self.prefix[i] + count
            self.max_clip_frames = max(self.max_clip_frames, window.length)
            self.frames += window.length
            self.frame_prefix[i + 1] = self.frames
            key = window.raw_motion_key.encode("utf-8")
            digest.update(struct.pack("<Q", len(key)))
            digest.update(key)
            digest.update(
                struct.pack(
                    "<QQQ",
                    int(window.shard_index),
                    int(window.start),
                    int(window.length),
                )
            )
        if len(self.prefix) < 2:
            raise ValueError("Source contains no eligible reference clips")
        if self.dataset_groups:
            self.group_ranges.append((group_start, len(dataset.windows)))
            if len(self.group_ranges) != len(self.dataset_groups):
                raise ValueError("Every dataset group needs eligible complete clips")
            dataset._async_reference_groups = tuple(self.group_ranges)
        self.group_bin_ends = [int(self.prefix[b]) for a, b in self.group_ranges]
        self.group_frame_ends = [int(self.frame_prefix[b]) for a, b in self.group_ranges]
        self.group_max_frames = [max(w.length for w in dataset.windows[a:b]) for a, b in self.group_ranges]
        self.bin_count = int(self.prefix[-1])
        self.identity = digest.hexdigest()

    def __getstate__(self):
        # A bootstrap can import NumPy 2 before adding the native Torch site,
        # while spawned CPU workers import NumPy 1 from that site. NumPy's
        # array pickle names private modules that differ across these versions.
        # Keep source metadata portable without changing its integer bytes.
        state = dict(vars(self))
        for name in ("prefix", "frame_prefix"):
            array = state[name]
            state[name] = (array.dtype.str, array.shape, array.tobytes())
        return state

    def __setstate__(self, state):
        state = dict(state)
        for name in ("prefix", "frame_prefix"):
            dtype, shape, payload = state[name]
            state[name] = (
                np.frombuffer(payload, dtype=dtype).reshape(shape).copy()
            )
        self.__dict__.update(state)

    def bind_bank(self, bank):
        """Prepare global bin aliases before this bank is admitted to resets.

        This is preparation, not a collection-loop readiness check. Data and
        metadata allocations/copies belong on the existing producer stream.
        Reloads retain the sampler instance; do not construct a new sampler.
        """
        indices = bank.source_window_indices
        lengths = bank.clip_len.tolist()
        if (
            not indices
            or len(indices) != len(lengths)
            or len(indices) != len(bank.names)
        ):
            raise ValueError("Bank source identities and clip lengths differ")
        arrays = []
        for index, length, name in zip(
            indices, lengths, bank.names, strict=True
        ):
            if (
                type(index) is not int
                or not 0 <= index < len(self.dataset.windows)
                or length != self.dataset.windows[index].length
                or name != self.dataset.windows[index].raw_motion_key
            ):
                raise ValueError("Bank changed its source clip identity")
            arrays.append(
                np.arange(
                    self.prefix[index], self.prefix[index + 1], dtype=np.int64
                )
            )
        aliases = np.concatenate(arrays)
        if len(aliases) != bank.num_bins:
            raise ValueError(
                "Bank reset lattice differs from source bin layout"
            )
        bank.bin_global = torch.from_numpy(aliases).to(bank.device)
        bank.return_sampler_bins = self.bin_count
        bank.return_sampler_frame_bin = bank.bin_global[bank.frame_bin]
        bank.source_frame_start = torch.tensor(
            [int(self.frame_prefix[i]) for i in indices],
            dtype=torch.long,
            device=bank.device,
        )
        unique, masks = set(), []
        for index, array in zip(indices, arrays, strict=True):
            masks.append(
                np.full(len(array), index not in unique, dtype=np.bool_)
            )
            unique.add(index)
        bank.unique_reset_bins = torch.from_numpy(np.concatenate(masks)).to(
            bank.device
        )
        bank.source_metadata_identity = self.identity
        return bank

    def summary(self):
        return dict(
            source_windows=len(self.prefix) - 1,
            eligible_source_frames=self.frames,
            source_bins=self.bin_count,
            metadata_identity=self.identity,
            metadata_prefix_bytes=self.prefix.nbytes
            + self.frame_prefix.nbytes,
            persistent_sampler_tensor_bytes=self.bin_count * 20,
            identity_scope="Ordered source metadata; not payload hashes",
            statistics_scope="All source bins; independent of residency",
            dataset_groups=[dict(name=g["name"], reset_probability=g["reset_probability"],
                                 source_windows=b-a, eligible_source_frames=int(self.frame_prefix[b]-self.frame_prefix[a]),
                                 source_bins=int(self.prefix[b]-self.prefix[a]))
                            for g, (a, b) in zip(self.dataset_groups, self.group_ranges)],
        )

    def bind_page(self, bank, neighbors, *, lookahead):
        """Attach immutable source-order future frames, not reset candidates.

        Both inputs use the existing full-clip compact conversion, preserving
        each clip's derivative boundaries. Only the required future prefix is
        retained; no whole-neighbor allocation is held by the returned halo.
        This CPU preparation must finish before reserving/writing the page.
        """
        if type(lookahead) is not int or lookahead < 1:
            raise ValueError("Page lookahead must be a positive integer")
        if (bank.source_metadata_identity != self.identity
                or len(bank.source_window_indices) != 1
                or torch.device(bank.device).type != "cpu"):
            raise ValueError("Page requires one bound CPU source clip")
        index = bank.source_window_indices[0]
        if index == len(self.dataset.windows) - 1:
            if neighbors is not None:
                raise ValueError("Last source clip has no following neighbor")
            bank.neighbor_halo = None
            return bank
        if neighbors is None:
            raise ValueError(
                "Nonterminal page requires ready source neighbors"
            )
        indices = neighbors.source_window_indices
        following = tuple(range(index + 1, index + 1 + len(indices)))
        if (neighbors.source_metadata_identity != self.identity
                or torch.device(neighbors.device).type != "cpu"
                or not indices
                or indices != following):
            raise ValueError(
                "Page halo must follow the canonical source order"
            )
        if neighbors.num_frames < lookahead and indices[-1] != (
            len(self.dataset.windows) - 1
        ):
            raise ValueError("Ready neighbors do not cover page lookahead")
        count = min(lookahead, neighbors.num_frames)
        clips = int((neighbors.clip_start < count).sum())

        def prefix(value):
            result = value[:count].clone()
            if count < lookahead:
                result = torch.cat((
                    result, result[-1:].expand(
                        (lookahead - count,) + result.shape[1:]
                    ),
                ))
            return result

        bank.neighbor_halo = SimpleNamespace(
            _pack=prefix(neighbors._pack),
            clip_id=prefix(neighbors.clip_id),
            return_sampler_frame_bin=prefix(
                neighbors.return_sampler_frame_bin
            ),
            clip_start=neighbors.clip_start[:clips].clone(),
            clip_end=neighbors.clip_end[:clips].clone(),
            clip_len=neighbors.clip_len[:clips].clone(),
            source_frame_start=neighbors.source_frame_start[:clips].clone(),
            names=list(neighbors.names[:clips]),
            source_window_indices=tuple(indices[:clips]),
            source_prefix_frames=tuple(
                min(int(length), count - int(start))
                for start, length in zip(
                    neighbors.clip_start[:clips], neighbors.clip_len[:clips],
                    strict=True,
                )
            ),
        )
        return bank
