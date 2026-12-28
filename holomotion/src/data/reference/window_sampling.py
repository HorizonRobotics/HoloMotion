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

from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from loguru import logger
from tabulate import tabulate
import torch
from torch.utils.data import Dataset, DistributedSampler, Sampler

from holomotion.src.data.reference.sampling.source_adaptive import (
    SourceAdaptiveConfig,
)

Tensor = torch.Tensor

def _allocate_batch_counts(
    raw_counts: List[float], target_total: int
) -> List[int]:
    """Allocate integer counts that sum exactly to target_total."""
    total = int(max(0, target_total))
    if len(raw_counts) == 0:
        return []
    base_counts = [max(0, int(c)) for c in raw_counts]
    residuals = [float(c) - float(int(c)) for c in raw_counts]
    remaining = total - int(sum(base_counts))
    if remaining > 0:
        order = sorted(
            range(len(residuals)),
            key=lambda i: residuals[i],
            reverse=True,
        )
        idx_pos = 0
        while remaining > 0:
            j = order[idx_pos % len(order)]
            base_counts[j] += 1
            remaining -= 1
            idx_pos += 1
    elif remaining < 0:
        order = sorted(range(len(residuals)), key=lambda i: residuals[i])
        idx_pos = 0
        while remaining < 0:
            j = order[idx_pos % len(order)]
            if base_counts[j] > 0:
                base_counts[j] -= 1
                remaining += 1
            idx_pos += 1
    if sum(base_counts) != total:
        raise RuntimeError(
            "Internal error: integer batch-count allocation did not preserve total."
        )
    return [max(0, int(c)) for c in base_counts]


def _configure_weighted_bins(
    keys: List[str],
    cfg: Mapping[str, Any],
    batch_size_for_log: int,
) -> Tuple[List[List[int]], List[float], List[Dict[str, Any]]]:
    """Common helper to parse config, assign bins, and compute batch fractions."""
    if batch_size_for_log <= 0:
        batch_size_for_log = 1

    cfg_local: Dict[str, Any] = dict(cfg or {})

    dataset_ratios = cfg_local.get("dataset_ratios")
    normalize_dataset_ratios = dataset_ratios is not None
    if dataset_ratios is not None:
        if not isinstance(dataset_ratios, Mapping) or not dataset_ratios:
            raise ValueError(
                "weighted_bin dataset_ratios must be a non-empty mapping"
            )
        patterns_cfg = [
            {
                "name": str(dataset_name),
                "regex": rf"^{re.escape(_normalize_dataset_id(dataset_name))}::",
                "ratio": ratio,
            }
            for dataset_name, ratio in dataset_ratios.items()
        ]
    else:
        patterns_cfg = cfg_local.get("bin_regex_patterns")
        if patterns_cfg is None:
            patterns_cfg = cfg_local.get("bin_regrex_patterns")
    if not patterns_cfg:
        raise ValueError(
            "weighted_bin configuration requires 'bin_regex_patterns' "
            "(list of {regex, ratio}) to be configured"
        )

    compiled_patterns: List[Dict[str, Any]] = []
    ratios: List[float] = []
    for idx, entry in enumerate(patterns_cfg):
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"Entry {idx} in bin_regex_patterns must be a mapping, "
                f"got {type(entry)}"
            )
        regex_str = entry.get("regex", entry.get("regrex", None))
        if not isinstance(regex_str, str) or not regex_str:
            raise ValueError(
                f"Entry {idx} in bin_regex_patterns is missing a non-empty "
                f"'regex' field"
            )
        ratio_val = entry.get("ratio", None)
        if ratio_val is None:
            raise ValueError(
                f"Entry {idx} in bin_regex_patterns is missing 'ratio'"
            )
        ratio_f = float(ratio_val)
        if ratio_f < 0.0 or ratio_f > 1.0:
            raise ValueError(
                f"Entry {idx} in bin_regex_patterns has invalid ratio "
                f"{ratio_f:.6f}; expected in [0.0, 1.0]"
            )
        compiled_patterns.append(
            {
                "name": str(entry.get("name", f"bin_{idx}")),
                "regex": regex_str,
                "compiled": re.compile(regex_str),
            }
        )
        ratios.append(ratio_f)

    sum_explicit = float(sum(ratios))
    if normalize_dataset_ratios:
        if sum_explicit <= 0.0:
            raise ValueError(
                "weighted_bin root ratios must contain at least one positive value"
            )
        ratios = [ratio / sum_explicit for ratio in ratios]
        sum_explicit = 1.0
    elif sum_explicit > 1.0 + 1.0e-6:
        raise ValueError(
            f"Sum of weighted-bin ratios is {sum_explicit:.6f} (> 1.0). "
            "Please reduce the ratios so that their sum is <= 1.0."
        )
    if sum_explicit > 1.0:
        sum_explicit = 1.0
    others_ratio = max(0.0, 1.0 - sum_explicit)

    if len(keys) == 0:
        raise ValueError(
            "weighted_bin configuration received an empty key set"
        )

    num_items_total = float(len(keys))
    num_explicit = len(compiled_patterns)
    bin_count = num_explicit if normalize_dataset_ratios else num_explicit + 1
    bin_indices: List[List[int]] = [[] for _ in range(bin_count)]

    for idx, motion_key in enumerate(keys):
        assigned = False
        for b_idx, pat in enumerate(compiled_patterns):
            if pat["compiled"].search(motion_key):
                bin_indices[b_idx].append(idx)
                assigned = True
                break
        if not assigned and not normalize_dataset_ratios:
            bin_indices[-1].append(idx)

    # Combine explicit ratios with implicit "others" ratio
    all_ratios: List[float] = list(ratios)
    if not normalize_dataset_ratios:
        all_ratios.append(others_ratio)

    # If all motion keys are covered by explicit regex bins, but the specified
    # ratios sum to less than 1.0, linearly reweight explicit ratios so that
    # they sum to 1.0 and disable the implicit "others" bin.
    others_count = 0 if normalize_dataset_ratios else len(bin_indices[-1])
    if (
        not normalize_dataset_ratios
        and others_count == 0
        and others_ratio > 0.0
        and sum_explicit > 0.0
    ):
        scale = 1.0 / sum_explicit
        ratios = [r * scale for r in ratios]
        others_ratio = 0.0
        all_ratios = list(ratios)
        all_ratios.append(others_ratio)
        logger.info(
            "Weighted-bin: all regex bins cover the dataset; "
            "linearly reweighted explicit ratios to sum to 1.0 and disabled "
            "the implicit 'others' bin."
        )

    # Validate non-empty bins for any positive ratio (including others)
    for b_idx, r in enumerate(all_ratios):
        if r > 0.0 and len(bin_indices[b_idx]) == 0:
            if b_idx < num_explicit:
                name = compiled_patterns[b_idx]["name"]
                regex_s = compiled_patterns[b_idx]["regex"]
                raise ValueError(
                    f"Weighted-bin '{name}' (regex='{regex_s}') has ratio "
                    f"{r:.6f} but matched no motion keys"
                )
            raise ValueError(
                f"Weighted-bin 'others' has ratio {r:.6f} but matched no motion keys"
            )

    # Prepare logging summary using the configured cache batch size
    raw_counts_log = [ratio * batch_size_for_log for ratio in all_ratios]
    base_counts_log = _allocate_batch_counts(
        raw_counts=raw_counts_log,
        target_total=batch_size_for_log,
    )
    batch_fractions_log = [
        float(c) / float(batch_size_for_log) for c in base_counts_log
    ]

    # Build specs using the final, actually used batch fractions
    specs: List[Dict[str, Any]] = []
    total_items = float(max(1, num_items_total))
    for b_idx in range(num_explicit):
        name = compiled_patterns[b_idx]["name"]
        regex_s = compiled_patterns[b_idx]["regex"]
        n = len(bin_indices[b_idx])
        ds_frac = float(n) / total_items
        bf = batch_fractions_log[b_idx]
        specs.append(
            {
                "name": name,
                "regex": regex_s,
                "ratio": bf,
                "count": n,
                "dataset_fraction": ds_frac,
                "batch_fraction": bf,
            }
        )
    if not normalize_dataset_ratios:
        n_o = len(bin_indices[-1])
        ds_frac_o = float(n_o) / total_items
        bf_o = batch_fractions_log[-1]
        specs.append(
            {
                "name": "others",
                "regex": "<unmatched>",
                "ratio": bf_o,
                "count": n_o,
                "dataset_fraction": ds_frac_o,
                "batch_fraction": bf_o,
            }
        )

    return bin_indices, all_ratios, specs


def _source_id_for_window(dataset: Any, window_index: int, field: str) -> str:
    window = dataset.windows[int(window_index)]
    key = getattr(window, "raw_motion_key", None)
    if key is None:
        key = getattr(window, "motion_key", "").split("__start_", 1)[0]
    clip = dataset.clips.get(key)
    if clip is None:
        raise ValueError(f"Window references an unknown clip {key!r}")
    metadata = clip.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ValueError(f"Invalid metadata for clip {key!r}")
    source = metadata.get(field)
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"Clip {key!r} lacks stable metadata {field!r}")
    return source


def _configure_source_baseline(
    dataset: Any,
    source_probabilities: Mapping[str, float],
    *,
    group_by: str = "source_id",
) -> Tuple[List[str], List[List[int]], List[float]]:
    """Group training windows by source and require exact coverage."""
    if not isinstance(group_by, str) or not group_by.strip():
        raise ValueError("group_by must name a stable metadata field")
    if (
        not isinstance(source_probabilities, Mapping)
        or not source_probabilities
    ):
        raise ValueError("source_sampling.probabilities must be a mapping")
    if any(
        not isinstance(name, str) or not name.strip()
        for name in source_probabilities
    ):
        raise ValueError("Source probability names must be nonempty strings")

    source_windows: Dict[str, List[int]] = {}
    for window_index in range(len(dataset.windows)):
        source = _source_id_for_window(dataset, window_index, group_by)
        source_windows.setdefault(source, []).append(window_index)
    source_names = sorted(source_windows)
    if not source_names:
        raise ValueError("Source sampling requires training windows")
    configured_names = set(source_probabilities)
    observed_names = set(source_names)
    if configured_names != observed_names:
        missing = sorted(observed_names - configured_names)
        unknown = sorted(configured_names - observed_names)
        raise ValueError(
            "Configured source probabilities must exactly cover training "
            f"sources; missing={missing}, unknown={unknown}"
        )

    values: List[float] = []
    for name in source_names:
        value = source_probabilities[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0.0
        ):
            raise ValueError(
                f"Invalid source probability for {name!r}: {value!r}"
            )
        values.append(float(value))
    probabilities = torch.tensor(values, dtype=torch.float64)
    probabilities /= probabilities.sum()
    return (
        source_names,
        [source_windows[name] for name in source_names],
        probabilities.tolist(),
    )


def _source_adaptive_identity(
    dataset: Any,
    *,
    group_by: str,
    source_names: Sequence[str],
    source_window_indices: Sequence[Tensor],
    base_probabilities: Sequence[float],
    config: SourceAdaptiveConfig,
    cache_size: int,
) -> str:
    """Bind a checkpoint to the public fixed-source contract and window order.

    This is intentionally a new identity namespace. A checkpoint made with
    the legacy weighted-bin configuration cannot be restored as if it
    were a checkpoint produced by this public fixed-source configuration.
    """
    if len(source_names) != len(source_window_indices):
        raise ValueError("Source names and groups must be aligned")
    path_lists: Dict[str, List[str]] = {}
    for field in ("_manifest_paths", "_shard_paths"):
        raw_paths = getattr(dataset, field, None)
        if not isinstance(raw_paths, (list, tuple)) or not raw_paths:
            raise ValueError(f"Source-adaptive dataset lacks {field}")
        normalized_paths = []
        for path in raw_paths:
            if not isinstance(path, (str, os.PathLike)):
                raise ValueError(f"Invalid source-adaptive {field} entry")
            value = os.fspath(path)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Invalid source-adaptive {field} entry")
            normalized_paths.append(os.path.realpath(os.path.abspath(value)))
        path_lists[field] = normalized_paths
    group_digests = []
    for group in source_window_indices:
        group_digest = hashlib.sha256()
        for index in group.tolist():
            group_digest.update(f"{int(index)},".encode())
        group_digests.append(group_digest.hexdigest())
    header = {
        "schema": "public_fixed_source_adaptive_v2",
        "group_by": group_by,
        "source_names": list(source_names),
        "source_groups": list(zip(source_names, group_digests, strict=True)),
        "base_probabilities": list(base_probabilities),
        "manifest_paths": path_lists["_manifest_paths"],
        "shard_paths": path_lists["_shard_paths"],
        "source_adaptive": asdict(config),
        "cache_size": int(cache_size),
        "window_count": len(dataset.windows),
    }
    digest = hashlib.sha256()
    digest.update(
        json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    )
    for index, window in enumerate(dataset.windows):
        key = getattr(window, "raw_motion_key", None)
        shard = getattr(window, "shard_index", None)
        start = getattr(window, "start", None)
        length = getattr(window, "length", None)
        if (
            not isinstance(key, str)
            or not key
            or any(type(value) is not int for value in (shard, start, length))
            or shard < 0
            or shard >= len(path_lists["_shard_paths"])
            or start < 0
            or length <= 0
        ):
            raise ValueError(
                f"Source-adaptive window {index} lacks stable identity fields"
            )
        record = [
            index,
            key,
            shard,
            start,
            length,
            _source_id_for_window(dataset, index, group_by),
        ]
        digest.update(b"\n")
        digest.update(json.dumps(record, separators=(",", ":")).encode())
    return digest.hexdigest()


def _normalize_dataset_id(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _manifest_dataset_id(
    manifest: Mapping[str, Any], manifest_path: str
) -> str:
    explicit = manifest.get("dataset_id")
    if explicit:
        return _normalize_dataset_id(explicit)

    path_candidates = [
        manifest.get("source_holosmpl_h5_root"),
        os.path.dirname(manifest_path),
    ]
    for path_value in path_candidates:
        if not path_value:
            continue
        for part in reversed(Path(str(path_value)).parts):
            lowered = part.lower()
            if lowered.startswith(("train_", "eval_")):
                return _normalize_dataset_id(part)

    for field in ("dataset_name", "dataset", "source_name"):
        value = manifest.get(field)
        if value:
            return _normalize_dataset_id(value)
    return "unknown"


def _weighted_bin_motion_key(
    motion_key: str, metadata: Mapping[str, Any] | None = None
) -> str:
    dataset_id = None if metadata is None else metadata.get("_dataset_id")
    if not dataset_id:
        return str(motion_key)
    return f"{dataset_id}::{motion_key}"


def _collect_manifest_keys(
    manifest_path: str | Sequence[str],
) -> Tuple[List[str], Dict[str, str], List[str]]:
    if isinstance(manifest_path, (str, os.PathLike)):
        manifest_paths: List[str] = [str(manifest_path)]
    else:
        manifest_paths = [str(p) for p in manifest_path]
    if len(manifest_paths) == 0:
        raise ValueError("Expected at least one manifest path")

    key_source: Dict[str, str] = {}
    for manifest_path in manifest_paths:
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(
                f"HDF5 manifest not found at {manifest_path}. "
                "Please set robot.motion.hdf5_root/train_hdf5_roots "
                "to the correct path."
            )
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        clips = manifest.get("clips", {})
        if not clips:
            raise ValueError(
                f"Manifest at {manifest_path} contains no clips; cannot preview sampling."
            )
        dataset_id = _manifest_dataset_id(manifest, manifest_path)
        for key in clips.keys():
            weighted_key = _weighted_bin_motion_key(
                key, {"_dataset_id": dataset_id}
            )
            if weighted_key in key_source:
                raise ValueError(
                    f"Duplicate weighted-bin key '{weighted_key}' found in multiple "
                    "manifests; clip keys must be globally unique."
                )
            key_source[weighted_key] = manifest_path

    return list(key_source.keys()), key_source, manifest_paths


def preview_weighted_bin_from_manifest(
    manifest_path: str | Sequence[str],
    batch_size: int,
    cfg: Mapping[str, Any],
) -> None:
    """Lightweight preview of weighted-bin sampling using manifest.json only.

    This helper is intended to be called at configuration time before any
    MotionClipBatchCache/DataLoader is constructed, so that invalid regex or
    ratio settings can fail fast without incurring the cost of cache setup.
    """
    if batch_size <= 0:
        batch_size = 1

    keys, _, _ = _collect_manifest_keys(manifest_path=manifest_path)
    _, _, specs = _configure_weighted_bins(
        keys=keys,
        cfg=cfg,
        batch_size_for_log=batch_size,
    )

    table_rows = []
    for item in specs:
        table_rows.append(
            [
                item["name"],
                item["regex"],
                f"{item['ratio']:.4f}",
                int(item["count"]),
                f"{item['dataset_fraction']:.4f}",
                f"{item['batch_fraction']:.4f}",
            ]
        )
    headers = [
        "bin",
        "regex",
        "final_ratio",
        "num_clips",
        "clip_fraction",
        "batch_fraction",
    ]
    logger.info(
        "Weighted-bin config preview (manifest-level):\n"
        + tabulate(table_rows, headers=headers, tablefmt="simple_outline")
    )


def preview_uniform_from_manifest(
    manifest_path: str | Sequence[str],
    batch_size: int,
    *,
    max_frame_length: int,
    min_window_length: int,
    handpicked_motion_names: Optional[Sequence[str]] = None,
    excluded_motion_names: Optional[Sequence[str]] = None,
) -> None:
    """Manifest-level preview table for uniform/curriculum sampling."""
    if batch_size <= 0:
        batch_size = 1
    if max_frame_length <= 0:
        raise ValueError("max_frame_length must be positive")
    if min_window_length <= 0:
        raise ValueError("min_window_length must be positive")

    _, _, manifest_paths = _collect_manifest_keys(manifest_path=manifest_path)
    handpicked_set = (
        set(handpicked_motion_names)
        if handpicked_motion_names is not None
        else None
    )
    excluded_set = (
        set(excluded_motion_names)
        if excluded_motion_names is not None
        else None
    )

    def _normalize_key(value: Any) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        key = value if isinstance(value, str) else str(value)
        if not key:
            return None
        return key

    def _build_aliases(motion_key: str, meta: Mapping[str, Any]) -> List[str]:
        aliases: List[str] = []

        def _add(value: Any) -> None:
            key = _normalize_key(value)
            if key is None or key in aliases:
                return
            aliases.append(key)

        _add(motion_key)
        if isinstance(meta, Mapping):
            _add(meta.get("motion_key"))
            metadata = meta.get("metadata")
            if isinstance(metadata, Mapping):
                _add(metadata.get("motion_key"))
                _add(metadata.get("raw_motion_key"))
        return aliases

    def _count_windows(clip_length: int) -> Tuple[int, int]:
        remaining = clip_length
        offset = 0
        num_windows = 0
        num_frames = 0
        while remaining > 0:
            window_length = min(max_frame_length, remaining)
            if window_length >= min_window_length:
                num_windows += 1
                num_frames += int(window_length)
            offset += int(window_length)
            remaining = max(0, clip_length - offset)
        return num_windows, num_frames

    stats_by_manifest: Dict[str, Dict[str, float]] = {}
    for manifest_path in manifest_paths:
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        clips = manifest.get("clips", {})
        if not clips:
            raise ValueError(
                f"Manifest at {manifest_path} contains no clips; cannot preview sampling."
            )
        num_windows = 0
        num_frames = 0
        duration_s = 0.0
        for key, meta in clips.items():
            if isinstance(meta, Mapping):
                aliases = _build_aliases(key, meta)
            else:
                aliases = [key]
            if handpicked_set is not None and not any(
                alias in handpicked_set for alias in aliases
            ):
                continue
            if excluded_set is not None and any(
                alias in excluded_set for alias in aliases
            ):
                continue
            length = (
                int(meta.get("length", 0)) if isinstance(meta, Mapping) else 0
            )
            if length <= 0:
                continue
            metadata = (
                meta.get("metadata") if isinstance(meta, Mapping) else None
            )
            motion_fps_val = None
            if isinstance(metadata, Mapping):
                motion_fps_val = metadata.get("motion_fps")
            if motion_fps_val is None and isinstance(meta, Mapping):
                motion_fps_val = meta.get("motion_fps")
            if motion_fps_val is None:
                raise ValueError(
                    f"motion_fps missing for clip {key} in manifest {manifest_path}"
                )
            motion_fps = float(motion_fps_val)
            if motion_fps <= 0.0:
                raise ValueError(
                    f"Invalid motion_fps {motion_fps} for clip {key} in {manifest_path}"
                )
            clip_windows, clip_frames = _count_windows(length)
            num_windows += int(clip_windows)
            num_frames += int(clip_frames)
            duration_s += float(clip_frames) / float(motion_fps)
        stats_by_manifest[manifest_path] = {
            "num_windows": float(num_windows),
            "num_frames": float(num_frames),
            "duration_s": float(duration_s),
        }

    total_windows = int(
        sum(stats["num_windows"] for stats in stats_by_manifest.values())
    )
    if total_windows == 0:
        raise ValueError(
            "No motion windows satisfy the requested frame length constraints"
        )

    table_rows = []
    denom = float(max(1, total_windows))
    for manifest_path in manifest_paths:
        stats = stats_by_manifest.get(manifest_path, {})
        count = int(stats.get("num_windows", 0))
        frames = int(stats.get("num_frames", 0))
        duration_h = float(stats.get("duration_s", 0.0)) / 3600.0
        frac = float(count) / denom
        table_rows.append(
            [
                os.path.dirname(manifest_path),
                count,
                f"{frac:.4f}",
                frames,
                f"{duration_h:.2f}",
                f"{frac:.4f}",
            ]
        )
    headers = [
        "dataset_root",
        "num_windows",
        "window_fraction",
        "num_frames",
        "duration_h",
        "batch_fraction",
    ]
    logger.info(
        "Uniform sampling preview (manifest-level):\n"
        + tabulate(table_rows, headers=headers, tablefmt="simple_outline")
    )


def preview_sampling_from_cfg(motion_cfg: Mapping[str, Any]) -> None:
    """Preview manifest-level sampling table for uniform/weighted-bin."""
    sampling_strategy_cfg = motion_cfg.get("sampling_strategy", None)
    if sampling_strategy_cfg is None:
        sampling_strategy = "uniform"
    else:
        sampling_strategy = str(sampling_strategy_cfg).lower()
    if sampling_strategy not in ("uniform", "weighted_bin", "curriculum"):
        return

    backend = str(motion_cfg.get("backend", "hdf5")).lower()
    if backend not in ("hdf5", "hdf5_simple", "hdf5_v2"):
        return

    train_roots = _normalize_root_list(
        motion_cfg.get("train_hdf5_roots", None)
    )
    if len(train_roots) == 0:
        hdf5_root = motion_cfg.get("hdf5_root", None)
        if not hdf5_root:
            return
        train_roots = [str(hdf5_root)]
    manifest_paths = [
        os.path.join(str(root), "manifest.json") for root in train_roots
    ]
    cache_cfg = motion_cfg.get("cache", {})
    batch_size = int(cache_cfg.get("max_num_clips", 1))

    if sampling_strategy == "weighted_bin":
        weighted_bin_cfg = weighted_bin_cfg_from_motion_cfg(motion_cfg)
        preview_weighted_bin_from_manifest(
            manifest_path=manifest_paths
            if len(manifest_paths) > 1
            else manifest_paths[0],
            batch_size=batch_size,
            cfg=weighted_bin_cfg,
        )
        return

    max_frame_length = int(motion_cfg.get("max_frame_length", 1))
    min_window_length = int(motion_cfg.get("min_frame_length", 1))
    handpicked_motion_names = motion_cfg.get("handpicked_motion_names", None)
    excluded_motion_names = motion_cfg.get("excluded_motion_names", None)
    preview_uniform_from_manifest(
        manifest_path=manifest_paths
        if len(manifest_paths) > 1
        else manifest_paths[0],
        batch_size=batch_size,
        max_frame_length=max_frame_length,
        min_window_length=min_window_length,
        handpicked_motion_names=handpicked_motion_names,
        excluded_motion_names=excluded_motion_names,
    )


def _normalize_root_list(value: Any) -> List[str]:
    roots, _ = normalize_hdf5_root_entries(value)
    return roots


def normalize_hdf5_root_entries(
    value: Any,
) -> Tuple[List[str], Dict[str, float]]:
    """Parse string roots or ``{root, ratio}`` entries."""

    if value is None:
        return [], {}
    if isinstance(value, (str, os.PathLike)):
        return [str(value)], {}

    roots: List[str] = []
    dataset_ratios: Dict[str, float] = {}
    for index, entry in enumerate(value):
        if isinstance(entry, Mapping):
            root = entry.get("root", entry.get("path"))
            if not root:
                raise ValueError(
                    f"train_hdf5_roots entry {index} requires 'root'"
                )
            root_str = str(root)
            ratio = entry.get("ratio")
            if ratio is not None:
                dataset_id = _manifest_dataset_id(
                    {}, os.path.join(root_str, "manifest.json")
                )
                if dataset_id in dataset_ratios:
                    raise ValueError(
                        f"Duplicate ratio-bearing HDF5 dataset '{dataset_id}'"
                    )
                dataset_ratios[dataset_id] = float(ratio)
            roots.append(root_str)
            continue
        roots.append(str(entry))
    return roots, dataset_ratios


def weighted_bin_cfg_from_motion_cfg(
    motion_cfg: Mapping[str, Any],
) -> Dict[str, Any]:
    cfg = dict(motion_cfg.get("weighted_bin", {}) or {})
    _, root_ratios = normalize_hdf5_root_entries(
        motion_cfg.get("train_hdf5_roots")
    )
    if not root_ratios:
        return cfg
    cfg.pop("bin_regex_patterns", None)
    cfg.pop("bin_regrex_patterns", None)
    cfg.pop("dataset_ratios", None)
    cfg["dataset_ratios"] = root_ratios
    return cfg


class InfiniteDistributedSampler(DistributedSampler):
    """Distributed sampler that yields an infinite stream by cycling epochs."""

    def __iter__(self):
        # Infinite stream by cycling epochs
        while True:
            self.set_epoch(getattr(self, "_epoch", 0))
            for idx in super().__iter__():
                yield idx
            self._epoch = getattr(self, "_epoch", 0) + 1


class InfiniteRandomSampler(Sampler[int]):
    """Random sampler that yields infinite reshuffled passes over the dataset."""

    def __init__(self, data_source: Dataset, seed: int = 0) -> None:
        self.data_source = data_source
        self.seed = int(getattr(data_source, "_async_checkpoint_seed", seed))
        self.epoch = 0

    def __iter__(self):
        from itertools import islice

        offset = getattr(self.data_source, "_async_checkpoint_offset", 0)
        if type(offset) is not int or offset < 0:
            raise ValueError("Invalid async source resume position")
        groups = getattr(self.data_source, "_async_reference_groups", ())
        if groups:
            from holomotion.src.data.reference.group_loading import (
                grouped_permutations,
            )

            yield from islice(grouped_permutations(groups, self.seed), offset, None)
            return
        # Yield infinite permutations of indices
        while True:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            perm = torch.randperm(len(self.data_source), generator=g)
            for idx in perm.tolist():
                if offset:
                    offset -= 1
                    continue
                yield int(idx)
            self.epoch += 1

    def __len__(self) -> int:
        # Large sentinel to satisfy components that query length
        return 2**31 - 1


class WeightedBinInfiniteSampler(Sampler[int]):
    """Infinite sampler that respects regex-based weighted bins over indices."""

    def __init__(
        self,
        dataset_len: int,
        bin_indices: List[List[int]],
        ratios: List[float],
        batch_size: int,
        seed: int,
    ) -> None:
        self._ds_len = int(max(0, dataset_len))
        self._bins = [torch.tensor(b, dtype=torch.long) for b in bin_indices]
        self._ratios = list(ratios)
        self._batch_size = int(max(1, batch_size))
        self._seed = int(seed)
        self._epoch = 0

        raw_counts = [r * float(self._batch_size) for r in self._ratios]
        self._counts = _allocate_batch_counts(
            raw_counts=raw_counts,
            target_total=self._batch_size,
        )

    def __iter__(self):
        while True:
            g = torch.Generator()
            g.manual_seed(self._seed + self._epoch)
            batch: List[int] = []
            for bin_idx, count in zip(self._bins, self._counts):
                if count <= 0 or bin_idx.numel() == 0:
                    continue
                choice = torch.randint(
                    0,
                    int(bin_idx.numel()),
                    size=(count,),
                    generator=g,
                )
                selected = bin_idx[choice].tolist()
                batch.extend(int(x) for x in selected)

            if not batch:
                # Fallback: uniform over dataset indices
                if self._ds_len == 0:
                    raise ValueError(
                        "WeightedBinInfiniteSampler cannot sample from an empty dataset"
                    )
                all_idx = torch.randint(
                    0,
                    self._ds_len,
                    size=(self._batch_size,),
                    generator=g,
                )
                batch = [int(x) for x in all_idx.tolist()]

            if len(batch) > self._batch_size:
                batch = batch[: self._batch_size]
            elif len(batch) < self._batch_size:
                pad = self._batch_size - len(batch)
                if pad > 0:
                    batch.extend(batch[:pad])

            perm = torch.randperm(len(batch), generator=g)
            for idx in perm.tolist():
                yield int(batch[idx])
            self._epoch += 1

    def __len__(self) -> int:
        return 2**31 - 1


class PrioritizedInfiniteSampler(Sampler[int]):
    """Infinite sampler with persistent prioritized and fresh uniform pools."""

    def __init__(
        self,
        dataset_len: int,
        batch_size: int,
        seed: int,
        *,
        p_a_ratio: float = 0.2,
        ema_alpha_signal: float = 0.2,
        ema_alpha_rel_improve: float = 0.2,
        relative_eps: float = 1.0e-6,
    ) -> None:
        self._ds_len = int(max(0, dataset_len))
        self._batch_size = int(max(1, batch_size))
        self._seed = int(seed)
        self._epoch = 0

        self._p_a_ratio = float(min(1.0, max(0.0, p_a_ratio)))
        self._ema_alpha_signal = float(min(1.0, max(0.0, ema_alpha_signal)))
        self._ema_alpha_rel_improve = float(
            min(1.0, max(0.0, ema_alpha_rel_improve))
        )
        self._relative_eps = float(max(1.0e-12, relative_eps))

        if self._ds_len <= 0:
            self._ema_completion_rate = torch.zeros(0, dtype=torch.float32)
            self._ema_completion_rate_sq = torch.zeros(0, dtype=torch.float32)
            self._ema_completion_rel_improve = torch.zeros(
                0, dtype=torch.float32
            )
            self._selection_counts = torch.zeros(0, dtype=torch.long)
            self._seen_mask = torch.zeros(0, dtype=torch.bool)
            self._prioritized_pool_indices = torch.zeros(0, dtype=torch.long)
            self._prioritized_pool_mask = torch.zeros(0, dtype=torch.bool)
        else:
            self._ema_completion_rate = torch.zeros(
                self._ds_len, dtype=torch.float32
            )
            self._ema_completion_rate_sq = torch.zeros(
                self._ds_len, dtype=torch.float32
            )
            self._ema_completion_rel_improve = torch.zeros(
                self._ds_len, dtype=torch.float32
            )
            self._selection_counts = torch.zeros(
                self._ds_len, dtype=torch.long
            )
            self._seen_mask = torch.zeros(self._ds_len, dtype=torch.bool)
            self._prioritized_pool_indices = torch.zeros(0, dtype=torch.long)
            self._prioritized_pool_mask = torch.zeros(
                self._ds_len, dtype=torch.bool
            )
        self._state_version = 0
        self._last_updated_swap = -1
        self._last_prioritized_pool_mean_score = 0.0
        self._last_uniform_pool_mean_score = 0.0
        self._last_entered_prioritized_pool_count = 0
        self._last_exited_prioritized_pool_count = 0
        self._uniform_cycle_start = 0
        self._uniform_cycle_step = 1
        self._uniform_cycle_offset = self._ds_len
        self._uniform_cycle_epoch = 0

    @property
    def state_version(self) -> int:
        return int(self._state_version)

    def get_pool_statistics(self) -> Optional[Dict[str, float]]:
        if self._ds_len <= 0:
            return None
        return self._pool_metric_stats()

    @staticmethod
    def _aggregate_by_index(
        window_indices: Tensor,
        values: Tensor,
        counts: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if window_indices.numel() == 0:
            return (
                torch.zeros(0, dtype=torch.long),
                torch.zeros(0, dtype=torch.float32),
                torch.zeros(0, dtype=torch.float32),
            )
        unique_indices, inverse = torch.unique(
            window_indices.to(dtype=torch.long),
            sorted=False,
            return_inverse=True,
        )
        out_weighted_sum = torch.zeros(
            unique_indices.numel(), dtype=torch.float32
        )
        out_count = torch.zeros(unique_indices.numel(), dtype=torch.float32)
        out_weighted_sum.scatter_add_(0, inverse, values * counts)
        out_count.scatter_add_(0, inverse, counts)
        return unique_indices, out_weighted_sum, out_count

    def _pool_batch_sizes(self) -> Tuple[int, int]:
        if self._ds_len <= 0:
            return 0, 0
        uniform_count = int(round(self._p_a_ratio * float(self._batch_size)))
        uniform_count = max(0, min(self._batch_size, uniform_count))
        prioritized_count = max(0, self._batch_size - uniform_count)
        return uniform_count, prioritized_count

    def _priority_scores_for_indices(self, indices: Tensor) -> Tensor:
        if indices.numel() == 0 or self._ds_len <= 0:
            return torch.zeros(0, dtype=torch.float32)
        idx = indices.to(dtype=torch.long)
        progress = torch.clamp(
            self._ema_completion_rel_improve.index_select(0, idx),
            min=0.0,
            max=1.0,
        )
        remaining_difficulty = torch.clamp(
            1.0 - self._ema_completion_rate.index_select(0, idx),
            min=0.0,
            max=1.0,
        )
        seen = self._seen_mask.index_select(0, idx).to(dtype=torch.float32)
        return progress * remaining_difficulty * seen

    def _pool_metric_stats(self) -> Dict[str, float]:
        prioritized_pool_size = int(self._prioritized_pool_indices.numel())
        return {
            "prioritized_pool_size": float(prioritized_pool_size),
            "prioritized_pool_mean_score": float(
                self._last_prioritized_pool_mean_score
            ),
            "uniform_pool_mean_score": float(
                self._last_uniform_pool_mean_score
            ),
            "entered_prioritized_pool_count": float(
                self._last_entered_prioritized_pool_count
            ),
            "exited_prioritized_pool_count": float(
                self._last_exited_prioritized_pool_count
            ),
        }

    def get_window_state_for_indices(
        self, window_indices: Tensor
    ) -> Dict[str, Tensor]:
        if self._ds_len <= 0:
            empty_bool = torch.zeros(0, dtype=torch.bool)
            empty_float = torch.zeros(0, dtype=torch.float32)
            return {
                "ema_completion_rate": empty_float,
                "completion_rate_rel_improve": empty_float,
                "selection_count": torch.zeros(0, dtype=torch.long),
                "seen": empty_bool,
                "in_prioritized_pool": empty_bool,
            }
        idx = window_indices.detach().to(dtype=torch.long).reshape(-1).cpu()
        if idx.numel() == 0:
            empty_bool = torch.zeros(0, dtype=torch.bool)
            empty_float = torch.zeros(0, dtype=torch.float32)
            return {
                "ema_completion_rate": empty_float,
                "completion_rate_rel_improve": empty_float,
                "selection_count": torch.zeros(0, dtype=torch.long),
                "seen": empty_bool,
                "in_prioritized_pool": empty_bool,
            }
        return {
            "ema_completion_rate": self._ema_completion_rate.index_select(
                0, idx
            ).to(dtype=torch.float32),
            "completion_rate_rel_improve": (
                self._ema_completion_rel_improve.index_select(0, idx).to(
                    dtype=torch.float32
                )
            ),
            "selection_count": self._selection_counts.index_select(0, idx),
            "seen": self._seen_mask.index_select(0, idx),
            "in_prioritized_pool": self._prioritized_pool_mask.index_select(
                0, idx
            ),
        }

    def _rebuild_prioritized_pool(self, candidate_indices: Tensor) -> None:
        if self._ds_len <= 0:
            return
        _, prioritized_count = self._pool_batch_sizes()
        previous_indices = self._prioritized_pool_indices
        selected = torch.zeros(0, dtype=torch.long)
        if prioritized_count > 0:
            candidates = torch.cat(
                [
                    previous_indices.to(dtype=torch.long),
                    candidate_indices.to(dtype=torch.long).reshape(-1),
                ]
            )
            candidates = torch.unique(candidates, sorted=False)
            scores = self._priority_scores_for_indices(candidates)
            positive = scores > 0.0
            if bool(positive.any().item()):
                candidates = candidates[positive]
                scores = scores[positive]
                order = torch.argsort(scores, descending=True)
                selected = candidates.index_select(
                    0, order[: min(prioritized_count, candidates.numel())]
                )
                scores = scores.index_select(
                    0, order[: min(prioritized_count, scores.numel())]
                )
                self._last_prioritized_pool_mean_score = float(
                    scores.mean().item()
                )
            else:
                self._last_prioritized_pool_mean_score = 0.0
            if candidates.numel() > selected.numel():
                selected_mask = torch.zeros(
                    candidates.numel(), dtype=torch.bool
                )
                if selected.numel() > 0:
                    matches = candidates[:, None] == selected[None, :]
                    selected_mask = matches.any(dim=1)
                nonselected_scores = self._priority_scores_for_indices(
                    candidates[~selected_mask]
                )
                self._last_uniform_pool_mean_score = (
                    float(nonselected_scores.mean().item())
                    if nonselected_scores.numel() > 0
                    else 0.0
                )
            else:
                self._last_uniform_pool_mean_score = 0.0
        else:
            self._last_prioritized_pool_mean_score = 0.0
            self._last_uniform_pool_mean_score = 0.0
        if previous_indices.numel() > 0:
            self._prioritized_pool_mask[previous_indices] = False
        if selected.numel() > 0:
            self._prioritized_pool_mask[selected] = True
        previous_set = set(previous_indices.tolist())
        selected_set = set(selected.tolist())
        self._last_entered_prioritized_pool_count = len(
            selected_set - previous_set
        )
        self._last_exited_prioritized_pool_count = len(
            previous_set - selected_set
        )
        self._prioritized_pool_indices = selected

    def maybe_update_from_observations(
        self,
        *,
        window_indices: Tensor,
        mpkpe_signal_means: Tensor,
        completion_rate_means: Tensor,
        counts: Tensor,
        swap_index: int,
    ) -> bool:
        if self._ds_len <= 0:
            return False
        swap_idx = int(swap_index)
        if swap_idx <= 0:
            return False
        if self._last_updated_swap == swap_idx:
            return False

        indices = (
            window_indices.detach().to(dtype=torch.long).reshape(-1).cpu()
        )
        # Keep validating the MPKPE tensor shape so the command-side
        # curriculum aggregation stays aligned with completion-rate updates.
        mpkpe_signal_numel = int(mpkpe_signal_means.numel())
        completion_rate = (
            completion_rate_means.detach()
            .to(dtype=torch.float32)
            .reshape(-1)
            .cpu()
        )
        cnt = counts.detach().to(dtype=torch.float32).reshape(-1).cpu()
        if not (
            indices.numel() == mpkpe_signal_numel
            and mpkpe_signal_numel == completion_rate.numel()
            and completion_rate.numel() == cnt.numel()
        ):
            raise ValueError(
                "Prioritized sampler update tensors must have matching shape."
            )

        valid_dataset_idx = (indices >= 0) & (indices < self._ds_len)
        valid = (
            valid_dataset_idx & torch.isfinite(completion_rate) & (cnt > 0.0)
        )
        if not bool(valid.any().item()):
            self._last_entered_prioritized_pool_count = 0
            self._last_exited_prioritized_pool_count = 0
            self._last_updated_swap = swap_idx
            return False

        idx_valid = indices[valid]
        completion_rate_valid = completion_rate[valid]
        cnt_valid = cnt[valid]

        touched_idx, completion_rate_sum, completion_rate_count_sum = (
            self._aggregate_by_index(
                idx_valid,
                completion_rate_valid,
                cnt_valid,
            )
        )
        if touched_idx.numel() == 0:
            self._last_entered_prioritized_pool_count = 0
            self._last_exited_prioritized_pool_count = 0
            self._last_updated_swap = swap_idx
            return False

        completion_rate_obs = (
            completion_rate_sum / completion_rate_count_sum.clamp_min(1.0e-12)
        )
        completion_rate_obs = torch.clamp(
            completion_rate_obs, min=0.0, max=1.0
        )

        prev_seen = self._seen_mask[touched_idx]
        prev_completion_rate = self._ema_completion_rate[touched_idx]
        prev_completion_rate_sq = self._ema_completion_rate_sq[touched_idx]
        prev_completion_rate_var = torch.clamp(
            prev_completion_rate_sq
            - prev_completion_rate * prev_completion_rate,
            min=1.0e-6,
        )
        prev_completion_rate_std = torch.sqrt(prev_completion_rate_var)
        next_completion_rate = torch.where(
            prev_seen,
            (1.0 - self._ema_alpha_signal) * prev_completion_rate
            + self._ema_alpha_signal * completion_rate_obs,
            completion_rate_obs,
        )
        next_completion_rate_sq = torch.where(
            prev_seen,
            (1.0 - self._ema_alpha_signal) * prev_completion_rate_sq
            + self._ema_alpha_signal
            * (completion_rate_obs * completion_rate_obs),
            completion_rate_obs * completion_rate_obs,
        )

        completion_rel_improve_obs = torch.zeros_like(next_completion_rate)
        completion_rel_improve_obs[prev_seen] = torch.tanh(
            (completion_rate_obs[prev_seen] - prev_completion_rate[prev_seen])
            / (prev_completion_rate_std[prev_seen] + self._relative_eps)
        )
        prev_completion_rel = self._ema_completion_rel_improve[touched_idx]
        next_completion_rel = torch.where(
            prev_seen,
            (1.0 - self._ema_alpha_rel_improve) * prev_completion_rel
            + self._ema_alpha_rel_improve * completion_rel_improve_obs,
            completion_rel_improve_obs,
        )

        self._ema_completion_rate[touched_idx] = next_completion_rate
        self._ema_completion_rate_sq[touched_idx] = next_completion_rate_sq
        self._ema_completion_rel_improve[touched_idx] = next_completion_rel
        self._seen_mask[touched_idx] = True

        self._rebuild_prioritized_pool(touched_idx)
        self._state_version += 1
        self._last_updated_swap = swap_idx
        return True

    def _reset_uniform_cycle(self) -> None:
        if self._ds_len <= 0:
            self._uniform_cycle_start = 0
            self._uniform_cycle_step = 1
            self._uniform_cycle_offset = 0
            return
        generator = torch.Generator()
        generator.manual_seed(self._seed + self._uniform_cycle_epoch * 1000003)
        self._uniform_cycle_epoch += 1
        self._uniform_cycle_start = int(
            torch.randint(
                low=0,
                high=self._ds_len,
                size=(1,),
                generator=generator,
            ).item()
        )
        if self._ds_len <= 1:
            self._uniform_cycle_step = 1
        else:
            step = int(
                torch.randint(
                    low=1,
                    high=self._ds_len,
                    size=(1,),
                    generator=generator,
                ).item()
            )
            while math.gcd(step, self._ds_len) != 1:
                step += 1
                if step >= self._ds_len:
                    step = 1
            self._uniform_cycle_step = step
        self._uniform_cycle_offset = 0

    def _next_uniform_index(self) -> int:
        if self._uniform_cycle_offset >= self._ds_len:
            self._reset_uniform_cycle()
        next_index = (
            self._uniform_cycle_start
            + self._uniform_cycle_offset * self._uniform_cycle_step
        ) % self._ds_len
        self._uniform_cycle_offset += 1
        return int(next_index)

    def _sample_uniform_indices(
        self,
        generator: torch.Generator,
        count: int,
        *,
        exclude: Optional[Tensor] = None,
    ) -> Tensor:
        del generator
        if count <= 0 or self._ds_len <= 0:
            return torch.zeros(0, dtype=torch.long)
        blocked = set()
        if exclude is not None and exclude.numel() > 0:
            blocked.update(
                exclude.detach().to(dtype=torch.long).reshape(-1).tolist()
            )
        take = min(int(count), max(0, self._ds_len - len(blocked)))
        if take <= 0:
            return torch.zeros(0, dtype=torch.long)
        selected: List[int] = []
        stagnant_steps = 0
        while len(selected) < take and stagnant_steps < self._ds_len:
            next_index = self._next_uniform_index()
            if next_index in blocked:
                stagnant_steps += 1
                continue
            selected.append(next_index)
            blocked.add(next_index)
            stagnant_steps = 0
        return torch.tensor(selected, dtype=torch.long)

    def _sample_prioritized_indices(
        self, generator: torch.Generator, count: int
    ) -> Tensor:
        if count <= 0 or self._prioritized_pool_indices.numel() == 0:
            return torch.zeros(0, dtype=torch.long)
        perm = torch.randperm(
            self._prioritized_pool_indices.numel(), generator=generator
        )
        take = min(count, int(self._prioritized_pool_indices.numel()))
        return self._prioritized_pool_indices.index_select(0, perm[:take])

    def _sample_batch_indices(self, generator: torch.Generator) -> Tensor:
        uniform_count, prioritized_count = self._pool_batch_sizes()
        prioritized_indices = self._sample_prioritized_indices(
            generator, prioritized_count
        )
        uniform_indices = self._sample_uniform_indices(
            generator,
            uniform_count,
            exclude=prioritized_indices,
        )
        sampled_indices = torch.cat(
            [uniform_indices, prioritized_indices], dim=0
        )
        if sampled_indices.numel() < self._batch_size:
            extra_indices = self._sample_uniform_indices(
                generator,
                self._batch_size - int(sampled_indices.numel()),
                exclude=sampled_indices,
            )
            sampled_indices = torch.cat(
                [sampled_indices, extra_indices], dim=0
            )
        if sampled_indices.numel() != self._batch_size:
            raise ValueError(
                "Prioritized sampler failed to assemble a full cache batch."
            )

        if sampled_indices.numel() > 0:
            self._selection_counts[sampled_indices] += 1
        return sampled_indices

    def get_scores_for_indices(self, window_indices: Tensor) -> Tensor:
        if self._ds_len <= 0:
            return torch.zeros_like(window_indices, dtype=torch.float32)
        idx = window_indices.detach().to(dtype=torch.long).reshape(-1).cpu()
        if idx.numel() == 0:
            return torch.zeros(0, dtype=torch.float32)
        scores = self._priority_scores_for_indices(idx)
        return scores.to(dtype=torch.float32)

    def __iter__(self):
        while True:
            if self._ds_len <= 0:
                raise ValueError(
                    "PrioritizedInfiniteSampler cannot sample from "
                    "an empty dataset."
                )
            g = torch.Generator()
            g.manual_seed(self._seed + self._epoch)
            sampled_indices = self._sample_batch_indices(generator=g)
            perm = torch.randperm(sampled_indices.numel(), generator=g)
            yielded_indices = sampled_indices.index_select(0, perm)
            for idx in yielded_indices.tolist():
                yield int(idx)
            self._epoch += 1

    def __len__(self) -> int:
        return 2**31 - 1
