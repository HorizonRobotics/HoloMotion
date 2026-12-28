"""Select explicit source sets without copying shards or changing motions."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path


def family_id(metadata, source_id, motion_key):
    """Keep all descendants of a known motion family in the same split."""
    for name in ("origin_motion_family_id", "original_motion_id",
                 "source_relative_path", "canonical_relative_path", "source_path"):
        if metadata.get(name):
            return f"{source_id}::{metadata[name]}"
    return f"{source_id}::{motion_key}"


def dataset_source_probabilities(dataset, *, split="train"):
    """Resolve explicit source budgets; retain the single-source recipe contract."""
    if split not in {"train", "val"}:
        raise ValueError("Original train/val split is required")
    values = dataset.get("source_probabilities")
    if split == "val" and dataset.get("validation_source_ids") is not None:
        ids = dataset["validation_source_ids"]
        if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids) or any(not isinstance(x, str) or not x for x in ids):
            raise ValueError("Validation source IDs must be explicit and unique")
        # Selection membership only. The native validation sampler stays uniform.
        values = {source: 1.0 for source in ids}
    if values is None:
        source = dataset.get("source_id")
        if not isinstance(source, str) or not source:
            raise ValueError("Explicit dataset source identity is required")
        return {source: 1.0}
    if not isinstance(values, dict) or not values:
        raise ValueError("Source probabilities must be a nonempty mapping")
    if any(not isinstance(k, str) or not k or isinstance(v, bool)
           or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
           for k, v in values.items()):
        raise ValueError("Source probabilities require explicit IDs and finite nonnegative weights")
    active = {k: float(v) for k, v in values.items() if v > 0}
    total = sum(active.values())
    if total <= 0:
        raise ValueError("At least one dataset source must have positive weight")
    return {k: v / total for k, v in active.items()}



def collector_reference_keys(clips, *, rank, world, source_probabilities=None, max_reference_clips=0):
    """Shard each active training source without duplicating or dropping clips.

    Uniform/validation callers retain the original global sorted-key stride.
    This avoids the current local sampler source-coverage restriction;
    the scientific source quotas remain global, not a per-collector requirement.
    """
    if not 0 <= rank < world or world < 1 or max_reference_clips < 0:
        raise ValueError("Invalid collector rank/world or reference limit")
    if source_probabilities is None:
        keys = sorted(clips)[rank::world]
    else:
        probabilities = dataset_source_probabilities(dict(source_probabilities=source_probabilities))
        groups = {source: [] for source in probabilities}
        for key, clip in clips.items():
            source = clip.get("metadata", {}).get("source_id")
            if source not in groups:
                raise ValueError(f"Unexpected source in selected training clips: {source!r}")
            groups[source].append(key)
        too_small = {source: len(keys) for source, keys in groups.items() if len(keys) < world}
        if too_small:
            raise ValueError(f"Current local sampler sharding needs at least {world} distinct clips per source; got {too_small!r}")
        keys = sorted(key for group in groups.values() for key in sorted(group)[rank::world])
    if max_reference_clips:
        keys = keys[:max_reference_clips]
    if not keys:
        raise ValueError("No reference clips assigned to this collector rank")
    if source_probabilities is not None:
        actual = {clips[key]["metadata"]["source_id"] for key in keys}
        if actual != set(groups):
            raise ValueError("Reference limit removed an adaptive source from the collector shard")
    return keys


def select_source_manifest(manifest_path, *, source_id=None, source_probabilities=None, split):
    """Return a source-only manifest with absolute paths to the original shards.

    Selection uses recorded source IDs, never filename keywords or sampler
    probabilities. No robot/model object or HDF5 array is read here.
    """
    probabilities = dataset_source_probabilities(dict(source_id=source_id, source_probabilities=source_probabilities))
    if split not in {"train", "val"}:
        raise ValueError("Original train/val split is required")
    path = Path(manifest_path).expanduser().resolve(strict=True)
    raw = path.read_bytes()
    original = json.loads(raw)
    if not isinstance(original.get("clips"), dict):
        raise ValueError("Expected the HoloMotion HDF5 clips mapping")
    shards = original.get("hdf5_shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError("Expected original HDF5 shard descriptors")
    selected, families = {}, set()
    source_counts = {name: 0 for name in probabilities}
    for key, clip in original["clips"].items():
        metadata = clip.get("metadata", {})
        actual_source = metadata.get("source_id")
        if actual_source not in probabilities:
            continue
        explicit = metadata.get("imitation_split")
        if explicit is not None and explicit != split:
            raise ValueError("Recorded family split disagrees with the input split")
        item = deepcopy(clip)
        item["metadata"]["imitation_split"] = split
        item["metadata"]["imitation_family_id"] = family_id(metadata, actual_source, key)
        selected[key] = item
        source_counts[actual_source] += 1
        families.add(item["metadata"]["imitation_family_id"])
    missing = [name for name, count in source_counts.items() if not count]
    if missing:
        raise ValueError(f"No clips for requested sources {missing!r}")
    used = sorted({clip.get("shard", 0) for clip in selected.values()})
    if any(isinstance(index, bool) or not isinstance(index, int)
           or not 0 <= index < len(shards) for index in used):
        raise ValueError("Selected clip has an invalid shard index")
    remap = {old: new for new, old in enumerate(used)}
    selected_shards = []
    for index in used:
        shard = deepcopy(shards[index])
        location = shard.get("file")
        if not isinstance(location, str) or not location:
            raise ValueError("Shard file path must be a nonempty string")
        shard["file"] = str((path.parent / location).resolve())
        selected_shards.append(shard)
    for clip in selected.values():
        clip["shard"] = remap[clip.get("shard", 0)]
    result = deepcopy(original)
    result.update(clips=selected, hdf5_shards=selected_shards)
    receipt = dict(source_id=source_id, split=split, input_manifest=str(path),
                   input_manifest_sha256=hashlib.sha256(raw).hexdigest(),
                   input_clips=len(original["clips"]), selected_clips=len(selected),
                   selected_shards=len(selected_shards), families=len(families),
                   motions_modified=False, shards_copied=False,
                   source_probabilities=probabilities, source_clip_counts=source_counts)
    result["imitation_selection"] = receipt
    return result, receipt, families


def prepare_source_views(train_manifest, val_manifest, output, *, source_id=None, source_probabilities=None, validation_source_probabilities=None):
    """Preserve the release split and reject motion-family leakage."""
    train, train_receipt, train_families = select_source_manifest(
        train_manifest, source_id=source_id, source_probabilities=source_probabilities, split="train")
    val, val_receipt, val_families = select_source_manifest(
        val_manifest, source_id=source_id, source_probabilities=(source_probabilities if validation_source_probabilities is None else validation_source_probabilities), split="val")
    overlap = train_families & val_families
    if overlap:
        raise ValueError(f"Train/validation share {len(overlap)} original motion families")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    receipts = {}
    for split, manifest, receipt in (("train", train, train_receipt),
                                     ("val", val, val_receipt)):
        folder = output / split
        folder.mkdir()
        path = folder / "manifest.json"
        raw = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
        path.write_bytes(raw)
        receipts[split] = dict(receipt, manifest=str(path.resolve()),
                               manifest_sha256=hashlib.sha256(raw).hexdigest())
    report = dict(source_id=source_id, source_probabilities=dataset_source_probabilities(dict(source_id=source_id, source_probabilities=source_probabilities)), family_split_disjoint=True, splits=receipts)
    (output / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
