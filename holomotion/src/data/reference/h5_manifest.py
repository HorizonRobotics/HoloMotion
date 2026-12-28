"""Read complete v2 clip metadata without selecting a fixed subset.

Shared compact-index reader extracted from the existing reference planner.
Only metadata is read; motion arrays remain under the ordinary DataLoader.
"""


import math


def resolve_dataset_group_masses(groups):
    """Resolve relative reset weights or validate explicit reset probabilities."""
    if not groups:
        return []

    weighted = any("reset_weight" in group for group in groups)
    field = "reset_weight" if weighted else "reset_probability"
    if weighted and any("reset_probability" in group for group in groups):
        raise ValueError("Use reset_weight or reset_probability exclusively")

    masses = [group.get(field) for group in groups]
    if any(
        type(mass) not in (int, float) or not math.isfinite(mass) or mass <= 0
        for mass in masses
    ):
        raise ValueError(f"Every dataset group requires a finite positive {field}")
    total = sum(masses)
    if weighted:
        if not math.isfinite(total):
            raise ValueError("Dataset reset weights must have a finite sum")
        return [
            dict(group, reset_probability=mass / total)
            for group, mass in zip(groups, masses, strict=True)
        ]
    if not math.isclose(total, 1.0, abs_tol=1e-12, rel_tol=0):
        raise ValueError("Dataset reset probabilities must sum to one")
    return groups


def iter_clips(metadata, root):
    """Read compact indices without materializing extra clip dictionaries."""
    clips = metadata.get("clips", {})
    compact = metadata.get("compact_clip_index")
    if clips:
        yield from clips.items()
        return
    if (
        not compact
        or compact.get("schema_version") != "robot_h5_compact_clip_index_v1"
    ):
        raise ValueError("No supported clip population")
    import h5py

    shard_ids = {r["file"]: i for i, r in enumerate(metadata["hdf5_shards"])}
    count = frames = 0
    for part in compact["parts"]:
        with h5py.File(root / part["file"], "r") as f:
            names = f["motion_key"].asstr()[:]
            starts, lengths, rates = (
                f["start"][:],
                f["length"][:],
                f["motion_fps"][:],
            )
            if not (
                len(names)
                == len(starts)
                == len(lengths)
                == len(rates)
                == part["clip_count"]
            ):
                raise ValueError("Compact index count mismatch")
            shard = shard_ids[part["output_shard_file"]]
            for name, start, length, rate in zip(
                names, starts, lengths, rates, strict=True
            ):
                count += 1
                frames += int(length)
                yield (
                    str(name),
                    dict(
                        shard=shard,
                        start=int(start),
                        length=int(length),
                        motion_fps=float(rate),
                    ),
                )
    if count != compact["clip_count"] or frames != compact["frame_count"]:
        raise ValueError("Compact index population mismatch")
