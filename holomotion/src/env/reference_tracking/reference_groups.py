"""Equal dataset reset mass; return-based priorities within each dataset."""

import torch


def configure_reference_groups(motion, groups):
    end = 0
    clip_group = torch.empty(
        len(motion.names), dtype=torch.long, device=motion.device
    )
    names = []
    for i, group in enumerate(groups):
        start, stop = group["clip_start"], group["clip_stop"]
        if start != end or not start < stop <= len(motion.names):
            raise ValueError(
                "Dataset groups must partition complete clips in order"
            )
        names.append(group["name"])
        clip_group[start:stop] = i
        end = stop
    if end != len(motion.names) or len(set(names)) != len(names):
        raise ValueError("Dataset group partition incomplete or duplicated")
    motion.dataset_bin_group = clip_group[motion.bin_clip]
    motion.dataset_group_count = len(groups)
    motion.dataset_group_names = names


def balanced_group_probabilities(probabilities, bin_group, count):
    """Keep conditional priorities and mass 1/count per nonempty dataset."""
    mass = torch.zeros(
        count, dtype=probabilities.dtype, device=probabilities.device
    )
    mass.scatter_add_(0, bin_group, probabilities)
    return (
        probabilities
        / mass[bin_group].clamp_min(torch.finfo(probabilities.dtype).tiny)
        / count
    )


def group_probabilities_for_motion(motion, probabilities, revision=None):
    """Cache exact group conditioning until sampler weights change."""
    version = probabilities._version
    if (
        revision is not None
        and getattr(motion, "_group_probability_source", None) is probabilities
        and getattr(motion, "_group_probability_revision", None)
        == (revision, version)
    ):
        return motion._group_probability_cache
    result = balanced_group_probabilities(
        probabilities, motion.dataset_bin_group, motion.dataset_group_count
    )
    if revision is not None:
        motion._group_probability_source = probabilities
        motion._group_probability_revision = (revision, version)
        motion._group_probability_cache = result
    return result
