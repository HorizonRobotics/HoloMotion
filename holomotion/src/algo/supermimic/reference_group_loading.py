"""Interleave independent complete source passes for declared async groups."""
import torch


def grouped_permutations(groups, seed=0):
    """One complete clip per group per cycle; no return-based loading rule.

    Each group reshuffles only after exhausting its own pass. Model RNG is
    untouched. Prefix ranges are validated by SourceReferenceBins.
    """
    generators, pending, positions = [], [], []
    for group, (start, stop) in enumerate(groups):
        if not 0 <= start < stop:
            raise ValueError("Reference groups must be nonempty")
        generators.append(torch.Generator().manual_seed(seed + 100003 * group))
        pending.append([])
        positions.append(0)
    while True:
        for group, (start, stop) in enumerate(groups):
            if positions[group] == len(pending[group]):
                pending[group] = torch.randperm(stop - start, generator=generators[group]).tolist()
                positions[group] = 0
            index = pending[group][positions[group]]
            positions[group] += 1
            yield start + index
