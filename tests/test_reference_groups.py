from types import SimpleNamespace

import pytest
import torch

from holomotion.src.env.reference_tracking.reference_groups import (
    balanced_group_probabilities,
    configure_reference_groups,
)


def test_equal_mass_preserves_within_dataset_priorities():
    ids = torch.tensor([0, 0, 1, 1, 1, 2])
    weights = torch.tensor([0.01, 0.09, 0.1, 0.2, 0.1, 0.5])
    p = balanced_group_probabilities(weights, ids, 3)
    mass = torch.zeros(3).scatter_add_(0, ids, p)
    torch.testing.assert_close(mass, torch.full((3,), 1 / 3))
    torch.testing.assert_close(p[0] / p[1], weights[0] / weights[1])
    torch.testing.assert_close(p[2] / p[3], weights[2] / weights[3])


def test_clip_partition_maps_bins_and_rejects_gap():
    motion = SimpleNamespace(
        names=["a", "b", "c"],
        device="cpu",
        bin_clip=torch.tensor([0, 0, 1, 2, 2]),
    )
    configure_reference_groups(
        motion,
        [
            dict(name="A", clip_start=0, clip_stop=2),
            dict(name="B", clip_start=2, clip_stop=3),
        ],
    )
    assert motion.dataset_bin_group.tolist() == [0, 0, 0, 1, 1]
    with pytest.raises(ValueError):
        configure_reference_groups(
            motion, [dict(name="A", clip_start=1, clip_stop=3)]
        )


def test_group_cache_is_exact_and_invalidates_for_inplace_and_replacement():
    from holomotion.src.env.reference_tracking.reference_groups import (
        group_probabilities_for_motion,
    )

    m = SimpleNamespace(
        dataset_bin_group=torch.tensor([0, 0, 1]), dataset_group_count=2
    )
    w = torch.tensor([0.2, 0.3, 0.5])
    a = group_probabilities_for_motion(m, w, 0)
    torch.testing.assert_close(
        a,
        balanced_group_probabilities(w, m.dataset_bin_group, 2),
        rtol=0,
        atol=0,
    )
    assert group_probabilities_for_motion(m, w, 0) is a
    w[0] = 0.1
    b = group_probabilities_for_motion(m, w, 0)
    assert b is not a
    torch.testing.assert_close(
        b,
        balanced_group_probabilities(w, m.dataset_bin_group, 2),
        rtol=0,
        atol=0,
    )
    c = group_probabilities_for_motion(m, w.clone(), 0)
    assert c is not b
    d = group_probabilities_for_motion(m, w, 1)
    assert d is not c
