"""Batched admission must preserve statistics, including contaminated rows."""

from copy import deepcopy

import pytest
import torch

from holomotion.src.algo.supermimic.networks import RunningNorm
from holomotion.src.algo.supermimic.sample_protection import (
    update_valid_norm,
    update_valid_norms,
)


@pytest.mark.parametrize(
    "case",
    [
        "healthy",
        "partial",
        "none",
        "nonfinite",
        "overflow_cast",
        "frozen",
        "crossing",
    ],
)
def test_batched_norms_match_original(case):
    generator = torch.Generator().manual_seed(4302)
    values = [torch.randn(8, n, generator=generator) for n in (7, 13, 29, 43)]
    valid = torch.ones(8, dtype=torch.bool)
    if case == "partial":
        valid[::2] = False
    elif case == "none":
        valid[:] = False
    elif case == "nonfinite":
        values[0][0, 0] = float("nan")
        values[1][1, 1] = float("inf")
        valid[2] = False
    elif case == "overflow_cast":
        values[0] = values[0].double()
        values[0][0, 0] = 1e300
    originals = [
        RunningNorm(
            x.shape[-1],
            max_count=8
            if case == "frozen"
            else 16
            if case == "crossing"
            else 1e12,
        )
        for x in values
    ]
    for normalizer in originals:
        normalizer.protect_nonfinite_inputs = True
        normalizer.update(torch.ones(8, normalizer.mean.numel()))
    batched = deepcopy(originals)
    for _ in range(3):
        for normalizer, x in zip(originals, values, strict=True):
            update_valid_norm(normalizer, x, valid)
        update_valid_norms(zip(batched, values, strict=True), valid)
        for left, right in zip(originals, batched, strict=True):
            for field in ("mean", "var", "count"):
                assert torch.equal(
                    getattr(left, field), getattr(right, field)
                ), (case, field)


def test_empty_norm_batch():
    update_valid_norms([], torch.zeros(8, dtype=torch.bool))


def test_replay_returns_the_same_admission_mask_used_for_storage():
    from holomotion.src.algo.supermimic.buffer import FIELDS, ReplayBuffer
    from holomotion.src.env.reference_tracking.physics_sanity import (
        PhysicalSanity,
    )

    policy = PhysicalSanity([40.0] * 29, [[-3.0, 3.0]] * 29)
    buffer = ReplayBuffer(2, 4, "cpu", protection=policy)
    tr = {
        key: torch.zeros(
            (4,) + ((shape,) if isinstance(shape, int) else shape), dtype=dtype
        )
        for key, (shape, dtype) in FIELDS.items()
    }
    tr["s"][:, 2] = tr["s1"][:, 2] = 1.0
    tr["s"][:, 3] = tr["s1"][:, 3] = 1.0
    tr["valid"] = torch.tensor([True, True, False, True])
    tr["s1"][1, 42] = 15588.0
    for _ in range(4):
        expected = tr["valid"] & buffer._transition_valid(tr)
        admitted = buffer.add(tr)
        assert torch.equal(admitted, expected)
        assert torch.equal(
            admitted, buffer.sample_valid[(buffer.ptr - 1) % buffer.T]
        )


def test_repeated_normalizer_keeps_sequential_freeze_semantics():
    one = RunningNorm(3, max_count=8)
    one.protect_nonfinite_inputs = True
    two = deepcopy(one)
    valid = torch.ones(8, dtype=torch.bool)
    values = torch.arange(24.0).reshape(8, 3)
    update_valid_norm(one, values, valid)
    update_valid_norm(one, values * 2, valid)
    update_valid_norms([(two, values), (two, values * 2)], valid)
    for field in ("mean", "var", "count"):
        assert torch.equal(getattr(one, field), getattr(two, field))
