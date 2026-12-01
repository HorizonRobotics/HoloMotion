"""Eligible-domain mixture masses and immutable source-global history."""

from types import SimpleNamespace

import pytest
import torch
from holomotion.src.algo.supermimic.official_return_sampler import (
    OfficialReturnSampler,
    ReturnSamplerConfig,
)
from holomotion.src.algo.supermimic.reference_retirement import (
    eligible_reset_probabilities,
)


def make(bins=1000):
    return OfficialReturnSampler(
        ReturnSamplerConfig(mixture="eligible-components"),
        bins,
        bins * 50,
        2,
        0.1,
    )


@pytest.mark.parametrize("zero_keep", [False, True])
def test_sparse_residency_concentrated_difficulty_duplicates_and_keep_fallback(
    zero_keep,
):
    s = make()
    s.value.fill_(s.v_max)
    s.value[0] = -100 * s.v_max  # Largest global focus weight is nonresident.
    s.value[750] = 0
    s.effort.copy_(torch.arange(1000, dtype=torch.float64))
    if zero_keep:
        s.effort.zero_()
    before = [t.clone() for t in (s.value, s.count, s.effort, s.weights)]
    bins = torch.tensor([750, 950, 750, 0, 999])
    motion = SimpleNamespace(
        unique_reset_bins=torch.tensor([True, True, False, True, True]),
        reset_bin_mask=torch.tensor([True, True, True, False, False]),
    )
    eligible = eligible_reset_probabilities(motion, torch.ones(5)).bool()
    p = s.eligible_distribution(bins, eligible)
    assert torch.isfinite(p).all()
    torch.testing.assert_close(p.sum(), torch.tensor(1.0))
    assert not p[~eligible].any()
    expected_keep = (
        torch.tensor([0.5, 0.5])
        if zero_keep
        else torch.tensor([750.0, 950.0]) / 1700
    )
    expected = (
        0.5 * torch.tensor([0.5, 0.5])
        + 0.4 * torch.softmax(torch.tensor([0.0, -25.0]), 0)
        + 0.1 * expected_keep
    )
    torch.testing.assert_close(p[eligible], expected)
    obs = s.eligible_distribution(bins, eligible, diagnostics=True)
    assert (
        obs["explore_mass"],
        obs["focus_mass"],
        obs["keep_mass"],
    ) == pytest.approx((0.5, 0.4, 0.1), abs=1e-7)
    assert obs["keep_uniform_fallback"] == zero_keep
    assert obs["eligible_unique_bins"] == 2
    for old, new in zip(
        before, (s.value, s.count, s.effort, s.weights), strict=True
    ):
        assert torch.equal(old, new)


def test_all_eligible_preserves_global_released_mixture():
    s = make(37)
    s.value.copy_(torch.linspace(0, s.v_max, 37))
    s.effort.copy_(torch.linspace(0, 1, 37, dtype=torch.float64))
    released = s._distribution()
    corrected = s.eligible_distribution(
        torch.arange(37), torch.ones(37, dtype=torch.bool)
    )
    torch.testing.assert_close(corrected, released, rtol=2e-6, atol=1e-8)


def test_empty_eligible_domain_cannot_reset_into_unready_bins():
    s = make(3)
    p = s.eligible_distribution(
        torch.arange(3), torch.zeros(3, dtype=torch.bool)
    )
    with pytest.raises(RuntimeError):
        torch.multinomial(p, 1)
