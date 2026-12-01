"""Library counts retain native eligible component semantics."""

import pytest
import torch

from holomotion.src.algo.supermimic.official_return_sampler import (
    OfficialReturnSampler,
    ReturnSamplerConfig,
)


@pytest.mark.parametrize("group_count", [1, 3, 6, 7])
@pytest.mark.parametrize("zero_keep", [False, True])
def test_library_count_sparse_duplicate_support_and_native_draw_state(
    zero_keep, group_count
):
    ends = torch.tensor([4, 7, 4, 8, 7, 7, 9][:group_count]).cumsum(0)
    bin_count = int(ends[-1])
    sampler = OfficialReturnSampler(
        ReturnSamplerConfig(mixture="eligible-components"),
        bin_count,
        bin_count * 50,
        4,
        0.1,
    )
    sampler.value.copy_(torch.linspace(-0.4, 1, bin_count) * sampler.v_max)
    sampler.effort.copy_(torch.arange(bin_count, dtype=torch.float64).square())
    if zero_keep:
        sampler.effort.zero_()
    starts = [0, *ends[:-1].tolist()]
    bins = torch.cat((torch.arange(bin_count), torch.tensor(starts)))
    eligible = torch.zeros(len(bins), dtype=torch.bool)
    starts = [0, *ends[:-1].tolist()]
    for begin, end in zip(starts, ends.tolist(), strict=True):
        eligible[begin] = eligible[end - 1] = True
    before = {
        k: v.clone()
        for k, v in sampler.state_dict().items()
        if torch.is_tensor(v)
    }
    rng = torch.get_rng_state().clone()
    actual = sampler.eligible_distribution(bins, eligible, group_ends=ends)
    reference = torch.zeros(len(bins), dtype=torch.float64)
    # Independent per-library calculation without global scatter reducers.
    for begin, end in zip(starts, ends.tolist(), strict=True):
        rows = torch.where(eligible & (bins >= begin) & (bins < end))[0]
        values = sampler.value[bins[rows]].double()
        effort = sampler.effort[bins[rows]]
        keep = (
            effort / effort.sum()
            if effort.sum()
            else torch.full_like(effort, 1 / len(rows))
        )
        reference[rows] = (
            0.5 / len(rows)
            + 0.4 * torch.softmax(-25 * values / sampler.v_max, dim=0)
            + 0.1 * keep
        ) / group_count
    torch.testing.assert_close(
        actual.double(), reference, rtol=3e-6, atol=1e-8
    )
    assert not actual[~eligible].any()
    assert torch.equal(torch.get_rng_state(), rng)
    for key, previous in before.items():
        assert torch.equal(sampler.state_dict()[key], previous), key
    diagnostics = sampler.eligible_distribution(
        bins, eligible, group_ends=ends, diagnostics=True
    )
    assert diagnostics["dataset_reset_mass"] == pytest.approx(
        [1 / group_count] * group_count, abs=1e-7
    )
    for component, mass in zip(
        diagnostics["dataset_component_mass"], [0.5, 0.4, 0.1], strict=True
    ):
        assert component == pytest.approx(
            [mass / group_count] * group_count, abs=1e-7
        )
