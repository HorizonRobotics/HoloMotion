"""Closed-form return, boundary, visit-count and reset-state checks."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from holomotion.src.algo.supermimic.official_return_sampler import (
    OfficialReturnSampler,
    ReturnSamplerConfig,
    record_native_transition,
)


def sampler(*, envs=2, horizon=2, bins=3, frames=6, mapping=None):
    return OfficialReturnSampler(
        ReturnSamplerConfig(gamma=0.5, horizon=horizon),
        bins,
        frames,
        envs,
        1.0,
        frame_to_bin=mapping,
    )


def test_released_defaults_and_twenty_step_update_clock():
    s = OfficialReturnSampler(ReturnSamplerConfig(), 3, 6, 2, 0.1)
    torch.testing.assert_close(s.value, torch.full((3,), 10.0))
    assert s.effort.dtype == torch.float64
    assert not s.count.any() and not s.effort.any()
    for step in range(20):
        result = s.record(
            torch.tensor([0, 4]),
            torch.tensor([0.0, 0.1]),
            torch.tensor([True, False]),
            torch.zeros(2, dtype=torch.bool),
            torch.zeros(2, dtype=torch.bool),
        )
        assert (result is None) == (step < 19)
    assert s.updates == 1 and s.pending_steps == 0
    assert s.count[1] == 0 and s.value[1] == s.v_max
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result.sum(), torch.tensor(1.0))


def test_scalar_returns_and_one_sample_per_env_episode_bin():
    s = sampler()
    captured = []
    original_returns = s._returns

    def observe_returns():
        result = original_returns()
        captured.append(result.clone())
        return result

    s._returns = observe_returns
    s.record(
        torch.tensor([0, 2]),
        torch.tensor([1.0, 0.5]),
        torch.tensor([False, True]),
        torch.zeros(2, dtype=torch.bool),
        torch.zeros(2, dtype=torch.bool),
    )
    s.record(
        torch.tensor([1, 3]),
        torch.tensor([0.0, 0.25]),
        torch.zeros(2, dtype=torch.bool),
        torch.tensor([True, False]),
        torch.tensor([False, True]),
    )
    # Env0: [1 + .5*(0 + .5*2), 0 + .5*2] = [1.5, 1].
    # Env1 terminates, then starts another episode: [.5, .25 + .5*2].
    torch.testing.assert_close(
        captured[0], torch.tensor([[1.5, 1.0], [0.5, 1.25]])
    )
    torch.testing.assert_close(s.count, torch.tensor([1.0, 2.0, 0.0]))
    torch.testing.assert_close(s.value, torch.tensor([1.25, 0.875, 2.0]))


def test_clip_end_uses_population_mean_and_period_end_uses_next_bin():
    s = sampler(envs=2, horizon=1)
    s.value[:] = torch.tensor([1.0, 2.0, 3.0])
    s.record(
        torch.tensor([1, 1]),
        torch.zeros(2),
        torch.zeros(2, dtype=torch.bool),
        torch.tensor([True, False]),
        torch.zeros(2, dtype=torch.bool),
    )
    # Both happen to equal1 here; force the next bin distinct from the mean.
    s.value[:] = torch.tensor([1.0, 4.0, 7.0])
    s.frames[:, 0] = torch.tensor([0, 1])
    s.clip_end[:, 0] = torch.tensor([True, False])
    torch.testing.assert_close(s._returns(), torch.tensor([[2.0], [2.0]]))
    s.frames[1, 0] = 3  # next frame goes to bin2, unlike the clip-end mean.
    torch.testing.assert_close(s._returns(), torch.tensor([[2.0], [3.5]]))


def test_parallel_duplicates_are_aggregated_before_capped_old_memory():
    s = sampler(envs=4, horizon=1)
    s.value[0] = 1.0
    s.count[0] = 300.0
    s.record(
        torch.zeros(4, dtype=torch.long),
        torch.full((4,), 0.25),
        torch.ones(4, dtype=torch.bool),
        torch.zeros(4, dtype=torch.bool),
        torch.zeros(4, dtype=torch.bool),
    )
    assert s.count[0] == 260  # clamp old300 to256, then add all4 new samples.
    torch.testing.assert_close(s.value[0], torch.tensor(1.0 - 3.0 / 260.0))
    assert s.count[1] == 0 and s.value[1] == 2.0


def test_keep_is_cumulative_focus_squared_not_reset_frequency():
    cfg = ReturnSamplerConfig(
        gamma=0.5, horizon=1, steepness=float(torch.log(torch.tensor(3.0)))
    )
    s = OfficialReturnSampler(cfg, 2, 4, 1, 1.0)
    s.value[:] = torch.tensor([0.0, s.v_max])
    first = s._distribution()
    torch.testing.assert_close(first, torch.tensor([0.64, 0.36]))
    s.value[:] = torch.tensor([s.v_max, 0.0])
    second = s._distribution()
    torch.testing.assert_close(
        s.effort, torch.full((2,), 0.625, dtype=torch.float64)
    )
    torch.testing.assert_close(second, torch.tensor([0.4, 0.6]))


def test_native_timeout_precedence_and_pre_reset_frame_labels():
    captured = []
    spy = SimpleNamespace(record=lambda *args: captured.append(args))
    motion = SimpleNamespace(
        clip_id=torch.zeros(6, dtype=torch.long), clip_end=torch.tensor([5])
    )
    transition = dict(
        f=torch.tensor([4, 0, 1]),
        ep_step=torch.tensor([9, 9, 0]),
        r=torch.tensor([0.1, 0.2, 0.3]),
        term=torch.ones(3, dtype=torch.bool),
    )
    record_native_transition(spy, transition, motion, 10)
    frames, rewards, terminated, clip_end, timed_out = captured[0]
    assert torch.equal(frames, transition["f"])
    assert torch.equal(rewards, transition["r"])
    assert terminated.tolist() == [False, False, True]
    assert clip_end.tolist() == [True, False, False]
    assert timed_out.tolist() == [False, True, False]
    assert transition[
        "term"
    ].all()  # Physical replay labels were not rewritten.


def test_native_mapping_preserves_ragged_clip_bins():
    mapping = torch.tensor([0, 0, 1, 1, 1, 2, 2])
    s = sampler(frames=7, mapping=mapping)
    assert s._bins(torch.tensor([2, 4, 6])).tolist() == [1, 1, 2]
    assert sampler(frames=7)._bins(torch.tensor([2, 4, 6])).tolist() == [
        0,
        1,
        2,
    ]
    with pytest.raises(ValueError, match="mapping"):
        sampler(frames=7, mapping=torch.tensor([0, 0, 1]))


def test_pending_restart_cuts_return_chain_without_changing_labels():
    s = sampler(envs=1, horizon=4)
    captured = []
    original_returns = s._returns

    def observe_returns():
        result = original_returns()
        captured.append(result.clone())
        return result

    s._returns = observe_returns
    for frame in [0, 1]:
        s.record(
            torch.tensor([frame]),
            torch.tensor([1.0]),
            *[torch.tensor([False])] * 3,
        )
    old_termination = s.terminated.clone()
    s.mark_physical_restart()
    for frame in [2, 3]:
        s.record(
            torch.tensor([frame]),
            torch.tensor([0.0]),
            *[torch.tensor([False])] * 3,
        )
    assert torch.equal(old_termination, s.terminated)
    assert s.restart_after[0, 1]
    torch.testing.assert_close(
        captured[0], torch.tensor([[2.0, 2.0, 0.5, 1.0]])
    )


def test_full_state_roundtrip_preserves_memory_keep_pending_and_reset_draw():
    mapping = torch.tensor([0, 0, 1, 1, 2, 2])
    s = sampler(envs=2, horizon=3, mapping=mapping)
    for i in range(5):
        s.record(
            torch.tensor([i % 6, (i + 1) % 6]),
            torch.tensor([0.1, 0.4]),
            torch.tensor([i == 2, False]),
            torch.zeros(2, dtype=torch.bool),
            torch.zeros(2, dtype=torch.bool),
        )
    state = s.state_dict()
    restored = sampler(envs=2, horizon=3, mapping=mapping)
    restored.load_state_dict(state)
    assert restored.pending_steps == 2 and restored.updates == 1
    for name in s.TENSORS:
        assert torch.equal(getattr(s, name), getattr(restored, name))
    generator = torch.Generator().manual_seed(7)
    rng = generator.get_state()
    before = torch.multinomial(
        s.weights, 100, replacement=True, generator=generator
    )
    generator.set_state(rng)
    after = torch.multinomial(
        restored.weights, 100, replacement=True, generator=generator
    )
    assert torch.equal(before, after)
    for obj in [s, restored]:
        obj.record(
            torch.tensor([5, 0]),
            torch.tensor([0.2, 0.3]),
            *[torch.zeros(2, dtype=torch.bool)] * 3,
        )
    for name in s.TENSORS:
        assert torch.equal(getattr(s, name), getattr(restored, name))
    bad = s.state_dict()
    bad["configuration"]["memory"] = 255
    with pytest.raises(ValueError, match="configuration"):
        restored.load_state_dict(bad)
    bad = s.state_dict()
    bad["effort"][0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        restored.load_state_dict(bad)


@pytest.mark.parametrize(
    "changes",
    [
        dict(gamma=0),
        dict(horizon=0),
        dict(memory=0),
        dict(explore=0.9, keep=0.1),
    ],
)
def test_invalid_sampler_configuration_is_rejected(changes):
    with pytest.raises(ValueError):
        OfficialReturnSampler(
            replace(ReturnSamplerConfig(), **changes), 2, 4, 2, 0.1
        )
