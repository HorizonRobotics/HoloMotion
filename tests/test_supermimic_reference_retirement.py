"""Retirement observations protect actual replay, sampler and future reads."""

from types import SimpleNamespace

import pytest
import torch

from holomotion.src.algo.supermimic.buffer import ReplayBuffer
from holomotion.src.algo.supermimic.reference_retirement import (
    eligible_reset_probabilities,
)


def add(replay, frames):
    transition = {
        key: torch.zeros_like(value[0]) for key, value in replay.data.items()
    }
    transition["f"] = torch.tensor(
        frames, dtype=torch.long, device=replay.device
    )
    replay.add(transition)


def snapshot(replay, active, *, sampler=None, leases=(), lookahead=0):
    return replay.reference_use_snapshot(
        torch.tensor(active, dtype=torch.long, device=replay.device),
        frame_start=100,
        frame_stop=200,
        lookahead=lookahead,
        return_sampler=sampler,
        execution_leases=leases,
    )


def test_unused_rows_do_not_keep_a_bank_alive_and_replay_is_unchanged():
    replay = ReplayBuffer(4, 2, "cpu")
    replay.data["f"].fill_(110)
    add(replay, [210, 211])
    before = replay.state_dict()
    result = snapshot(replay, [210, 211]).poll()
    assert result.clear
    after = replay.state_dict()
    assert (before["ptr"], before["size"]) == (after["ptr"], after["size"])
    for name in before["data"]:
        torch.testing.assert_close(after["data"][name], before["data"][name])
    assert not replay.break_after.any()


def test_active_and_wrapped_replay_drain_naturally_without_cuts():
    replay = ReplayBuffer(2, 2, "cpu")
    add(replay, [120, 220])
    result = snapshot(replay, [120, 220]).poll()
    assert result.active and result.replay and not result.clear
    add(replay, [220, 221])
    result = snapshot(replay, [220, 221]).poll()
    assert not result.active and result.replay
    add(replay, [222, 223])
    assert snapshot(replay, [222, 223]).poll().clear
    assert replay.size == 2 and not replay.break_after.any()


def test_imagination_and_future_read_span_protect_adjacent_bank():
    replay = ReplayBuffer(2, 2, "cpu")
    # Neither physical start lies in the retiring bank, but C8's gathered
    # imagination window reaches its first frame from the preceding bank.
    add(replay, [59, 220])
    assert snapshot(replay, [220, 221]).poll().clear
    assert snapshot(replay, [220, 221], lookahead=41).poll().replay
    replay.data["f"][0, 0] = 58
    assert snapshot(replay, [220, 221], lookahead=41).poll().clear
    assert snapshot(replay, [99, 220], lookahead=1).poll().active
    assert snapshot(replay, [200, 220], lookahead=1).poll().clear


def test_pending_return_sampler_frames_prevent_reuse_until_consumed():
    replay = ReplayBuffer(2, 2, "cpu")
    add(replay, [220, 221])
    sampler = SimpleNamespace(
        frames=torch.tensor([[220, 110], [221, 111]]), pending_steps=1
    )
    assert snapshot(replay, [220, 221], sampler=sampler).poll().clear
    sampler.pending_steps = 2
    result = snapshot(replay, [220, 221], sampler=sampler).poll()
    assert result.pending_return and not result.clear
    sampler.pending_steps = 0
    assert snapshot(replay, [220, 221], sampler=sampler).poll().clear


def test_external_execution_lease_is_polled_until_all_consumers_complete():
    replay = ReplayBuffer(2, 2, "cpu")
    flags = [False, True]
    leases = tuple(
        SimpleNamespace(ready=lambda i=i: flags[i]) for i in range(2)
    )
    probe = snapshot(replay, [220, 221], leases=leases)
    assert probe.poll().consumers_pending
    flags[0] = True
    assert probe.poll().clear


def test_reset_mask_conditions_weights_without_destroying_sampler_history():
    probabilities = torch.tensor([0.2, 0.1, 0.3, 0.4])
    motion = SimpleNamespace(
        reset_bin_mask=torch.tensor([False, False, True, True])
    )
    expected = probabilities.clone()
    selected = eligible_reset_probabilities(motion, probabilities)
    assert torch.multinomial(selected, 4096, replacement=True).min() >= 2
    torch.testing.assert_close(probabilities, expected, rtol=0, atol=0)
    assert (
        eligible_reset_probabilities(SimpleNamespace(), probabilities)
        is probabilities
    )
    motion.reset_bin_mask.zero_()
    with pytest.raises(RuntimeError):
        torch.multinomial(
            eligible_reset_probabilities(motion, probabilities), 1
        )


def test_actual_backend_reset_sampling_respects_ready_bank_mask():
    pytest.importorskip("mujoco_warp")
    from holomotion.src.env.reference_tracking.warp_backend import (
        WarpTrackingBackend,
    )

    motion = SimpleNamespace(
        num_bins=4,
        bin_start=torch.tensor([0, 50, 100, 150]),
        clip_end=torch.tensor([199]),
        bin_clip=torch.zeros(4, dtype=torch.long),
        reset_bin_mask=torch.tensor([False, False, True, True]),
    )
    weights = torch.tensor([0.4, 0.3, 0.2, 0.1])
    env = SimpleNamespace(
        motion=motion,
        device="cpu",
        reset_sampler=SimpleNamespace(weights=weights, cfg=SimpleNamespace(mixture="global")),
    )
    frames, bins = WarpTrackingBackend.sample_frames(env, 4096)
    assert bins.min() >= 2 and frames.min() >= 100 and frames.max() < 199
    torch.testing.assert_close(
        weights, torch.tensor([0.4, 0.3, 0.2, 0.1]), rtol=0, atol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_probe_does_not_wait_for_delayed_collection_stream():
    replay = ReplayBuffer(2, 2, "cuda:0")
    replay.prepare_reference_retirement()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        add(replay, [110, 220])
        active = torch.tensor([220, 221], dtype=torch.long, device="cuda")
        torch.cuda._sleep(200_000_000)
        probe = replay.reference_use_snapshot(
            active, frame_start=100, frame_stop=200, lookahead=41
        )
        assert probe.poll() is None
        # Later replay writes may drain references, but must not corrupt the
        # already ordered observation. No reset or label mutation is needed.
        with pytest.raises(RuntimeError, match="still in flight"):
            replay.reference_use_snapshot(
                active, frame_start=100, frame_stop=200, lookahead=41
            )
        transition = {
            key: torch.zeros_like(value[0])
            for key, value in replay.data.items()
        }
        transition["f"].fill_(220)
        replay.add(transition)
        transition["f"].fill_(222)
        replay.add(transition)
    stream.synchronize()
    assert probe.poll().replay
    current = replay.reference_use_snapshot(
        active, frame_start=100, frame_stop=200, lookahead=41
    )
    torch.cuda.synchronize()
    assert current.poll().clear
    assert probe.poll().replay
    assert not replay.break_after.any()


@pytest.mark.parametrize(
    "mask", [torch.ones(3, dtype=torch.bool), torch.ones(4)]
)
def test_invalid_reset_mask_fails_instead_of_admitting_unknown_bins(mask):
    with pytest.raises(ValueError, match="match sampler bins"):
        eligible_reset_probabilities(
            SimpleNamespace(reset_bin_mask=mask), torch.ones(4)
        )


@pytest.mark.parametrize("lookahead", [-1, True, 1.5])
def test_invalid_read_span_is_rejected(lookahead):
    replay = ReplayBuffer(2, 2, "cpu")
    with pytest.raises(ValueError, match="lookahead"):
        snapshot(replay, [220, 221], lookahead=lookahead)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_capture_requires_explicit_precollection_preparation():
    replay = ReplayBuffer(2, 2, "cuda:0")
    with pytest.raises(ValueError, match="before collection"):
        snapshot(replay, [220, 221])
