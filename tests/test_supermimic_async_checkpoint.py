"""CPU restart qualification, distinct from exact simulator/GPU continuation."""

import copy
import itertools
import time
from types import SimpleNamespace

import pytest
import torch

from holomotion.src.algo.supermimic.async_checkpoint import (
    SEMANTICS,
    capture_reference_state,
    prepare_resume_source,
    release_reference_payload,
    source_cursor,
    validate_learning_closure,
    validate_reference_state,
)
from holomotion.src.algo.supermimic.async_reference import (
    AsyncCompactReferences,
)
from holomotion.src.algo.supermimic.reference_group_loading import (
    grouped_permutations,
)
from holomotion.src.training.h5_dataloader import InfiniteRandomSampler
from test_supermimic_async_reference import Dataset, Kinematics


class LargerDataset(Dataset):
    def __init__(self):
        super().__init__()
        self.windows = [
            SimpleNamespace(
                raw_motion_key=f"clip_{i}",
                start=i * 64,
                length=64,
                shard_index=0,
            )
            for i in range(13)
        ]
        self.clips = {
            w.raw_motion_key: dict(start=w.start, length=64, motion_fps=50.0)
            for w in self.windows
        }

    def __len__(self):
        return len(self.windows)


def supply(dataset=None, *, resume_state=None):
    return AsyncCompactReferences(
        dataset or LargerDataset(),
        Kinematics(),
        "cpu",
        bank_frames=256,
        cache_clips=13,
        num_envs=2,
        buffer_steps=4,
        gamma=0.99,
        goal_stride=5,
        horizon=24,
        future_frames=4,
        seed=3,
        num_workers=0,
        publication="pages",
        page_preparation="workers",
        ram_reuse="off",
        read_ahead="region",
        return_sampler_mixture="eligible-components",
        resume_state=resume_state,
    )


@pytest.mark.parametrize("groups", [(), ((0, 2), (2, 5), (5, 10))])
@pytest.mark.parametrize("offset", [0, 1, 5, 17, 51])
def test_real_source_sampler_continues_instead_of_repeating(groups, offset):
    class Source:
        _async_reference_groups = groups

        def __len__(self):
            return 10

    original = list(
        itertools.islice(InfiniteRandomSampler(Source(), seed=7), 100)
    )
    data = Source()
    data._async_checkpoint_seed = 7
    data._async_checkpoint_offset = offset
    torch_rng = torch.get_rng_state().clone()
    resumed = list(itertools.islice(InfiniteRandomSampler(data, seed=99), 25))
    assert resumed == original[offset : offset + 25]
    assert torch.equal(torch_rng, torch.get_rng_state())
    cursor = source_cursor(
        7, groups, 10, offset, original[offset : offset + 25]
    )
    assert cursor["committed"] == offset
    if groups:
        consumed = [offset // 3 + (i < offset % 3) for i in range(3)]
        assert cursor["group_positions"] == [
            dict(completed_passes=n // (b - a), position=n % (b - a))
            for n, (a, b) in zip(consumed, groups)
        ]


def test_bad_queued_source_identity_is_not_accepted():
    with pytest.raises(ValueError, match="source order"):
        source_cursor(0, (), 5, 2, [999])


def test_real_cpu_supply_restores_aliases_owner_and_next_source(tmp_path):
    old = supply()
    new = None
    try:
        deadline = time.monotonic() + 15
        while old.owner._generation < 3 and time.monotonic() < deadline:
            old.tick(torch.empty(0, dtype=torch.long))
            time.sleep(0.002)
        assert old.owner._generation >= 3
        # Capture an actual admitted physical frame; source data contain legal
        # normalized references. No simulator or learner update is fabricated.
        bank = next(
            b
            for b in old.owner._banks.values()
            if b.generation in old.owner._reset_banks
        )
        old.record_visits(torch.tensor([bank.frame_start, bank.frame_start]))
        old.sampler.value.fill_(0.125)
        old.sampler.count.fill_(7)
        old.sampler.effort.copy_(
            torch.arange(old.sampler.bin_count, dtype=torch.float64)
        )
        deadline = time.monotonic() + 5
        while (
            not old.pages.queue.status()["ready_pages"]
            and time.monotonic() < deadline
        ):
            time.sleep(0.001)
        assert old.pages.queue.status()["ready_pages"]
        assert isinstance(old.pages.queue._pages[0], tuple)
        rng = torch.get_rng_state().clone()
        state = capture_reference_state(old)
        assert (
            state["semantics"] == SEMANTICS
            and state["source_cursor"]["committed"] > 0
        )
        assert (
            state["snapshot_memory"]["unique_storage_bytes"]
            < state["snapshot_memory"]["logical_tensor_bytes"]
        )
        assert torch.equal(rng, torch.get_rng_state())
        saved_sampler = old.sampler.state_dict()
        path = tmp_path / "reference.pt"
        torch.save(state, path)
        loaded = torch.load(
            path, map_location="cpu", weights_only=False, mmap=True
        )
        new = supply(resume_state=loaded)
        assert (
            new._async_checkpoint_restored["committed_source_pages"]
            == state["source_cursor"]["committed"]
        )
        assert new.owner.state_dict()["banks"] == state["owner"]["banks"]
        assert new.owner._generation == state["owner"]["generation"]
        assert new.owner._reset_banks == set(
            state["owner"]["reset_generations"]
        )
        for name, value in state["tensors"].items():
            from holomotion.src.algo.supermimic.async_checkpoint import (
                _tensor_fields,
            )

            torch.testing.assert_close(
                _tensor_fields(new.motion)[name],
                value,
                rtol=0,
                atol=0,
                equal_nan=True,
            )
        new.sampler.load_state_dict(saved_sampler)
        for name in old.sampler.TENSORS:
            torch.testing.assert_close(
                getattr(new.sampler, name), saved_sampler[name], rtol=0, atol=0
            )
        ptr = new.motion._pack.data_ptr()
        released = release_reference_payload(loaded)
        assert released > 0 and "tensors" not in loaded
        assert new.motion._pack.data_ptr() == ptr
        committed = state["source_cursor"]["committed"]
        expected = list(
            itertools.islice(
                InfiniteRandomSampler(LargerDataset()),
                committed,
                committed + 6,
            )
        )
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            new.tick(torch.empty(0, dtype=torch.long))
            time.sleep(0.002)
            fresh = [
                index
                for e in new._events[len(state["events"]) :]
                if e["phase"] == "admitted"
                for index in e["source_windows"]
            ]
            if len(fresh) >= 6:
                break
        assert len(fresh) >= 6
        assert fresh[:6] == expected
    finally:
        if new is not None:
            new.close()
        old.close()


def test_old_summary_and_wrong_source_fail_before_loading_resident():
    old = supply()
    try:
        with pytest.raises(ValueError, match="closure"):
            prepare_resume_source(old.dataset, old.source, old.state_dict())
        state = capture_reference_state(old)
        bad = copy.deepcopy(state)
        bad["source"]["metadata_identity"] = "wrong"
        with pytest.raises(ValueError, match="source identity"):
            validate_reference_state(bad, old.source)
        bad = copy.deepcopy(state)
        bad["tensors"]["_pack"][bad["owner"]["banks"][0]["frame_start"], 0] = (
            float("nan")
        )
        with pytest.raises(ValueError, match="Nonfinite"):
            validate_reference_state(bad, old.source)
    finally:
        old.close()


def test_replay_and_sampler_join_reject_aba_or_missing_closure():
    old = supply()
    try:
        state = capture_reference_state(old)
        bank = state["owner"]["banks"][0]
        frames = torch.tensor([[bank["frame_start"], bank["frame_start"]]])
        bundle = dict(
            async_reference_resume=state,
            return_sampler=old.sampler.state_dict(),
            replay=dict(
                data=dict(f=frames),
                sample_valid=torch.ones_like(frames, dtype=torch.bool),
            ),
        )
        validate_learning_closure(bundle)
        bad = copy.deepcopy(bundle)
        bad["return_sampler"]["frame_to_bin"][0] += 1
        with pytest.raises(ValueError, match="mapping join"):
            validate_learning_closure(bad)
        bad = copy.deepcopy(bundle)
        bad["replay"]["data"]["f"].fill_(old.motion.num_frames + 1)
        with pytest.raises(ValueError, match="no resident owner"):
            validate_learning_closure(bad)
        with pytest.raises(ValueError, match="summary"):
            validate_learning_closure(dict(reference_supply=old.state_dict()))
    finally:
        old.close()


def test_checkpoint_never_joins_packing_waiting_on_paused_resource_gate():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from holomotion.src.training.spare_resources import SpareResourceGate

    old = supply()
    gate = SpareResourceGate(1, sample={"cpu.max": "100000 100000"})
    gate.set_phase("checkpoint")
    # Stop only the monitor for deterministic control of this actual gate.
    # allowed=0 still uses the real condition/permit path, not a fake Future.
    gate._stop.set()
    gate._thread.join(timeout=2)
    with gate.condition:
        gate.allowed.value = 0
    attempted = Event()
    executor = ThreadPoolExecutor(max_workers=1)
    original = old.pages.future

    def packing():
        attempted.set()
        with gate.unit():
            return None, False

    pending = executor.submit(packing)
    try:
        assert attempted.wait(2) and not pending.done()
        old.pages.future = pending
        started = time.monotonic()
        state = capture_reference_state(old)
        assert time.monotonic() - started < 2
        assert not state["pending_prefix_observed"]
        assert not pending.done()
        assert state["source_cursor"]["pending_source_prefix"] == []
    finally:
        old.pages.future = original
        gate.close()
        executor.shutdown(wait=True)
        old.close()


def test_complete_cpu_learning_restart_preserves_models_optimizers_replay_and_distribution(
    tmp_path,
):
    from torch import nn
    from holomotion.src.algo.supermimic.buffer import FIELDS
    from holomotion.src.algo.supermimic.checkpoint import (
        capture_learning_state,
        restore_learning_state,
    )
    from holomotion.src.algo.supermimic.schedule import (
        UpdateSchedule,
        ScheduleConfig,
    )
    from holomotion.src.algo.supermimic.reference_retirement import (
        eligible_reset_probabilities,
    )

    def learner():
        value = SimpleNamespace(
            dev="cpu", args=SimpleNamespace(train_shared_moe=False)
        )
        for model, optimizer in [
            ("wm", "opt_wm"),
            ("pi", "opt_pi"),
            ("critic", "opt_v"),
        ]:
            net = nn.Linear(3, 2)
            opt = torch.optim.Adam(net.parameters(), lr=0.003)
            net(torch.ones(2, 3)).square().mean().backward()
            opt.step()
            setattr(value, model, net)
            setattr(value, optimizer, opt)
        return value

    config = ScheduleConfig(
        physical_envs=2,
        actor_batch_size=2,
        imagination_horizon=2,
        world_batch_size=2,
        world_window_length=2,
        world_batches_per_update=1,
    )

    def environment(s):
        def reset(ids):
            probability = distribution(s)
            reset.last = torch.multinomial(
                probability, len(ids), replacement=True
            )

        return SimpleNamespace(
            N=2,
            reset_sampler=s.sampler,
            bin_G=torch.ones(s.motion.num_bins),
            bin_w_avg=torch.zeros(s.motion.num_bins),
            reset=reset,
        )

    def distribution(s):
        eligible = s.motion.reset_bin_mask & s.motion.unique_reset_bins
        raw = s.sampler.eligible_distribution(s.motion.bin_global, eligible)
        return eligible_reset_probabilities(s.motion, raw)

    def equal(left, right):
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        elif isinstance(left, dict):
            assert left.keys() == right.keys()
            for key in left:
                equal(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            assert len(left) == len(right)
            for a, b in zip(left, right):
                equal(a, b)
        else:
            assert left == right

    old = supply()
    new = None
    try:
        bank = next(iter(old.owner._banks.values()))
        for step in range(4):
            tr = {
                name: torch.zeros(
                    (2,) + ((shape,) if isinstance(shape, int) else shape),
                    dtype=dtype,
                )
                for name, (shape, dtype) in FIELDS.items()
            }
            tr["f"].fill_(bank.frame_start + step)
            tr["ep_step"].fill_(step)
            tr["s"][:, 2] = tr["s1"][:, 2] = 0.8
            tr["s"][:, 3] = tr["s1"][:, 3] = 1.0
            old.replay.add(tr)
        old.sampler.value.copy_(torch.arange(old.sampler.bin_count) * 0.07)
        old.sampler.count.fill_(3)
        old.sampler.effort.copy_(
            torch.arange(old.sampler.bin_count, dtype=torch.float64) + 1
        )
        source_learner = learner()
        env = environment(old)
        schedule = UpdateSchedule(config)
        for _ in range(8):
            schedule.advance()
        bundle = capture_learning_state(
            source_learner, old.replay, schedule, env, reference_supply=old
        )
        bundle["specification"] = {"arguments": {"reference_storage": "async"}}
        path = tmp_path / "full.pt"
        torch.save(bundle, path)
        restored = torch.load(
            path, map_location="cpu", weights_only=False, mmap=True
        )
        new = supply(resume_state=restored["async_reference_resume"])
        new_learner = learner()
        new_env = environment(new)
        new_schedule = UpdateSchedule(config)
        # Clearing resident-only mmap references must not destroy sampler/replay validation.
        release_reference_payload(restored["async_reference_resume"])
        restore_learning_state(
            restored,
            new_learner,
            new.replay,
            new_schedule,
            new_env,
            reference_supply=new,
        )
        for name in ("wm", "pi", "critic", "opt_wm", "opt_pi", "opt_v"):
            equal(
                getattr(source_learner, name).state_dict(),
                getattr(new_learner, name).state_dict(),
            )
        equal(old.replay.state_dict()["data"], new.replay.state_dict()["data"])
        equal(schedule.state_dict(), new_schedule.state_dict())
        torch.testing.assert_close(
            distribution(old), distribution(new), rtol=0, atol=0
        )
        assert new.replay.break_after[
            (new.replay.ptr - 1) % new.replay.T
        ].all()
        assert not old.replay.break_after[
            (old.replay.ptr - 1) % old.replay.T
        ].any()
        assert SEMANTICS["exact_training_resume"] is False
        assert hasattr(new_env.reset, "last")
    finally:
        if new is not None:
            new.close()
        old.close()
