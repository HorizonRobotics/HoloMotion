"""Ready cache clips preserve native reference values and source boundaries."""

from types import SimpleNamespace

import pytest
import torch

from holomotion.src.env.reference_tracking.compact_motion import (
    CompactMotionLib,
)
from holomotion.src.env.reference_tracking.motion import MotionLib
from holomotion.src.training.h5_dataloader import ClipBatch, MotionClipSample


class Kinematics:
    def forward(self, p, r, v, w, q, qd):
        return (
            p[..., None, :],
            r[..., None, :, :],
            v[..., None, :],
            w[..., None, :],
        )


def fixture(device, packed=False):
    samples, clips, windows = [], {}, []
    for i, n in enumerate((44, 71)):
        t = torch.arange(n, device=device) * 0.02
        p = torch.stack((t * 0.1, t.sin() * 0.02, 0.8 + t * 0), -1)
        q = torch.zeros(n, 4, device=device)
        q[:, 2], q[:, 3] = torch.sin(t * 0.1), torch.cos(t * 0.1)
        j = torch.sin(t[:, None] + torch.arange(29, device=device)) * 0.03
        key = f"clip_{i}"
        samples.append(
            MotionClipSample(
                key,
                key,
                i,
                dict(
                    ref_root_pos=p,
                    ref_root_rot=q,
                    ref_dof_pos=j,
                    motion_fps=torch.full((n,), 50.0, device=device),
                ),
                n,
            )
        )
        clips[key] = dict(start=i * 1000, length=n)
        windows.append(
            SimpleNamespace(raw_motion_key=key, start=i * 1000, length=n)
        )
    batch = (
        ClipBatch.collate_packed(samples)
        if packed
        else ClipBatch.collate_fn(samples)
    )
    dataset = SimpleNamespace(clips=clips, windows=windows)
    native = MotionLib.__new__(MotionLib)
    native.device, native.names = device, list(clips)
    native._initialize(
        [s.tensors["ref_root_pos"] for s in samples],
        [s.tensors["ref_root_rot"][:, [3, 0, 1, 2]] for s in samples],
        [s.tensors["ref_dof_pos"] for s in samples],
        [44, 71],
        Kinematics(),
        device,
    )
    native.goal_stride = 5
    return batch, dataset, native


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
@pytest.mark.parametrize("packed", [False, True])
def test_ready_cache_matches_native_reference_and_owns_storage(device, packed):
    batch, dataset, native = fixture(device, packed)
    bank = CompactMotionLib.from_cache_batch(
        batch, dataset, Kinematics(), device, goal_stride=5
    )
    frames = torch.arange(bank.num_frames, device=device)
    for a, b in zip(
        bank.ref_state(frames), native.ref_state(frames), strict=True
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for a, b in zip(
        bank.body_targets(frames),
        (native.body_p, native.body_R, native.body_v, native.body_w),
        strict=True,
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for name in (
        "clip_id",
        "clip_start",
        "clip_end",
        "frame_bin",
        "bin_start",
        "bin_clip",
    ):
        torch.testing.assert_close(
            getattr(bank, name), getattr(native, name), rtol=0, atol=0
        )
    torch.testing.assert_close(
        bank.goal(frames, 4), native.goal(frames, 4), rtol=0, atol=0
    )
    starts = torch.tensor([0, 43, 44, 114], device=device)
    local, remapped = bank.local_actor_reference(dict(f=starts), 24, 4)
    offsets = torch.arange(42, device=device)
    targets = (starts[:, None] + offsets).clamp(max=native.num_frames - 1)
    torch.testing.assert_close(
        local["root_p"], native.root_p[targets].reshape(-1, 3), rtol=0, atol=0
    )
    expected_end = remapped["f"][:, None] + (
        native.clip_end[native.clip_id[targets]] - starts[:, None]
    ).clamp(max=41)
    torch.testing.assert_close(local["clip_end"], expected_end.reshape(-1))
    saved = bank._pack.clone()
    batch.tensors["ref_root_pos"].fill_(1000)
    batch.tensors["ref_dof_pos"].zero_()
    torch.testing.assert_close(bank._pack, saved, rtol=0, atol=0)
    assert bank.source_window_indices == (0, 1)


def test_single_clip_bank_can_start_without_other_clips():
    batch, dataset, _ = fixture("cpu")
    batch.lengths = batch.lengths[:1]
    batch.window_indices = batch.window_indices[:1]
    batch.raw_motion_keys = batch.raw_motion_keys[:1]
    batch.tensors = {k: v[:1] for k, v in batch.tensors.items()}
    bank = CompactMotionLib.from_cache_batch(
        batch, dataset, Kinematics(), "cpu"
    )
    assert bank.num_frames == 44 and bank.names == ["clip_0"]


@pytest.mark.parametrize("packed", [False, True])
def test_reward_reuses_compact_body_targets_and_preserves_dense_gradients(
    packed, monkeypatch
):
    from holomotion.src.env.reference_tracking.mdp import MDP

    torch.manual_seed(19)
    batch, dataset, dense = fixture("cpu", packed)
    kin = Kinematics()
    kin.q_lo = torch.full((29,), -2.0)
    kin.q_hi = torch.full((29,), 2.0)
    compact = CompactMotionLib.from_cache_batch(
        batch, dataset, kin, "cpu", goal_stride=5
    )
    frames = torch.tensor([0, 43, 44, 114, 43])
    state = tuple(
        (x + torch.randn_like(x) * 0.003).requires_grad_()
        for x in dense.ref_state(frames)
    )
    action = torch.randn(5, 29, requires_grad=True)
    previous = torch.randn(5, 29)
    calls = []
    original = compact.body_targets

    def counted(indices):
        calls.append(indices.clone())
        return original(indices)

    monkeypatch.setattr(compact, "body_targets", counted)
    rewards, components, gradients = [], [], []
    for motion in (dense, compact):
        task = MDP(kin, motion, torch.zeros(29))
        reward, terms = task.reward(
            state, frames, action, previous, terms=True
        )
        rewards.append(reward)
        components.append(terms)
        gradients.append(
            torch.autograd.grad(
                reward.sum(), (*state, action), allow_unused=True
            )
        )
    assert len(calls) == 1
    torch.testing.assert_close(calls[0], frames, rtol=0, atol=0)
    torch.testing.assert_close(*rewards, rtol=0, atol=0)
    assert components[0].keys() == components[1].keys()
    for key in components[0]:
        torch.testing.assert_close(
            components[0][key], components[1][key], rtol=0, atol=0
        )
    for dense_grad, compact_grad in zip(*gradients, strict=True):
        if dense_grad is None:
            assert compact_grad is None
        else:
            torch.testing.assert_close(
                dense_grad, compact_grad, rtol=0, atol=0
            )


@pytest.mark.parametrize("field", ["start", "length", "raw_motion_key"])
def test_rejects_artificial_window_boundaries(field):
    batch, dataset, _ = fixture("cpu")
    setattr(
        dataset.windows[0], field, "other" if field == "raw_motion_key" else 1
    )
    with pytest.raises(ValueError, match="complete eligible"):
        CompactMotionLib.from_cache_batch(batch, dataset, Kinematics(), "cpu")


def test_rejects_changed_timing():
    batch, dataset, _ = fixture("cpu")
    batch.tensors["motion_fps"][0, 0] = 30
    with pytest.raises(ValueError, match="50-Hz"):
        CompactMotionLib.from_cache_batch(batch, dataset, Kinematics(), "cpu")


def test_local_jax_goals_preserve_dense_c8_across_clip_boundaries():
    jax = pytest.importorskip("jax")
    pytest.importorskip("xmimic")
    import numpy as np

    from holomotion.src.algo.supermimic import jax_task as task
    from holomotion.src.algo.supermimic.jax_bridge import to_jax

    device = "cuda" if jax.default_backend() == "gpu" else "cpu"
    batch, dataset, native = fixture(device)
    bank = CompactMotionLib.from_cache_batch(
        batch, dataset, Kinematics(), device, goal_stride=5
    )
    starts = torch.tensor([0, 43, 44, 114], device=device)
    local, remapped = bank.local_actor_reference(dict(f=starts), 24, 4)
    dense = {
        key: to_jax(getattr(native, key))
        for key in (
            "root_p",
            "root_R",
            "root_v_local",
            "root_w_local",
            "q",
            "qd",
            "clip_id",
            "clip_end",
        )
    }
    dense["goal_stride"] = 5
    local = jax.tree.map(to_jax, local)
    f_dense, f_local = to_jax(starts), to_jax(remapped["f"])
    goal = jax.jit(lambda m, f: task.goal(m, f, 4))
    for step in range(25):
        expected, actual = (
            goal(dense, f_dense + step),
            goal(local, f_local + step),
        )
        np.testing.assert_array_equal(
            jax.device_get(actual), jax.device_get(expected)
        )


def test_historical_actor_window_clamps_at_initial_clip_end():
    batch, dataset, _ = fixture("cpu", packed=True)
    bank = CompactMotionLib.from_cache_batch(
        batch, dataset, Kinematics(), "cpu", goal_stride=5
    )
    bank.actor_clip_clamp = True
    starts = torch.tensor([0, 43, 44, 114])
    local, remapped = bank.local_actor_reference(dict(f=starts), 24, 4)
    ends = bank.clip_end[bank.clip_id[starts]]
    indices = torch.minimum(starts[:, None] + torch.arange(42), ends[:, None])
    torch.testing.assert_close(local["root_p"], bank.root_p[indices].reshape(-1, 3))
    torch.testing.assert_close(local["q"], bank.q[indices].reshape(-1, 29))
    torch.testing.assert_close(local["clip_id"], torch.arange(4).repeat_interleave(42))
    torch.testing.assert_close(local["clip_end"], remapped["f"] + (ends-starts).clamp(max=41))
    bank.actor_clip_clamp = False
    dense, _ = bank.local_actor_reference(dict(f=starts), 24, 4)
    assert not torch.equal(local["q"], dense["q"])
