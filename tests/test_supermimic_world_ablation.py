"""Discriminating checks for independent World-only changes."""

from types import SimpleNamespace

import pytest
import torch

from holomotion.src.algo.supermimic.buffer import FIELDS, ReplayBuffer
from holomotion.src.algo.supermimic.learner import ReferenceLearner
from holomotion.src.algo.supermimic.world_ablation import (
    ClampedWorldNorm,
    ExpandedPhysicsContext,
)


def test_frozen_population_statistics_floor_and_roundtrip():
    n = ClampedWorldNorm(3, torch.tensor([0.01, 0.02, 0.05]))
    x = torch.tensor([[1.0, 2.0, 4.0], [1.0, 4.0, 4.0], [1.0, 6.0, 4.0]])
    n.update(x[:1])
    n.update(x[1:])
    n.freeze()
    torch.testing.assert_close(n.mean, x.mean(0))
    torch.testing.assert_close(
        n.std(), torch.maximum(x.std(0, unbiased=False), n.floor)
    )
    before = {k: v.clone() for k, v in n.state_dict().items()}
    n.update(x * 30)
    assert all(torch.equal(before[k], v) for k, v in n.state_dict().items())
    restored = ClampedWorldNorm(3, torch.ones(3))
    restored.load_state_dict(n.state_dict())
    restored.update(x * 30)
    torch.testing.assert_close(restored(x), n(x), rtol=0, atol=0)
    assert torch.isfinite(n(x)).all()


def test_expanded_context_reconstructs_actual_training_arrays():
    template = torch.tensor(
        [[0.8, 0.005, 0.0001], [0.3, 0.005, 0.0001], [0.8, 0.005, 0.0001]]
    )
    nominal = torch.tensor([0.01, -0.03, 0.1])
    encoder = ExpandedPhysicsContext(
        dict(
            geom_friction=template,
            floor_id=1,
            torso_com=nominal,
            training_floor_friction=0.3,
        )
    )
    xi = torch.zeros(2, 33)
    xi[:, 0] = torch.tensor([0.4, 1.1])
    xi[:, 1:30] = 0.003
    xi[:, 30:33] = 0.02
    from holomotion.src.env.reference_tracking.mdp import normalize_xi

    out = encoder(normalize_xi(xi))
    expected = template.repeat(2, 1, 1)
    expected[:, [0, 2], 0] = xi[:, :1]
    torch.testing.assert_close(out[:, :9], expected.flatten(1))
    torch.testing.assert_close(out[:, 9:12], nominal + xi[:, 30:33])
    torch.testing.assert_close(out[:, 12:], xi[:, 1:30])
    assert encoder.output_dim == 41


def fill_replay(buffer, dones):
    for step, done in enumerate(dones):
        tr = {
            key: torch.zeros(
                (buffer.N,) + ((shape,) if isinstance(shape, int) else shape),
                dtype=dtype,
            )
            for key, (shape, dtype) in FIELDS.items()
        }
        tr["s"].fill_(step)
        tr["s1"].fill_(step + 1)
        tr["done"].fill_(done)
        buffer.add(tr)


def test_complete_windows_terminal_last_ring_restart_and_no_candidates():
    b = ReplayBuffer(8, 1, "cpu")
    fill_replay(
        b, [False, True, False, False, False, True, False, False, False, False]
    )
    w = b.sample_complete_windows(
        100, 3, generator=torch.Generator().manual_seed(4)
    )
    assert (w["mask"] == 1).all()
    assert not w["done"][:, :-1].any()
    assert ((w["s"][:, 1:, 0] - w["s"][:, :-1, 0]) == 1).all()
    # Cache invalidation must respect newly marked physical restarts.
    b.mark_episode_boundary()
    assert not b._complete_cache
    b.data["done"].fill_(True)
    b._complete_cache.clear()
    with pytest.raises(ValueError, match="No complete"):
        b.sample_complete_windows(1, 3)


def test_mean_reduction_changes_backprop_by_window_length():
    class World:
        out_norm = SimpleNamespace(std=lambda: torch.ones(70))
        state_error = staticmethod(lambda prediction, state: prediction)

    predicted = torch.full((2, 8, 70), 0.3, requires_grad=True)
    mask = torch.ones(2, 8)
    mask[1, 3:] = 0
    learner = SimpleNamespace(
        wm=World(),
        ERR_FLOOR=torch.zeros(70),
        args=SimpleNamespace(wm_loss_reduction="sum"),
    )
    target = torch.zeros(2, 8, 71)
    target[..., 3] = 1
    summed, _ = ReferenceLearner._wm_err(learner, predicted, target, mask)
    grad_sum = torch.autograd.grad(summed, predicted, retain_graph=True)[0]
    learner.args.wm_loss_reduction = "mean"
    mean, _ = ReferenceLearner._wm_err(learner, predicted, target, mask)
    grad_mean = torch.autograd.grad(mean, predicted)[0]
    torch.testing.assert_close(summed, mean * 8)
    torch.testing.assert_close(grad_sum, grad_mean * 8)
