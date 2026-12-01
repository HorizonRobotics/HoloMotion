"""CPU numerical qualification of the real shared release/JAX FK path.

The synthetic, named 16-link tree isolates equations and indexing; it is not
a MuJoCo rollout or a replacement for the real-GPU training qualification.
"""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import torch

from holomotion.src.algo.supermimic import jax_task as task
from holomotion.src.env.reference_tracking.kinematics import G1Kinematics
from holomotion.src.env.reference_tracking.release_objective import (
    RECIPES,
    RELEASE_BODIES,
    release_objective,
)


def run_qualification():
    rng = np.random.default_rng(9325)
    names = tuple(RELEASE_BODIES)
    count, batch, frames = len(names), 3, 6
    axes = np.eye(3, dtype=np.float32)[np.arange(count) % 3]
    offsets = rng.uniform(-.15, .15, (count, 3)).astype(np.float32)
    identity = np.broadcast_to(np.eye(3, dtype=np.float32), (count, 3, 3)).copy()
    native = SimpleNamespace(
        body_names=list(names), parent=[-1] + [0] * (count - 1),
        joint_idx=[-1] + list(range(count - 1)),
        tracked_idx=list(range(count)), num_bodies=count,
        axes=torch.from_numpy(axes), off_p=torch.from_numpy(offsets),
        off_R=torch.from_numpy(identity),
    )
    original = dict(
        parent=native.parent, joint_idx=native.joint_idx,
        tracked_idx=list(range(14)), axes=jnp.asarray(axes),
        off_p=jnp.asarray(offsets), off_R=jnp.asarray(identity),
    )
    kin = task.release_kinematics(original, names)
    assert original["tracked_idx"] == list(range(14))
    assert tuple(kin["tracked_idx"]) == tuple(range(count))
    try:
        task.release_kinematics(original, names[:-1])
    except ValueError as error:
        assert "ankle_pitch" in str(error)
    else:
        raise AssertionError("Missing ankle-pitch link was accepted")

    def values(shape, scale):
        return rng.normal(0, scale, shape).astype(np.float32)

    yaw = np.linspace(-.4, .5, frames, dtype=np.float32)
    rotations = np.zeros((frames, 3, 3), dtype=np.float32)
    rotations[:, 0, 0] = rotations[:, 1, 1] = np.cos(yaw)
    rotations[:, 1, 0], rotations[:, 0, 1] = np.sin(yaw), -np.sin(yaw)
    rotations[:, 2, 2] = 1
    root = values((frames, 3), .05)
    root[:, 2] += .8
    ref_v, ref_w = values((frames, 3), .3), values((frames, 3), .2)
    ref_q, ref_qd = values((frames, 29), .15), values((frames, 29), .3)
    motion_np = dict(
        root_p=root, root_R=rotations, q=ref_q, qd=ref_qd,
        root_v_local=np.einsum("nji,nj->ni", rotations, ref_v),
        root_w_local=np.einsum("nji,nj->ni", rotations, ref_w),
        # Poison the old 14-body cache. The release path must use ref FK.
        body_p=np.full((frames, 14, 3), np.nan, np.float32),
    )
    motion = jax.tree.map(jnp.asarray, motion_np)
    ids = np.array([1, 3, 5], dtype=np.int32)
    reference = tuple(torch.from_numpy(x[ids].copy()) for x in
                      (root, rotations, ref_v, ref_w, ref_q, ref_qd))
    state = list(x.clone() for x in reference)
    state[0] += torch.from_numpy(values((batch, 3), .04))
    state[2] += torch.from_numpy(values((batch, 3), .1))
    state[4] += torch.from_numpy(values((batch, 29), .04))
    state[5] += torch.from_numpy(values((batch, 29), .2))
    state = tuple(state)
    action = torch.from_numpy(values((batch, 29), .1))
    previous = torch.from_numpy(values((batch, 29), .1))
    previous_qd = state[5] - torch.from_numpy(values((batch, 29), .2))
    lower, upper = torch.full((29,), -1.), torch.full((29,), 1.)
    bodies = G1Kinematics.forward(native, *state)
    ref_bodies = G1Kinematics.forward(native, *reference)
    jstate = tuple(jnp.asarray(x.numpy()) for x in state)
    jaction, jprevious, jqd = (jnp.asarray(x.numpy()) for x in
                              (action, previous, previous_qd))
    jl, ju = jnp.asarray(lower.numpy()), jnp.asarray(upper.numpy())
    errors = {}
    gradient_errors = {}
    for recipe in RECIPES:
        cfg = SimpleNamespace(tracking_recipe=recipe)
        actual = task.release_reward_termination(
            kin, motion, cfg, jstate, jnp.asarray(ids), jaction,
            jprevious, jqd, jl, ju,
        )
        expected = release_objective(
            torch, recipe, names, state, bodies, reference[:4], ref_bodies,
            action, previous, previous_qd, lower, upper,
        )
        np.testing.assert_array_equal(np.asarray(actual[1]), expected[1].numpy())
        for index in (0, 2):
            np.testing.assert_allclose(np.asarray(actual[index]),
                                       expected[index].numpy(), atol=2e-6, rtol=2e-5)
        errors[recipe] = float(np.max(np.abs(np.asarray(actual[0]) - expected[0].numpy())))
        for key, value in actual[3].items():
            np.testing.assert_allclose(np.asarray(value), expected[3][key].numpy(),
                                       atol=3e-6, rtol=3e-5)

        def objective(q, qd, a):
            updated = (*jstate[:4], q, qd)
            reward, _, done, _ = task.release_reward_termination(
                kin, motion, cfg, updated, jnp.asarray(ids), a,
                jprevious, jqd, jl, ju,
            )
            return (reward * (1 - done)).sum()

        _, gradients = jax.jit(jax.value_and_grad(objective, argnums=(0, 1, 2)))(
            jstate[4], jstate[5], jaction
        )
        tq, tqd, ta = [x.detach().clone().requires_grad_() for x in
                       (state[4], state[5], action)]
        tstate = (*state[:4], tq, tqd)
        reward, _, done, _ = release_objective(
            torch, recipe, names, tstate, G1Kinematics.forward(native, *tstate),
            reference[:4], ref_bodies, ta, previous, previous_qd, lower, upper,
        )
        expected_gradients = torch.autograd.grad((reward * (1 - done)).sum(), (tq, tqd, ta))
        for actual_gradient, expected_gradient in zip(gradients, expected_gradients):
            assert np.isfinite(np.asarray(actual_gradient)).all()
            np.testing.assert_allclose(np.asarray(actual_gradient),
                                       expected_gradient.numpy(), atol=5e-6, rtol=5e-4)
        assert np.max(np.abs(np.asarray(gradients[2]))) > 0
        gradient_errors[recipe] = max(float(np.max(np.abs(np.asarray(a) - b.numpy())))
                                      for a, b in zip(gradients, expected_gradients))
    assert not torch.cuda.is_initialized()
    return dict(
        passed=True, recipes=list(RECIPES), body_names=list(names),
        scalar_error_max=errors, gradient_error_max=gradient_errors,
        old_14body_cache_ignored=True, missing_ankle_rejected=True,
        native_indices_preserved=True, jax_backend=jax.default_backend(),
        cuda_initialized=False,
        scope="CPU synthetic named tree; actual shared objective, JAX helper, Torch/JAX FK and gradients. No GPU rollout claim.",
        source_sha256={str(Path(module.__file__).name): hashlib.sha256(
            Path(module.__file__).read_bytes()).hexdigest()
            for module in (task, __import__(release_objective.__module__, fromlist=["_"]))},
    )


def test_release_jax_numerics_and_gradients():
    assert run_qualification()["passed"]


if __name__ == "__main__":
    import sys
    result = run_qualification()
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
