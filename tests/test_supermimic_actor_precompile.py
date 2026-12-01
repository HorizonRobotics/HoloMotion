import json

import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from holomotion.src.algo.supermimic.actor_precompile import (
    ActorPrecompile,
    signature,
)


def test_precompile_matches_real_program_inputs_and_preserves_values(tmp_path):
    device = jax.local_devices()[0]
    args = (
        {
            "weights": jax.device_put(jnp.arange(6.0).reshape(2, 3), device),
            "stride": jnp.asarray(2),
        },
    )
    fn = jax.jit(lambda batch: batch["weights"] * batch["stride"])
    path = tmp_path / "signature.json"
    path.write_text(json.dumps(signature(args)))
    prepared = ActorPrecompile(path)
    lowered = fn.lower(*args)
    assert prepared.match(fn, args, lowered) is None
    prepared.start(fn)
    assert prepared.ready.result(timeout=30) is not None
    executable = prepared.match(fn, args, lowered)
    assert executable is not None
    assert jnp.array_equal(executable(*args), fn(*args))

    other_fn = jax.jit(lambda batch: batch["weights"] + batch["stride"])
    assert prepared.match(other_fn, args, other_fn.lower(*args)) is None
    assert prepared.match(fn, args, other_fn.lower(*args)) is None
    resized = (dict(args[0], weights=jnp.ones((3, 2))),)
    assert prepared.match(fn, resized, fn.lower(*resized)) is None


def test_unavailable_signature_falls_back(tmp_path):
    prepared = ActorPrecompile(tmp_path / "missing.json")
    fn = jax.jit(lambda x: x + 1)
    args = (jnp.arange(3),)
    prepared.start(fn)
    assert prepared.ready.result(timeout=30) is None
    assert prepared.match(fn, args, fn.lower(*args)) is None
