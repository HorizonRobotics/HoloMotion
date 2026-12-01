"""CPU-only public-config and native-VJP wiring checks; not FFI math qualification."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from holomotion.scripts.training.holomotion_1_5_runner import build_parser
from holomotion.src.algo.supermimic.config import (
    CRITIC_K2_FMA_CONTRACT, SuperMimicConfig,
    validate_critic_k2_fma_contract, validate_critic_k2_fma_backend,
)
from holomotion.src.algo.supermimic import critic_k2_fma as f


class PublicContract(TestCase):
    def test_real_cli_defaults_off(self):
        args = ["--manifest", "m", "--robot-urdf", "r", "--output", "o"]
        parser = build_parser()
        self.assertFalse(parser.parse_args(args).critic_k2_fma)
        self.assertTrue(parser.parse_args(args + ["--critic-k2-fma"]).critic_k2_fma)

    def test_real_mapping_and_incompatible_recipe(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "manifest.json").write_text("{}")
            (p / "robot.urdf").write_text("<robot/>")
            cfg = SuperMimicConfig.from_mapping(dict(
                manifest=p / "manifest.json", robot_urdf=p / "robot.urdf",
                output=p / "out", critic_k2_fma=True, **CRITIC_K2_FMA_CONTRACT))
            for key, value in (("hist", 16), ("pi_batch", 1024), ("amp", "fp32"),
                               ("critic_epochs", 4), ("reference_compact", True)):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    validate_critic_k2_fma_contract(replace(cfg, **{key: value}))
            with self.assertRaises(ValueError):
                validate_critic_k2_fma_backend(cfg, {})
            validate_critic_k2_fma_backend(cfg, {k: "1" for k in (
                "HOLOMOTION_XMIMIC_JAX", "HOLOMOTION_XMIMIC_DEFERRED",
                "HOLOMOTION_XMIMIC_REMAT")})


class NativeVjpWiring(TestCase):
    def test_raw_qk_and_pv_native_reverse_with_ffi_stub(self):
        self.assertEqual(jax.default_backend(), "cpu")
        rng = np.random.default_rng(3)
        q = jnp.asarray(rng.standard_normal((2, 8, 2, 64), dtype=np.float32), jnp.bfloat16)
        k = jnp.asarray(rng.standard_normal((2, 8, 2, 64), dtype=np.float32), jnp.bfloat16)
        prob = jax.nn.softmax(jnp.asarray(rng.standard_normal((2, 8, 2, 2), dtype=np.float32)), -1)
        value = q.astype(jnp.float32)
        gq = jnp.asarray(rng.standard_normal((2, 8, 2, 2), dtype=np.float32))
        gv = jnp.asarray(rng.standard_normal((2, 8, 2, 64), dtype=np.float32))
        stub = lambda n: lambda a, b: (f.native_dot(a, b, transpose_a=True),)
        with patch.object(f, "CRITIC_BATCH", 2), patch.object(f, "PACKED_HEAD_BATCH", 16), \
                patch.object(f, "_get_warp_call", stub):
            for native, actual, a, b, grad in (
                (f._native_qk, lambda a, b: f.qk(a, b, a.astype(jnp.float32)), q, k, gq), (f._native_pv, f.pv, prob, value, gv)
            ):
                expected = jax.jit(lambda a, b, g: jax.vjp(native, a, b)[1](g))(a, b, grad)
                observed = jax.jit(lambda a, b, g: jax.vjp(actual, a, b)[1](g))(a, b, grad)
                for x, y in zip(expected, observed, strict=True):
                    self.assertEqual(x.dtype, y.dtype)
                    self.assertEqual(np.asarray(x).tobytes(), np.asarray(y).tobytes())

    def test_raw_q_residual_no_duplicate_gradient(self):
        rng = np.random.default_rng(17)
        raw = jnp.asarray(rng.standard_normal((2, 8, 2, 64), dtype=np.float32))
        q = raw.astype(jnp.bfloat16)
        k = (raw * 0.3).astype(jnp.bfloat16)
        dy = jnp.asarray(rng.standard_normal((2, 8, 2, 2), dtype=np.float32))
        stub = lambda n: lambda a, b: (f.native_dot(a, b, transpose_a=True),)
        with patch.object(f, "CRITIC_BATCH", 2), patch.object(f, "PACKED_HEAD_BATCH", 16), \
                patch.object(f, "_get_warp_call", stub):
            actual = jax.jit(lambda q, k, raw, g: jax.vjp(f.qk, q, k, raw)[1](g))(q, k, raw, dy)
            expected_dq = jax.jit(lambda q, k, g: jax.vjp(f._native_qk, q, k)[1](g)[0])(q, k, dy)
            expected_dk = f.native_dot(dy.reshape(16, 2, 2), raw.reshape(16, 2, 64),
                                       transpose_a=True).reshape(raw.shape).astype(k.dtype)
            for observed, expected in zip(actual, (expected_dq, expected_dk, jnp.zeros_like(raw)), strict=True):
                self.assertEqual(observed.dtype, expected.dtype)
                self.assertEqual(np.asarray(observed).tobytes(), np.asarray(expected).tobytes())
            self.assertTrue(np.any(np.asarray(raw) != np.asarray(q.astype(jnp.float32))))
            # The actual consumer passes stop_gradient(raw); the auxiliary residual
            # must not introduce a second gradient path into the original q.
            connected = lambda x: f.qk(x.astype(jnp.bfloat16), k, jax.lax.stop_gradient(x))
            dx = jax.jit(lambda x, g: jax.vjp(connected, x)[1](g)[0])(raw, dy)
            self.assertEqual(np.asarray(dx).tobytes(), np.asarray(expected_dq.astype(jnp.float32)).tobytes())


if __name__ == "__main__":
    main()
