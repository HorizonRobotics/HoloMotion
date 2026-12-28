"""Experimental Critic-gradient-only K2 FMA path; no production default change.

Only the two packed transpose K2 terms inside the indexed Critic VJP use FFI.
Native forwards, other derivatives, precision, RNG and ownership stay unchanged.
No Warp dependency is imported until the enabled gradient is actually lowered.
"""
from functools import lru_cache

import jax
import jax.numpy as jnp

from holomotion.src.algo.supermimic.jax import jax_heft as h

QUALIFICATION_STATUS = "QUALIFIED_FIXED_C8_NATIVE_H8_S3_20K_RTX5090"
CRITIC_BATCH = 24576
PACKED_HEAD_BATCH = 196608


def native_dot(a, b, *, transpose_a=False):
    """Same native oracle as frozen94a, without the failed prototype import."""
    if type(transpose_a) is not bool:
        raise TypeError("transpose_a must be static")
    if a.dtype != jnp.float32 or b.dtype != jnp.float32:
        raise TypeError("F32 packed oracle required")
    if (a.ndim != 3 or b.ndim != 3 or a.shape[0] != b.shape[0]
            or a.shape[1:] != (2, 2) or b.shape[1] != 2):
        raise ValueError("Packed K2 oracle shape mismatch")
    return jax.lax.dot_general(
        a, b,
        dimension_numbers=(((1 if transpose_a else 2,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )


@lru_cache(maxsize=1)
def _build_warp_kernel():
    # This path is unreachable from native mode, imports and CPU metadata review.
    import warp as wp

    @wp.func_native(snippet="""
    #if defined(__CUDA_ARCH__)
        return __fmaf_rn(a, b, c);
    #else
        return fmaf(a, b, c);
    #endif
    """)
    def fma_rn(a: wp.float32, b: wp.float32, c: wp.float32) -> wp.float32:
        ...

    @wp.kernel(module="unique", module_options={"fast_math": False},
               enable_backward=False)
    def packed_transpose_kernel(a: wp.array3d(dtype=wp.float32),
                                b: wp.array3d(dtype=wp.float32),
                                out: wp.array3d(dtype=wp.float32)):
        batch, row, col = wp.tid()
        acc = fma_rn(a[batch, 0, row], b[batch, 0, col], wp.float32(0.0))
        out[batch, row, col] = fma_rn(a[batch, 1, row], b[batch, 1, col], acc)

    return wp, packed_transpose_kernel


@lru_cache(maxsize=8)
def _get_warp_call(batch):
    if jax.default_backend() != "gpu":
        raise RuntimeError("Experimental FFI execution is GPU-only and unqualified")
    wp, kernel = _build_warp_kernel()
    # Official FFI uses JAX-owned outputs and XLA's actual CUDA stream.
    # No aliases, Warp Tape/AD, private graph cache or foreign-stream launch.
    return wp.jax_kernel(kernel, num_outputs=1, launch_dims=(batch, 2, 64),
                         output_dims=(batch, 2, 64), in_out_argnames=None,
                         enable_backward=False, has_side_effect=False)


def _run_ffi(a, b):
    return _get_warp_call(a.shape[0])(a, b)[0]


def _slow_t(a, b, label):
    batch = a.shape[0]
    expected_a = (batch, 8, 2, 2)
    expected_b = (batch, 8, 2, 64)
    if batch not in (CRITIC_BATCH // 2, CRITIC_BATCH) or a.shape != expected_a or b.shape != expected_b:
        raise ValueError("Critic slow-T consumer shape is not qualified")
    if a.dtype != jnp.float32 or b.dtype != jnp.float32:
        raise TypeError("Critic slow-T operands must remain F32")
    with jax.named_scope("critic_k2_slow_t/" + label):
        out = _run_ffi(a.reshape(batch * 8, 2, 2),
                       b.reshape(batch * 8, 2, 64))
    return out.reshape(expected_b)


def _native_qk(q, k):
    if (q.shape[0] not in (CRITIC_BATCH // 2, CRITIC_BATCH)
            or q.shape[1:] != (8, 2, 64) or k.shape != q.shape
            or q.dtype != jnp.bfloat16 or k.dtype != jnp.bfloat16):
        raise ValueError("Critic QK requires the fixed BF16 token/head contract")
    return jnp.einsum("bhtd,bhsd->bhts", q, k,
                      preferred_element_type=jnp.float32)


@jax.custom_vjp
def qk(q, k, q_raw):
    return _native_qk(q, k)


def _qk_fwd(q, k, q_raw):
    if q_raw.shape != q.shape or q_raw.dtype != jnp.float32:
        raise ValueError("Critic dK requires the pre-final-cast F32 q residual")
    return _native_qk(q, k), (q, k, q_raw)


def _qk_bwd(residual, dy):
    q, k, q_raw = residual
    _, native_pullback = jax.vjp(_native_qk, q, k)
    dq, _ = native_pullback(dy)
    # Actual native CUDA HLO consumes RoPE F32 before its final BF16 cast.
    # q_raw is a nondifferentiable extra residual; it must not add a second dq.
    dk = _slow_t(dy, q_raw, "qk_dk").astype(k.dtype)
    return dq, dk, jnp.zeros_like(q_raw)


qk.defvjp(_qk_fwd, _qk_bwd)


def _native_pv(probability, value):
    batch = probability.shape[0]
    if (batch not in (CRITIC_BATCH // 2, CRITIC_BATCH)
            or probability.shape != (batch, 8, 2, 2)
            or value.shape != (batch, 8, 2, 64)
            or probability.dtype != jnp.float32 or value.dtype != jnp.float32):
        raise ValueError("Critic PV requires the fixed F32 token/head contract")
    return jnp.einsum("bhts,bhsd->bhtd", probability, value)


@jax.custom_vjp
def pv(probability, value):
    return _native_pv(probability, value)


def _pv_fwd(probability, value):
    return _native_pv(probability, value), (probability, value)


def _pv_bwd(residual, dy):
    probability, value = residual
    _, native_pullback = jax.vjp(_native_pv, probability, value)
    dp, _ = native_pullback(dy)  # K64 reduction stays exactly native.
    dv = _slow_t(probability, dy, "pv_dv")
    # value's BF16->F32 cast remains outside this dot boundary in h.attend;
    # its native reverse cast therefore stays outside this custom VJP too.
    return dp, dv


pv.defvjp(_pv_fwd, _pv_bwd)
DOT_OPS = (qk, pv)


def validate_model(critic):
    from holomotion.src.algo.supermimic.models.critic_transformer import DenseTransformerCritic
    import torch
    if type(critic) is not DenseTransformerCritic:
        raise ValueError("Critic K2 FMA requires the original dense Critic class")
    actual = (critic.feature_dims, critic.d_model, critic.n_heads,
              critic.n_kv_heads, critic.embed_hidden, tuple(critic.token_types.shape))
    if actual != ((185, 292), 512, 8, 4, 512, (2, 512)):
        raise ValueError("Critic architecture differs from the qualified contract")
    if any(p.dtype != torch.float32 for p in critic.parameters()):
        raise ValueError("Critic parameters must remain F32")
