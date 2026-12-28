"""Native Torch rotation-log limit over the pinned XMimic conversion.

The released quaternion log computes a norm at zero in an inactive branch.
JAX can propagate its undefined derivative as NaN, even for a zero loss.
Keep the original values and use a finite inactive branch at small angles.
"""

import jax
import jax.numpy as jnp
from xmimic.rot import mat_to_quat


def so3_log(rotation):
    """Match Torch at identity and retain the original near-zero branch."""
    q = mat_to_quat(rotation)
    q = q * jnp.where(q[..., :1] < 0, -1.0, 1.0)
    vector = q[..., 1:]
    # Preserve the released forward branch decision without differentiating
    # norm(0). The inactive square root then sees one instead of zero.
    small = (
        jax.lax.stop_gradient(jnp.linalg.norm(vector, axis=-1, keepdims=True))
        < 1e-6
    )
    squared = (vector * vector).sum(-1, keepdims=True)
    sine = jnp.sqrt(jnp.where(small, 1.0, squared))
    half = jnp.arctan2(sine, q[..., :1])
    scale = jnp.where(
        small,
        2.0 / jnp.maximum(q[..., :1], 1e-6),
        2 * half / (sine + 1e-12),
    )
    return vector * scale
