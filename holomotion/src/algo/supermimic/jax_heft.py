"""JAX math for the fixed SuperMimic HEFT transformer baseline.

This is a backend port, not an architectural replacement. Parameters retain
their PyTorch names and shapes. XMimic's released rotation functions supply
the common state math; no official MLP actor is substituted for the baseline.
The whole trainer/simulator integration is a separate, explicitly gated step.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from xmimic.rot import mat_to_6d, mm3, mv3, so3_exp, tr3, yaw_mat

from holomotion.src.algo.supermimic.jax_rotations import so3_log

COMPUTE_DTYPE = None


def set_compute_dtype(dtype):
    """Select before tracing; parameters, state and moments stay FP32."""
    global COMPUTE_DTYPE
    COMPUTE_DTYPE = dtype


def silu(x):
    """Match Torch CUDA BF16 SiLU with internal FP32 arithmetic."""
    return jax.nn.silu(x.astype(jnp.float32)).astype(x.dtype)


@jax.custom_vjp
def sigmoid(x):
    """Match Torch sigmoid using its rounded output in the backward."""
    return jax.nn.sigmoid(x.astype(jnp.float32)).astype(x.dtype)


def _sigmoid_fwd(x):
    y = jax.nn.sigmoid(x.astype(jnp.float32)).astype(x.dtype)
    return y, y


def _sigmoid_bwd(y, dy):
    yy = y.astype(jnp.float32)
    return ((dy.astype(jnp.float32) * yy * (1 - yy)).astype(y.dtype),)


sigmoid.defvjp(_sigmoid_fwd, _sigmoid_bwd)


def linear(p, name, x, *, defer=False, tap=None):
    w = p[name + ".weight"]
    bias = p.get(name + ".bias")
    if defer:
        w = jax.lax.stop_gradient(w)
        if bias is not None:
            bias = jax.lax.stop_gradient(bias)
    if COMPUTE_DTYPE is None:
        y = x @ w.T
        y = y + bias if bias is not None else y
        return y + tap if tap is not None else y
    # Torch autocast Linear rounds the matmul+bias result once to BF16.
    y = jnp.matmul(
        x.astype(COMPUTE_DTYPE),
        w.T.astype(COMPUTE_DTYPE),
        preferred_element_type=jnp.float32,
    )
    if bias is not None:
        y = y + bias
    y = y.astype(COMPUTE_DTYPE)
    return y + tap if tap is not None else y


def rms(p, name, x):
    return (
        x
        * jax.lax.rsqrt((x * x).mean(-1, keepdims=True) + 1e-6)
        * p[name + ".weight"]
    )


def running_norm(b, name, x, eps=1e-2):
    return (x - b[name + ".mean"]) / jnp.sqrt(b[name + ".var"] + eps**2)


def adam_step(p, g, m, v, step, lr, *, beta1=0.9, beta2=0.999, eps=1e-8):
    """Torch Adam default equations: epsilon outside the corrected square root.

    Parameters and moments remain FP32 independently of compute precision.
    ``step`` is the completed-step counter before this update. No decay is
    introduced. Gradient clipping is a separate operation owned by the recipe.
    """
    count = step + 1
    m = jax.tree.map(lambda old, grad: beta1 * old + (1 - beta1) * grad, m, g)
    v = jax.tree.map(
        lambda old, grad: beta2 * old + (1 - beta2) * grad * grad, v, g
    )
    c1, c2 = 1 - beta1**count, 1 - beta2**count
    updated = jax.tree.map(
        lambda par, mt, vt: (
            par - (lr / c1) * mt / (jnp.sqrt(vt) / jnp.sqrt(c2) + eps)
        ),
        p,
        m,
        v,
    )
    return updated, m, v, count


def rotate_half(x):
    a, b = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((-b, a), -1)


def rope(x, positions):
    d = x.shape[-1]
    freq = 1 / (10000 ** (jnp.arange(0, d, 2, dtype=jnp.float32) / d))
    phase = positions[..., None] * freq
    phase = jnp.concatenate((phase, phase), -1)[:, None]
    return x * jnp.cos(phase) + rotate_half(x) * jnp.sin(phase)


def project_qkv(p, prefix, x, positions, heads=8, kv_heads=4):
    b, t, d = x.shape
    hd = d // heads
    q = (
        linear(p, prefix + ".q_proj", x)
        .reshape(b, t, heads, hd)
        .transpose(0, 2, 1, 3)
    )
    kv = linear(p, prefix + ".kv_proj", x).reshape(b, t, 2, kv_heads, hd)
    k, v = kv[:, :, 0].transpose(0, 2, 1, 3), kv[:, :, 1].transpose(0, 2, 1, 3)
    q, k = rms(p, prefix + ".q_norm", q), rms(p, prefix + ".k_norm", k)
    return rope(q, positions), rope(k, positions), v


def attend(p, prefix, x, q, k, v, mask, *, _critic_dot_ops=None):
    # Repeat only the KV head axis, exactly matching GQA semantics.
    rep = q.shape[1] // k.shape[1]
    k, v = jnp.repeat(k, rep, axis=1), jnp.repeat(v, rep, axis=1)
    if _critic_dot_ops is not None:
        # CUDA native dK consumes the pre-final-cast F32 RoPE residual.
        q_raw = jax.lax.stop_gradient(q)
    if COMPUTE_DTYPE is not None:
        q, k, v = (a.astype(COMPUTE_DTYPE) for a in (q, k, v))
    logits = (
        jnp.einsum("bhtd,bhsd->bhts", q, k, preferred_element_type=jnp.float32)
        if _critic_dot_ops is None else _critic_dot_ops[0](q, k, q_raw)
    ) / jnp.sqrt(jnp.float32(q.shape[-1]))
    if mask is not None:
        logits = jnp.where(mask, logits, -jnp.inf)
    probability, value = jax.nn.softmax(logits, -1), v.astype(jnp.float32)
    out = (
        jnp.einsum("bhts,bhsd->bhtd", probability, value)
        if _critic_dot_ops is None else _critic_dot_ops[1](probability, value)
    )
    if COMPUTE_DTYPE is not None:
        out = out.astype(COMPUTE_DTYPE)
    gate = sigmoid(linear(p, prefix + ".gate_proj", x)).transpose(0, 2, 1)[
        ..., None
    ]
    out = (out * gate).transpose(0, 2, 1, 3).reshape(x.shape)
    return linear(p, prefix + ".o_proj", out)


def swiglu(p, prefix, x):
    gate, up = jnp.split(linear(p, prefix + ".gate_up_proj", x), 2, -1)
    return linear(p, prefix + ".down_proj", silu(gate) * up)


def reference_router_input(token):
    from .reference_router import reference_motion_indices

    indices = reference_motion_indices("heft_style", token.shape[-1])
    return jnp.take(token, jnp.asarray(indices), axis=-1)


def ffn(
    p,
    prefix,
    x,
    top_k=0,
    *,
    router_x=None,
    entmax_progress=None,
    entmax_k=0,
    expert_output_scale=None,
    trainable_experts=False,
):
    if not top_k:
        return swiglu(p, prefix + ".mlp", x)
    if router_x is None:
        raise ValueError(
            "SuperMimic routing requires the reference motion input"
        )
    out = swiglu(p, prefix + ".shared_experts", x)
    logits = (
        linear(p, prefix + ".router", router_x)
        if prefix + ".router.weight" in p
        else jnp.zeros((*x.shape[:-1], 1), dtype=x.dtype)
    )
    logits32 = logits.astype(jnp.float32)
    xp, guw, dw = x, p[prefix + ".gate_up_proj"], p[prefix + ".down_proj"]
    if COMPUTE_DTYPE is not None:
        xp, guw, dw = (v.astype(COMPUTE_DTYPE) for v in (xp, guw, dw))
    expert_count = guw.shape[0]
    token_count = xp.size // xp.shape[-1]
    mixture = None
    if entmax_k:
        from holomotion.src.algo.supermimic.stage2_entmax import (
            jax_entmax_route,
        )

        mixture = jax_entmax_route(logits32, entmax_progress, entmax_k)

    full_small_bank = expert_count == top_k == 32
    hard_top2 = top_k == 2 and not entmax_k
    if full_small_bank:
        if mixture is None:
            normalizer = jax.nn.logsumexp(logits32, -1, keepdims=True)
            mixture = jnp.exp(logits32 - normalizer)
            mixture /= jnp.maximum(mixture.sum(-1, keepdims=True), 1e-20)
        probs = mixture.astype(logits.dtype)
    elif expert_count != 1024 or hard_top2:
        scores, ids = jax.lax.top_k(logits32, top_k)
        if mixture is None:
            selected = jnp.exp(
                scores - jax.nn.logsumexp(logits32, -1, keepdims=True)
            )
            probs = (
                selected / jnp.maximum(selected.sum(-1, keepdims=True), 1e-20)
            ).astype(logits.dtype)
        else:
            probs = jnp.take_along_axis(mixture, ids, -1).astype(logits.dtype)

    if expert_count == 1024:
        from holomotion.src.algo.supermimic.stage3 import jax_dense, jax_selected
        from holomotion.src.algo.supermimic.stage3_experts import (
            jax_adaptive_frozen_mix,
            jax_adaptive_mix,
        )

        mix = (
            jax_adaptive_mix if trainable_experts else jax_adaptive_frozen_mix
        )
        if hard_top2 and token_count < 1024:
            routed = jax_selected(xp, guw, dw, ids, probs.astype(jnp.float32))
        elif hard_top2:
            selected = jax.nn.one_hot(ids, expert_count, dtype=jnp.float32)
            selected = selected * probs[..., None]
            routed = mix(xp, guw, dw, selected.sum(-2))
        elif mixture is not None:
            routed = mix(xp, guw, dw, mixture)
        else:
            routed = jax_dense(xp, guw, dw, jax.nn.softmax(logits32, axis=-1))
        gate_name = prefix + ".residual_gate"
        if gate_name + ".weight" in p:
            gate = router_x.astype(jnp.float32) @ p[gate_name + ".weight"].T
            gate = gate + p[gate_name + ".bias"]
            raw_scale = (gate + 3.0) / 6.0
            # Match torch.clamp's full derivative at the feasible endpoints.
            scale = jnp.where(
                raw_scale < 0.0, 0.0, jnp.where(raw_scale > 1.0, 1.0, raw_scale)
            ).astype(out.dtype)
        else:
            scale = 1.0 if expert_output_scale is None else expert_output_scale
        return out + routed.astype(out.dtype) * scale

    if expert_count == 32 and hard_top2 and token_count >= 2048:
        from holomotion.src.algo.supermimic.stage3_experts import (
            jax_tiled_top2,
        )

        routed = jax_tiled_top2(xp, guw, dw, ids, probs)
    else:
        gu = jnp.einsum("btd,edh->bteh", xp, guw)
        gate, up = jnp.split(gu, 2, -1)
        experts = jnp.einsum("bteh,ehd->bted", silu(gate) * up, dw)
        if not full_small_bank:
            experts = jnp.take_along_axis(experts, ids[..., None], 2)
        routed = (experts * probs[..., None]).sum(2)
    if expert_output_scale is not None:
        routed = routed * jnp.asarray(expert_output_scale, dtype=routed.dtype)
    return out + routed


def block(p, prefix, x, positions, mask, top_k=0, *, router_x=None, _critic_dot_ops=None):
    n = rms(p, prefix + ".norm1", x)
    q, k, v = project_qkv(p, prefix + ".attn", n, positions)
    x = x + attend(p, prefix + ".attn", n, q, k, v, mask,
                   _critic_dot_ops=_critic_dot_ops)
    return x + ffn(p, prefix, rms(p, prefix + ".norm2", x), top_k, router_x=router_x)


def actor_sequence(p, tokens, *, top_k=0, positions=None, mask=None):
    """Port SharedTransformerPolicy.net.sequence_mu at fixed widths."""
    b, t, _ = tokens.shape
    if positions is None:
        positions = jnp.broadcast_to(jnp.arange(t)[None], (b, t))
    if mask is None:
        mask = jnp.tril(jnp.ones((t, t), bool))[None, None]
    x = linear(
        p, "net.obs_embed.2", silu(linear(p, "net.obs_embed.0", tokens))
    )
    router_x = reference_router_input(tokens) if top_k else None
    x = block(p, "net.layers.0", x, positions, mask, top_k, router_x=router_x)
    x = rms(p, "net.norm_f", x)
    return linear(
        p, "net.action_mu_head.2", silu(linear(p, "net.action_mu_head.0", x))
    )


def actor_empty(batch, hist, dtype=jnp.float32):
    dtype = COMPUTE_DTYPE or dtype
    return (
        jnp.zeros((batch, 4, hist, 64), dtype),
        jnp.zeros((batch, 4, hist, 64), dtype),
        jnp.zeros((batch,), jnp.int32),
    )


def actor_prefill(p, tokens, hist):
    """Differentiable one-layer prefix: only embedding and K/V projections."""
    batch, length, _ = tokens.shape
    x = linear(
        p, "net.obs_embed.2", silu(linear(p, "net.obs_embed.0", tokens))
    )
    n = rms(p, "net.layers.0.norm1", x)
    kv = linear(p, "net.layers.0.attn.kv_proj", n).reshape(
        batch, length, 2, 4, 64
    )
    k = rms(p, "net.layers.0.attn.k_norm", kv[:, :, 0]).transpose(0, 2, 1, 3)
    positions = jnp.broadcast_to(jnp.arange(length)[None], (batch, length))
    k = rope(k, positions)
    v = kv[:, :, 1].transpose(0, 2, 1, 3)
    return (
        jnp.pad(k, ((0, 0), (0, 0), (0, hist - length), (0, 0))),
        jnp.pad(v, ((0, 0), (0, 0), (0, hist - length), (0, 0))),
        jnp.full((batch,), length, jnp.int32),
    )


def actor_stream_step(p, token, cache, *, top_k=0, fresh=None,
                      entmax_progress=None, entmax_k=0, expert_output_scale=None,
                      trainable_experts=False):
    """Fixed-size ring KV cache, including independent episode starts."""
    kp, vp, pos = cache
    if fresh is not None:
        kp = jnp.where(fresh[:, None, None, None], 0, kp)
        vp = jnp.where(fresh[:, None, None, None], 0, vp)
        pos = jnp.where(fresh, 0, pos)
    x = linear(
        p, "net.obs_embed.2", silu(linear(p, "net.obs_embed.0", token))
    )[:, None]
    n = rms(p, "net.layers.0.norm1", x)
    q, k, v = project_qkv(p, "net.layers.0.attn", n, pos[:, None])
    b = jnp.arange(token.shape[0])
    index = pos % kp.shape[2]
    kp = kp.at[b, :, index, :].set(k[:, :, 0, :])
    vp = vp.at[b, :, index, :].set(v[:, :, 0, :])
    mask = (
        jnp.arange(kp.shape[2])[None]
        < jnp.minimum(pos + 1, kp.shape[2])[:, None]
    )[:, None, None]
    x = x + attend(p, "net.layers.0.attn", n, q, kp, vp, mask)
    router_x = reference_router_input(token)[:, None] if top_k else None
    x = x + ffn(p, "net.layers.0", rms(p, "net.layers.0.norm2", x), top_k,
                router_x=router_x, entmax_progress=entmax_progress, entmax_k=entmax_k,
                expert_output_scale=expert_output_scale, trainable_experts=trainable_experts)
    x = rms(p, "net.norm_f", x)[:, 0]
    action = linear(
        p, "net.action_mu_head.2", silu(linear(p, "net.action_mu_head.0", x))
    )
    return action, (kp, vp, pos + 1)


def critic(p, b, x, state_dim, goal_dim, *, _critic_dot_ops=None):
    leading = x.shape[:-1]
    x = running_norm(b, "norm", x).reshape(-1, state_dim + goal_dim)
    features = jnp.split(x, [state_dim], axis=-1)
    tokens = (
        jnp.stack(
            [
                linear(
                    p,
                    f"embeddings.{i}.2",
                    silu(linear(p, f"embeddings.{i}.0", v)),
                )
                for i, v in enumerate(features)
            ],
            1,
        )
        + p["token_types"]
    )
    positions = jnp.broadcast_to(jnp.arange(2)[None], tokens.shape[:2])
    tokens = block(p, "block", tokens, positions, jnp.ones((1, 1, 2, 2), bool),
                   _critic_dot_ops=_critic_dot_ops)
    return (
        linear(p, "head", rms(p, "final_norm", tokens[:, 0]))
        .astype(jnp.float32)
        .reshape(leading)
    )


def invariant_features(state):
    p, rotation, v, w, q, qd = state
    return jnp.concatenate(
        (
            p[..., 2:3],
            mat_to_6d(mm3(tr3(yaw_mat(rotation)), rotation)),
            mv3(tr3(rotation), v),
            mv3(tr3(rotation), w),
            q,
            qd,
        ),
        -1,
    )


def heft_observation(
    state, previous, frame, motion, default_q, future_frames=4
):
    """Exact 3ce15092 HEFT style: 99 sensors/bridge + 71 per future frame."""
    _, rotation, _, w, q, qd = state
    f = jnp.minimum(
        frame[..., None] + 1 + jnp.arange(future_frames) * motion.goal_stride,
        motion.clip_end[motion.clip_id[frame]][..., None],
    )
    reference_rotation, refp, joint = (
        motion.root_R[f],
        motion.root_p[f],
        motion.q[f],
    )
    delta_p = mv3(
        tr3(motion.root_R[frame])[..., None, :, :],
        refp - motion.root_p[frame][..., None, :],
    )
    relative = mm3(tr3(rotation)[..., None, :, :], reference_rotation)
    # HEFT 6D is column-major first-two columns; retain the baseline ordering.
    rot6 = jnp.swapaxes(relative[..., :, :2], -1, -2).reshape(
        *relative.shape[:-2], 6
    )
    target = jnp.concatenate(
        (
            delta_p,
            rot6,
            joint,
            joint - q[..., None, :],
            refp[..., 2:3],
            -reference_rotation[..., 2, :],
        ),
        -1,
    )
    sensors = jnp.concatenate(
        (
            q - default_q,
            qd,
            mv3(tr3(rotation), w),
            -rotation[..., 2, :],
            previous,
        ),
        -1,
    )
    alignment = mat_to_6d(mm3(tr3(rotation), motion.root_R[frame]))
    return jnp.concatenate(
        (sensors, alignment, target.reshape(*target.shape[:-2], -1)), -1
    )


def integrate_velocity_delta(state, delta, dt, coeff):
    """JAX form of the current-root-frame velocity integrator."""
    pos, rotation, v, w, q, qd = state
    dv, dw, dqd = jnp.split(delta, [3, 6], axis=-1)
    dv_world, dw_world = mv3(rotation, dv), mv3(rotation, dw)
    w_body = mv3(tr3(rotation), w)
    return (
        pos + (v + coeff * dv_world) * dt,
        mm3(rotation, so3_exp((w_body + coeff * dw) * dt)),
        v + dv_world,
        w + dw_world,
        q + (qd + coeff * dqd) * dt,
        qd + dqd,
    )


def wm_step(
    p, b, state, action, xi_normalized, *, defer=False, taps=None,
    prediction_mode="state_delta", control_dt=0.02, substep_coeff=0.625,
    activation="silu",
):
    """Native state-delta WM or optional velocity-level analytic integrator."""
    x = jnp.concatenate((invariant_features(state), action, xi_normalized), -1)
    x = running_norm(b, "in_norm", x)
    inputs = []
    for j, i in enumerate((0, 3, 6)):
        inputs.append(
            jax.lax.stop_gradient(x.astype(COMPUTE_DTYPE or jnp.float32))
        )
        x = linear(
            p,
            f"net.{i}",
            x,
            defer=defer,
            tap=None if taps is None else taps[j],
        )
        x = x.astype(jnp.float32)
        mu = x.mean(-1, keepdims=True)
        var = ((x - mu) ** 2).mean(-1, keepdims=True)
        x = (x - mu) * jax.lax.rsqrt(var + 1e-5) * p[
            f"net.{i + 1}.weight"
        ] + p[f"net.{i + 1}.bias"]
        x = silu(x) if activation == "silu" else jax.nn.gelu(x, approximate=False)
    inputs.append(
        jax.lax.stop_gradient(x.astype(COMPUTE_DTYPE or jnp.float32))
    )
    y = linear(
        p, "net.9", x, defer=defer, tap=None if taps is None else taps[3]
    ).astype(jnp.float32)
    std, mean = jnp.sqrt(b["out_norm.var"] + 1e-8), b["out_norm.mean"]
    if prediction_mode == "velocity_integrator":
        d = y * jnp.concatenate((std[6:12], std[41:]))
        d = d + jnp.concatenate((mean[6:12], mean[41:]))
        result = integrate_velocity_delta(state, d, control_dt, substep_coeff)
        return (result, tuple(inputs)) if defer else result
    d = y * std + mean
    dp, dth, dv, dw, dq, dqd = jnp.split(d, [3, 6, 9, 12, 41], -1)
    pos, rotation, v, w, q, qd = state
    result = (
        pos + mv3(yaw_mat(rotation), dp),
        mm3(rotation, so3_exp(dth)),
        v + mv3(rotation, dv),
        w + mv3(rotation, dw),
        q + dq,
        qd + dqd,
    )
    return (result, tuple(inputs)) if defer else result


def state_error(pred, true):
    p, rotation, v, w, q, qd = true
    ph, pred_rotation, vh, wh, qh, qdh = pred
    return jnp.concatenate(
        (
            mv3(tr3(yaw_mat(rotation)), ph - p),
            so3_log(mm3(tr3(rotation), pred_rotation)),
            mv3(tr3(rotation), vh - v),
            mv3(tr3(rotation), wh - w),
            qh - q,
            qdh - qd,
        ),
        -1,
    )
