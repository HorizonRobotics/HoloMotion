"""Group-local, top-k-aware Entmax for Stage 2 specialization."""

import math

DENSE_STEPS = 1_000
HARD_STEP = 17_000
TARGET_TOP_K = 2
TOTAL_STEPS = 20_000

ACTIVE_DENSE_FRACTION = 0.2875
ACTIVE_HARD_TOP2_FRACTION = 0.8125


def smoothstep(progress):
    """Ease a normalized position with zero slope at both ends."""
    p = min(1.0, max(0.0, progress))
    return p * p * (3.0 - 2.0 * p)


def active_training_ramp(progress):
    """Return expert output scale and Entmax progress from one training clock."""
    route_progress = (progress - ACTIVE_DENSE_FRACTION) / (
        ACTIVE_HARD_TOP2_FRACTION - ACTIVE_DENSE_FRACTION
    )
    return smoothstep(progress), smoothstep(route_progress)


def routing_progress(completed_steps):
    """Return the interpolation progress for the next vector step."""
    return min(1.0, max(0.0, (completed_steps - DENSE_STEPS) / (HARD_STEP - DENSE_STEPS)))


def torch_entmax_route(logits, progress, top_k):
    """Compute the transition gate for a PyTorch collection or learner."""
    import torch

    scores = logits.float()
    if progress <= 0:
        return scores.softmax(-1)
    values, ids = scores.topk(top_k, dim=-1)
    hard = torch.zeros_like(scores).scatter(-1, ids, values.softmax(-1))
    if progress >= 1:
        return hard

    beta = progress
    shifted = scores - scores.amax(dim=-1, keepdim=True).detach()

    def weights(threshold):
        delta = beta * (shifted - threshold)
        return torch.where(
            delta > -1,
            torch.exp(torch.log1p(delta.clamp_min(-1 + 1e-7)) / beta),
            0.0,
        )

    with torch.no_grad():
        low = torch.zeros_like(shifted[..., :1])
        high = torch.full_like(low, math.log(scores.shape[-1]))
        for _ in range(18):
            mid = (low + high) * 0.5
            above = weights(mid).sum(-1, keepdim=True) > 1
            low, high = torch.where(above, mid, low), torch.where(above, high, mid)
        threshold = (low + high) * 0.5
        slope = weights(threshold).pow(1 - beta)
        slope = slope / slope.sum(-1, keepdim=True).clamp_min(1e-20)

    threshold = threshold + ((shifted - shifted.detach()) * slope).sum(-1, keepdim=True)
    soft = weights(threshold)
    soft = soft / soft.sum(-1, keepdim=True)
    return torch.lerp(soft, hard, progress)


def jax_entmax_route(logits, progress, top_k):
    """The same gate, with a dynamic scalar inside the compiled Actor update."""
    import jax
    import jax.numpy as jnp

    scores = logits.astype(jnp.float32)
    beta = jnp.clip(progress, 1e-6, 1.0)
    shifted = scores - jax.lax.stop_gradient(jnp.max(scores, axis=-1, keepdims=True))

    def weights(x, threshold):
        delta = beta * (x - threshold)
        return jnp.where(
            delta > -1,
            jnp.exp(jnp.log1p(jnp.maximum(delta, -1 + 1e-7)) / beta),
            0.0,
        )

    def solve(_iteration, bounds):
        low, high = bounds
        mid = (low + high) * 0.5
        above = weights(jax.lax.stop_gradient(shifted), mid).sum(-1, keepdims=True) > 1
        return jnp.where(above, mid, low), jnp.where(above, high, mid)

    low = jnp.zeros_like(shifted[..., :1])
    high = jnp.full_like(low, math.log(scores.shape[-1]))
    low, high = jax.lax.fori_loop(0, 18, solve, (low, high))
    threshold = jax.lax.stop_gradient((low + high) * 0.5)
    slope = weights(jax.lax.stop_gradient(shifted), threshold) ** (1 - beta)
    slope = jax.lax.stop_gradient(slope / jnp.maximum(slope.sum(-1, keepdims=True), 1e-20))
    threshold += ((shifted - jax.lax.stop_gradient(shifted)) * slope).sum(-1, keepdims=True)
    soft = weights(shifted, threshold)
    soft = soft / soft.sum(-1, keepdims=True)
    values, ids = jax.lax.top_k(scores, top_k)
    selected = jax.nn.softmax(values, axis=-1)
    hard = (jax.nn.one_hot(ids, scores.shape[-1]) * selected[..., None]).sum(-2)
    mixed = (1 - progress) * soft + progress * hard
    return jnp.where(progress <= 0, jax.nn.softmax(scores, axis=-1), mixed)


def set_routing_step(learner, parent_steps, completed_steps):
    return set_routing_progress(learner, routing_progress(completed_steps - parent_steps))


def set_routing_progress(learner, progress):
    """Compile each routing shape once, with a dynamic Entmax scalar."""
    layer, = learner.pi.net.layers
    mode = "dense" if progress == 0 else "hard" if progress == 1 else "entmax"
    if getattr(learner, "_stage2_route_mode", None) != mode:
        previous_update = getattr(learner, "_actor_grad", None)
        layer.top_k = TARGET_TOP_K if mode == "hard" else layer.num_fine_experts
        layer.stage2_entmax_target_k = TARGET_TOP_K if mode == "entmax" else 0
        learner._stage2_route_mode = mode
        if mode != "dense" and previous_update is not None:
            learner._compile_actor()
            for key in tuple(learner._executables):
                if key[0] is previous_update:
                    del learner._executables[key]
    layer.stage2_entmax_progress = progress
    return progress
