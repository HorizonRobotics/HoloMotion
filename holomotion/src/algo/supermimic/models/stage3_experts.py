"""Density-adaptive expert execution for the JAX Actor."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from holomotion.src.algo.supermimic.models.stage3 import jax_dense

_PAIR_BUDGET_PER_TOKEN = 12
_MAX_EXPERTS_PER_TOKEN = 32
_TILE_TOKENS = 32
_TILES_PER_BLOCK = 16


class _Plan(NamedTuple):
    blocks: jax.Array
    expert: jax.Array
    row: jax.Array
    valid: jax.Array
    slot: jax.Array
    token_slots: jax.Array
    token_valid: jax.Array


def _pair_capacity(weights):
    return min(len(weights) * _PAIR_BUDGET_PER_TOKEN, weights.size)


def _eligible(weights):
    row_count = (weights > 0).sum(axis=-1, dtype=jnp.int32)
    return (row_count.sum() <= row_count.size * _PAIR_BUDGET_PER_TOKEN) & (
        row_count.max() <= _MAX_EXPERTS_PER_TOKEN
    )


def _plan(weights):
    token_count, expert_count = weights.shape
    active = weights > 0
    counts = active.sum(axis=0, dtype=jnp.int32)
    pair_limit = _pair_capacity(weights)
    (pair_ids,) = jnp.nonzero(active.T.reshape(-1), size=pair_limit)
    pair_end = jnp.cumsum(counts)
    tile_count = (counts + _TILE_TOKENS - 1) // _TILE_TOKENS
    tile_end = jnp.cumsum(tile_count)
    capacity = expert_count + (pair_limit + _TILE_TOKENS - 1) // _TILE_TOKENS
    blocks = (capacity + _TILES_PER_BLOCK - 1) // _TILES_PER_BLOCK
    tile = jnp.arange(blocks * _TILES_PER_BLOCK)
    expert = jnp.minimum(
        jnp.searchsorted(tile_end, tile, side="right"), expert_count - 1
    )
    first_tile = tile_end[expert] - tile_count[expert]
    first_pair = pair_end[expert] - counts[expert]
    pair = first_pair[:, None] + (tile - first_tile)[:, None] * _TILE_TOKENS
    pair += jnp.arange(_TILE_TOKENS)[None, :]
    valid = (tile < tile_end[-1])[:, None] & (pair < pair_end[expert, None])
    safe_pair = jnp.where(valid, pair, 0)
    row = pair_ids[safe_pair] % token_count

    # Assign each active token/expert pair its own slot. This lets us sum in
    # expert order per token, without floating-point scatter collisions.
    pair_indices = jnp.arange(pair_limit)
    token_key = jnp.where(
        pair_indices < pair_end[-1], pair_ids % token_count, token_count
    )
    order = jnp.argsort(token_key, stable=True)
    slots = (
        jnp.zeros_like(pair_indices)
        .at[order]
        .set(pair_indices, unique_indices=True)
    )
    slot = jnp.where(valid, slots[safe_pair], pair_limit)
    token_sizes = active.sum(axis=1)
    token_ends = jnp.cumsum(token_sizes)
    token_starts = token_ends - token_sizes
    token_slots = (
        token_starts[:, None] + jnp.arange(_MAX_EXPERTS_PER_TOKEN)[None, :]
    )
    token_valid = token_slots < token_ends[:, None]
    groups = (blocks, _TILES_PER_BLOCK)
    return _Plan(
        (tile_end[-1] + _TILES_PER_BLOCK - 1) // _TILES_PER_BLOCK,
        expert.reshape(groups),
        row.reshape(*groups, _TILE_TOKENS),
        valid.reshape(*groups, _TILE_TOKENS),
        slot.reshape(*groups, _TILE_TOKENS),
        jnp.where(token_valid, token_slots, 0),
        token_valid,
    )


def _expert(tokens, gate_up, down):
    gate, up = jnp.split(
        jnp.einsum("gtd,gdh->gth", tokens, gate_up), 2, axis=-1
    )
    return jnp.einsum("gth,ghd->gtd", jax.nn.silu(gate) * up, down)


def jax_tiled_top2(x, gate_up, down, indices, weights):
    """Batch selected token/expert pairs in fixed-size matrix blocks."""
    from holomotion.src.algo.supermimic.jax.jax_heft import silu

    tile_size = 128
    expert_count = gate_up.shape[0]
    width = x.shape[-1]
    indices = indices.reshape(-1)
    pair_count = indices.size
    counts = jnp.bincount(indices, length=expert_count)
    order = jnp.argsort(indices, stable=True)
    pair_ends = jnp.cumsum(counts)
    tiles_per_expert = (counts + tile_size - 1) // tile_size
    tile_ends = jnp.cumsum(tiles_per_expert)
    tile = jnp.arange((pair_count + tile_size - 1) // tile_size + expert_count)
    expert = jnp.minimum(
        jnp.searchsorted(tile_ends, tile, side="right"), expert_count - 1
    )
    offset = tile - (tile_ends[expert] - tiles_per_expert[expert])
    first_pair = pair_ends[expert] - counts[expert] + offset * tile_size
    rank = first_pair[:, None] + jnp.arange(tile_size)
    valid = (tile < tile_ends[-1])[:, None] & (rank < pair_ends[expert, None])
    pair = order[jnp.where(valid, rank, 0)]
    tokens = jnp.where(valid[..., None], x.reshape(-1, width)[pair // 2], 0)
    hidden = jnp.einsum("gtd,gdh->gth", tokens, gate_up[expert])
    gate, up = jnp.split(hidden, 2, axis=-1)
    value = jnp.einsum("gth,ghd->gtd", silu(gate) * up, down[expert])
    weighted = value * weights.reshape(-1)[pair, None]
    contribution = jnp.where(valid[..., None], weighted, 0)
    # Give padding distinct out-of-bounds destinations so every index is unique.
    padding = pair_count + jnp.arange(pair.size).reshape(pair.shape)
    destination = jnp.where(valid, pair, padding)
    restored = jnp.zeros((pair_count, width), contribution.dtype)
    restored = restored.at[destination.reshape(-1)].set(
        contribution.reshape(-1, width), mode="drop", unique_indices=True
    )
    return restored.reshape(*x.shape[:-1], 2, width).sum(axis=-2)


def _reduce_slots(values, plan):
    return jnp.where(
        plan.token_valid[..., None], values[plan.token_slots], 0
    ).sum(1)


def _sparse_forward(tokens, gate_up, down, weights, plan):
    def forward(i, result):
        expert, row, mask = plan.expert[i], plan.row[i], plan.valid[i]
        weight = jnp.where(mask, weights[row, expert[:, None]], 0)
        value = _expert(tokens[row], gate_up[expert], down[expert])
        contribution = value.astype(jnp.float32) * weight[..., None]
        return result.at[plan.slot[i].flatten()].set(
            contribution.reshape(-1, tokens.shape[-1]),
            mode="drop",
            unique_indices=True,
        )

    initial = jnp.zeros(
        (_pair_capacity(weights), tokens.shape[-1]), dtype=jnp.float32
    )
    return _reduce_slots(
        jax.lax.fori_loop(0, plan.blocks, forward, initial), plan
    )


def _group_gradients(grad, expert, is_last):
    grad = grad.astype(jnp.float32)

    def mixed():
        def add(previous, inputs):
            finish, update = inputs
            current = previous + update
            return jnp.where(finish, jnp.zeros_like(current), current), current

        _, partial = jax.lax.scan(
            add, jnp.zeros(grad.shape[1:], jnp.float32), (is_last, grad)
        )
        return partial

    def repeated():
        return jnp.zeros_like(grad).at[-1].set(grad.sum(axis=0))

    return jax.lax.cond(
        is_last.all(),
        lambda: grad,
        lambda: jax.lax.cond((expert == expert[0]).all(), repeated, mixed),
    )


def _sparse_backward(tokens, gate_up, down, weights, plan, incoming, *, trainable):
    width = tokens.shape[-1]

    def backward(i, accum):
        token_grad, weight_grad, *expert_grads = accum
        expert, row, mask = plan.expert[i], plan.row[i], plan.valid[i]
        weight = jnp.where(mask, weights[row, expert[:, None]], 0)
        first, second = gate_up[expert], down[expert]
        if trainable:
            value, pullback = jax.vjp(_expert, tokens[row], first, second)
        else:
            value, pullback = jax.vjp(lambda x: _expert(x, first, second), tokens[row])
        dy = incoming[row]
        dx, *updates = pullback((dy * weight[..., None]).astype(value.dtype))
        dp = jnp.sum(value.astype(jnp.float32) * dy, axis=-1)
        token_grad = token_grad.at[plan.slot[i].flatten()].set(
            dx.reshape(-1, width).astype(jnp.float32),
            mode="drop",
            unique_indices=True,
        )
        index = jnp.where(
            mask, row * weights.shape[-1] + expert[:, None], weights.size
        )
        weight_grad = weight_grad.at[index.flatten()].set(
            dp.flatten(), mode="drop"
        )
        if not trainable:
            return token_grad, weight_grad

        is_last = jnp.concatenate(
            (expert[:-1] != expert[1:], jnp.array([True]))
        )
        unique = jnp.where(is_last, expert, gate_up.shape[0])
        first_grad, down_grad = (
            grad.at[unique].add(
                _group_gradients(update, expert, is_last),
                mode="drop",
                unique_indices=True,
            )
            for grad, update in zip(expert_grads, updates, strict=True)
        )
        return token_grad, weight_grad, first_grad, down_grad

    initial = (
        jnp.zeros((_pair_capacity(weights), width), dtype=jnp.float32),
        jnp.zeros(weights.size, dtype=jnp.float32),
    )
    if trainable:
        initial += (
            jnp.zeros(gate_up.shape, dtype=jnp.float32),
            jnp.zeros(down.shape, dtype=jnp.float32),
        )
    dx, dw, *expert_grads = jax.lax.fori_loop(0, plan.blocks, backward, initial)
    da, db = ((expert_grads[0].astype(gate_up.dtype), expert_grads[1].astype(down.dtype))
              if trainable else (None, None))
    return _reduce_slots(dx, plan).astype(tokens.dtype), da, db, dw.reshape(weights.shape)


def _flatten(x, weights):
    tokens = x.reshape(-1, x.shape[-1])
    return tokens, weights.reshape(len(tokens), -1)


def _execute(x, gate_up, down, weights, eligible):
    def sparse():
        tokens, mixes = _flatten(x, weights)
        return _sparse_forward(
            tokens, gate_up, down, mixes, _plan(mixes)
        ).reshape(x.shape)

    return jax.lax.cond(
        eligible, sparse, lambda: jax_dense(x, gate_up, down, weights)
    )


@jax.custom_vjp
def jax_adaptive_mix(x, gate_up, down, weights):
    """Compute the mixture, skipping zero-weight Entmax pairs when sparse."""
    return _execute(x, gate_up, down, weights, _eligible(weights))


def _forward(x, gate_up, down, weights):
    eligible = _eligible(weights)
    return _execute(x, gate_up, down, weights, eligible), (
        x,
        gate_up,
        down,
        weights,
        eligible,
    )


def _backward(saved, incoming, *, trainable):
    x, gate_up, down, weights, eligible = saved

    def sparse():
        tokens, mixes = _flatten(x, weights)
        dx, da, db, dw = _sparse_backward(
            tokens,
            gate_up,
            down,
            mixes,
            _plan(mixes),
            incoming.reshape(tokens.shape),
            trainable=trainable,
        )
        return dx.reshape(x.shape), da, db, dw.reshape(weights.shape)

    def dense():
        if trainable:
            _, pullback = jax.vjp(jax_dense, x, gate_up, down, weights)
            return pullback(incoming)
        _, pullback = jax.vjp(lambda v, w: jax_dense(v, gate_up, down, w), x, weights)
        dx, dw = pullback(incoming)
        return dx, None, None, dw

    # Dense calls save no sparse intermediates and allocate no sparse buffers.
    return jax.lax.cond(eligible, sparse, dense)


@jax.custom_vjp
def jax_adaptive_frozen_mix(x, gate_up, down, weights):
    """The same dispatch with no gradients or buffers for frozen weights."""
    return _execute(x, gate_up, down, weights, _eligible(weights))


jax_adaptive_mix.defvjp(_forward, lambda saved, dy: _backward(saved, dy, trainable=True))
jax_adaptive_frozen_mix.defvjp(
    _forward, lambda saved, dy: _backward(saved, dy, trainable=False)
)
