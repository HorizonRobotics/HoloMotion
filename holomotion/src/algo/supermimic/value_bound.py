"""Optional analytical value ceiling for actor bootstrap and critic targets.

The ceiling is max_step_reward / (1 - gamma). Intermediate critic values and
lambda-return recursion remain unbounded; only completed targets are clipped.
"""

import torch


def torch_upper_bound(value, upper_bound):
    """Keep the state gradient below and at the ceiling, matching clamp."""
    return value if upper_bound is None else value.clamp(max=upper_bound)


def jax_upper_bound(value, upper_bound):
    """Match Torch clamp at the nondifferentiable equality boundary."""
    if upper_bound is None:
        return value
    import jax.numpy as jnp

    # minimum splits the equality gradient; Torch clamp keeps it intact.
    return jnp.where(value > upper_bound, upper_bound, value)


def torch_lambda_returns(rewards, dones, values, gamma, lam, upper_bound=None):
    """Form complete lambda targets from raw V, then apply the ceiling."""
    carry, targets = values[-1], []
    for t in range(rewards.shape[0] - 1, -1, -1):
        carry = rewards[t] + gamma * (1 - dones[t]) * (
            (1 - lam) * values[t + 1] + lam * carry
        )
        targets.append(carry)
    return torch_upper_bound(torch.stack(targets[::-1]), upper_bound)


def jax_lambda_returns(rewards, dones, values, gamma, lam, upper_bound=None):
    """JIT-compatible counterpart using the same unclipped recursion."""
    import jax

    def target_body(carry, row):
        reward, done, value = row
        carry = reward + gamma * (1 - done) * ((1 - lam) * value + lam * carry)
        return carry, carry

    targets = jax.lax.scan(
        target_body, values[-1], (rewards, dones, values[1:]), reverse=True
    )[1]
    return jax_upper_bound(targets, upper_bound)


def torch_bound_stats(value, upper_bound, prefix):
    """Detached scalar observations; never alter values or random streams."""
    value = value.detach()
    above = (value > upper_bound).sum()
    return {
        prefix + "_above_count": above,
        prefix + "_sample_count": value.numel(),
        prefix + "_clipped_fraction": above / value.numel(),
        prefix + "_raw_max": value.max(),
    }
