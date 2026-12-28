"""Budget-aligned learning-rate phases adapted from BlinkMimic 2.

Only the learning-rate treatment is exposed. Actor multipliers, critic
update counts and all other optimization choices remain unchanged.
"""

import math


def blink_learning_rate(step, budget, base_lr):
    """Return the budget-aligned rate for the current vector step."""
    if budget <= 0 or step < 0:
        raise ValueError("Expected nonnegative progress and a positive budget")
    fraction = min(step / budget, 1.0)
    if fraction < 2000 / 6500:
        multiplier = 0.03 + 0.97 * 0.5 * (
            1 + math.cos(math.pi * fraction * 6500 / 250000)
        )
    else:
        horizon = (5757 if fraction < 3000 / 6500 else 6200) / 6500
        multiplier = 0.3 + 0.7 * 0.5 * (
            1 + math.cos(math.pi * min(fraction / horizon, 1))
        )
    return base_lr * multiplier
