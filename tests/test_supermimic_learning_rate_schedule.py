from pathlib import Path

import pytest

from holomotion.src.algo.supermimic.config import SuperMimicConfig
from holomotion.src.algo.supermimic.learning_rate_schedule import (
    blink_learning_rate,
)


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (0, 0.0004),
        (6153, 0.00039993874956741705),
        (6154, 0.0003245708167159001),
        (9230, 0.0002507435066522976),
        (9231, 0.0002670855700218748),
        (10000, 0.00024936936400846556),
        (15000, 0.00015038580798217504),
        (19077, 0.00012),
        (20000, 0.00012),
        (30000, 0.00012),
    ],
)
def test_rates_match_tested_phase_reference(step, expected):
    assert blink_learning_rate(step, 20000, 0.0004) == pytest.approx(
        expected, rel=1e-14
    )


def test_budget_scaling_and_stateless_continuation():
    assert blink_learning_rate(10000, 20000, 0.0004) == blink_learning_rate(
        3250, 6500, 0.0004
    )
    for step in (6154, 9231, 15000, 19077):
        rate = blink_learning_rate(step, 20000, 0.0004)
        blink_learning_rate(20000, 20000, 0.0004)
        assert blink_learning_rate(step, 20000, 0.0004) == rate
    with pytest.raises(ValueError):
        blink_learning_rate(0, 0, 0.0004)
    with pytest.raises(ValueError):
        blink_learning_rate(-1, 20000, 0.0004)


@pytest.mark.parametrize(("mode", "steps"), [("wall", 20000), ("steps", 0)])
def test_learning_rate_schedule_requires_declared_step_budget(mode, steps):
    cfg = SuperMimicConfig(
        Path("/tmp/m"),
        Path("/tmp/u"),
        Path("/tmp/o"),
        optimization_schedule="blink_lr",
        budget_mode=mode,
        max_vector_steps=steps,
    )
    with pytest.raises(ValueError, match="positive step budget"):
        cfg.validate()
