"""Equal tensors do not excuse comparing different seeds or recipes."""

import copy

import pytest

from holomotion.scripts.training.verify_supermimic_repeat import (
    numerical_contract,
)


def specification():
    return dict(
        arguments=dict(
            deterministic=True,
            budget_mode="steps",
            seed=0,
            horizon=24,
            output="one",
            log_steps=50,
            checkpoint_steps=0,
        ),
        runtime=dict(
            torch="2.9.1",
            mujoco="3.16.0",
            warp="1.18.0",
            mujoco_warp="3.16.0",
            torch_cuda="12.8",
            gpu="same GPU model",
            cuda_allocator_backend="cudaMallocAsync",
        ),
    )


def test_reporting_changes_are_allowed_but_seed_changes_are_not():
    first = specification()
    second = copy.deepcopy(first)
    second["arguments"].update(
        output="two", log_steps=10, checkpoint_steps=100
    )
    assert numerical_contract(first) == numerical_contract(second)
    second["arguments"]["seed"] = 1
    assert numerical_contract(first) != numerical_contract(second)


def test_qualifier_rejects_wall_budget_even_if_output_tensors_match():
    value = specification()
    value["arguments"]["budget_mode"] = "wall"
    with pytest.raises(ValueError, match="step-budget"):
        numerical_contract(value)
