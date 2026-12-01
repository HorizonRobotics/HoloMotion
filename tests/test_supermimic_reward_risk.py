"""Failure-tail accounting and strict reward replay contracts."""

from types import SimpleNamespace

import pytest
import torch

from holomotion.src.env.reference_tracking.mdp import flatten_state
from holomotion.src.evaluation.reference_tracking.reward_diagnostics import (
    replay_reward_audit,
    summarize_reward_risk,
)


def fixture_trace():
    # Clip zero fails on its last planned frame. Clip one survives four frames.
    ids = torch.tensor([0, 1, 0, 1, 1, 1])
    rewards = torch.tensor([0.08, 0.05, 0.08, 0.05, 0.05, 0.05])
    values = torch.zeros(6, 8)
    values[:, 0] = rewards
    values[2, 6] = 0.26
    return dict(
        clip_id=ids,
        reference_frame=torch.tensor([1, 4, 2, 5, 6, 7]),
        clip_start=torch.tensor([0, 3]),
        reward=rewards,
        reward_diagnostics=values,
        terminated=torch.tensor([False, False, True, False, False, False]),
        control_interval_s=0.02,
    ), [
        dict(
            name="failure_on_final_frame",
            failed=True,
            planned_steps=2,
            executed_steps=2,
            normalized_return=0.8,
        ),
        dict(
            name="lower_reward_success",
            failed=False,
            planned_steps=4,
            executed_steps=4,
            normalized_return=0.5,
        ),
    ]


def test_high_dense_reward_can_fail_even_on_final_planned_frame():
    trace, clips = fixture_trace()
    result = summarize_reward_risk(
        trace, clips, term_height=0.25, term_tilt=0.8
    )
    assert result["success_rate"] == 0.5
    assert result["progress_survival"][-1]["fraction"] == 0.5
    failed, success = result["clips"]
    assert failed["normalized_return"] > success["normalized_return"]
    assert failed["first_failure"]["transition"] == 2
    assert failed["first_failure"]["causes"] == ["height"]
    assert failed["executed_fraction"] == 1.0
    assert failed["min_height_margin_m"] < 0
    assert success["first_failure"] is None


def test_missing_tail_is_zero_reward_and_not_observed_safe():
    trace, clips = fixture_trace()
    clips[0].update(planned_steps=4, normalized_return=0.4)
    result = summarize_reward_risk(
        trace, clips, term_height=0.25, term_tilt=0.8
    )
    failed = result["clips"][0]
    assert failed["executed_fraction"] == 0.5
    assert failed["normalized_return"] == pytest.approx(
        failed["executed_fraction"] * failed["executed_reward_fraction_of_max"]
    )
    assert result["progress_survival"][0]["fraction"] == 1.0
    assert result["progress_survival"][-1]["fraction"] == 0.5


def test_reward_or_failure_evidence_corruption_is_rejected():
    trace, clips = fixture_trace()
    trace["reward_diagnostics"][0, 0] += 1e-4
    with pytest.raises(AssertionError):
        summarize_reward_risk(trace, clips, term_height=0.25, term_tilt=0.8)
    trace, clips = fixture_trace()
    trace["reward_diagnostics"][2, 6] = 0.2
    with pytest.raises(ValueError, match="margins"):
        summarize_reward_risk(trace, clips, term_height=0.25, term_tilt=0.8)


def test_replay_restores_population_shape_previous_actions_and_precision():
    trace, _ = fixture_trace()
    n = len(trace["clip_id"])
    rotation = torch.eye(3).repeat(n, 1, 1)
    state = (
        torch.zeros(n, 3),
        rotation,
        torch.zeros(n, 3),
        torch.zeros(n, 3),
        torch.zeros(n, 29),
        torch.zeros(n, 29),
    )
    trace.update(
        next_state=flatten_state(state),
        next_root_rotation_matrix=rotation,
        action=torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])[:, None],
        reward=torch.tensor([1.0, 2.0, 2.0, 2.0, 1.0, 1.0]),
        reward_replay_contract=dict(
            batch_size=2,
            matmul_allow_tf32=False,
        ),
    )
    calls = []

    def make_mdp():
        assert torch.backends.cuda.matmul.allow_tf32 is False

        def reward(state, frame, action, previous):
            calls.append(len(frame))
            return (action - previous).squeeze(-1)

        return SimpleNamespace(
            motion=SimpleNamespace(root_p=torch.zeros(8, 3)), reward=reward
        )

    previous = torch.backends.cuda.matmul.allow_tf32
    audit = replay_reward_audit(trace, make_mdp)
    assert audit["frames"] == 6 and audit["max_abs_residual"] == 0.0
    assert calls == [2, 2, 2, 2]
    assert torch.backends.cuda.matmul.allow_tf32 == previous
    trace["reward"][0] += 1e-4
    with pytest.raises(AssertionError):
        replay_reward_audit(trace, make_mdp)
    assert torch.backends.cuda.matmul.allow_tf32 == previous


@pytest.mark.parametrize("column,threshold", [(6, 0.25), (7, 0.8)])
def test_native_float32_threshold_is_strict_without_float64_false_failure(
    column, threshold
):
    trace, clips = fixture_trace()
    trace["reward_diagnostics"][:, 6:] = 0
    trace["terminated"].zero_()
    clips[0]["failed"] = False
    native_boundary = torch.tensor(threshold, dtype=torch.float32)
    trace["reward_diagnostics"][2, column] = native_boundary
    result = summarize_reward_risk(
        trace, clips, term_height=0.25, term_tilt=0.8
    )
    assert result["success_rate"] == 1.0
    assert result["clips"][0]["min_relative_margin"] == 0.0
    trace["reward_diagnostics"][2, column] = torch.nextafter(
        native_boundary, torch.tensor(float("inf"))
    )
    trace["terminated"][2] = True
    clips[0]["failed"] = True
    result = summarize_reward_risk(
        trace, clips, term_height=0.25, term_tilt=0.8
    )
    assert result["success_rate"] == 0.5
