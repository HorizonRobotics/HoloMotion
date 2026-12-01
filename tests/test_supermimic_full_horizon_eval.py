"""A failed trial runs to its reference end and retains prefix scores."""

from types import SimpleNamespace

import pytest
import torch

from holomotion.src.env.reference_tracking.evaluation_horizon import step_done
from holomotion.src.env.reference_tracking.mdp import flatten_state
from holomotion.src.evaluation.reference_tracking.evaluation import (
    FullClipEvaluator,
)
from holomotion.src.evaluation.reference_tracking.reward_diagnostics import (
    scored_prefix,
)


class Env:
    N = 2
    device = "cpu"

    def __init__(self, motion, full, fail_at=2):
        self.motion = motion
        self.continue_after_failure = full
        self.fail_at = fail_at
        self.done_eval = torch.zeros(2, dtype=torch.bool)
        self.failed_eval = self.done_eval.clone()
        self.xi = torch.zeros(2, 34)
        self.a_prev = torch.zeros(2, 29)
        self.resets = 0

    def reset(self, ids, frames):
        self.resets += 1
        self.f = frames.clone()
        self.steps = 0

    def state(self):
        p = torch.zeros(2, 3)
        if self.steps == self.fail_at:
            p[0, 2] = 0.3
        if self.steps > self.fail_at:
            p[0, 0] = 2.0
            p[0, 2] = 0.1
        return (
            p,
            torch.eye(3).repeat(2, 1, 1),
            torch.zeros(2, 3),
            torch.zeros(2, 3),
            torch.zeros(2, 29),
            torch.zeros(2, 29),
        )

    def step(self, action):
        self.steps += 1
        self.f = torch.minimum(
            self.f + 1, self.motion.clip_start + self.motion.clip_len - 1
        )
        state = self.state()
        term = state[0][:, 2] > 0.25
        timeout = self.steps >= self.motion.clip_len - 1
        done = step_done(
            term,
            timeout,
            evaluation=True,
            continue_after_failure=self.continue_after_failure,
        )
        self.failed_eval |= term & ~self.done_eval
        self.done_eval |= done
        reward = torch.full((2,), 0.08)
        zero = torch.zeros(2)
        return dict(
            s1=flatten_state(state),
            a=action,
            r=reward,
            term=term,
            done=done,
            terms=dict(
                track=reward,
                action_rate=zero,
                joint_limit=zero,
                e_body_pos=zero,
                e_body_ori=zero,
                e_root_pos=zero,
            ),
        )

    def status_summary(self):
        return {}


def evaluator(full, fail_at=2):
    motion = SimpleNamespace(
        names=["failed", "success"],
        clip_len=torch.tensor([7, 5]),
        clip_start=torch.tensor([0, 7]),
        root_p=torch.zeros(12, 3),
        root_R=torch.eye(3).repeat(12, 1, 1),
        body_p=torch.zeros(12, 1, 3),
    )
    motion.goal = lambda f, k: torch.zeros(len(f), 73 * k)
    cfg = SimpleNamespace(
        term_height=0.25, term_tilt=0.8, w_action_rate=-0.1, w_joint_limit=-2.0
    )
    mdp = SimpleNamespace(
        cfg=cfg,
        kin=SimpleNamespace(forward=lambda *s: (s[0][:, None],)),
        obs=lambda *a: torch.zeros(2, 3),
    )
    e = FullClipEvaluator.__new__(FullClipEvaluator)
    e.motion = motion
    e.mdp = mdp
    e.env = Env(motion, full, fail_at)
    e.continue_after_failure = full
    e.history_length = 3
    e.future_frames = 4
    e.evaluation_mode = "native"
    return e


def policy(history, goal):
    return torch.zeros(2, 29)


def test_failed_trajectory_continues_and_keeps_first_failure_after_recovery():
    old = evaluator(False)
    new = evaluator(True)
    a = old.evaluate(policy)
    b = new.evaluate(policy)
    assert new.env.resets == 1
    assert b["evaluation_coverage_pct"] == 100.0
    assert b["evaluation_passes"] == 1
    views = b["metric_views"]
    assert views["first_failure"]["success"] == 1
    assert views["first_failure"]["completion_pct"] == pytest.approx(
        100 * (2 / 6 + 1) / 2
    )
    assert views["first_failure"]["body_error_mm"] == pytest.approx(
        sum(c["mean_global_tracked_body_error_mm"] for c in a["clips"]) / 2
    )
    assert (
        views["full_trajectory"]["body_error_mm"]
        > views["first_failure"]["body_error_mm"]
    )
    assert len(new.last_trace["global_tracked_body_error_mm"]) == 10
    assert len(new.last_trace["root_position_error_mm"]) == 10
    assert [c["evaluated_steps"] for c in b["clips"]] == [6, 4]
    assert [c["executed_steps"] for c in b["clips"]] == [2, 4]
    assert b["failed_clips"] == a["failed_clips"] == 1
    assert b["clips"][0]["failed"] and b["clips"][0]["first_failure_step"] == 2
    assert b["clips"][0]["first_failure_time_s"] == pytest.approx(0.04)
    assert b["clips"][1]["first_failure_step"] is None
    assert b["normalized_return"] == a["normalized_return"]
    assert b["reward_risk"] == a["reward_risk"]
    for old_clip, clip in zip(a["clips"], b["clips"], strict=True):
        assert (
            clip["mean_global_tracked_body_error_mm_until_failure"]
            == old_clip["mean_global_tracked_body_error_mm"]
        )
    assert (
        b["clips"][0]["mean_global_tracked_body_error_mm"]
        > a["clips"][0]["mean_global_tracked_body_error_mm"]
    )
    assert b["full_trajectory_normalized_return"] > b["normalized_return"]
    assert len(new.last_trace["reward"]) == 10
    assert len(scored_prefix(new.last_trace)["reward"]) == 6
    assert len(old.last_trace["reward"]) == 6
    assert "legacy_scored" not in old.last_trace


@pytest.mark.parametrize(
    "evaluation,full,expected",
    [
        (False, False, True),
        (False, True, True),
        (True, False, True),
        (True, True, False),
    ],
)
def test_training_termination_never_changes(evaluation, full, expected):
    result = step_done(
        torch.tensor([True]),
        torch.tensor([False]),
        evaluation=evaluation,
        continue_after_failure=full,
    )
    assert bool(result[0]) == expected


def test_backend_that_still_stops_early_is_rejected():
    e = evaluator(True)
    e.env.continue_after_failure = False
    with pytest.raises(RuntimeError, match="cover every planned"):
        e.evaluate(policy)


def test_failure_on_last_frame_is_still_failed_and_fully_evaluated():
    e = evaluator(True, fail_at=6)
    x = e.evaluate(policy)
    assert x["clips"][0]["failed"]
    assert (
        x["clips"][0]["evaluated_steps"]
        == x["clips"][0]["executed_steps"]
        == 6
    )
