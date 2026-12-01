"""Active budgets exclude overhead without synthetic learner updates."""

from copy import deepcopy

import pytest
import torch

from holomotion.src.algo.supermimic.training_clock import FORMAT, TrainingClock


class FakeTime:
    value = 0.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


def configured(fake, *, parent=None, hours=10 / 3600):
    clock = TrainingClock(monotonic=fake)
    clock.configure(max_hours=1, training_hours=hours, resumed=parent)
    return clock


def test_fresh_budget_counts_collection_world_warmup_and_updates_only():
    t = FakeTime()
    c = configured(t)
    t.advance(120)  # Initial setup, including physics construction.
    with c.phase("evaluation"):
        t.advance(300)
    with c.phase("checkpoint"):
        t.advance(40)
    assert c.training_seconds() == 0
    c.set_phase("training")
    t.advance(2)  # Real collection, before any policy update.
    c.compile_start()
    t.advance(200)
    c.compile_start()  # Nesting must not double-count.
    t.advance(80)
    c.compile_end()
    t.advance(20)
    c.compile_end()
    t.advance(5)  # Includes world-only learning.
    with c.phase("checkpoint"):
        t.advance(70)
        with c.phase("diagnostics"):
            t.advance(15)
    assert c.training_seconds() == 7
    assert not c.exhausted()
    t.advance(3)
    assert c.exhausted()
    c.set_phase("finalization")
    t.advance(90)
    result = c.report()
    assert result["run_training_s"] == 10
    assert result["first_collection_process_s"] == 460
    assert result["phase_wall_s"]["compilation"] == 300
    assert sum(result["phase_wall_s"].values()) == result["process_wall_s"]


def test_resume_always_gets_additional_budget_and_keeps_parent_active_total():
    t = FakeTime()
    first = configured(t)
    first.set_phase("training")
    t.advance(12)  # Event-boundary overrun remains measured.
    first.set_phase("finalization")
    parent = dict(timing=first.report(), training_wall_s=500)
    resumed = configured(t, parent=parent)
    t.advance(1000)
    assert resumed.training_seconds() == 12
    assert resumed.target == 22
    resumed.set_phase("training")
    t.advance(9)
    assert not resumed.exhausted()
    t.advance(1)
    assert resumed.exhausted()
    assert not resumed.report()["parent_active_total_unknown"]


def test_legacy_parent_duration_stays_unknown_instead_of_being_fabricated():
    t = FakeTime()
    c = configured(t, parent=dict(training_wall_s=1000))
    assert c.previous == 0
    assert c.target == 10
    assert c.report()["parent_active_total_unknown"]
    c.set_phase("training")
    t.advance(10)
    next_clock = configured(t, parent=dict(timing=c.report()))
    assert next_clock.previous == 10
    assert next_clock.report()["parent_active_total_unknown"]


def test_legacy_mode_has_no_implicit_active_limit():
    c = configured(FakeTime(), hours=None)
    assert c.target is None
    with pytest.raises(RuntimeError, match="not configured"):
        c.exhausted()


def test_nontraining_compilation_does_not_pause_actual_training_or_drop_time():
    t = FakeTime()
    c = configured(t)
    c.compile_start()
    t.advance(20)
    c.compile_end()
    assert c.report()["phase_wall_s"]["startup"] == 20
    assert c.training_seconds() == 0
    with pytest.raises(RuntimeError, match="Unbalanced"):
        c.compile_end()


def test_callbacks_removed_on_failure_without_clearing_other_users():
    from torch._dynamo.callback import callback_handler

    before = (
        callback_handler.start_callbacks[:],
        callback_handler.end_callbacks[:],
    )
    c = configured(FakeTime())
    with pytest.raises(ValueError, match="failure"):
        with c.compiler_callbacks(True):
            assert c.compile_start in callback_handler.start_callbacks
            raise ValueError("failure")
    assert callback_handler.start_callbacks == before[0]
    assert callback_handler.end_callbacks == before[1]


def test_real_cpu_compile_backward_preserves_learning_state():
    from torch._dynamo.callback import callback_handler

    c = TrainingClock()
    c.configure(max_hours=1, training_hours=1)
    c.set_phase("training")
    triggers = []

    def record(args):
        triggers.append(args.callback_trigger.name)

    callback_handler.register_start_callback(record)
    try:
        torch.manual_seed(781)
        eager = torch.nn.Linear(3, 2)
        compiled_model = deepcopy(eager)
        x = torch.randn(4, 3)
        eager_optimizer = torch.optim.Adam(eager.parameters(), lr=0.01)
        compiled_optimizer = torch.optim.Adam(
            compiled_model.parameters(), lr=0.01
        )
        state_before = torch.random.get_rng_state().clone()
        # AOT eager uses real Dynamo and lazy AOT backward compilation on CPU.
        fn = torch.compile(compiled_model, backend="aot_eager")
        with c.compiler_callbacks(True):
            for _ in range(2):
                fn(x).square().sum().backward()
                compiled_optimizer.step()
                compiled_optimizer.zero_grad()
        for _ in range(2):
            eager(x).square().sum().backward()
            eager_optimizer.step()
            eager_optimizer.zero_grad()
        assert torch.equal(state_before, torch.random.get_rng_state())
        for a, b in zip(
            eager.parameters(), compiled_model.parameters(), strict=True
        ):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for state in compiled_optimizer.state.values():
            assert int(state["step"]) == 2
        assert "DYNAMO" in triggers
        assert "LAZY_BACKWARD" in triggers
        assert c.compile_depth == 0
        assert c.compile_events >= 2
        measured = c.report()
        assert measured["phase_wall_s"]["compilation"] > 0
        assert measured["run_training_s"] > 0
        assert measured["run_training_s"] < measured["process_wall_s"]
    finally:
        callback_handler.remove_start_callback(record)


@pytest.mark.parametrize("duration", [-1, float("nan"), float("inf")])
def test_invalid_checkpoint_active_time_is_rejected(duration):
    with pytest.raises(ValueError, match="Invalid checkpoint"):
        configured(
            FakeTime(),
            parent=dict(
                timing=dict(
                    format=FORMAT,
                    cumulative_training_s=duration,
                )
            ),
        )


def test_unknown_timing_schema_does_not_silently_reset_history():
    with pytest.raises(ValueError, match="Unsupported"):
        configured(FakeTime(), parent=dict(timing=dict(format="future_v9")))


@pytest.mark.parametrize("body_fails", [False, True])
def test_unbalanced_callbacks_reset_and_report_error_without_hiding_failure(
    body_fails,
):
    from torch._dynamo.callback import callback_handler

    timer = FakeTime()
    c = configured(timer)
    c.set_phase("training")
    before = (
        callback_handler.start_callbacks[:],
        callback_handler.end_callbacks[:],
    )
    expected = ValueError if body_fails else RuntimeError
    with pytest.raises(expected) as caught:
        with c.compiler_callbacks(True):
            c.compile_start()
            timer.advance(5)
            if body_fails:
                raise ValueError("original training failure")
    assert c.compile_depth == 0
    timer.advance(3)
    assert c.training_seconds() == 3
    assert c.report()["phase_wall_s"]["compilation"] == 5
    assert callback_handler.start_callbacks == before[0]
    assert callback_handler.end_callbacks == before[1]
    if body_fails:
        assert str(caught.value) == "original training failure"
        assert "Unbalanced" in caught.value.__notes__[0]
    else:
        assert "Unbalanced" in str(caught.value)
