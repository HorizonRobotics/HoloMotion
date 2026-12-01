"""Exercise the real training loop with CPU timing doubles.

These checks establish timing integration, not simulator or learner quality.
Actual learning-state recovery is covered by test_supermimic_resume.py.
"""

import importlib.metadata
import json
import math
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from holomotion.src.algo.supermimic.config import SuperMimicConfig
from holomotion.src.algo.supermimic.training import _run
from holomotion.src.algo.supermimic.training_clock import TrainingClock


@pytest.fixture
def cpu_runner(monkeypatch, tmp_path):
    import warp

    from holomotion.src.algo.supermimic import (
        backends,
        buffer,
        checkpoint,
        diagnostics,
        learner,
        training,
    )
    from holomotion.src.env.reference_tracking import mdp, task

    class FakeTime:
        value = 0.0

        def __call__(self):
            return self.value

        def advance(self, seconds):
            self.value += seconds

    timer = FakeTime()
    monkeypatch.setattr(training.time, "monotonic", timer)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "cpu-test")
    for name in (
        "set_device",
        "memory_allocated",
        "memory_reserved",
        "max_memory_allocated",
    ):
        monkeypatch.setattr(torch.cuda, name, lambda *a, **k: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda *a: "CPU test double"
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a: SimpleNamespace(uuid="cpu-test"),
    )
    monkeypatch.setattr(
        torch.cuda.memory, "get_allocator_backend", lambda: "CPU test double"
    )
    monkeypatch.setattr(warp, "get_mempool_used_mem_current", lambda *a: 0)

    class Normalizer:
        count = 0

        def update(self, value):
            pass

    class Policy(torch.nn.Linear):
        def __init__(self):
            super().__init__(2, 29)
            self.obs_norm = self.goal_norm = Normalizer()

        def forward(self, history, goal):
            return torch.zeros(history.shape[0], 29)

    class World(torch.nn.Linear):
        def __init__(self):
            super().__init__(1, 1)
            self.in_norm = self.out_norm = Normalizer()

        def inputs(self, *values):
            return values[0]

        def targets(self, *values):
            return values[0]

    class Learner:
        def __init__(self, *values):
            timer.advance(80)
            self.pi, self.wm, self.critic = (
                Policy(),
                World(),
                torch.nn.Linear(1, 1),
            )
            self.last_world_gradient_norm = 1

        def set_learning_rate(self, rate):
            pass

        def wm_update(self):
            timer.advance(3)
            return torch.tensor(0.1), torch.tensor(0.2)

        def policy_update(self):
            timer.advance(4)
            return (torch.tensor(0.1),) * 5

    class Buffer:
        def physical_context(self, xi):
            return xi

        def __init__(
            self, *values, mixed_actuators, environment_domains, protection, sonic_height, heft
        ):
            pass

        def add(self, transition):
            pass

    class MDP:
        obs_dim = 2
        kin = default_q = None
        cfg = SimpleNamespace(term_height=0.25, term_tilt=0.8)

        def __init__(self, *a, **k):
            pass

        def obs(self, state, *values):
            return torch.zeros(len(state), 2)

        def add_noise(self, value):
            return value

    class Env:
        def __init__(self, model, motion, mdp, count, **kwargs):
            self.f = self.ep_step = torch.zeros(count, dtype=torch.long)
            self.a_prev = torch.zeros(count, 29)
            self.xi = torch.zeros(count, 1)

        def state(self):
            return self.xi

        def step(self, action):
            timer.advance(2)
            self.ep_step += 1
            return dict(
                s=self.xi,
                s1=self.xi,
                a=action,
                xi=self.xi,
                r=torch.full(
                    (len(action),),
                    0.5 + 0.25 * math.sin(float(self.ep_step[0])),
                ),
                done=torch.zeros(len(action), dtype=torch.bool),
                term=torch.zeros(len(action), dtype=torch.bool),
            )

        def status_summary(self, **kwargs):
            return dict(scope="CPU timing double")

    def load_task(**kwargs):
        timer.advance(100)
        (kwargs["output"] / "g1.xml").write_text("<mujoco/>")
        return (
            SimpleNamespace(
                opt=SimpleNamespace(
                    timestep=0.005, iterations=1, ls_iterations=1
                )
            ),
            SimpleNamespace(
                names=["test"],
                num_frames=10,
                clip_len=torch.tensor([10]),
                goal=lambda f, k: torch.zeros(len(f), 73 * k),
            ),
            MDP(),
        )

    def diagnostic(*a, **k):
        timer.advance(30)
        return dict(scope="CPU timing double")

    original_load = torch.load

    def load(*a, **k):
        timer.advance(50)
        return original_load(*a, **k)

    monkeypatch.setattr(torch, "load", load)
    original_save = torch.save

    def save(*a, **k):
        original_save(*a, **k)
        timer.advance(40)

    monkeypatch.setattr(torch, "save", save)
    monkeypatch.setattr(task, "load_task", load_task)
    monkeypatch.setattr(task, "standard_evaluation_mdp", lambda value: value)
    monkeypatch.setattr(mdp, "MDP", MDP)
    monkeypatch.setattr(mdp, "normalize_xi", lambda x: x)
    monkeypatch.setattr(mdp, "unflatten_state", lambda x: x)
    monkeypatch.setattr(backends, "backend_class", lambda args: Env)
    monkeypatch.setattr(learner, "ReferenceLearner", Learner)
    monkeypatch.setattr(buffer, "ReplayBuffer", Buffer)
    monkeypatch.setattr(diagnostics, "dynamics_diagnostics", diagnostic)
    monkeypatch.setattr(
        checkpoint,
        "capture_learning_state",
        lambda learner, buffer, schedule, env, reference_supply=None: dict(
            format=checkpoint.FORMAT,
            schedule=schedule.state_dict(),
        ),
    )
    monkeypatch.setattr(
        checkpoint,
        "restore_learning_state",
        lambda value, learner, buffer, schedule, env, reference_supply=None: schedule.load_state_dict(
            value["schedule"]
        ),
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"hdf5_shards": []}')
    robot = tmp_path / "robot.urdf"
    robot.write_text("<robot/>")

    def run(
        name,
        *,
        active=True,
        resume=None,
        training_seconds=10,
        checkpoint_steps=0,
        optimization_schedule="baseline",
    ):
        output = tmp_path / name
        output.mkdir()
        args = SuperMimicConfig(
            manifest=manifest,
            robot_urdf=robot,
            output=output,
            device="cpu",
            compile=False,
            skip_evaluation=True,
            release_phase_cache=False,
            num_envs=2,
            wm_window=1,
            wm_batches=1,
            warmup_steps=1,
            world_only_updates=2,
            utd="1",
            training_hours=training_seconds / 3600 if active else None,
            optimization_schedule=optimization_schedule,
            max_hours=10 / 3600,
            max_updates=10000,
            max_vector_steps=10000,
            checkpoint_minutes=100,
            checkpoint_steps=checkpoint_steps,
            log_steps=1,
            resume=resume,
        )
        clock = TrainingClock(launched=timer(), monotonic=timer)
        with ExitStack() as lifecycle:
            report = _run(
                args, launched=clock.launched, clock=clock, lifecycle=lifecycle
            )
        return report, output / "checkpoint_final.pt"

    return run


def test_active_runner_excludes_startup_and_saving(cpu_runner):
    report, path = cpu_runner("fresh")
    startup = json.loads((path.parent / "startup_progress.json").read_text())
    assert startup["stage"] == "first_collection_complete"
    assert startup["vector_step"] == 1
    assert report["budget_clock"] == "active_training"
    assert report["budget_target_s"] == 10
    assert report["active_training_s"] == 12
    assert report["budget_overrun_s"] == 2
    assert report["clock"]["world_updates"] == 2
    assert report["clock"]["actor_updates"] == 0
    assert report["timing"]["phase_wall_s"]["startup"] == 180
    assert report["training_wall_s"] > report["active_training_s"] + 200
    saved = torch.load(path, weights_only=False)
    assert saved["timing"]["cumulative_training_s"] == 12


def test_active_wall_budget_keeps_common_iteration_checkpoints(cpu_runner):
    report, path = cpu_runner("common", checkpoint_steps=1)
    assert report["active_training_s"] == 12
    assert report["clock"]["vector_steps"] == 3
    assert (path.parent / "checkpoint_step_0000001.pt").exists()
    assert (path.parent / "checkpoint_step_0000002.pt").exists()
    assert (path.parent / "checkpoint_step_0000003.pt").exists()


def test_legacy_wall_budget_is_unchanged(cpu_runner):
    report, _ = cpu_runner("legacy", active=False)
    assert report["clock"]["vector_steps"] == 0
    assert report["active_training_s"] == 0


def test_active_reward_area_uses_training_clock(cpu_runner):
    report, path = cpu_runner("area", training_seconds=12)
    curve = json.loads(
        (path.parent / "training_reward_curve.json").read_text()
    )
    assert curve["columns"][0] == "active_training_s"
    assert curve["summary"]["horizon_seconds"] == 12
    assert curve["summary"]["observed_training_seconds"] == 12
    assert curve["summary"]["clock"] == "active_training"



def test_active_budget_drives_the_standard_learning_rate_curve(cpu_runner, monkeypatch):
    from holomotion.src.algo.supermimic import learning_rate_schedule

    blink = learning_rate_schedule.blink_learning_rate
    calls = []

    def record(progress, budget, initial_rate):
        calls.append((progress, budget))
        return blink(progress, budget, initial_rate)

    monkeypatch.setattr(learning_rate_schedule, "blink_learning_rate", record)
    cpu_runner("timed", optimization_schedule="blink_lr")
    assert calls == [(0.0, 1.0), (0.2, 1.0), (0.7, 1.0)]
