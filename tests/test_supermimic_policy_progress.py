import json
from types import SimpleNamespace

import pytest
import torch

from holomotion.scripts.training.holomotion_1_5_runner import build_parser
from holomotion.src.algo.supermimic.config import SuperMimicConfig
from holomotion.src.algo.supermimic.policy_progress import (
    PolicyProgressSnapshots,
)


class Clock:
    now = 7.0

    def __call__(self):
        return self.now


def recorder(tmp_path, interval=3, budget=1800):
    clock = Clock()
    policy = torch.nn.Linear(2, 1)
    schedule = SimpleNamespace(
        state_dict=lambda: dict(
            vector_steps=1, world_updates=0, actor_updates=0
        )
    )
    return (
        PolicyProgressSnapshots(
            tmp_path, policy, {}, schedule, clock, interval, budget
        ),
        clock,
        policy,
    )


def test_eleven_real_snapshots_with_immutable_policy_and_no_rng_draw(tmp_path):
    r, c, p = recorder(tmp_path)
    rng = torch.random.get_rng_state().clone()
    r.initial()
    c.now = 179.999
    r.due()
    assert len(r.records) == 1
    for target in range(180, 1800, 180):
        c.now = float(target) + 0.25
        with torch.no_grad():
            p.weight.add_(1)
        r.due()
    c.now = 1800.2
    r.due()
    r.final()
    assert [x["target_seconds"] for x in r.records] == list(
        range(0, 1801, 180)
    )
    assert len(r.records) == 11
    assert torch.equal(rng, torch.random.get_rng_state())
    a = torch.load(tmp_path / r.records[0]["path"], weights_only=False)
    b = torch.load(tmp_path / r.records[-1]["path"], weights_only=False)
    assert not torch.equal(a["pi"]["weight"], b["pi"]["weight"])
    assert a["purpose"] == "policy_progress_only" and not a["resume_supported"]
    assert not ({"replay", "opt_pi", "opt_wm", "wm", "critic"} & a.keys())
    assert json.loads((tmp_path / "policy_progress/index.json").read_text())[
        "finished"
    ]


def test_late_boundary_keeps_actual_capture_time_not_target_time(tmp_path):
    r, c, _ = recorder(tmp_path)
    r.initial()
    c.now = 400
    r.due()
    assert [x["target_seconds"] for x in r.records] == [0, 180, 360]
    assert [x["training_wall_s"] for x in r.records] == [7, 400, 400]
    c.now = 500
    r.final()
    assert r.records[-1]["target_seconds"] == 1800
    assert len(r.records) == 4  # final never fills unavailable future stages


def test_non_divisible_budget_and_duplicate_final(tmp_path):
    r, c, _ = recorder(tmp_path, interval=3, budget=500)
    r.initial()
    c.now = 500
    r.due()
    r.final()
    assert [x["target_seconds"] for x in r.records] == [0, 180, 360, 500]
    with pytest.raises(RuntimeError):
        r.final()


def test_config_defaultoff_validation_and_cli(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    urdf = tmp_path / "robot.urdf"
    urdf.write_text("robot")
    base = dict(manifest=manifest, robot_urdf=urdf, output=tmp_path / "output")
    assert SuperMimicConfig.from_mapping(base).policy_snapshot_minutes == 0
    assert (
        SuperMimicConfig.from_mapping(
            dict(base, policy_snapshot_minutes=3)
        ).policy_snapshot_minutes
        == 3
    )
    with pytest.raises(ValueError):
        SuperMimicConfig.from_mapping(dict(base, policy_snapshot_minutes=-1))
    with pytest.raises(ValueError):
        SuperMimicConfig.from_mapping(
            dict(base, policy_snapshot_minutes=3, resume="resume.pt")
        )
    p = build_parser().parse_args(
        [
            "--manifest",
            "a",
            "--robot-urdf",
            "b",
            "--output",
            "c",
            "--policy-snapshot-minutes",
            "3",
        ]
    )
    assert p.policy_snapshot_minutes == 3


def test_save_cost_uses_training_clock(tmp_path, monkeypatch):
    r, c, _ = recorder(tmp_path)
    original = torch.save

    def save(bundle, path):
        original(bundle, path)
        c.now += 0.25

    monkeypatch.setattr(torch, "save", save)
    r.initial()
    assert r.records[0]["training_wall_s"] == 7
    assert r.records[0]["save_seconds"] == 0.25
    assert c.now == 7.25


def test_active_snapshot_waits_for_completed_iteration_and_excludes_save(
    tmp_path, monkeypatch
):
    from holomotion.src.algo.supermimic.schedule import (
        ScheduleConfig,
        UpdateSchedule,
    )
    from holomotion.src.algo.supermimic.training_clock import TrainingClock
    from holomotion.src.utils.artifacts import fingerprint

    wall = Clock()
    clock = TrainingClock(monotonic=wall)
    clock.configure(max_hours=1)
    policy = torch.nn.Linear(2, 1)
    policy.register_buffer("normalizer", torch.ones(2))
    schedule = UpdateSchedule(
        ScheduleConfig(2, 2, 2, 2, 2, 1, warmup_vector_steps=0)
    )
    snapshots = PolicyProgressSnapshots(
        tmp_path,
        policy,
        {},
        schedule,
        wall,
        interval_minutes=15,
        budget_seconds=None,
        active_clock=clock.training_seconds,
    )
    original = torch.save

    def save(bundle, path):
        original(bundle, path)
        wall.now += 10

    monkeypatch.setattr(torch, "save", save)
    rng = torch.random.get_rng_state()
    with clock.phase("policy_snapshot"):
        snapshots.initial()
    with clock.phase("checkpoint"):
        wall.now += 30
    clock.set_phase("training")

    def finish_iteration():
        world, actor = schedule.advance()
        for _ in range(world):
            schedule.complete_world()
        for _ in range(actor):
            schedule.complete_actor()
        with clock.phase("policy_snapshot"):
            snapshots.due()

    wall.now += 899
    clock.compile_start()
    wall.now += 100
    clock.compile_end()
    finish_iteration()
    assert len(snapshots.records) == 1
    assert clock.training_seconds() == 899
    wall.now += 2
    policy.normalizer.add_(1)
    finish_iteration()
    assert clock.training_seconds() == 901
    periodic = snapshots.records[-1]
    assert periodic["target_seconds"] == 900
    assert periodic["active_training_s"] == 901
    assert periodic["late_by_seconds"] == 1
    assert periodic["save_seconds"] == 10
    assert periodic["vector_steps"] == 2
    assert periodic["actor_updates"] == schedule.actor_updates
    assert periodic["world_updates"] == schedule.world_updates
    path = tmp_path / periodic["path"]
    assert periodic["sha256"] == fingerprint(path)
    bundle = torch.load(path, weights_only=False)
    assert bundle["active_training_s"] == 901
    assert bundle["schedule"] == schedule.state_dict()
    assert torch.equal(bundle["pi"]["normalizer"], policy.normalizer)

    with clock.phase("policy_snapshot"):
        snapshots.final()
    final = snapshots.records[-1]
    assert (
        final["target_seconds"] is None and final["active_training_s"] == 901
    )
    index = json.loads((tmp_path / "policy_progress/index.json").read_text())
    assert index["finished"] and index["clock"] == "active_training"
    assert index["budget_seconds"] is None
    assert clock.report()["phase_wall_s"]["policy_snapshot"] == 30
    assert torch.equal(rng, torch.random.get_rng_state())


def test_active_snapshot_cli_and_two_stage_recipe(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    urdf = tmp_path / "robot.urdf"
    urdf.write_text("robot")
    base = dict(manifest=manifest, robot_urdf=urdf, output=tmp_path / "output")
    assert (
        SuperMimicConfig.from_mapping(base).policy_snapshot_active_minutes == 0
    )
    parser = build_parser()
    argv = [
        item
        for name, value in base.items()
        for item in ("--" + name.replace("_", "-"), str(value))
    ]
    config = SuperMimicConfig.from_mapping(
        vars(
            parser.parse_args(
                argv
                + [
                    "--actor",
                    "shared_transformer",
                    "--deterministic",
                    "--budget-mode",
                    "steps",
                    "--shared-stage-steps",
                    "15000",
                    "--routed-stage-steps",
                    "5000",
                    "--max-vector-steps",
                    "20000",
                    "--policy-snapshot-active-minutes",
                    "15",
                    "--checkpoint-steps",
                    "5000",
                ]
            )
        )
    )
    assert config.policy_snapshot_active_minutes == 15
    assert config.policy_snapshot_minutes == 0
    assert config.checkpoint_steps == 5000
    with pytest.raises(ValueError, match="deterministic fixed-step"):
        SuperMimicConfig.from_mapping(
            dict(base, policy_snapshot_active_minutes=15)
        )
    with pytest.raises(ValueError, match="finite and nonnegative"):
        SuperMimicConfig.from_mapping(
            dict(base, policy_snapshot_active_minutes=-1)
        )
    resume = tmp_path / "checkpoint.pt"
    resume.touch()
    with pytest.raises(ValueError, match="cannot be combined with resume"):
        SuperMimicConfig.from_mapping({**vars(config), "resume": resume})
    with pytest.raises(ValueError, match="deterministic fixed-step"):
        SuperMimicConfig.from_mapping({**vars(config), "preflight_only": True})
    with pytest.raises(ValueError, match="only one policy snapshot clock"):
        SuperMimicConfig.from_mapping(
            {**vars(config), "policy_snapshot_minutes": 15}
        )


def test_active_policy_snapshot_includes_ema_at_same_clock(tmp_path):
    from holomotion.src.algo.supermimic.policy_ema import PolicyEMA

    raw = torch.nn.Linear(2, 1)
    raw.register_buffer("normalizer", torch.ones(2))
    raw.bias.requires_grad_(False)
    opt = torch.optim.Adam([raw.weight])
    ema = PolicyEMA(raw, opt, 0.75)
    wall, active = Clock(), Clock()
    active.now = 0
    schedule = SimpleNamespace(
        state_dict=lambda: dict(
            vector_steps=1, world_updates=1, actor_updates=1
        )
    )
    snapshots = PolicyProgressSnapshots(
        tmp_path,
        raw,
        {},
        schedule,
        wall,
        interval_minutes=1,
        budget_seconds=None,
        active_clock=active,
        ema_parameters=lambda: ema.shadow,
    )
    snapshots.initial()
    raw(torch.ones(1, 2)).sum().backward()
    opt.step()
    raw.normalizer.fill_(2)
    active.now = 60
    snapshots.due()
    bundle = torch.load(
        tmp_path / snapshots.records[-1]["path"], weights_only=False
    )
    assert bundle["active_training_s"] == 60
    assert bundle["schedule"] == schedule.state_dict()
    assert torch.equal(bundle["pi"]["weight"], raw.weight)
    assert torch.equal(bundle["pi_ema"]["weight"], ema.shadow["weight"])
    assert not torch.equal(bundle["pi"]["weight"], bundle["pi_ema"]["weight"])
    for name in ("bias", "normalizer"):
        assert torch.equal(bundle["pi_ema"][name], raw.state_dict()[name])
        assert (
            bundle["pi"][name].data_ptr() == bundle["pi_ema"][name].data_ptr()
        )
