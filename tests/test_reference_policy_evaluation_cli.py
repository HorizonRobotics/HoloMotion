import json
import subprocess

import pytest

from holomotion.scripts.evaluation import eval_reference_policy as cli


def test_training_set_submits_both_plants_before_waiting(
    tmp_path, monkeypatch
):
    from holomotion.scripts.evaluation import eval_training_plants as plants

    submitted = []
    output = tmp_path / "results"
    (tmp_path / "legacy.json").write_text(json.dumps({"output": str(output)}))

    class Future:
        def result(self):
            assert submitted == ["humantracker", "motionchallenge"]
            return {"scored": 40}

    class Pool:
        def __init__(self, *, max_workers, mp_context):
            assert max_workers == 2
            assert mp_context.get_start_method() == "spawn"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, worker, payload, robot, plant):
            assert worker is plants.evaluate_plant
            assert payload == tmp_path
            submitted.append(plant)
            return Future()

    monkeypatch.setattr(plants, "ProcessPoolExecutor", Pool)
    cli.main(["training-set", "--payload", str(tmp_path)])
    scores = json.loads((output / "scores.json").read_text())
    assert scores == {plant: {"scored": 40} for plant in submitted}


def test_serial_worker_flags_are_rejected(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(
            ["--worker", "--checkpoint", "old.pt", "--output", str(tmp_path)]
        )


@pytest.mark.parametrize(
    "failure",
    [
        subprocess.TimeoutExpired("worker", 1),
        subprocess.CalledProcessError(1, "worker"),
    ],
)
def test_worker_failure_never_becomes_success(tmp_path, monkeypatch, failure):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    output = tmp_path / "evaluation"

    def run(*args, **kwargs):
        raise failure

    monkeypatch.setattr(cli.subprocess, "run", run)
    with pytest.raises(type(failure)):
        cli.main(["--checkpoint", str(checkpoint), "--output", str(output)])
    assert (
        json.loads((output / "run_status.json").read_text())["completed"]
        is False
    )


def test_existing_results_are_preserved(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    with pytest.raises(SystemExit):
        cli.main(["--checkpoint", str(checkpoint), "--output", str(tmp_path)])
    assert checkpoint.read_bytes() == b"checkpoint"


@pytest.mark.parametrize("native", [True, False])
def test_lafan_dispatch_checks_release_bytes(tmp_path, monkeypatch, native):
    from holomotion.scripts.evaluation import official_benchmarks as official

    manifest = tmp_path / "MotionChallenge-Core/suites/lafan/dataset.json"
    manifest.parent.mkdir(parents=True)
    csv = tmp_path / "g1/motion.csv"
    csv.parent.mkdir()
    csv.write_bytes(b"trajectory")
    manifest.write_text(
        json.dumps(
            {
                "files": [
                    {
                        "path": "g1/motion.csv",
                        "sha256": official.file_sha256(csv),
                    }
                ]
            }
        )
    )
    monkeypatch.setattr(official, "checkout", lambda *args: None)
    calls = []
    monkeypatch.setattr(
        official.subprocess, "run", lambda cmd, **kwargs: calls.append(cmd)
    )
    args = [
        "motionchallenge-lafan",
        "--slots",
        "32",
        "--data",
        str(tmp_path),
        "--source",
        str(tmp_path),
        "--output",
        str(tmp_path / "results"),
    ]
    if native:
        args.extend(
            [
                "--local-ordered-physics",
                "--checkpoint",
                str(tmp_path / "policy.pt"),
            ]
        )
    official.main(args)
    (cmd,) = calls
    assert ("--local-ordered-physics" in cmd) == native
    assert cmd[cmd.index("--dataset") + 1] == "lafan"
    assert cmd[cmd.index("--slots") + 1] == "32"
    csv.write_bytes(b"other retarget")
    with pytest.raises(ValueError, match="checksum mismatch"):
        official.main(args)
    assert len(calls) == 1


def test_trace_identity_catches_trajectory_only_changes(tmp_path):
    from holomotion.scripts.evaluation.mjwarp_repeatability import (
        trace_comparison,
    )

    first, repeat = tmp_path / "first", tmp_path / "repeat"
    first.mkdir()
    repeat.mkdir()
    trace = {"path": "trace-00000.npz", "samples": 128, "sha256": "first"}
    for path in (first, repeat):
        (path / "result.json").write_text(json.dumps({"traces": [trace]}))
    assert trace_comparison(first, repeat)
    for other in (
        [],
        [dict(trace, sha256="different")],
        [dict(trace, samples=127)],
    ):
        (repeat / "result.json").write_text(json.dumps({"traces": other}))
        assert not trace_comparison(first, repeat)


def write_suite_verifications(
    output,
    *,
    repeat=False,
    seed_profile="local_ordered_mjwarp",
    lafan_change=None,
):
    """CPU fixture for single-run verification and optional repeats."""
    for suite, count in (("lafan", 40), ("seed", 129561)):
        directory = output / f"{suite}-ordered"
        (directory / "rollout").mkdir(parents=True)
        (directory / "rollout/verification.json").write_text(
            json.dumps(
                dict(
                    verification="independent_cpu_trace_recomputation_passed",
                    clips=count,
                )
            )
        )
        if repeat:
            report = dict(
                physics_execution=seed_profile
                if suite == "seed"
                else "local_ordered_mjwarp",
                changed_success_motions=[],
                numerically_identical_metrics=True,
                identical_trajectory_bytes=True,
            )
            if suite == "lafan":
                report.update(lafan_change or {})
            (directory / "reproduction.json").write_text(json.dumps(report))


@pytest.mark.parametrize(
    "repeat_rollout,seed_profile",
    [
        (False, "local_ordered_mjwarp"),
        (True, "local_ordered_mjwarp"),
        (True, "upstream_mjwarp"),
    ],
)
def test_dispatches_single_default_and_explicit_repeat_to_three_suites(
    tmp_path, monkeypatch, repeat_rollout, seed_profile
):
    checkpoint = tmp_path / "policy.pt"
    checkpoint.write_bytes(b"policy")
    output = tmp_path / "output"
    calls = []

    def run(cmd, check):
        calls.append(cmd)
        write_suite_verifications(
            output, repeat=repeat_rollout, seed_profile=seed_profile
        )

    monkeypatch.setattr(cli.subprocess, "run", run)
    args = ["--checkpoint", str(checkpoint), "--output", str(output)]
    if repeat_rollout:
        args.append("--repeat-rollout")
    if repeat_rollout and seed_profile != "local_ordered_mjwarp":
        with pytest.raises(ValueError, match="execution profiles differ"):
            cli.main(args)
        assert not json.loads((output / "run_status.json").read_text())[
            "completed"
        ]
        return
    cli.main(args)
    (command,) = calls
    assert command[1].name == "run_official_three.sh"
    assert command[2:4] == [checkpoint, output]
    assert ("--repeat-rollout" in command) == repeat_rollout
    status = json.loads((output / "run_status.json").read_text())
    assert status["suites"] == ["humantracker", "lafan", "seed"]
    expected = (
        {
            suite: f"{suite}-ordered/reproduction.json"
            for suite in ("lafan", "seed")
        }
        if repeat_rollout
        else {}
    )
    assert status["reproduction_reports"] == expected
    if not repeat_rollout:
        assert not list(output.rglob("reproduction.json"))


@pytest.mark.parametrize(
    "change",
    [
        {"changed_success_motions": ["walk.csv"]},
        {"numerically_identical_metrics": False},
        {"identical_trajectory_bytes": False},
    ],
)
def test_explicit_repeat_rejects_unstable_lafan(tmp_path, monkeypatch, change):
    checkpoint = tmp_path / "policy.pt"
    checkpoint.touch()
    output = tmp_path / "out"

    def run(cmd, check):
        assert "--repeat-rollout" in cmd
        write_suite_verifications(output, repeat=True, lafan_change=change)

    monkeypatch.setattr(cli.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="repeatability failed"):
        cli.main(
            [
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(output),
                "--repeat-rollout",
            ]
        )
    assert (
        json.loads((output / "run_status.json").read_text())["completed"]
        is False
    )


@pytest.mark.parametrize(
    "suite,change",
    [
        ("lafan", {"clips": 39}),
        ("seed", {"clips": 129560}),
        ("lafan", {"verification": "not_verified"}),
    ],
)
@pytest.mark.parametrize("repeat_rollout", [False, True])
def test_every_mode_requires_complete_single_rollout_verification(
    tmp_path, monkeypatch, suite, change, repeat_rollout
):
    checkpoint = tmp_path / "policy.pt"
    checkpoint.touch()
    output = tmp_path / "out"

    def run(cmd, check):
        write_suite_verifications(output, repeat=repeat_rollout)
        path = output / f"{suite}-ordered/rollout/verification.json"
        value = json.loads(path.read_text())
        value.update(change)
        path.write_text(json.dumps(value))

    monkeypatch.setattr(cli.subprocess, "run", run)
    args = ["--checkpoint", str(checkpoint), "--output", str(output)]
    if repeat_rollout:
        args.append("--repeat-rollout")
    with pytest.raises(ValueError, match="CPU verification"):
        cli.main(args)
    assert (
        json.loads((output / "run_status.json").read_text())["completed"]
        is False
    )
