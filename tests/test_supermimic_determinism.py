"""Fixed-step stopping and isolated randomness are numerical contracts."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from holomotion.src.algo.supermimic.config import SuperMimicConfig
from holomotion.src.algo.supermimic.reproducibility import (
    configure,
    isolated_rng,
    iteration_due,
    keep_training,
)


@pytest.fixture
def paths(tmp_path):
    manifest, robot = tmp_path / "manifest.json", tmp_path / "robot.urdf"
    manifest.write_text("{}")
    robot.write_text("<robot/>")
    return dict(
        manifest=manifest, robot_urdf=robot, output=tmp_path / "output"
    )


@pytest.mark.parametrize(
    "changes",
    [
        dict(budget_mode="wall"),
        dict(profile="vibed"),
        dict(physics_backend="isaac_physx"),
        dict(checkpoint_steps=-1),
        dict(evaluate_steps=True),
        dict(policy_snapshot_minutes=1),
    ],
)
def test_deterministic_contract_rejects_unsupported_modes(paths, changes):
    values = dict(paths, deterministic=True, budget_mode="steps")
    values.update(changes)
    with pytest.raises(ValueError):
        SuperMimicConfig.from_mapping(values)


def test_step_budget_does_not_change_with_runtime_speed():
    options = SimpleNamespace(
        max_vector_steps=100,
        max_updates=1000,
        max_hours=0.001,
        budget_mode="steps",
    )
    clock = SimpleNamespace(vector_steps=99, world_updates=40)
    assert keep_training(options, clock, 0)
    assert keep_training(options, clock, 1e9)
    clock.vector_steps = 100
    assert not keep_training(options, clock, 0)
    assert not keep_training(options, clock, 1e9)
    options.budget_mode = "wall"
    clock.vector_steps = 99
    assert keep_training(options, clock, 0)
    assert not keep_training(options, clock, 1e9)


def test_step_maintenance_is_independent_of_wall_time():
    assert not iteration_due(0, 10)
    assert not iteration_due(10, 0)
    assert not iteration_due(19, 10)
    assert iteration_due(20, 10)


@pytest.mark.parametrize("raise_error", [False, True])
def test_evaluation_and_diagnostics_restore_all_random_streams(raise_error):
    random.seed(71)
    np.random.seed(71)
    torch.manual_seed(71)
    expected = (random.random(), np.random.rand(), torch.rand(8))
    random.seed(71)
    np.random.seed(71)
    torch.manual_seed(71)
    try:
        with isolated_rng("cpu"):
            random.random()
            np.random.rand(121)
            torch.rand(279)
            if raise_error:
                raise RuntimeError("failed evaluator")
    except RuntimeError:
        assert raise_error
    actual = (random.random(), np.random.rand(), torch.rand(8))
    assert actual[:2] == expected[:2]
    assert torch.equal(actual[2], expected[2])


def test_strict_cuda_setup_rejects_uncontrolled_existing_context(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(RuntimeError, match="before CUDA"):
        configure(SimpleNamespace(deterministic=True, seed=0))


def test_strict_cuda_setup_rejects_unsupported_workspace(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":0:0")
    with pytest.raises(RuntimeError, match="workspace"):
        configure(SimpleNamespace(deterministic=True, seed=0))


def test_strict_compilation_does_not_time_select_matrix_padding(monkeypatch):
    from torch._inductor import config as inductor_config
    from torch._inductor.fx_passes import pad_mm

    def forbidden_benchmark(*args, **kwargs):
        raise AssertionError("Deterministic padding must not depend on timing")

    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(pad_mm, "get_do_bench", lambda: forbidden_benchmark)
    previous = torch.are_deterministic_algorithms_enabled()
    previous_cudnn = (
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.deterministic,
    )
    try:
        with (
            isolated_rng("cpu"),
            inductor_config.patch(
                shape_padding=False,
                force_shape_pad=False,
                fallback_random=False,
            ),
        ):
            controls = configure(SimpleNamespace(deterministic=True, seed=0))
            # This is the real compiler decision that diverged across cold
            # caches: BF16 [batch,70] @ [70,2048], with reduction70 padded72.
            left = torch.empty(32, 70, dtype=torch.bfloat16)
            right = torch.empty(70, 2048, dtype=torch.bfloat16)
            assert pad_mm._should_pad_bench(
                None, left, right, torch.ops.aten.mm
            )
            assert controls["compiler_controls"]["force_shape_pad"]
    finally:
        torch.use_deterministic_algorithms(previous)
        (
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic,
        ) = previous_cudnn


def test_deterministic_active_wall_budget_is_explicit_and_fresh(paths):
    options = SuperMimicConfig.from_mapping(
        dict(paths, deterministic=True, budget_mode="wall", training_hours=0.5)
    )
    assert options.training_hours == 0.5
    with pytest.raises(ValueError, match="fresh"):
        SuperMimicConfig.from_mapping(
            dict(paths, training_hours=0.5, resume=paths["manifest"])
        )


@pytest.mark.parametrize("hours", [0, -1, float("nan"), float("inf")])
def test_invalid_active_training_duration_is_rejected(paths, hours):
    with pytest.raises(ValueError, match="training_hours"):
        SuperMimicConfig.from_mapping(dict(paths, training_hours=hours))
