import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def simulation():
    path = (
        Path(__file__).resolve().parents[2]
        / "scripts/simulate_supermimic_walk.py"
    )
    specification = importlib.util.spec_from_file_location(
        "simulate_supermimic_walk", path
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_reference_traces_use_recorded_vectors_and_discard_absent_rows(
    simulation, tmp_path
):
    episode = tmp_path / "episodes/example"
    episode.mkdir(parents=True)
    windows = np.arange(2 * 22 * 36, dtype=float).reshape(2, 22 * 36)
    references = np.ones((2, 1334))
    windows[0] = np.nan
    np.savez(
        episode / "ticks_000000.npz",
        **{
            "controller/walk_window": windows,
            "controller/stand_reference": references,
        },
    )
    actual_windows, actual_references = simulation.reference_traces(tmp_path)
    np.testing.assert_array_equal(
        actual_windows, windows[1:].reshape(1, 22, 36)
    )
    np.testing.assert_array_equal(actual_references, references[1:])


@pytest.mark.parametrize("gait_time_scale", [1.0, 2.0])
def test_simulation_refuses_real_robot_hal_before_building(
    simulation, tmp_path, monkeypatch, gait_time_scale
):
    from holodeploy import rs

    model = b"not an executable model"
    (tmp_path / "policy.onnx").write_bytes(model)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "kind": "supermimic_transformer",
                "model_sha256": hashlib.sha256(model).hexdigest(),
            }
        )
    )
    monkeypatch.setattr(
        rs, "load_profile", lambda path: {"hal": {"kind": "unitree_hg"}}
    )
    monkeypatch.setattr(
        rs,
        "build_system",
        lambda config: pytest.fail("must not construct a robot runtime"),
    )
    with pytest.raises(ValueError, match="Only MuJoCo"):
        simulation.simulate(
            tmp_path, tmp_path / "out", [0.2, 0.0, 0.0], False, gait_time_scale
        )
    assert not (tmp_path / "out").exists()


def test_gait_retiming_preserves_stride_and_source(simulation):
    library = {
        "clips": [
            {"period_s": 1.0, "velocity": [0.6, -0.2], "q": [[0.1, 0.2]]}
        ]
    }
    retimed = simulation.retime_gait(library, 2.0)
    assert library["clips"][0]["period_s"] == 1.0
    assert library["clips"][0]["velocity"] == [0.6, -0.2]
    assert retimed["clips"][0]["period_s"] == 2.0
    assert retimed["clips"][0]["velocity"] == [0.3, -0.1]
    assert retimed["clips"][0]["q"] == library["clips"][0]["q"]
    np.testing.assert_array_equal(
        np.asarray(retimed["clips"][0]["velocity"])
        * retimed["clips"][0]["period_s"],
        np.asarray(library["clips"][0]["velocity"])
        * library["clips"][0]["period_s"],
    )


def test_generic_simulation_refuses_real_robot_hal(
    simulation, tmp_path, monkeypatch
):
    from holodeploy import rs

    monkeypatch.setattr(
        rs,
        "build_system",
        lambda config: pytest.fail("must not construct a robot runtime"),
    )
    with pytest.raises(ValueError, match="Only MuJoCo"):
        simulation.simulate_config(
            {"hal": {"kind": "unitree_hg"}},
            tmp_path / "out",
            [0.0, 0.0, 0.0],
            True,
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("time_scale", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_gait_retiming_rejects_invalid_scale(simulation, tmp_path, time_scale):
    with pytest.raises(ValueError, match="finite and positive"):
        simulation.retime_gait({"clips": []}, time_scale)
    with pytest.raises(ValueError, match="finite and positive"):
        simulation.simulate(
            tmp_path, tmp_path / "out", [0.2, 0.0, 0.0], False, time_scale
        )
    assert not (tmp_path / "out").exists()
