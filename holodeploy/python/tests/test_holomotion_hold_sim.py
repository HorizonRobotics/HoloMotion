import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from holodeploy.core.config import expand_env, load_yaml

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    os.environ.get("HOLODEPLOY_RUN_MODEL_SIM") != "1",
    reason="set HOLODEPLOY_RUN_MODEL_SIM=1 with model weights and a rebuilt Rust binding",
)


@pytest.mark.parametrize("version", ["v141", "v2"])
@pytest.mark.parametrize("hold_at", [4.5, 6.5])
def test_active_to_hold_stays_upright(tmp_path, version, hold_at):
    config = expand_env(load_yaml(ROOT / f"configs/profiles/sim_holomotion_{version}.yaml"))
    assert config["robot"]["name"] == "unitree_g1_29dof"
    assert not config["robot"].get("payloads")
    assert (ROOT / config["controller"]["model"]).is_file()
    config["controller"]["require_pinned_sha256"] = True
    config["controller"]["providers"] = "cpu"
    config["hal"] = {"kind": "mujoco", "realtime": False, "viewer": False}
    config["guard"]["hold_gains"] = "stand"
    config["sources"]["script"]["steps"] = [
        {"t": 0.2, "events": ["standup"]},
        {"t": 3.5, "events": ["activate", "episode_start"]},
        {"t": hold_at, "events": ["hold"]},
    ]
    config["recording"] = {
        "enabled": True,
        "root": str(tmp_path / "episodes"),
        "task": f"hold-{version}-{hold_at}",
    }
    profile = tmp_path / "profile.yaml"
    profile.write_text(yaml.safe_dump(config), encoding="utf-8")
    completed = subprocess.run(
        [
            str(ROOT / ".venv/bin/holodeploy"),
            "run",
            str(profile),
            "--backend",
            "rust",
            "--duration",
            "15",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "last_fault=None" in completed.stdout
    heights = []
    modes = []
    for path in sorted((tmp_path / "episodes").glob("*/ticks_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            heights.append(data["state/base_pos"][:, 2])
            modes.append(data["fsm"])
    assert heights, completed.stdout
    height = np.concatenate(heights)
    mode = np.concatenate(modes)
    assert np.isfinite(height).all()
    assert height.min() > 0.65
    assert set(mode) == {2, 3, 4}
    assert mode[-1] == 3
