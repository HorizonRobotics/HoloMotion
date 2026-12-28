"""Hardware-free regression checks for HoloMotion v2.1 Flow-BFM integration."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
from holodeploy.core.config import expand_env, load_yaml

from holodeploy import cli

ROOT = Path(__file__).resolve().parents[2]


def test_v21_controller_and_sim_profiles_have_clean_contracts():
    sim = expand_env(load_yaml(ROOT / "configs/profiles/sim_holomotion_v21.yaml"))
    assert sim["robot"]["name"] == "unitree_g1_29dof"
    assert not sim["robot"].get("payloads")
    assert sim["controller"]["kind"] == "holomotion_v21_flow"
    assert sim["controller"]["control_hz"] == 50
    assert sim["controller"]["reference_fps"] == 50
    assert sim["controller"]["command_mode"] == "WholeBody-14"
    assert sim["controller"]["include_reference_height"] is False
    assert sim["controller"]["noise_mode"] == "fixed"
    assert sim["runtime"]["hold_prepare_s"] == 3.0
    assert sim["guard"]["hold_torque_continuity"] is True

    op = expand_env(load_yaml(ROOT / "configs/profiles/sim_holomotion_v21_operator.yaml"))
    assert op["hal"]["kind"] == "mujoco"
    assert op["controller"]["kind"] == "holomotion_v21_flow"
    assert op["controller"]["require_pinned_sha256"] is True
    assert op["sources"]["clip"] is None
    assert op["sources"]["operator"]["kind"] == "operator_xr"
    assert op["sources"]["operator"]["mode"] == "holomotion"
    assert op["sources"]["script"]["steps"] == [{"t": 0.2, "events": ["standup"]}]


@pytest.mark.parametrize(
    ("profile_name", "shadow", "has_operator"),
    [
        ("real_g1_holomotion_v21_clip.yaml", False, False),
        ("real_g1_holomotion_v21_shadow.yaml", True, False),
        ("real_g1_holomotion_v21_operator.yaml", False, True),
        ("real_g1_holomotion_v21_operator_shadow.yaml", True, True),
        ("orin_jp5_holomotion_v21_operator.yaml", False, True),
    ],
)
def test_v21_real_and_shadow_profiles_preserve_safety_gates(profile_name, shadow, has_operator):
    cfg = expand_env(load_yaml(ROOT / "configs/profiles" / profile_name))
    assert cfg["robot"]["name"] == "unitree_g1_29dof"
    assert cfg["hal"]["kind"] == "unitree_hg"
    assert bool(cfg["hal"].get("shadow", False)) is shadow
    assert cfg["guard"]["mode"] == "process"
    assert cfg["guard"]["hold_gains"] == "stand"
    assert cfg["controller"]["kind"] == "holomotion_v21_flow"
    assert cfg["controller"]["providers"] == "tensorrt"
    assert cfg["controller"]["require_pinned_sha256"] is True
    assert cfg["controller"]["allow_cpu_fallback"] is False
    if has_operator:
        assert cfg["sources"]["operator"]["kind"] == "operator_xr"
        assert cfg["sources"]["operator"]["mode"] == "holomotion"
    if not shadow:
        assert "joystick" not in cfg["controller"]
        assert cfg["controller"]["stand_walk"]["library"] == "assets/gaits/holomotion_stand_walk_v21.yaml"
        assert cfg["sources"]["remote"]["bindings"]["L2+R2"] == "estop"


@pytest.mark.parametrize("command", ["validate", "preflight", "model-check"])
def test_v21_checks_route_to_native(monkeypatch, command):
    captured = []
    monkeypatch.setattr(cli, "_native_check", lambda args: captured.append(args) or 0)
    profile = str(ROOT / "configs/profiles/sim_holomotion_v21.yaml")
    assert cli.main([command, profile]) == 0
    assert captured[0][:2] == [command, profile]


def test_jp5_validation_supports_v21_overrides(tmp_path):
    binary = tmp_path / "bin/holodeploy-rs"
    binary.parent.mkdir()
    binary.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
    binary.chmod(0o755)
    env = {
        **os.environ,
        "HOLODEPLOY_ROOT": str(tmp_path),
        "HOLODEPLOY_CONTROLLER_CONFIG": "configs/controllers/holomotion_v21.yaml",
        "HOLODEPLOY_SHADOW_PROFILE": "configs/profiles/real_g1_holomotion_v21_shadow.yaml",
    }
    mc = subprocess.run(
        ["bash", str(ROOT / "ops/runtime/orin_jp5_checks.sh"), "model-check"],
        env=env,
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert mc.returncode == 0, mc.stderr
    assert mc.stdout.splitlines() == [
        "model-check",
        "configs/controllers/holomotion_v21.yaml",
        "--robot",
        "robots/unitree_g1.yaml",
        "--print-sha",
    ]
    pf = subprocess.run(
        ["bash", str(ROOT / "ops/runtime/orin_jp5_checks.sh"), "preflight"],
        env=env,
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert pf.returncode == 0, pf.stderr
    assert pf.stdout.splitlines() == [
        "preflight",
        "configs/profiles/real_g1_holomotion_v21_shadow.yaml",
    ]


def test_clip_launcher_accepts_v21_and_preserves_preflight_order(tmp_path):
    release = tmp_path / "release"
    (release / "configs").mkdir(parents=True)
    (release / "bin").mkdir()
    policy = release / "bin/holodeploy-rs"
    policy.write_text("#!/bin/sh\nexit 0\n")
    policy.chmod(0o755)
    auth = release / "ops/scripts/authorize.sh"
    auth.parent.mkdir(parents=True)
    auth.write_text('#!/bin/sh\n[ -s "$TRACE" ] || exit 9\nexit 0\n')
    auth.chmod(0o755)
    identity = release / "ops/runtime/orin_jp5_container_identity.py"
    identity.parent.mkdir(parents=True)
    identity.write_text((ROOT / "ops/runtime/orin_jp5_container_identity.py").read_text())
    fake = tmp_path / "fake-bin"
    fake.mkdir()
    docker = fake / "docker"
    docker.write_text(
        "#!/usr/bin/python3\n"
        "import json, os, sys\n"
        "if '/opt/venv/bin/python' in sys.argv:\n"
        "    print(json.dumps({'passwd': 'root:x:0:0::/root:/bin/sh\\n', 'group': 'root:x:0:\\n'}))\n"
        "    sys.exit(0)\n"
        "with open(os.environ['TRACE'], 'a') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    docker.chmod(0o755)
    getent = fake / "getent"
    getent.write_text('#!/bin/sh\necho "$2:x:1000:"\n')
    getent.chmod(0o755)
    trace = tmp_path / "trace.jsonl"
    env = {
        **os.environ,
        "HOLODEPLOY_RELEASE_ROOT": str(release),
        "HOLODEPLOY_BASE": str(tmp_path / "site"),
        "TRACE": str(trace),
        "PATH": f"{fake}:{os.environ['PATH']}",
    }
    res = subprocess.run(
        [
            "bash",
            str(ROOT / "ops/runtime/orin_jp5_clip_models.sh"),
            "v21",
            "prepare-control",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    calls = [json.loads(line) for line in trace.read_text().splitlines()]
    assert len(calls) == 2
    assert "configs/profiles/real_g1_holomotion_v21_clip.yaml" in calls[0]
    assert "--skip-dds" in calls[0]
    assert "prepare-control" in calls[1]
    assert "configs/profiles/real_g1_holomotion_v21_clip.yaml" in calls[1]
