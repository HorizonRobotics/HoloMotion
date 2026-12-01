"""Hardware-free regression checks for the body-only v2 migration."""

import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest

from holodeploy import cli

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("version", ["v141", "v2"])
def test_official_model_sim_profiles_have_no_backpack(version):
    from holodeploy.core.config import expand_env, load_yaml

    config = expand_env(load_yaml(ROOT / f"configs/profiles/sim_holomotion_{version}.yaml"))
    assert config["robot"]["name"] == "unitree_g1_29dof"
    assert not config["robot"].get("payloads")
    if version == "v2":
        assert config["runtime"]["hold_prepare_s"] == 3.0
        assert config["guard"]["hold_torque_continuity"] is True
    else:
        assert config["runtime"].get("hold_prepare_s", 0.0) == 0.0
        assert not config["guard"].get("hold_torque_continuity", False)


def test_v2_operator_sim_uses_live_input_without_auto_activation():
    from holodeploy.core.config import expand_env, load_yaml

    config = expand_env(load_yaml(ROOT / "configs/profiles/sim_holomotion_v2_operator.yaml"))
    assert config["hal"]["kind"] == "mujoco"
    assert config["robot"]["name"] == "unitree_g1_29dof"
    assert not config["robot"].get("payloads")
    assert config["controller"]["kind"] == "holomotion_link"
    assert config["controller"]["require_pinned_sha256"] is True
    assert config["guard"]["hold_torque_continuity"] is True
    assert config["runtime"]["hold_prepare_s"] == 3.0
    assert config["runtime"]["pace_lockstep"] is True
    assert config["runtime"]["auto_record_on_activate"] is True
    assert config["sources"]["clip"] is None
    assert not config["sources"].get("remote")
    assert config["sources"]["operator"]["kind"] == "operator_xr"
    assert config["sources"]["operator"]["mode"] == "holomotion"
    assert config["sources"]["operator"]["blueprint"]["collection"] == "off"
    assert config["sources"]["script"]["steps"] == [{"t": 0.2, "events": ["standup"]}]
    assert config["arbiter"]["human_priority"] == ["operator", "script"]


@pytest.fixture
def session(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("body_session", ROOT / "ops/orin_jp5_session.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", ROOT)
    monkeypatch.setattr(module, "BASE", tmp_path)
    monkeypatch.setattr(module, "SITE", tmp_path / "site")
    monkeypatch.setattr(module, "deployment_plan", lambda *_: {"test": "no hardware"})
    for name in ("HOLODEPLOY_BRAIN", "HOLODEPLOY_HAND", "HOLODEPLOY_COLLECT"):
        monkeypatch.delenv(name, raising=False)
    return module


@pytest.mark.parametrize("mode", ["run", "record"])
def test_body_only_materialization(session, mode):
    env, errors = session.materialize(mode)
    assert not errors
    assert env["HOLODEPLOY_HAND"] == env["HOLODEPLOY_COLLECT"] == "off"
    assert env["HOLODEPLOY_HAND_ARM"] == "false"
    body = json.loads((session.SITE / "body.json").read_text())
    assert body["defaults"] == [str(ROOT / "configs/profiles/orin_jp5_holomotion_v2_operator.yaml")]
    assert body["recording"]["enabled"] == (mode == "record")
    assert body["sources"]["operator"]["session"]["video_feeds"] == []
    assert body["sources"]["operator"]["blueprint"]["collection"] == "off"
    assert not (session.SITE / "hand.json").exists()
    assert not (session.SITE / "collect.json").exists()


def test_utc_audit_does_not_block_single_host_body_control(session):
    session.SITE.mkdir()
    marker = session.SITE / "clock-blocked.json"
    marker.write_text('{"ok": false, "offset_s": -769}')
    _, errors = session.materialize()
    assert not errors
    assert json.loads(marker.read_text())["offset_s"] == -769


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("HOLODEPLOY_BRAIN", "replay"),
        ("HOLODEPLOY_BRAIN", "vla"),
        ("HOLODEPLOY_BRAIN", "holobrain"),
        ("HOLODEPLOY_BRAIN", "calib"),
        ("HOLODEPLOY_HAND", "on"),
        ("HOLODEPLOY_COLLECT", "on"),
    ],
)
def test_removed_services_refused_before_plan(session, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    monkeypatch.setattr(session, "deployment_plan", lambda *_: pytest.fail("plan must not run"))
    with pytest.raises(ValueError, match="removed"):
        session.materialize()
    assert not session.SITE.exists()


@pytest.mark.parametrize("action", ["prepare", "run", "record"])
def test_failed_preparation_never_authorizes_or_executes(session, monkeypatch, action):
    monkeypatch.setattr(session.sys, "argv", ["session", action])
    monkeypatch.setattr(session, "preparation", lambda *_: ({}, ["blocked"]))
    monkeypatch.setattr(
        session, "call", lambda *_args, **_kwargs: pytest.fail("no subprocess allowed")
    )
    monkeypatch.setattr(session.os, "execve", lambda *_: pytest.fail("no runtime allowed"))
    assert session.main() == 2


def test_prepare_is_read_only(session, monkeypatch):
    calls = []
    monkeypatch.setattr(session.sys, "argv", ["session", "prepare"])
    monkeypatch.setattr(
        session, "preparation", lambda *_: ({"HOLODEPLOY_BODY_PROFILE": "body.json"}, [])
    )
    monkeypatch.setattr(session, "call", lambda args, **_: calls.append([str(arg) for arg in args]))
    monkeypatch.setattr(session.os, "execve", lambda *_: pytest.fail("no runtime allowed"))
    assert session.main() == 0
    assert any("preflight" in args for args in calls)
    assert not any(
        "body" in args or "--confirm-real" in args or any("authorize.sh" in arg for arg in args)
        for args in calls
    )


def test_authorization_failure_never_releases_motion_control(session, monkeypatch):
    monkeypatch.setattr(session.sys, "argv", ["session", "run"])
    monkeypatch.setattr(
        session, "preparation", lambda *_: ({"HOLODEPLOY_BODY_PROFILE": "body.json"}, [])
    )
    calls = []

    def call(args, **_kwargs):
        calls.append([str(arg) for arg in args])
        if any("authorize.sh" in str(arg) for arg in args):
            raise subprocess.CalledProcessError(4, args)

    monkeypatch.setattr(session, "call", call)
    monkeypatch.setattr(session.os, "execve", lambda *_: pytest.fail("no runtime allowed"))
    with pytest.raises(subprocess.CalledProcessError):
        session.main()
    assert len(calls) == 3
    assert "authorize.sh" in calls[-1][1]


@pytest.mark.parametrize("command", ["validate", "preflight", "model-check"])
def test_v2_checks_route_to_native(monkeypatch, command):
    captured = []
    monkeypatch.setattr(cli, "_native_check", lambda args: captured.append(args) or 0)
    profile = str(ROOT / "configs/profiles/sim_holomotion_v2.yaml")
    assert cli.main([command, profile]) == 0
    assert captured[0][:2] == [command, profile]


def test_missing_native_fails_closed(monkeypatch):
    monkeypatch.setattr(cli, "_native_runtime", lambda: None)
    assert cli._native_check(["validate", "unused"]) == 2


def test_legacy_replay_has_clear_error(capsys):
    assert cli.main(["replay", "old.mcap", "--info"]) == 2
    assert "removed" in capsys.readouterr().out


def test_build_and_sync_defaults_no_removed_packages():
    workspace = (ROOT / "ops/makefiles/Makefile.workspace").read_text()
    cross = (ROOT / "ops/build/orin_jp5_cross.sh").read_text()
    for package in ("hd-hand", "hd-collect", "hd-video", "hd-sonic"):
        assert f"-p {package}" not in workspace + cross
    assert "PROFILE ?= configs/profiles/sim_holomotion_v2.yaml" in workspace
    assert (
        'MODELS="${HOLODEPLOY_MODELS:-models/model_10500.onnx}"'
        in (ROOT / "ops/runtime/sync_payload.sh").read_text()
    )


@pytest.mark.parametrize("action", ["camera-test", "hand-test", "replay", "calib", "brain"])
def test_removed_actions_rejected_before_container_start(tmp_path, action):
    result = subprocess.run(
        ["bash", str(ROOT / "ops/runtime/orin_jp5_session.sh"), action],
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 2
    assert "unsupported body-only" in result.stderr
    assert not list(tmp_path.iterdir())


def test_sim_session_never_auto_confirms_real():
    script = (ROOT / "ops/scripts/session.sh").read_text()
    assert "--confirm-real" not in script
    assert "kind not in ('mujoco', 'null')" in script
    assert "gear_sonic" not in script


@pytest.mark.parametrize("script", ["orin_jp5_checks.sh", "orin_jp5_container.sh"])
def test_legacy_golden_check_is_not_a_v2_pass(tmp_path, script):
    result = subprocess.run(
        ["bash", str(ROOT / "ops/runtime" / script), "compare"],
        cwd=tmp_path, text=True, capture_output=True,
    )
    assert result.returncode == 2
    assert "v2 TensorRT golden comparison is not implemented" in result.stderr


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("model-check", ["model-check", "configs/controllers/holomotion_v2.yaml",
                         "--robot", "robots/unitree_g1.yaml", "--print-sha"]),
        ("profile-info", ["profile-info", "configs/profiles/real_g1_holomotion_v2_shadow.yaml"]),
        ("preflight", ["preflight", "configs/profiles/real_g1_holomotion_v2_shadow.yaml"]),
    ],
)
def test_jp5_validation_uses_v2_with_fake_runtime(tmp_path, action, expected):
    binary = tmp_path / "bin/holodeploy-rs"
    binary.parent.mkdir()
    binary.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
    binary.chmod(0o755)
    result = subprocess.run(
        ["bash", str(ROOT / "ops/runtime/orin_jp5_checks.sh"), action],
        env={**os.environ, "HOLODEPLOY_ROOT": str(tmp_path)},
        cwd=tmp_path, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == expected
