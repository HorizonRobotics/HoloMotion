"""Runtime entry selection and argument forwarding without running hardware."""
import argparse

import pytest

from holodeploy import cli


def args(**kw):
    values = dict(profile="profile.yaml", set=[], duration=None, confirm_real=False, backend="rust")
    values.update(kw)
    return argparse.Namespace(**values)


def test_run_defaults_to_rust(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "_profile", lambda a: {"hal": {"kind": "null"}, "robot": {}})
    monkeypatch.setattr(cli, "_run_rust", lambda a, c: seen.append(a.backend) or 0)
    assert cli.main(["run", "profile.yaml"]) == 0
    assert seen == ["rust"]


def test_native_forwards_overrides_duration_and_confirmation(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "_native_runtime", lambda: "/installed/holodeploy-rs")
    monkeypatch.setattr(cli.os, "execv", lambda binary, argv: calls.append((binary, argv)))
    a = args(set=["controller.kind=hold", "hal.kind=null"], duration=1.5, confirm_real=True)
    assert cli._run_rust(a, {"hal": {"kind": "null"}}) == 0
    assert calls == [("/installed/holodeploy-rs", ["/installed/holodeploy-rs", "run", "profile.yaml",
        "--set", "controller.kind=hold", "--set", "hal.kind=null",
        "--duration", "1.5", "--confirm-real"])]


def test_real_confirmation_gate_precedes_native_exec(monkeypatch):
    monkeypatch.setattr(cli, "_profile", lambda a: {"robot": {}, "hal": {
        "kind": "unitree_hg", "network_interface": "eth0"}})
    monkeypatch.setattr(cli, "_run_rust", lambda *a: pytest.fail("must refuse before runtime"))
    assert cli.cmd_run(args()) == 2


def test_python_reference_refuses_real_hardware_even_when_confirmed(monkeypatch):
    monkeypatch.setattr(cli, "_profile", lambda a: {"robot": {}, "hal": {
        "kind": "unitree_hg", "network_interface": "eth0"}})
    assert cli.cmd_run(args(backend="python", confirm_real=True)) == 2


def test_explicit_native_path_is_respected(monkeypatch, tmp_path):
    binary = tmp_path / "runtime"
    binary.write_text("#!/bin/sh\\nexit 0\\n")
    binary.chmod(0o755)
    monkeypatch.setenv("HOLODEPLOY_RS_BIN", str(binary))
    assert cli._native_runtime() == str(binary)


def test_missing_rust_does_not_fall_back_to_python(monkeypatch):
    import holodeploy.rs as hdrs
    monkeypatch.setattr(cli, "_native_runtime", lambda: None)
    monkeypatch.setattr(hdrs, "backend_available", lambda: False)
    monkeypatch.setattr(hdrs, "backend_error", lambda: "missing extension")
    assert cli._run_rust(args(), {"hal": {"kind": "null"}}) == 2
