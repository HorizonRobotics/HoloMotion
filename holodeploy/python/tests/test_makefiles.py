"""ops/makefiles: the copied top Makefile + the payload's modules dispatch to the deployment scripts; hardware-free."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# Orin deployment Makefiles: Makefile.<brain>-<controller>-<robot> (Makefile.workspace is the repo-checkout template)
MAKEFILES = ["Makefile.operator-holomotion-g1"]
STUB = 'echo "$(basename "$0") $* | brain=${HOLODEPLOY_BRAIN:-} mode=${MODE:-} policy=${POLICY:-}"\n'


def deployment(tmp_path, makefile):
    """<base>/Makefile (copied) + <base>/current = a payload with the real modules and stub scripts."""
    if shutil.which("make") is None:
        pytest.skip("make not installed")
    payload = tmp_path / "payloads/p"
    for d in ("ops/runtime", "ops/brain"):
        (payload / d).mkdir(parents=True)
    shutil.copytree(ROOT / "ops/makefiles", payload / "ops/makefiles")
    (payload / "ops/runtime/orin_jp5_session.sh").write_text(STUB)
    (payload / "ops/brain/holobrain_tmux_orin.sh").write_text(STUB)
    (payload / "VERSION").write_text("v-test\n")
    (tmp_path / "current").symlink_to(payload)
    shutil.copy(payload / "ops/makefiles" / makefile, tmp_path / "Makefile")

    def make(*targets, **env):
        e = {k: v for k, v in os.environ.items() if not k.startswith(("HOLODEPLOY_", "HOLOBRAIN_", "MAKE"))}
        e.pop("MODE", None)
        e.pop("POLICY", None)
        return subprocess.run(["make", "-s", "--no-print-directory", *targets], cwd=tmp_path, env={**e, **env},
                              capture_output=True, text=True, timeout=30)  # fmt: skip

    return make


@pytest.mark.parametrize("makefile", MAKEFILES)
def test_every_deployment_makefile_has_help_version_and_the_session(tmp_path, makefile):
    make = deployment(tmp_path, makefile)
    r = make()
    assert r.returncode == 0 and "make run" in r.stdout, r.stderr
    assert "record" not in r.stdout
    assert "v-test" in make("version").stdout
    for action in ("run", "stop", "status"):
        r = make(action)
        assert r.returncode == 0 and f"orin_jp5_session.sh {action} |" in r.stdout, (action, r.stdout, r.stderr)


def test_operator_makefile_is_the_vr_session(tmp_path):
    make = deployment(tmp_path, "Makefile.operator-holomotion-g1")
    assert "orin_jp5_session.sh record | brain= mode=run policy=holomotion" in make("record").stdout
    assert make("thor-status").returncode != 0


def test_missing_payload_modules_fail_clearly(tmp_path):
    shutil.copy(ROOT / "ops/makefiles/Makefile.operator-holomotion-g1", tmp_path / "Makefile")
    r = subprocess.run(["make", "-s"], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert r.returncode != 0 and "no ops/makefiles" in r.stderr


def test_workspace_makefile_lists_the_checkout_workflows(tmp_path):
    if shutil.which("make") is None:
        pytest.skip("make not installed")
    shutil.copy(ROOT / "ops/makefiles/Makefile.workspace", tmp_path / "Makefile")
    r = subprocess.run(["make", "-s", "--no-print-directory", "help"], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert "record" not in r.stdout
    for target in ("setup", "test", "sync", "build", "run", "rust-py", "orin-sync"):
        assert f"  {target} " in r.stdout, (target, r.stdout)
