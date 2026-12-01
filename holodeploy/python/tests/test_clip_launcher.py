"""Exercise control-preparation ordering with fake Docker; never access a robot."""
import json
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "ops/runtime/orin_jp5_clip_models.sh"


@pytest.fixture
def launch(tmp_path):
    release = tmp_path / "release"
    (release / "configs").mkdir(parents=True)
    (release / "bin").mkdir()
    policy = release / "bin/holodeploy-rs"
    policy.write_text("#!/bin/sh\nexit 0\n")
    policy.chmod(0o755)
    auth = release / "ops/scripts/authorize.sh"
    auth.parent.mkdir(parents=True)
    auth.write_text((ROOT / "ops/scripts/authorize.sh").read_text())
    auth.chmod(0o755)
    identity = release / "ops/runtime/orin_jp5_container_identity.py"
    identity.parent.mkdir(parents=True)
    identity.write_text((ROOT / "ops/runtime/orin_jp5_container_identity.py").read_text())
    fake = tmp_path / "fake-bin"
    fake.mkdir()
    docker = fake / "docker"
    docker.write_text("""#!/usr/bin/python3
import json, os, sys
if '/opt/venv/bin/python' in sys.argv:
    print(json.dumps({'passwd': 'root:x:0:0::/root:/bin/sh\\n', 'group': 'root:x:0:\\n'}))
    sys.exit(0)
with open(os.environ['TRACE'], 'a') as f:
    f.write(json.dumps(sys.argv[1:]) + '\\n')
if '--skip-dds' in sys.argv:
    sys.exit(int(os.environ.get('STATIC_FAILURE', '0')))
if 'preflight' in sys.argv:
    sys.exit(int(os.environ.get('FULL_FAILURE', '0')))
""")
    docker.chmod(0o755)
    getent = fake / "getent"
    getent.write_text('#!/bin/sh\necho "$2:x:1000:"\n')
    getent.chmod(0o755)
    trace = tmp_path / "trace.jsonl"
    env = dict(os.environ, HOLODEPLOY_RELEASE_ROOT=str(release),
               HOLODEPLOY_BASE=str(tmp_path / "site"), TRACE=str(trace),
               PATH=str(fake) + ":" + os.environ["PATH"])

    def run(action, **extra):
        result = subprocess.run(["bash", str(LAUNCHER), "hist8", action],
                                env={**env, **extra}, capture_output=True, text=True)
        calls = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
        return result, calls

    return run, auth, trace


def test_failed_static_check_cannot_release_control(launch):
    run, _, _ = launch
    result, calls = run("prepare-control", STATIC_FAILURE="7")
    assert result.returncode == 7
    assert len(calls) == 1 and "--skip-dds" in calls[0]
    assert "prepare-control" not in calls[0]


def test_preparation_requires_real_interactive_authorization(launch):
    run, _, _ = launch
    result, calls = run("prepare-control")
    assert result.returncode != 0
    assert "needs an interactive TTY" in result.stderr
    assert len(calls) == 1 and "--skip-dds" in calls[0]


def test_authorized_preparation_follows_static_check_and_starts_no_guard(launch):
    run, auth, trace = launch
    auth.write_text('#!/bin/sh\n[ -s "$TRACE" ] || exit 9\nexit 0\n')
    result, calls = run("prepare-control")
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(calls) == 2
    assert "preflight" in calls[0] and "--skip-dds" in calls[0]
    assert "prepare-control" in calls[1] and "--confirm-real" in calls[1]
    assert "/workspace/bin/holodeploy-guard" in calls[1]
    assert any(value.endswith(":/etc/passwd:ro") for value in calls[1])
    assert any(value.endswith(":/etc/group:ro") for value in calls[1])
    assert all("run" not in call[call.index("holodeploy:orin-jp5-release") + 1:] for call in calls)


def test_guard_cannot_bypass_failed_full_dds_check(launch):
    run, _, _ = launch
    result, calls = run("guard", FULL_FAILURE="6")
    assert result.returncode == 6
    assert len(calls) == 1 and "preflight" in calls[0]
    assert "--skip-dds" not in calls[0]
    assert "/workspace/bin/holodeploy-guard" not in calls[0]
