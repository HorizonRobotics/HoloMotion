"""Exercise startup ordering/failure gates with fake executables; no DDS or robot."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "ops/runtime/holodeploy_runtime.sh"


def run_fake(tmp_path, *, prepare_code=0, static_code=0, shadow=False, hal="unitree_hg", allow=True):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    trace = tmp_path / "calls"
    body = tmp_path / "profile.yaml"
    body.write_text("{}")
    fake_rs = fake_bin / "holodeploy-rs"
    fake_rs.write_text("#!/usr/bin/env bash\n" +
        f'echo "rs $*" >> "{trace}"\n' +
        'case "$1" in\n' +
        f'profile-info) echo "hal={hal} shadow={str(shadow).lower()} actuating={str(not shadow and hal == "unitree_hg").lower()} guard_mode=process http_port=none" ;;\n' +
        'plan) printf "%s\\n" "DP_RETARGET_ENABLED=false" "DP_RETARGET_CONFIG=configs/retarget/holoretarget.yaml" '
        '"DP_COLLECT_ENABLED=false" "DP_COLLECT_REQUIRED=false" "DP_COLLECT_CONFIG=configs/collect/thor_collect.yaml" '
        '"DP_COLLECT_HAND=" "DP_HAND_ENABLED=false" "DP_ROBOT_STREAM=false" "DP_REFERENCE_ENDPOINT=" "DP_REFERENCE_COUNT=0" '
        '"DP_TELEOP_REQUIRED=false" "DP_LABEL_MODE=executed_actions" "DP_REQUIRE_SONIC_TOKEN=false" '
        '"DP_REQUIRE_BATCH_MANIFEST=false" "DP_HAND_COMMAND_SOURCE=" "DP_HAND_COMMAND_ENDPOINT=" "DP_HAND_COMMAND_BIND=false" ;;\n'
        f'preflight) if [[ " $* " == *" --skip-dds "* ]]; then exit {static_code}; fi; exit 17 ;;\n'
        '*) exit 99 ;;\nesac\n')
    fake_guard = fake_bin / "holodeploy-guard"
    fake_guard.write_text("#!/usr/bin/env bash\n" +
        f'echo "guard $*" >> "{trace}"\n' +
        f'if [[ "$1" == prepare-control ]]; then exit {prepare_code}; fi\nexit 99\n')
    fake_rs.chmod(0o755)
    fake_guard.chmod(0o755)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("HOLODEPLOY_", "UNITREE_"))}
    env.update(HOME=str(tmp_path), HOLODEPLOY_ROOT=str(ROOT), HOLODEPLOY_ENV_FILE="/dev/null",
               HOLODEPLOY_BIN_DIR=str(fake_bin), HOLODEPLOY_BODY_PROFILE=str(body),
               HOLODEPLOY_DRYRUN_PROFILE=str(body), HOLODEPLOY_DATA=str(tmp_path / "data"),
               HOLODEPLOY_STATE_DIR=str(tmp_path / "state"), HOLODEPLOY_RETARGET="off",
               HOLODEPLOY_COLLECT="off", HOLODEPLOY_DOCKER=str(tmp_path / "no-docker"),
               UNITREE_V14_DRY_RUN="false", UNITREE_V14_ALLOW_START=str(allow).lower())
    result = subprocess.run(["bash", str(RUNTIME), "body-dry-run" if shadow else "body"],
                            # The real /proc ownership scan runs unchanged. Shared CI hosts can have
                            # thousands of compiler/process entries, so allow scan latency.
                            env=env, capture_output=True, text=True, timeout=45)
    return result, trace.read_text().splitlines() if trace.exists() else []


def test_static_preflight_then_release_then_full_readonly_preflight(tmp_path):
    result, calls = run_fake(tmp_path)
    assert result.returncode == 6, result.stdout + result.stderr
    preparation = next(i for i, s in enumerate(calls) if s.startswith("guard prepare-control"))
    preflights = [i for i, call in enumerate(calls) if call.startswith("rs preflight")]
    assert len(preflights) == 2
    assert preflights[0] < preparation < preflights[1]
    assert "--skip-dds" in calls[preflights[0]]
    assert "--skip-dds" not in calls[preflights[1]]
    assert "--confirm-real" in calls[preparation]
    assert not any(s.startswith(("guard run", "rs run")) for s in calls)


def test_failed_static_preflight_never_releases_factory_control(tmp_path):
    result, calls = run_fake(tmp_path, static_code=23)
    assert result.returncode == 6, result.stdout + result.stderr
    assert "factory controller left unchanged" in result.stderr
    assert any(call.startswith("rs preflight") for call in calls)
    assert not any(call.startswith(("guard ", "rs run")) for call in calls)


def test_failed_release_aborts_before_full_preflight_or_body(tmp_path):
    result, calls = run_fake(tmp_path, prepare_code=31)
    assert result.returncode == 6, result.stdout + result.stderr
    assert "control preparation failed" in result.stderr
    preflights = [call for call in calls if call.startswith("rs preflight")]
    assert len(preflights) == 1 and "--skip-dds" in preflights[0]
    assert not any(call.startswith(("guard run", "rs run")) for call in calls)


@pytest.mark.parametrize("shadow,hal", [(True, "unitree_hg"), (False, "null")])
def test_shadow_and_simulated_start_never_release_mode(tmp_path, shadow, hal):
    result, calls = run_fake(tmp_path, shadow=shadow, hal=hal)
    assert result.returncode == 6, result.stdout + result.stderr
    assert any(s.startswith("rs preflight") for s in calls)
    assert not any(s.startswith("guard ") for s in calls)


def test_locked_start_never_queries_or_releases_mode(tmp_path):
    result, calls = run_fake(tmp_path, allow=False)
    assert result.returncode == 4
    assert calls == []
