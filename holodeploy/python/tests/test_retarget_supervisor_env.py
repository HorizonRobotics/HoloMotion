"""Actual sidecar/supervisor with GPU-free backend; never calls robot executables."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


RUNTIME = Path(os.environ.get("HOLODEPLOY_TEST_BIN_DIR", ROOT / "rust/target/release")) / "holodeploy-rs"
if not RUNTIME.exists():
    RUNTIME = ROOT / "bin/holodeploy-rs"
pytestmark = pytest.mark.skipif(
    not RUNTIME.is_file(), reason="Build holodeploy-rs to resolve the deployment plan"
)


def probe(tmp_path, env_text):
    env_file = tmp_path / 'child.env'
    env_file.write_text(env_text)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('HOLODEPLOY_', 'UNITREE_'))}
    env.update(HOLODEPLOY_RS=str(RUNTIME), HOLODEPLOY_ROOT=str(ROOT), HOLODEPLOY_ENV_FILE='/dev/null',
               HOLODEPLOY_STATE_DIR=str(tmp_path / 'state'), HOLODEPLOY_LOG_DIR=str(tmp_path / 'logs'),
               HOLODEPLOY_RETARGET_PY=sys.executable, HOLODEPLOY_RETARGET_ENV_FILE=str(env_file),
               HOLODEPLOY_RETARGET_ARGS='--fake-backend --fake-warmup-s 0.5',
               HOLODEPLOY_RETARGET_READY_TIMEOUT_S='5', LD_LIBRARY_PATH='/parent-only',
               PYTHONPATH=str(ROOT / "python"))
    result = subprocess.run(['bash', str(ROOT / 'ops/runtime/orin_jp5_retarget_check.sh')],
                            env=env, capture_output=True, text=True, timeout=15)
    return result


def test_real_supervisor_tracks_python_and_keeps_child_environment_isolated(tmp_path):
    result = probe(tmp_path, 'export LD_LIBRARY_PATH="/child-only:$LD_LIBRARY_PATH"\n'
                   'printf "%s" "$LD_LIBRARY_PATH" > "$HOLODEPLOY_STATE_DIR/child-env"\n')
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    assert 'RETARGET SUPERVISOR CHECK: ready impl=python pid=' in out
    assert sys.executable + ' -m holodeploy.retarget' in out
    assert 'Parent LD_LIBRARY_PATH=/parent-only' in out
    assert 'retarget exit status 0' in out
    state = next((tmp_path / 'state').glob('retarget-probe-*'))
    assert (state / 'child-env').read_text().split(':')[:2] == ['/child-only', '/parent-only']
    status = json.loads((state / 'retarget.status.json').read_text())
    assert status['state'] == 'stopped'
    stats = json.loads(next((tmp_path / 'logs').glob('retarget-probe-*/stats.json')).read_text())
    assert stats['counters']['published'] == 0
    assert not (state / 'retarget.pid').exists()
    assert 'ipc://' in out and 'tcp://' not in out
    assert 'prepare-control' not in out and 'holodeploy-guard run' not in out


def test_child_environment_failure_is_reported_without_starting_services(tmp_path):
    result = probe(tmp_path, 'echo "env setup failed" >&2\nexit 23\n')
    out = result.stdout + result.stderr
    assert result.returncode == 1, out
    assert 'env setup failed' in out
    assert 'RETARGET SUPERVISOR CHECK: ready' not in out
    assert 'prepare-control' not in out and 'holodeploy-guard run' not in out
    assert not list((tmp_path / 'state').glob('*/retarget.pid'))


def test_failed_supervised_probe_blocks_start_before_authorization(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location('jp5', ROOT / 'ops/orin_jp5_session.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, 'ROOT', ROOT)
    monkeypatch.setattr(m, 'SITE', tmp_path)
    monkeypatch.setattr(m.sys, 'argv', ['session', 'start'])
    monkeypatch.setattr(m, 'preparation', lambda mode='record': ({}, []))
    calls = []
    def call(args, **kw):
        calls.append([str(a) for a in args])
        raise subprocess.CalledProcessError(1, args)
    monkeypatch.setattr(m, 'call', call)
    monkeypatch.setattr(m.os, 'execve', lambda *a: pytest.fail('must not enter body'))
    with pytest.raises(subprocess.CalledProcessError):
        m.main()
    assert calls == [['bash', str(ROOT / 'ops/runtime/orin_jp5_retarget_check.sh')]]


@pytest.mark.parametrize('impl, expected', [('python', 'child_only'), ('rust', 'None')])
def test_child_environment_does_not_reach_guard_and_reap_preserves_real_exit(tmp_path, impl, expected):
    env_file = tmp_path / 'child.env'
    env_file.write_text('export RETARGET_TEST_SENTINEL=child_only\n')
    env = dict(os.environ, HOLODEPLOY_ROOT=str(ROOT), HOLODEPLOY_ENV_FILE='/dev/null',
               HOLODEPLOY_STATE_DIR=str(tmp_path / 'state'), HOLODEPLOY_RETARGET_ENV_FILE=str(env_file),
               HOLODEPLOY_RETARGET_IMPL=impl)
    script = r'''
set -euo pipefail
source "$1"
mkdir -p "$STATE_DIR" "$3/logs"
LOG_DIR="$3/logs"
start_child retarget "$2" -c 'import os; print(os.environ.get("RETARGET_TEST_SENTINEL"), flush=True); raise SystemExit(23)'
reap "$STARTED_PID"
[[ "$REAP_STATUS" == 23 ]]
start_child guard "$2" -c 'import os; print(os.environ.get("RETARGET_TEST_SENTINEL"), flush=True)'
reap "$STARTED_PID"
[[ "$REAP_STATUS" == 0 ]]
[[ -z "${RETARGET_TEST_SENTINEL:-}" ]]
cat "$LOG_DIR/retarget.log" "$LOG_DIR/guard.log"
'''
    result = subprocess.run(['bash', '-c', script, 'test',
                             str(ROOT / 'ops/runtime/holodeploy_runtime.sh'), sys.executable, str(tmp_path)],
                            env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines() == [expected, 'None']
