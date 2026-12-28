"""Safety checks for the retained Orin JP5 body-only session."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(path=None):
    path = path or ROOT / 'ops/orin_jp5_session.py'
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_materialize_selects_v2_and_recording_only_when_requested(tmp_path, monkeypatch):
    session = load()
    monkeypatch.setattr(session, 'ROOT', ROOT)
    monkeypatch.setattr(session, 'BASE', tmp_path)
    monkeypatch.setattr(session, 'SITE', tmp_path / 'site')
    monkeypatch.setattr(session, 'deployment_plan', lambda profile, env: {'profile': str(profile)})
    monkeypatch.delenv('HOLODEPLOY_BRAIN', raising=False)
    for mode in ('run', 'record'):
        env, errors = session.materialize(mode)
        profile = json.loads((tmp_path / 'site/body.json').read_text())
        assert not errors
        assert profile['defaults'][0].endswith('orin_jp5_holomotion_v2_operator.yaml')
        assert profile['recording']['enabled'] is (mode == 'record')
        assert env['HOLODEPLOY_HAND'] == env['HOLODEPLOY_COLLECT'] == 'off'
        assert env['HOLODEPLOY_HAND_ARM'] == 'false'


def test_materialize_holomotion_1_5_uses_nested_pico_source(tmp_path, monkeypatch):
    session = load()
    monkeypatch.setattr(session, 'ROOT', ROOT)
    monkeypatch.setattr(session, 'BASE', tmp_path)
    monkeypatch.setattr(session, 'SITE', tmp_path)
    monkeypatch.setattr(session, 'deployment_plan', lambda *_: {})
    profile = 'configs/profiles/real_g1_holomotion_1_5_operator.yaml'
    monkeypatch.setenv('HOLODEPLOY_OPERATOR_PROFILE', profile)
    monkeypatch.setenv('HOLODEPLOY_OPERATOR_BLUEPRINT', 'off')
    session.materialize()
    generated = json.loads((tmp_path / 'body.json').read_text())
    assert generated['defaults'] == [str(ROOT / profile)]
    assert generated['sources'] == {
        'live': {'operator': {
            'blueprint': {'enabled': False, 'collection': 'off'},
            'session': {'video_feeds': []},
        }},
    }


@pytest.mark.parametrize('key,value', [('HOLODEPLOY_BRAIN','brain'), ('HOLODEPLOY_HAND','on'), ('HOLODEPLOY_COLLECT','on'), ('HOLODEPLOY_OPERATOR_BLUEPRINT','invalid')])
def test_removed_services_and_invalid_switch_fail_before_plan(tmp_path, monkeypatch, key, value):
    session = load()
    monkeypatch.setattr(session, 'ROOT', ROOT)
    monkeypatch.setattr(session, 'SITE', tmp_path)
    monkeypatch.setattr(session, 'deployment_plan', lambda *_: pytest.fail('must reject before planning'))
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError):
        session.materialize('run')


def test_preparation_failure_never_authorizes_or_starts(monkeypatch):
    session = load()
    monkeypatch.setattr(sys, 'argv', ['session', 'run'])
    monkeypatch.setattr(session, 'preparation', lambda mode: ({}, ['not ready']))
    monkeypatch.setattr(session, 'call', lambda *a, **k: pytest.fail('must not run commands'))
    monkeypatch.setattr(session.os, 'execve', lambda *a: pytest.fail('must not start runtime'))
    assert session.main() == 2


@pytest.mark.parametrize('ntp_state', ['no', 'unavailable'])
def test_unsynced_utc_is_diagnostic_and_preparation_never_sets_time(
    tmp_path, monkeypatch, capsys, ntp_state
):
    session = load()
    monkeypatch.setattr(session, 'ROOT', tmp_path)
    monkeypatch.setattr(session, 'SITE', tmp_path / 'site')
    session.SITE.mkdir()
    (session.SITE / 'clock-blocked.json').write_text(
        '{"ok": false, "offset_s": -769}'
    )
    (tmp_path / 'binaries.sha256').write_text('checked by fake checksum command')
    monkeypatch.setattr(session, 'BINS', ())
    monkeypatch.setattr(session, 'materialize', lambda _: ({}, []))
    monkeypatch.setattr(session, 'check_container_identity', lambda: None)
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        if args[0] == 'sha256sum':
            return SimpleNamespace(returncode=0)
        assert args == ['timedatectl', 'show', '-p', 'NTPSynchronized', '--value']
        return SimpleNamespace(
            returncode=0 if ntp_state == 'no' else 1, stdout='no\n'
        )

    monkeypatch.setattr(session.subprocess, 'run', run)
    monkeypatch.setattr(
        session.ctypes, 'CDLL',
        lambda name: SimpleNamespace(
            gnu_get_libc_version=lambda: b'2.35', getInferLibVersion=lambda: 8502
        ),
    )
    _, errors = session.preparation('run')
    assert not errors
    report = json.loads(capsys.readouterr().out.split('\n', 1)[1])
    assert report['prepared']
    assert report['clock']['utc_sync_required'] is False
    assert report['clock']['utc_audit']['offset_s'] == -769
    assert report['clock']['ntp_synchronized'] == (
        'no' if ntp_state == 'no' else 'unknown'
    )
    assert len(calls) == 2  # checksum + read-only time status; no clock mutation


@pytest.mark.parametrize('action', ['run','record','start'])
def test_start_authorizes_before_exec(monkeypatch, action):
    session = load()
    monkeypatch.setattr(sys, 'argv', ['session', action])
    monkeypatch.setattr(session, 'preparation', lambda mode: ({'HOLODEPLOY_BODY_PROFILE': 'test-profile'}, []))
    calls = []
    monkeypatch.setattr(session, 'call', lambda args, **kwargs: calls.append([str(x) for x in args]) or SimpleNamespace(stdout='{}'))
    def execve(*args):
        calls.append(['execve'])
        raise RuntimeError('stopped before execution')
    monkeypatch.setattr(session.os, 'execve', execve)
    with pytest.raises(RuntimeError, match='stopped before execution'):
        session.main()
    assert any('authorize.sh' in ' '.join(c) for c in calls[:-1])
    assert calls[-1] == ['execve']


def test_prepare_runs_preflight_without_authorizing(monkeypatch):
    session = load()
    monkeypatch.setattr(sys, 'argv', ['session', 'prepare'])
    monkeypatch.setattr(session, 'preparation', lambda mode: ({'HOLODEPLOY_BODY_PROFILE': 'test-profile'}, []))
    calls = []
    monkeypatch.setattr(session, 'call', lambda args, **kwargs: calls.append([str(x) for x in args]) or SimpleNamespace(stdout='{}'))
    monkeypatch.setattr(session.os, 'execve', lambda *a: pytest.fail('prepare must not start runtime'))
    assert session.main() == 0
    assert any('preflight' in c for c in calls)
    assert not any('authorize.sh' in ' '.join(c) for c in calls)


def test_container_identity_rejects_root_and_unwritable_home(tmp_path, monkeypatch):
    session = load()
    monkeypatch.setattr(session, 'BASE', tmp_path)
    monkeypatch.setattr(session.os, 'getuid', lambda: 0)
    monkeypatch.setattr(session.os, 'getgid', lambda: 0)
    monkeypatch.setattr(session.pwd, 'getpwuid', lambda _: SimpleNamespace(pw_gid=0, pw_dir=str(tmp_path / 'home')))
    monkeypatch.setattr(session.grp, 'getgrgid', lambda _: SimpleNamespace(gr_name='root'))
    with pytest.raises(RuntimeError, match='non-root'):
        session.check_container_identity()


# Retained safety and identity checks from the legacy session suite.

def test_missing_preparation_cannot_reach_authorization_or_runtime(tmp_path, monkeypatch):
    m = load(ROOT / 'ops/orin_jp5_session.py')
    monkeypatch.setattr(m, 'SITE', tmp_path)
    monkeypatch.setattr(m.sys, 'argv', ['session', 'start'])
    monkeypatch.setattr(m, 'preparation', lambda mode='record': ({}, ['hands not identified']))
    monkeypatch.setattr(m, 'call', lambda *a, **k: (_ for _ in ()).throw(AssertionError('must not execute')))
    assert m.main() == 2


@pytest.mark.parametrize('action', ['run', 'record', 'start'])
def test_host_start_without_terminal_refuses_before_docker(tmp_path, action):
    import os
    import subprocess
    base = tmp_path / 'ws/holodeploy'
    payload = base / 'payloads/test'
    payload.mkdir(parents=True)
    (payload / '.payload-sha256').write_text('test')
    (base / 'current').symlink_to(payload)
    result = subprocess.run(['bash', str(ROOT / 'ops/runtime/orin_jp5_session.sh'), action],
                            env=dict(os.environ, HOME=str(tmp_path)), stdin=subprocess.DEVNULL,
                            capture_output=True, text=True)
    assert result.returncode == 4
    assert 'interactive terminal' in result.stderr
    assert not (base / 'site').exists()


def test_clock_repair_refuses_noninteractive_execution():
    import subprocess
    result = subprocess.run(['bash', str(ROOT / 'ops/runtime/orin_jp5_fix_time_source.sh')],
                            stdin=subprocess.DEVNULL, capture_output=True, text=True)
    assert result.returncode == 2
    assert 'Operator: run sudo bash' in result.stderr


def test_container_identity_keeps_image_accounts_and_maps_runtime_home():
    m = load(ROOT / 'ops/runtime/orin_jp5_container_identity.py')
    passwd = ('root:x:0:0:root:/root:/bin/bash\n'
              'old:x:1000:1000::/example/old:/bin/sh\n'
              'nobody:x:65534:65534::/nonexistent:/usr/sbin/nologin\n')
    group = 'root:x:0:\nvideo:x:44:\ndialout:x:20:\n'
    result = m.account_files(passwd, group, 1000, 1000)
    assert 'root:x:0:0:root:/root:/bin/bash\n' in result['passwd']
    assert 'nobody:x:65534:65534:' in result['passwd']
    assert 'old:' not in result['passwd']
    assert 'holodeploy:x:1000:1000:HoloDeploy session:/holodeploy/home:/bin/bash\n' in result['passwd']
    assert result['group'] == group + 'holodeploy:x:1000:\n'
    assert m.account_files(result['passwd'], result['group'], 1000, 1000) == result
    # A primary device GID must keep its name for --group-add video.
    assert m.account_files(passwd, group, 1001, 44)['group'] == group
    for uid, gid in [(0, 1000), (1000, 0)]:
        with pytest.raises(ValueError, match='non-root'):
            m.account_files(passwd, group, uid, gid)


def test_container_identity_missing_uid_stops_preparation_before_sdk(tmp_path, monkeypatch):
    m = load(ROOT / 'ops/orin_jp5_session.py')
    monkeypatch.setattr(m, 'materialize', lambda mode='record': ({}, []))
    def missing(uid):
        raise KeyError(uid)
    monkeypatch.setattr(m.pwd, 'getpwuid', missing)
    monkeypatch.setattr(m.subprocess, 'run', lambda *a, **kw: pytest.fail('must stop before binaries/SDK'))
    _, errors = m.preparation()
    assert len(errors) == 1
    assert 'container NSS identity missing' in errors[0]


def test_container_identity_requires_matching_writable_task_home(tmp_path, monkeypatch):
    from types import SimpleNamespace
    m = load(ROOT / 'ops/orin_jp5_session.py')
    monkeypatch.setattr(m, 'BASE', tmp_path)
    monkeypatch.setattr(m.os, 'getuid', lambda: 1000)
    monkeypatch.setattr(m.os, 'getgid', lambda: 1000)
    user = SimpleNamespace(pw_name='holodeploy', pw_gid=1000, pw_dir=str(tmp_path / 'home'))
    monkeypatch.setattr(m.pwd, 'getpwuid', lambda uid: user)
    monkeypatch.setattr(m.grp, 'getgrgid', lambda gid: SimpleNamespace(gr_name='holodeploy'))
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    with pytest.raises(RuntimeError, match='unwritable'):
        m.check_container_identity()
    (tmp_path / 'home').mkdir()
    m.check_container_identity()
    user.pw_dir = str(tmp_path / 'other-user')
    with pytest.raises(RuntimeError, match='non-root with home'):
        m.check_container_identity()


def test_robot_nic_follows_control_address_after_boot_and_refuses_bad_override():
    m = load(ROOT / 'ops/runtime/orin_jp5_robot_nic.py')
    def nic(name, address, state='UP'):
        return dict(ifname=name, operstate=state, flags=['UP', 'LOWER_UP'] if state=='UP' else ['UP'],
                    addr_info=[dict(family='inet', local=address)])
    interfaces = [nic('eth0', '192.0.2.31', 'DOWN'),
                  nic('eth1', '192.0.2.20'), nic('wlan0', '198.51.100.25')]
    assert m.select_nic(interfaces, control_ip='192.0.2.20') == 'eth1'
    assert m.select_nic(interfaces, 'eth1', control_ip='192.0.2.20') == 'eth1'
    with pytest.raises(ValueError, match='configured UNITREE_NIC=eth0'):
        m.select_nic(interfaces, 'eth0', control_ip='192.0.2.20')
    for invalid in [interfaces[:1]+interfaces[2:],
                    interfaces+[nic('eth2', '192.0.2.20')],
                    [nic('eth0', '192.0.2.20', 'DOWN')]]:
        with pytest.raises(ValueError, match='expected one linked'):
            m.select_nic(invalid, control_ip='192.0.2.20')


def test_jp5_record_keeps_user_task_catalog(tmp_path, monkeypatch):
    m = load(ROOT / 'ops/orin_jp5_session.py')
    monkeypatch.setattr(m, 'ROOT', ROOT)
    monkeypatch.setattr(m, 'BASE', tmp_path)
    monkeypatch.setattr(m, 'SITE', tmp_path)
    monkeypatch.setattr(m, 'deployment_plan', lambda profile, env: {})
    catalog = 'tasks: [{id: custom, name: Custom task, instruction: Keep this task}]\n'
    (tmp_path / 'tasks.yaml').write_text(catalog)
    m.materialize('record')
    assert (tmp_path / 'tasks.yaml').read_text() == catalog


@pytest.mark.parametrize('value', ['maybe', '', 'False-ish'])
def test_blueprint_invalid_switch_refuses_before_any_site_write(tmp_path, monkeypatch, value):
    m = load(ROOT / 'ops/orin_jp5_session.py')
    monkeypatch.setattr(m, 'SITE', tmp_path)
    monkeypatch.setenv('HOLODEPLOY_OPERATOR_BLUEPRINT', value)
    with pytest.raises(ValueError, match='HOLODEPLOY_OPERATOR_BLUEPRINT'):
        m.materialize('run')
    assert list(tmp_path.iterdir()) == []
