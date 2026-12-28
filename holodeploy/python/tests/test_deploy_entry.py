"""Native make workflow: actual rsync to an isolated receiver, fake builds, launch plans."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('deploy_entry', REPO / 'ops/deploy.py')
deploy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deploy)



def test_legacy_record_rejected_before_setup(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["deploy.py", "record"])
    monkeypatch.setattr(deploy, "environment", lambda: pytest.fail("unexpected deployment setup"))
    with pytest.raises(SystemExit) as exc:
        deploy.main()
    assert exc.value.code == 2
    assert "record is currently unsupported" in capsys.readouterr().err


def plan_fixture(kind, mode, *, human=True):
    encoder = kind == 'sonic' and human
    return {
        'schema': 'holodeploy.deployment_plan/1',
        'controller': {'kind': kind, 'models': []},
        'brain': [{'id': 'operator', 'kind': 'operator_xr'}] if human else [
            {'id': 'brain', 'kind': 'policy_client'}],
        'start_order': ['guard', 'runtime'] + (['hand'] if human else []) +
                       (['collector'] if mode == 'record' else []),
        'decisions': {
            'retarget': {'enabled': kind == 'holomotion_motion'},
            'collection': {
                'hand_enabled': human, 'hand': 'configs/hand/revo2.yaml' if human else '',
                'config': 'configs/collect/thor_collect.yaml',
                'teleop_stream_required': human,
                'label_mode': 'encoder_demo' if encoder else 'executed_actions',
                'require_sonic_token': encoder, 'require_batch_manifest': encoder,
            }},
    }

def identity(root, names):
    return {'commit': 'a' * 40, 'branch': 'test', 'dirty': False, 'files': {
        name: deploy.digest(root / name) for name in names}, 'worktree_sha256': 'b' * 64,
        'deleted': [], 'submodules': []}




@pytest.mark.parametrize('ip,directory', [('-oProxyCommand=bad', 'ws/test'), ('1.2.3.4', '/'),
                                         ('1.2.3.4', '../elsewhere'), ('x;id', 'ws/test')])
def test_unsafe_sync_arguments_never_execute(ip, directory, monkeypatch):
    monkeypatch.setattr(deploy, 'execute', lambda *a, **k: pytest.fail('must reject before execution'))
    with pytest.raises(RuntimeError):
        deploy.sync(argparse.Namespace(ip=ip, user='unitree', directory=directory))


def test_build_failure_preserves_installed_binaries(tmp_path, monkeypatch):
    monkeypatch.setattr(deploy.shutil, 'which', lambda *args, **kwargs: '/test/cargo')
    monkeypatch.setattr(deploy, 'ROOT', tmp_path)
    monkeypatch.setattr(deploy, 'idle', lambda: None)
    monkeypatch.setattr(deploy, 'verify_source', lambda: {'worktree_sha256': 'before'})
    (tmp_path / 'bin').mkdir()
    for name in deploy.BINS:
        (tmp_path / 'bin' / name).write_text('previous working executable')
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(17, ['cargo', 'build'])
    monkeypatch.setattr(deploy, 'execute', fail)
    with pytest.raises(subprocess.CalledProcessError):
        deploy.build(argparse.Namespace(jobs=2), dict(os.environ))
    assert all((tmp_path / 'bin' / name).read_text() == 'previous working executable'
               for name in deploy.BINS)


@pytest.mark.parametrize('policy,mode,explicit', [
    ('sonic', 'run', False), ('holomotion', 'run', False),
    ('sonic', 'record', False), ('holomotion', 'record', False),
    ('custombrain', 'run', True), ('custombrain', 'record', True),
])
def test_both_policies_share_launcher_and_authorization(tmp_path, monkeypatch, policy, mode, explicit):
    monkeypatch.setattr(deploy, 'ROOT', tmp_path)
    monkeypatch.setattr(deploy, 'idle', lambda: None)
    ident = {'worktree_sha256': 'test-build', 'commit': 'c' * 40, 'dirty': False}
    monkeypatch.setattr(deploy, 'verify_source', lambda: ident)
    source = (tmp_path / 'brain-controller-composition.yaml' if explicit else
              tmp_path / f'configs/profiles/real_g1_backpack_{policy}_operator.yaml')
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text('{}')
    (tmp_path / 'bin').mkdir()
    for name in deploy.BINS:
        (tmp_path / 'bin' / name).write_bytes(b'test fake executable')
    deploy.atomic_json(tmp_path / 'deploy-manifest.json', {'unified_deployment': {
        'source_worktree_sha256': 'test-build',
        'binary_sha256': {n: deploy.digest(tmp_path / 'bin' / n) for n in deploy.BINS}}})
    monkeypatch.setattr(deploy, 'materialize_hand', lambda *a: None)
    prepared = []
    monkeypatch.setattr(deploy, 'prep_record', lambda *args: prepared.append('prepare'))
    monkeypatch.setattr(deploy, 'check_record', lambda *args: prepared.append('check'))
    kind = {'sonic': 'sonic', 'holomotion': 'holomotion_motion', 'custombrain': 'hold'}[policy]
    resolved = plan_fixture(kind, mode, human=not explicit)
    planned = []
    def plan(profile, env):
        planned.append(Path(profile))
        # Component dependency decisions now belong to the shared planner.
        assert env['HOLODEPLOY_RETARGET'] == 'auto'
        return resolved
    monkeypatch.setattr(deploy, 'deployment_plan', plan)
    authorized = []
    def execute(argv, **kwargs):
        assert planned == [source, tmp_path / '.tools/launch' / f'{policy}-{mode}.yaml']
        assert prepared == (['prepare', 'check'] if mode == 'record' else [])
        authorized.append(argv)
    monkeypatch.setattr(deploy, 'execute', execute)
    class Started(Exception):
        pass
    def start(exe, argv, env):
        assert authorized and 'ops/scripts/authorize.sh' in authorized[0]
        assert env['HOLODEPLOY_UNIFIED_MODE'] == mode
        assert env['HOLODEPLOY_ENV_PRELOADED'] == 'true'
        assert env['HOLODEPLOY_RETARGET'] == 'auto'
        assert resolved['decisions']['retarget']['enabled'] == (policy == 'holomotion')
        assert env['UNITREE_V14_ALLOW_START'] == 'true'
        assert env['UNITREE_V14_DRY_RUN'] == 'false'
        assert env['HD_GIT_REV'] == 'c' * 12
        profile_path = Path(env['HOLODEPLOY_BODY_PROFILE'])
        profile = json.loads(profile_path.read_text())
        assert profile['defaults'] == [str(source)]
        assert profile['recording']['enabled'] == (mode == 'record')
        if explicit:
            assert 'sources' not in profile  # generic profiles do not acquire an XR source
        else:
            assert profile['sources']['operator']['blueprint']['collection'] == ('on' if mode == 'record' else 'off')
        assert json.loads(profile_path.with_suffix('.plan.json').read_text()) == resolved
        assert argv[-1] == 'body'
        raise Started
    monkeypatch.setattr(os, 'execve', start)
    with pytest.raises(Started):
        deploy.launch(argparse.Namespace(policy=policy, command=mode, profile=str(source) if explicit else ''),
                      {'HOLODEPLOY_DATA': str(tmp_path / 'data')})
    assert prepared == (['prepare', 'check'] if mode == 'record' else [])


def test_source_rev_marks_dirty_snapshot_and_tolerates_missing_commit():
    assert deploy.source_rev({'commit': 'd' * 40, 'dirty': False}) == 'd' * 12
    assert deploy.source_rev({'commit': 'd' * 40, 'dirty': True}) == 'd' * 12 + '-dirty'
    assert deploy.source_rev({'worktree_sha256': 'x'}) == ''
    assert deploy.source_rev({'commit': 'd' * 40, 'version': 'v0.2.0', 'dirty': False}) == 'v0.2.0'
    assert deploy.source_rev({'commit': 'd' * 40, 'version': 'v0.1.0-3-gdddddddddddd', 'dirty': True}) \
        == 'v0.1.0-3-gdddddddddddd-dirty'


def test_record_preparation_keeps_policy_specific_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(deploy, 'ROOT', tmp_path)
    for policy in ('sonic', 'holomotion'):
        env = {'HOLODEPLOY_HAND_CONFIG': '/actual/hand.yaml'}
        kind = 'sonic' if policy == 'sonic' else 'holomotion_motion'
        deploy.prep_record(policy, tmp_path / 'data' / policy, env, tmp_path / f'{policy}.yaml',
                           plan_fixture(kind, 'record'))
        cfg = json.loads(Path(env['HOLODEPLOY_COLLECT_CONFIG']).read_text())
        assert cfg['episode']['require_sonic_token'] == (policy == 'sonic')
        assert cfg['episode']['require_metadata']
        assert cfg['episode']['preserve_raw_episodes']
        assert Path(env['HD_EPISODE_METADATA']).exists()


def test_unbuilt_or_changed_source_refuses_before_authorization(tmp_path, monkeypatch):
    monkeypatch.setattr(deploy, 'ROOT', tmp_path)
    monkeypatch.setattr(deploy, 'idle', lambda: None)
    monkeypatch.setattr(deploy, 'verify_source', lambda: {'worktree_sha256': 'new-source'})
    monkeypatch.setattr(deploy, 'execute', lambda *a, **k: pytest.fail('must refuse before START'))
    source = tmp_path / 'configs/profiles/real_g1_backpack_sonic_operator.yaml'
    source.parent.mkdir(parents=True)
    source.write_text('{}')
    monkeypatch.setattr(deploy, 'deployment_plan', lambda *a: pytest.fail('must refuse before planning'))
    with pytest.raises(RuntimeError, match='make build'):
        deploy.launch(argparse.Namespace(policy='sonic', command='run'), {})


def test_hand_snapshot_contains_actual_enabled_configuration(tmp_path, monkeypatch):
    binary = REPO / 'rust/target/release/holodeploy-rs'
    if not binary.exists():
        pytest.skip('native config resolver not built')
    (tmp_path / 'bin').mkdir()
    (tmp_path / 'bin/holodeploy-rs').symlink_to(binary)
    monkeypatch.setattr(deploy, 'ROOT', tmp_path)
    env = dict(os.environ, HOLODEPLOY_HAND_CONFIG=str(REPO / 'configs/hand/revo2.yaml'),
               HD_HAND_ENABLE_COMMANDS='true', HD_HAND_LEFT_SERIAL='test-left',
               HD_HAND_RIGHT_SERIAL='test-right', HD_HAND_LEFT_PORT='/dev/null',
               HD_HAND_RIGHT_PORT='/dev/null')
    deploy.materialize_hand('sonic', env, plan_fixture('sonic', 'run'))
    import yaml
    hand = yaml.safe_load(Path(env['HOLODEPLOY_HAND_CONFIG']).read_text())['hand']
    assert hand['enable_commands'] is True
    assert hand['left']['expected_serial'] == 'test-left'
    assert hand['left']['port'] == '/dev/null'


def test_bins_include_rust_retarget_and_idle_matches_truncated_comm(tmp_path, monkeypatch):
    # make build must install the Rust retarget sidecar (HOLODEPLOY_RETARGET_IMPL=rust needs bin/).
    assert 'holodeploy-retarget-rs' in deploy.BINS
    # /proc/<pid>/comm holds at most 15 characters; idle() and the sync receiver must match that.
    assert all(len(n) <= 15 for n in deploy.COMM_NAMES)
    assert {n[:15] for n in deploy.BINS} == set(deploy.COMM_NAMES)
    for name in deploy.COMM_NAMES:
        assert repr(name) in deploy.RECEIVE, name
    proc = tmp_path / 'proc'
    (proc / '4242').mkdir(parents=True)
    (proc / '4242' / 'comm').write_text('holodeploy-reta\n')
    real_path = deploy.Path
    monkeypatch.setattr(deploy, 'Path', lambda p, *a: proc if p == '/proc' else real_path(p, *a))
    with pytest.raises(RuntimeError, match='holodeploy-reta is running'):
        deploy.idle()
