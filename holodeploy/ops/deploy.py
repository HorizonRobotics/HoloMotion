#!/usr/bin/env python3
"""Inspect or stop a legacy deployment."""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINS = ('holodeploy-rs', 'holodeploy-guard', 'holodeploy-hand', 'holodeploy-collect', 'holodeploy-cam', 'holodeploy-retarget-rs',
        'holodeploy-voice')
# /proc/<pid>/comm is truncated to 15 characters (TASK_COMM_LEN - 1): holodeploy-retarget-rs -> holodeploy-reta.
COMM_NAMES = frozenset(name[:15] for name in BINS)
EXCLUDES = ('.git', '.venv*', '__pycache__', '.pytest_cache', '.ruff_cache', '*.egg-info',
            '/models', '/data', '/holodeploy_data', '/bin', '/lib', '/logs', '/rust/target',
            '/.tools', '/.cargo', '/ops/env/local.env', '/ops/env/robot.env', '/ops/env/site.env',
            '/ops/env/deployed.env', '/ops/env/*_cameras.env', '/ops/source_identity.json',
            '/deploy-manifest.json', '/Makefile', 'target')
# Executed on the receiver before rsync starts, including the very first sync.
RECEIVE = '''import fcntl,os,pathlib,sys
root=pathlib.Path(sys.argv[1]).expanduser()
if not root.is_absolute(): root=pathlib.Path.home()/root
if root.resolve() in (pathlib.Path('/'),pathlib.Path.home()): raise SystemExit('Refusing unsafe deployment directory')
for p in pathlib.Path('/proc').iterdir():
 if p.name.isdigit():
  try: name=(p/'comm').read_text().strip()
  except OSError: continue
  if name in ('holodeploy-rs','holodeploy-guar','holodeploy-hand','holodeploy-coll','holodeploy-cam','holodeploy-reta','holodeploy-voic'):
   raise SystemExit('Refusing sync while '+name+' is running; stop the owned stack first')
(root/'.tools').mkdir(parents=True,exist_ok=True)
f=open(root/'.tools/deploy.lock','a')
fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
os.set_inheritable(f.fileno(),True)
os.execvp('rsync',['rsync',*sys.argv[2:]])
'''


def execute(argv, *, env=None, capture=False, **kw):
    return subprocess.run([str(a) for a in argv], cwd=ROOT, env=env,
                          check=True, capture_output=capture, **kw)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def idle():
    for proc in Path('/proc').iterdir():
        if proc.name.isdigit():
            try:
                name = (proc / 'comm').read_text().strip()
            except OSError:
                continue
            if name in COMM_NAMES:
                raise RuntimeError(f'{name} is running; use make stop before sync/build/run')


@contextlib.contextmanager
def deployment_lock():
    (ROOT / '.tools').mkdir(exist_ok=True)
    with (ROOT / '.tools/deploy.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError('Another sync, build or runtime owns the deployment lock') from e
        yield lock


def source_identity():
    """Same source fingerprint layout used by collection.batch; no site files/data."""
    def git(*args):
        return execute(['git', *args], capture=True).stdout
    names = git('ls-files', '--cached', '--others', '--exclude-standard', '-z').split(b'\0')
    excluded = ('data/', 'holodeploy_data/', 'models/', 'bin/', 'lib/', 'logs/', '.tools/', '.venv', 'rust/target/')
    local_files = {'ops/env/robot.env', 'ops/env/site.env', 'ops/env/local.env', 'ops/env/deployed.env',
                   'ops/source_identity.json', 'deploy-manifest.json'}
    files, deleted = {}, []
    for raw in names:
        name = os.fsdecode(raw)
        if not name or name.startswith(excluded) or name in local_files or name.endswith('_cameras.env'):
            continue
        p = ROOT / name
        if p.is_file():
            files[name] = digest(p)
        elif not p.exists():
            deleted.append(name)
    subs = execute(['git', 'submodule', 'status', '--recursive'], capture=True).stdout.decode().splitlines()
    payload = {'files': files, 'deleted': deleted, 'submodules': subs}
    changed = git('diff', '--name-only', 'HEAD', '-z') + git('ls-files', '--others', '--exclude-standard', '-z')
    dirty = sorted({os.fsdecode(n) for n in changed.split(b'\0') if os.fsdecode(n) in files})
    described = subprocess.run(['git', 'describe', '--tags', '--abbrev=12', '--match', 'v[0-9]*'],
                               cwd=ROOT, capture_output=True)  # no release tag yet -> ''
    return {**payload, 'commit': git('rev-parse', 'HEAD').decode().strip(),
            'version': described.stdout.decode().strip() if described.returncode == 0 else '',
            'branch': git('branch', '--show-current').decode().strip(), 'dirty': bool(dirty),
            'dirty_paths': dirty,
            'worktree_sha256': hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()}


def verify_identity(identity):
    for name, sha in identity['files'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise RuntimeError(f'Unsafe source identity path: {name}')
        if not (ROOT / name).is_file() or digest(ROOT / name) != sha:
            raise RuntimeError(f'Source differs from synced snapshot: {name}; run make sync again')


def receive_identity():
    incoming = json.load(sys.stdin)
    with deployment_lock():
        idle()
        verify_identity(incoming)
        previous = ROOT / 'ops/source_identity.json'
        if previous.exists():
            old = json.loads(previous.read_text())
            for name, sha in old.get('files', {}).items():
                p = ROOT / name
                if name not in incoming['files'] and p.is_file():
                    if Path(name).is_absolute() or '..' in Path(name).parts:
                        raise RuntimeError(f'Unsafe previous source path: {name}')
                    if digest(p) != sha:
                        raise RuntimeError(f'Removed source has target edits; preserving {name}')
                    p.unlink()
        atomic_json(previous, incoming)


def sync(args):
    if not args.ip or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.:-]*', args.ip):
        raise RuntimeError('Use make sync IP=<robot-IP> [ROBOT_USER=unitree] [ROBOT_DIR=ws/holodeploy]')
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_-]*', args.user):
        raise RuntimeError('Invalid ROBOT_USER')
    dest = args.directory.removeprefix("~/")
    if not dest or dest in ('/', '.', '~') or '..' in Path(dest).parts or not re.fullmatch(r'[A-Za-z0-9_./~-]+', dest):
        raise RuntimeError('ROBOT_DIR must be a safe home-relative or absolute project directory')
    host = f'{args.user}@{args.ip}'
    rsync_host = f'{args.user}@[{args.ip}]' if ':' in args.ip else host
    # --protect-args protects receiver filenames; no --delete: local hardware files survive.
    # Files removed from an earlier managed snapshot are cleaned only after SHA verification.
    receiver = shlex.join(['python3', '-c', RECEIVE, dest])
    identity = source_identity()
    execute(['rsync', '-azs', '--no-owner', '--no-group', '--delay-updates', '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=8',
             *[f'--exclude={x}' for x in EXCLUDES], f'--rsync-path={receiver}',
             str(ROOT) + '/', f'{rsync_host}:{dest.rstrip("/")}/'])
    script = f'cd {shlex.quote(dest)} && python3 ops/deploy.py _receive-identity'
    execute(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', host, script],
            input=json.dumps(identity).encode())
    print(f'Synced {host}:{dest} ({identity["worktree_sha256"][:12]}). On the Thor: cd {dest} && make build')


def robot_env():
    """This machine's untracked config (robot.env); ops/env/site.env is its old name."""
    path, legacy = ROOT / 'ops/env/robot.env', ROOT / 'ops/env/site.env'
    return legacy if legacy.exists() and not path.exists() else path


def environment():
    env = dict(os.environ, HOLODEPLOY_ROOT=str(ROOT))
    sources = [ROOT / '.tools/build.env', ROOT / 'ops/env/defaults/thor.env', robot_env()]
    script = 'set -euo pipefail; for f in "$@"; do if [[ -f "$f" ]]; then source "$f"; fi; done; env -0'
    raw = execute(['bash', '-c', script, 'deploy-env', *sources], env=env, capture=True).stdout
    result = {}
    for item in raw.split(b'\0'):
        if b'=' in item:
            k, v = item.split(b'=', 1)
            result[os.fsdecode(k)] = os.fsdecode(v)
    result['HOLODEPLOY_ROOT'] = str(ROOT)
    result.setdefault('HOLODEPLOY_STATE_DIR', str(ROOT / '.tools/runtime_state'))
    result.setdefault('HOLODEPLOY_LOG_DIR', str(ROOT / 'data/runtime_logs'))
    result['PYTHONPATH'] = str(ROOT / 'python') + os.pathsep + str(ROOT) + (os.pathsep + result['PYTHONPATH'] if result.get('PYTHONPATH') else '')
    return result


def source_rev(identity):
    """Release version (git describe) or commit recorded in episode provenance (synced robots have no .git)."""
    rev = identity.get('version') or (identity.get('commit') or '')[:12]
    if not rev:
        return ''
    return rev + ('-dirty' if identity.get('dirty') else '')


def verify_source():
    if (ROOT / '.git').exists():
        return source_identity()
    path = ROOT / 'ops/source_identity.json'
    if not path.exists():
        raise RuntimeError('No source snapshot; sync this checkout with make sync first')
    value = json.loads(path.read_text())
    verify_identity(value)
    return value


def build(args, env):
    with deployment_lock():
        idle()
        identity = verify_source()
        if not shutil.which('cargo', path=env.get('PATH')):
            raise RuntimeError('Rust toolchain missing; configure .tools/build.env on this Thor')
        execute(['cargo', 'build', '--manifest-path', 'rust/Cargo.toml', '--release', '--locked',
                 '-p', 'hd-app', '-p', 'hd-guard', '-p', 'hd-hand', '-p', 'hd-collect', '-p', 'hd-video',
                 '-p', 'hd-retarget-sidecar', '-p', 'hd-hal-unitree',
                 '--bins', '-j', str(args.jobs)], env=env)
        metadata = json.loads(execute(['cargo', 'metadata', '--manifest-path', 'rust/Cargo.toml',
                                      '--no-deps', '--format-version', '1'], env=env, capture=True).stdout)
        release = Path(metadata['target_directory']) / 'release'
        for name in BINS:
            execute([release / name, '--help'], env=env, capture=True)
        idle()
        verify_identity(identity)
        stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
        backup = ROOT / 'bin/backups' / stamp
        backup.mkdir(parents=True)
        installed = []
        try:
            for name in BINS:
                target = ROOT / 'bin' / name
                if target.exists():
                    shutil.copy2(target, backup / name)
                staged = target.with_name('.' + name + '.new')
                shutil.copy2(release / name, staged)
                staged.replace(target)
                installed.append(name)
        except BaseException:
            for name in reversed(installed):
                target = ROOT / 'bin' / name
                if (backup / name).exists():
                    shutil.copy2(backup / name, target)
                else:
                    target.unlink()
            raise
        manifest_path = ROOT / 'deploy-manifest.json'
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        manifest['unified_deployment'] = {'built_at': stamp, 'version': source_rev(identity),
                                          'source_worktree_sha256': identity['worktree_sha256'],
                                          'binary_sha256': {n: digest(ROOT / 'bin' / n) for n in BINS}}
        atomic_json(manifest_path, manifest)
        site = robot_env()
        if site.name == 'site.env':
            print('ops/env/site.env is the old name of ops/env/robot.env; please rename it.')
        elif not site.exists():
            shutil.copy2(ROOT / 'ops/env/robot.env.example', site)
            print('Created ops/env/robot.env; fill this machine’s hardware/model paths once.')
        print('Built and installed: ' + ', '.join(BINS))
        print('Next: make run [POLICY=<name>]; --profile accepts explicit compositions')


def python(env):
    value = env.get('HOLODEPLOY_PYTHON', str(ROOT / '.venv/bin/python'))
    if not Path(value).is_file():
        raise RuntimeError('Python environment missing; set HOLODEPLOY_PYTHON in ops/env/robot.env')
    return value


def deployment_plan(profile, env):
    """Read-only shared planner; resolves composition without loading drivers/models."""
    result = execute([ROOT / 'bin/holodeploy-rs', 'plan', profile], env=env, capture=True)
    return json.loads(result.stdout)


def profile_selection(args, env):
    explicit = getattr(args, 'profile', '') or env.get('HOLODEPLOY_PROFILE', '')
    policy = args.policy or env.get('HOLODEPLOY_POLICY_NAME', 'sonic')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', policy):
        raise RuntimeError('POLICY must be a simple profile name; use --profile for a path')
    source = Path(explicit) if explicit else ROOT / f'configs/profiles/real_g1_backpack_{policy}_operator.yaml'
    if not source.is_absolute():
        source = ROOT / source
    if not source.is_file():
        raise RuntimeError(f'Profile missing: {source}; supply --profile or HOLODEPLOY_PROFILE')
    return policy, source


def launch(args, env):
    with deployment_lock() as lock:
        policy, source = profile_selection(args, env)
        recording = args.command == 'record'
        idle()
        identity = verify_source()
        env['HD_GIT_REV'] = source_rev(identity)
        manifest_path = ROOT / 'deploy-manifest.json'
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        built = manifest.get('unified_deployment', {})
        if built.get('source_worktree_sha256') != identity['worktree_sha256']:
            raise RuntimeError('Source changed since the installed build; run make build')
        for name in BINS:
            if not (ROOT / 'bin' / name).is_file():
                raise RuntimeError('Binaries missing; run make build first')
            if built.get('binary_sha256', {}).get(name) != digest(ROOT / 'bin' / name):
                raise RuntimeError(f'Installed {name} changed; run make build')
        state = Path(env.get('HOLODEPLOY_DATA', str(ROOT / 'data'))) / policy
        env.update(HOLODEPLOY_DATA=str(state), HD_COLLECT_ROOT=str(state / 'collect'),
                   HOLODEPLOY_UNIFIED_MODE=args.command, HOLODEPLOY_HAND_ARM='true')
        env['HOLODEPLOY_ENV_PRELOADED'] = 'true'
        env.setdefault('HOLODEPLOY_RETARGET', 'auto')
        env.pop('HD_TELEOP_REFERENCE_STREAM', None)
        initial_plan = deployment_plan(source, env)
        if initial_plan['decisions']['collection']['hand_enabled']:
            env['HOLODEPLOY_HAND_CONFIG'] = initial_plan['decisions']['collection']['hand']
            materialize_hand(policy, env, initial_plan)
        profile = ROOT / '.tools/launch' / f'{policy}-{args.command}.yaml'
        body = {'defaults': [str(source)],
                'runtime': {'auto_record_on_activate': recording}, 'recording': {'enabled': recording}}
        if any(s['id'] == 'operator' and s['kind'] == 'operator_xr' for s in initial_plan['brain']):
            # Headset UI follows collection only when this composition has Operator XR.
            body['sources'] = {'operator': {'blueprint': {'collection': 'on' if recording else 'off'}}}
        if recording:
            prep_record(policy, state, env, profile, initial_plan)
        atomic_json(profile, body)
        plan = deployment_plan(profile, env)
        atomic_json(profile.with_suffix('.plan.json'), plan)
        if recording:
            check_record(policy, state, env, profile, plan)
        execute(['bash', 'ops/scripts/authorize.sh',
                 f'{args.command}: {policy}; components: ' + ', '.join(plan['start_order'])], env=env)
        env.update(UNITREE_V14_ALLOW_START='true', UNITREE_V14_DRY_RUN='false', HOLODEPLOY_BODY_PROFILE=str(profile))
        # Keep source and installed binaries stable through the supervised runtime.
        os.set_inheritable(lock.fileno(), True)
        os.execve('/bin/bash', ['bash', str(ROOT / 'ops/runtime/holodeploy_runtime.sh'), 'body'], env)


def materialize_hand(policy, env, plan):
    """Freeze the same resolved hand config for runtime and collection provenance."""
    source = env['HOLODEPLOY_HAND_CONFIG']
    extra = shlex.split(env.get('HOLODEPLOY_HAND_ARGS', ''))
    overrides = []
    for side in ('left', 'right'):
        for field, suffix in (('port', 'PORT'), ('expected_serial', 'SERIAL')):
            value = env.get(f'HD_HAND_{side.upper()}_{suffix}')
            if value:
                overrides.extend(['--set', f'hand.{side}.{field}={json.dumps(value)}'])
    it = iter(extra)
    for arg in it:
        if arg == '--set':
            value = next(it, None)
            if value is None:
                raise RuntimeError('HOLODEPLOY_HAND_ARGS: --set requires KEY=VALUE')
            overrides.extend(['--set', value])
        elif arg.startswith('--set='):
            overrides.append(arg)
    if env.get('HD_HAND_ENABLE_COMMANDS', '').lower() in ('true', '1', 'yes'):
        overrides.extend(['--set', 'hand.enable_commands=true'])
    receiver = plan['decisions']['collection'].get('hand_receiver')
    if receiver is not None:
        # Apply after user transport overrides: an explicitly routed composition
        # must consume that actor's deadline-bearing HDHC commands.
        overrides.extend(['--set', 'hand.command_source=zmq',
                          '--set', 'hand.zmq_command.endpoint=' + json.dumps(receiver['endpoint']),
                          '--set', 'hand.zmq_command.bind=' + json.dumps(receiver['bind']),
                          '--set', 'hand.zmq_command.require_deadline=true'])
    result = execute([ROOT / 'bin/holodeploy-rs', 'config', source, *overrides], env=env, capture=True)
    dest = ROOT / '.tools/launch' / f'{policy}-hand.yaml'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(result.stdout)
    env['HOLODEPLOY_HAND_CONFIG'] = str(dest)


def prep_record(policy, state, env, profile, plan):
    env['HD_BATCH_MANIFEST'] = ''
    env.setdefault('HD_EPISODE_METADATA', str(state / 'session.json'))
    metadata = Path(env['HD_EPISODE_METADATA'])
    if not metadata.exists():
        atomic_json(metadata, {'operator_id': '', 'task_id': '', 'task_name': '', 'instruction': '',
                               'metas': {'scene': '', 'object_config': ''}})
    env.setdefault('HD_CALIBRATION_CONFIG', str(ROOT / 'data/camera_calibration.yaml'))
    config = ROOT / '.tools/launch' / f'{policy}-collect.yaml'
    collection = plan['decisions']['collection']
    models = list(dict.fromkeys(m['path'] for m in plan['controller']['models']))
    atomic_json(config, {'defaults': [collection['config'], env['HD_CALIBRATION_CONFIG']],
                        'robot_id': env.get('HD_ROBOT_ID', os.uname().nodename),
                        'teleop_stream': {'required': collection['teleop_stream_required']},
                        'episode': {'require_metadata': True, 'metadata_file': str(metadata),
                                    'require_sonic_token': collection['require_sonic_token'], 'preserve_raw_episodes': True},
                        'provenance': {'require_batch_manifest': collection['require_batch_manifest'],
                                       'batch_manifest': '${HD_BATCH_MANIFEST:-}',
                                       'controller_files': [str(profile)] +
                                                           ([env['HOLODEPLOY_HAND_CONFIG']] if env.get('HOLODEPLOY_HAND_CONFIG') else []) +
                                                           ([str(ROOT / 'ops/source_identity.json')]
                                                            if (ROOT / 'ops/source_identity.json').exists() else []),
                                       'model_files': models, 'extra': {'policy': policy,
                                           'label_mode': collection['label_mode'],
                                           'external_sonic_latent': collection.get('external_sonic_latent', False),
                                           'hand_receiver': collection.get('hand_receiver')}}})
    env['HOLODEPLOY_COLLECT_CONFIG'] = str(config)


def check_record(policy, state, env, profile, plan):
    py = python(env)
    execute([py, 'scripts/check_sonic_collection_preparation.py', '--metadata', env['HD_EPISODE_METADATA'],
             '--collect-config', env['HOLODEPLOY_COLLECT_CONFIG']], env=env)
    if plan['decisions']['collection']['require_batch_manifest']:
        batch = state / 'batches' / dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
        env['HD_BATCH_MANIFEST'] = str(batch / 'manifest.json')
        execute([py, '-m', 'holodeploy.collection.batch', '--profile', profile,
                 '--hand-config', env['HOLODEPLOY_HAND_CONFIG'], '--collect-config', env['HOLODEPLOY_COLLECT_CONFIG'],
                 '--urdf', env.get('HD_ROBOT_URDF', str(ROOT / 'assets/robots/unitree_g1/urdf/g1_29dof_rev_1_0.urdf')),
                 '--binary-dir', ROOT / 'bin', '--out', batch], env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', metavar='{status,stop}',
                        choices=['sync', 'build', 'run', 'record', 'status', 'stop', '_receive-identity'])
    parser.add_argument('--ip', default=os.environ.get('IP', ''))
    parser.add_argument('--user', default=os.environ.get('ROBOT_USER', 'unitree'))
    parser.add_argument('--directory', default=os.environ.get('ROBOT_DIR', 'ws/holodeploy'))
    parser.add_argument('--policy', default=os.environ.get('POLICY', ''))
    parser.add_argument('--profile', default=os.environ.get('HOLODEPLOY_PROFILE', ''),
                        help='explicit composition profile; POLICY only names the session directory')
    parser.add_argument('--jobs', type=int, default=int(os.environ.get('JOBS', '4')))
    args = parser.parse_args()
    if args.command == 'record':
        parser.error("record is currently unsupported in the open-source deploy.py entrypoint. "
                     "No deployment was started.")
    if args.command not in ('status', 'stop'):
        raise RuntimeError('The legacy Thor build/sync/run entrypoint was removed. '
                           'Use make rust-build or the Orin JP5 payload/session entrypoints.')
    if args.command == '_receive-identity':
        receive_identity()
    elif args.command == 'sync':
        sync(args)
    else:
        env = environment()
        if args.command == 'build':
            if args.jobs < 1:
                raise RuntimeError('JOBS must be positive')
            build(args, env)
        elif args.command in ('run', 'record'):
            launch(args, env)
        else:
            if args.command == 'status':
                manifest_path = ROOT / 'deploy-manifest.json'
                built = json.loads(manifest_path.read_text()).get('unified_deployment', {}) if manifest_path.exists() else {}
                print(f"holodeploy version={built.get('version') or 'unknown'} built_at={built.get('built_at') or 'never'}", flush=True)
            execute(['bash', 'ops/runtime/holodeploy_runtime.sh', 'stop-owned' if args.command == 'stop' else 'status'], env=env)


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(f'deploy: {Path(error.cmd[0]).name} failed (exit {error.returncode})', file=sys.stderr)
        sys.exit(1)
    except (RuntimeError, OSError, ValueError) as error:
        print(f'deploy: {error}', file=sys.stderr)
        sys.exit(1)
