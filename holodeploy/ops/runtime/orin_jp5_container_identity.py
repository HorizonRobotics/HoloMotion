#!/usr/bin/env python3
"""Give the non-root session UID an NSS identity without changing host or image."""
import argparse
import json
import os
import subprocess
from pathlib import Path


def account_files(passwd, group, uid, gid):
    if uid <= 0 or gid <= 0:
        raise ValueError('JP5 session requires a non-root UID and GID')
    users = [line.split(':') for line in passwd.splitlines() if line]
    groups = [line.split(':') for line in group.splitlines() if line]
    if any(len(row) != 7 for row in users) or any(len(row) != 4 for row in groups):
        raise ValueError('invalid image passwd/group files')
    # Preserve image service accounts; replace only our name/numeric UID.
    users = [row for row in users if row[0] != 'holodeploy' and int(row[2]) != uid]
    users.append(['holodeploy', 'x', str(uid), str(gid), 'HoloDeploy session', '/holodeploy/home', '/bin/bash'])
    # Keep device group names (video/dialout) even when one is the primary GID.
    if not any(int(row[2]) == gid for row in groups):
        name = 'holodeploy'
        while any(row[0] == name for row in groups):
            name += '_session'
        groups.append([name, 'x', str(gid), ''])
    return {name: ''.join(':'.join(row) + '\n' for row in rows)
            for name, rows in [('passwd', users), ('group', groups)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--image', required=True)
    args = parser.parse_args()
    uid, gid = os.getuid(), os.getgid()
    # Isolated, read-only inspection: no host network/devices/mounts or robot SDK.
    result = subprocess.run([
        'docker', 'run', '--rm', '--runtime', 'runc', '--network', 'none',
        '--read-only', '--cap-drop', 'ALL', '--user', f'{uid}:{gid}',
        '--entrypoint', '/opt/venv/bin/python', args.image, '-I', '-c',
        'import json; from pathlib import Path; '
        'print(json.dumps({n: Path("/etc", n).read_text() for n in ("passwd", "group")}))',
    ], check=True, capture_output=True, text=True)
    files = account_files(**json.loads(result.stdout), uid=uid, gid=gid)
    dest = args.base / 'site/container-identity'
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        temp = dest / (name + '.tmp')
        temp.write_text(data)
        temp.chmod(0o644)
        temp.replace(dest / name)
    print(f'Container NSS: holodeploy uid={uid} gid={gid} home=/holodeploy/home', flush=True)


if __name__ == '__main__':
    main()
