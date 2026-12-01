#!/usr/bin/env bash
# OPERATOR ONLY: root permission is required. The assistant must not execute this.
# Persistent Orin chrony source change + UTC step; changes only the known old source.
set -euo pipefail
SCRIPT_PATH="$(readlink -f -- "${BASH_SOURCE[0]}")"
BASE="${HOLODEPLOY_BASE:-$(cd -- "$(dirname -- "$SCRIPT_PATH")/../../../.." && pwd)}"
[[ "$EUID" == 0 && -t 0 ]] || { echo "Operator: run sudo bash $BASE/current/ops/runtime/orin_jp5_fix_time_source.sh in your terminal" >&2; exit 2; }
[[ "$(uname -m)" == aarch64 ]] || { echo "Orin only" >&2; exit 2; }
# Workstation relay address is site configuration; parse it, never source a user file as root.
ENV_FILE="$BASE/site/robot.env"; [[ -f "$ENV_FILE" ]] || ENV_FILE="$BASE/site/session.env"  # old name
SOURCE="$(sed -n 's/^export HOLODEPLOY_NTP_SOURCE=\([0-9.]*\)[[:space:]]*\(#.*\)\{0,1\}$/\1/p' "$ENV_FILE" 2>/dev/null | tail -n 1)"
[[ "$SOURCE" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || { echo "Set export HOLODEPLOY_NTP_SOURCE=<workstation relay IPv4> in $BASE/site/robot.env" >&2; exit 2; }
OLD_SOURCE="$(sed -n 's/^export HOLODEPLOY_NTP_OLD_SOURCE=\([0-9.]*\).*/\1/p' "$ENV_FILE" 2>/dev/null | tail -n 1)"
[[ "$OLD_SOURCE" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || { echo 'Set HOLODEPLOY_NTP_OLD_SOURCE to the current server IPv4 in site/robot.env' >&2; exit 2; }
if [[ -n "$(docker ps -q)" ]] || pgrep -x holodeploy-rs >/dev/null || pgrep -x holodeploy-guar >/dev/null; then
  echo "A container or robot runtime is active; no clock changes made. Have the operator assess it." >&2
  exit 3
fi
echo "Will replace ONLY chrony source $OLD_SOURCE with $SOURCE port 60123."
echo "This workstation relay must remain online. The clock steps to the relay time (may jump)."
read -r -p 'Confirm recording/control are stopped; type FIX_TIME: ' confirm
[[ "$confirm" == FIX_TIME ]] || exit 4
mkdir -p "$BASE/site/time-backups"
python3 - "$BASE" "$SOURCE" "$OLD_SOURCE" <<'CONFIG'
from pathlib import Path
import datetime,ipaddress,re,shutil,subprocess,sys
base=Path(sys.argv[1]); source=str(ipaddress.IPv4Address(sys.argv[2])); old_source=str(ipaddress.IPv4Address(sys.argv[3]))
# Read-only NTP query verifies a synchronized relay BEFORE changing the system config.
import socket,struct,time
sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sock.settimeout(3)
request=bytearray(48);request[0]=0x23;now=time.time()
struct.pack_into('!II',request,40,int(now)+2208988800,int(now%1*2**32))
sock.sendto(request,(source,60123));data,peer=sock.recvfrom(512);sock.close()
if len(data)<48 or data[0]>>6==3 or data[0]&7!=4 or not 1<=data[1]<=15 or data[24:32]!=request[40:48]:
 raise SystemExit('relay NTP response is not synchronized/valid; config unchanged')
path=Path('/etc/chrony/chrony.conf'); text=path.read_text()
new=f'server {source} port 60123 iburst minpoll 4 maxpoll 6'
old=rf'(?m)^server[ \t]+{re.escape(old_source)}(?:[ \t]+[^\n]*)?$'
updated,count=re.subn(old,new,text)
if count!=1:
 if new not in text.splitlines(): raise SystemExit('unexpected chrony source config; refusing to replace it')
 updated=text
sources=[line.strip() for line in updated.splitlines() if re.match(r'^\s*(server|pool|peer)\s+',line)]
if sources!=[new]: raise SystemExit('unexpected additional NTP sources; operator must review them')
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
backup=base/'site/time-backups'/('chrony.conf.'+stamp)
shutil.copy2(path,backup)
prepared=base/'site/time-backups/chrony.conf.proposed';prepared.write_text(updated)
# JP5 has chrony 3.5, which has no -p. Validate the changed server directive
# with an isolated -Q probe (prints offset, NEVER corrects the clock).
probe=base/'tmp/chrony-relay-probe.conf'
probe.write_text(new+'\n'+f'pidfile {base}/tmp/chrony-relay-probe.pid\ncmdport 0\nport 0\n')
check=subprocess.run(['chronyd','-Q','-u','unitree','-t','8','-f',str(probe)],capture_output=True,text=True,timeout=12)
(base/'logs/chrony-relay-probe.log').write_text(check.stdout+check.stderr)
if check.returncode: raise SystemExit('chrony 3.5 relay probe failed; system config unchanged: '+check.stderr)
if updated!=text: path.write_text(updated)
print('original chrony config saved:',backup)
CONFIG
systemctl restart chrony
for attempt in {1..30}; do
  if chronyc -n tracking | grep -Fq "($SOURCE)"; then
    chronyc makestep
    chronyc waitsync 20 0.05 0 1
    chronyc -n tracking
    date -u
    echo 'Run workstation UTC audit to clear the managed readiness block.'
    exit 0
  fi
  sleep 1
done
echo 'Relay not selected; inspect chronyc -n sources/tracking. No readiness block removed.' >&2
exit 5
