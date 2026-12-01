#!/usr/bin/env python3
"""Read-only cross-host UTC audit; persist task readiness, never change either clock.

Run on the NTP-synchronized workstation after the operator corrects robot NTP.
A known UTC mismatch blocks JP5 start until this audit passes. Existing recorder
clock checks are unchanged. All target writes stay under ~/ws/holodeploy/site.
"""
import argparse
import json
import platform
import re
import shlex
import subprocess
import time

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('host')
a = ap.parse_args()
if a.host.startswith('-'):
    ap.error('host must not be an ssh option')
if platform.machine() != 'x86_64':
    raise SystemExit('run this audit on the x86_64 ubuntu workstation, not on Orin')
local_ntp = subprocess.check_output(['timedatectl', 'show', '-p', 'NTPSynchronized', '--value'], text=True).strip()
if local_ntp != 'yes':
    raise SystemExit('workstation is not NTP synchronized; cannot establish a UTC reference')
code = '''import time,json,subprocess
wall=time.time()
ntp=subprocess.check_output(['timedatectl','show','-p','NTPSynchronized','--value'],text=True).strip()
p=subprocess.run(['chronyc','tracking'],capture_output=True,text=True)
print(json.dumps(dict(wall=wall,ntp=ntp,chrony=p.stdout)))
'''
samples = []
for _ in range(3):
    t0 = time.time()
    remote = json.loads(subprocess.check_output(['ssh', '-o', 'BatchMode=yes', a.host,
                                                shlex.join(['python3', '-c', code])], text=True))
    t1 = time.time()
    samples.append(dict(round_trip_s=t1-t0, offset_s=remote['wall']-(t0+t1)/2, **remote))
best = min(samples, key=lambda x: x['round_trip_s'])
tracking = re.search(r'System time\s*:\s*([0-9.eE+-]+) seconds', best['chrony'])
tracking_offset = float(tracking[1]) if tracking else None
ok = (best['ntp'] == 'yes' and best['round_trip_s'] < 1 and abs(best['offset_s']) + best['round_trip_s']/2 <= 2
      and tracking_offset is not None and abs(tracking_offset) <= 2
      and re.search(r'Leap status\s*:\s*Normal', best['chrony']) is not None)
proof = dict(format='holodeploy.jp5.clock/1', ok=ok, checked_utc=time.time(), reference='ubuntu workstation (NTP synchronized)',
             maximum_offset_s=2, **best)
write_code = '''import json,pathlib,sys
v=json.load(sys.stdin)
site=pathlib.Path.home()/'ws/holodeploy/site';site.mkdir(parents=True,exist_ok=True)
block=site/'clock-blocked.json'
for p in (block,site/'clock-check.json'):
 if p.exists() and json.loads(p.read_text()).get('format')!='holodeploy.jp5.clock/1':
  raise SystemExit('refusing to replace an unmanaged clock file: '+str(p))
p=site/'clock-check.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2)+'\\n');tmp.replace(p)
if v['ok']:
 if block.exists():block.unlink()
else:
 tmp=block.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2)+'\\n');tmp.replace(block)
'''
subprocess.run(['ssh', '-o', 'BatchMode=yes', a.host, shlex.join(['python3', '-c', write_code])],
               input=json.dumps(proof), text=True, check=True)
print(json.dumps(proof, indent=2))
raise SystemExit(0 if ok else 2)
