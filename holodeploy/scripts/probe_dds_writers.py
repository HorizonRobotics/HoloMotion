"""PASSIVE: list every DDS writer (publisher) of rt/lowstate and rt/lowcmd with its
participant's host/process (Cyclone participant properties), and per-writer message
rates for rt/lowstate. Creates readers only.

    python probe_dds_writers.py <nic> [seconds]
"""

import re
import sys
import time
from collections import Counter

from cyclonedds.builtin import (
    BuiltinDataReader,
    BuiltinTopicDcpsParticipant,
    BuiltinTopicDcpsPublication,
)
from cyclonedds.qos import Policy, Qos
from cyclonedds.sub import DataReader
from cyclonedds.topic import Topic
from unitree_sdk2py.core.channel import ChannelFactory, ChannelFactoryInitialize
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

nic = sys.argv[1]
dur = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
ChannelFactoryInitialize(0, nic)
dp = ChannelFactory()._ChannelFactory__participant  # the participant bound to `nic`

pubs_r = BuiltinDataReader(dp, BuiltinTopicDcpsPublication)
parts_r = BuiltinDataReader(dp, BuiltinTopicDcpsParticipant)
state_r = DataReader(dp, Topic(dp, "rt/lowstate", LowState_), Qos(Policy.History.KeepLast(1000)))
time.sleep(2.0)  # discovery

parts = {}
for p in parts_r.take(N=1000):
    parts[str(p.key)] = str(p.qos)
writers = {}
for w in pubs_r.take(N=1000):
    if w.topic_name in ("rt/lowstate", "rt/lowcmd"):
        writers[str(w.key)] = (w.topic_name, str(w.participant_key), w.type_name)

state_r.take(N=5000)  # drain samples buffered during discovery
counts = Counter()
ticks = {}
t_end = time.monotonic() + dur
while time.monotonic() < t_end:
    for s in state_r.take(N=200):
        h = s.sample_info.publication_handle
        counts[h] += 1
        ticks.setdefault(h, []).append(int(s.tick))
    time.sleep(0.002)

print(f"participants discovered: {len(parts)}")
def prop(q, k):
    m = re.search(r'Property\(key="%s", value="([^"]*)"\)' % k, q)
    return m.group(1) if m else "?"
summary = Counter()
for q in parts.values():
    addrs = [a.split("@")[0].split("/")[1].split(":")[0] for a in prop(q, "__NetworkAddresses").split(",") if a.startswith("udp/") and not a.startswith("udp/239.")]
    summary[(prop(q, "__Hostname"), ",".join(sorted(set(addrs))), prop(q, "__ProcessName"))] += 1
for (host, addr, proc), n in sorted(summary.items()):
    print(f"   participant host={host:14s} addr={addr:18s} process={proc} x{n}")
for _wk, (topic, pk, tn) in sorted(writers.items(), key=lambda x: x[1][0]):
    q = parts.get(pk, "?")
    print(f"WRITER topic={topic} type={tn}\n   participant={pk}\n   participant_qos={q[:600]}")
print("rt/lowstate samples per writer handle:")
for h, n in counts.items():
    tk = ticks[h]
    steps = Counter(b - a for a, b in zip(tk, tk[1:])).most_common(3)
    print(f"   handle={h} n={n} rate={n / dur:.1f}Hz tick_steps={steps} last_tick={tk[-1]}")
