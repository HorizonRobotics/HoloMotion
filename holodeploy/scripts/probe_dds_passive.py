"""PASSIVE DDS probe: subscribes rt/lowstate and rt/lowcmd, never publishes anything.

    python probe_dds_passive.py <nic> [seconds] [out.npz]

With `out.npz` it also records the time series (lowstate: t, q, dq, tau_est, mode;
lowcmd from any publisher: t, kp, kd, q) for offline analysis, e.g. what the motor
board does when lowcmd stops (docs/controller/deployment_g1_backpack.md §9.4).

Reports lowstate rate / tick continuity / CRC validity / mode_machine, and whether any
process is currently publishing rt/lowcmd (count, rate, CRC).
"""

import sys
import threading
import time

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

nic = sys.argv[1]
dur = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
out = sys.argv[3] if len(sys.argv) > 3 else None
rec = {"ls_t": [], "ls_q": [], "ls_dq": [], "ls_tau": [], "ls_mode": [], "lc_t": [], "lc_kp": [], "lc_kd": [], "lc_q": []}
crc = CRC()
lock = threading.Lock()
ls = {"n": 0, "crc_ok": 0, "t": [], "ticks": [], "mode_machine": set(), "q0": None}
lc = {"n": 0, "crc_ok": 0, "t": []}


def on_state(m):
    now = time.monotonic()
    with lock:
        ls["n"] += 1
        ls["crc_ok"] += int(crc.Crc(m) == m.crc)
        ls["t"].append(now)
        ls["ticks"].append(int(m.tick))
        ls["mode_machine"].add(int(m.mode_machine))
        if out:
            ms = m.motor_state
            rec["ls_t"].append(now)
            rec["ls_q"].append([ms[i].q for i in range(29)])
            rec["ls_dq"].append([ms[i].dq for i in range(29)])
            rec["ls_tau"].append([ms[i].tau_est for i in range(29)])
            rec["ls_mode"].append([ms[i].mode for i in range(29)])
        if ls["q0"] is None:
            ls["q0"] = [round(m.motor_state[i].q, 3) for i in range(29)]
            ls["imu"] = [round(v, 4) for v in m.imu_state.quaternion]


def on_cmd(m):
    now = time.monotonic()
    with lock:
        lc["n"] += 1
        lc["crc_ok"] += int(crc.Crc(m) == m.crc)
        lc["t"].append(now)
        if out:
            mc = m.motor_cmd
            rec["lc_t"].append(now)
            rec["lc_kp"].append([mc[i].kp for i in range(29)])
            rec["lc_kd"].append([mc[i].kd for i in range(29)])
            rec["lc_q"].append([mc[i].q for i in range(29)])


ChannelFactoryInitialize(0, nic)
s1 = ChannelSubscriber("rt/lowstate", LowState_)
s1.Init(on_state, 10)
s2 = ChannelSubscriber("rt/lowcmd", LowCmd_)
s2.Init(on_cmd, 10)
time.sleep(1.0)  # discovery
with lock:
    for d in (ls, lc):
        d["n"] = 0
        d["crc_ok"] = 0
        d["t"] = []
    ls["ticks"] = []
time.sleep(dur)
with lock:
    t = ls["t"]
    dts = [b - a for a, b in zip(t, t[1:])]
    ticks = ls["ticks"]
    tick_steps = sorted({b - a for a, b in zip(ticks, ticks[1:])})[:5]
    print(f"lowstate: msgs={ls['n']} rate={ls['n'] / dur:.1f}Hz crc_ok={ls['crc_ok']}/{ls['n']}")
    if dts:
        dts_ms = sorted(x * 1e3 for x in dts)
        p = lambda q: dts_ms[min(len(dts_ms) - 1, int(q * len(dts_ms)))]  # noqa: E731
        print(f"lowstate interarrival ms: p50={p(0.5):.2f} p99={p(0.99):.2f} max={dts_ms[-1]:.2f}")
    print(f"lowstate tick steps (first distinct): {tick_steps}  mode_machine={sorted(ls['mode_machine'])}")
    print(f"lowstate first q[0:29]={ls['q0']}")
    print(f"lowstate imu quat={ls.get('imu')}")
    print(f"lowcmd (other publishers): msgs={lc['n']} rate={lc['n'] / dur:.1f}Hz crc_ok={lc['crc_ok']}")

if out:
    import numpy as np

    with lock:
        np.savez_compressed(out, **{k: np.asarray(v, dtype=np.float64) for k, v in rec.items()})
    print(f"recorded {len(rec['ls_t'])} lowstate / {len(rec['lc_t'])} lowcmd samples -> {out}")
