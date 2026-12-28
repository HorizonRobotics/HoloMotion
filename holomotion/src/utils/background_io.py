"""Linux background scheduling, without changing the training thread."""

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path


def lower_background_io_priority(*, allow_process_main=False):
    """Apply lowest normal CPU priority and idle disk I/O to this thread.

    Linux nice values are per-thread. Dedicated DataLoader processes may opt
    in on their main thread; caller-side bootstrap must never do so.
    I/O class is a disk-scheduler request, not a network or GPU bandwidth cap.
    """
    tid = threading.get_native_id()
    state = dict(process_id=os.getpid(), native_thread_id=tid, errors=[])
    if not sys.platform.startswith("linux"):
        return dict(state, supported=False, reason="Linux scheduling required")
    if (
        threading.current_thread() is threading.main_thread()
        and not allow_process_main
    ):
        return dict(
            state, supported=False, reason="Training main thread protected"
        )
    state["supported"] = True
    try:
        state["nice_before"] = os.getpriority(os.PRIO_PROCESS, tid)
        os.setpriority(os.PRIO_PROCESS, tid, 19)
        state["nice_after"] = os.getpriority(os.PRIO_PROCESS, tid)
    except OSError as error:
        state["errors"].append(str(error))
    tool = shutil.which("ionice")
    state["idle_io_applied"] = False
    if tool is None:
        state["errors"].append("ionice unavailable")
    else:
        try:
            result = subprocess.run(
                [tool, "-c", "3", "-p", str(tid)],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if result.returncode == 0:
                observed = subprocess.run(
                    [tool, "-p", str(tid)],
                    capture_output=True,
                    text=True,
                    timeout=2,
                    env=dict(os.environ, LC_ALL="C"),
                )
                state["io_priority_readback"] = observed.stdout.strip()
                state["idle_io_applied"] = (
                    observed.returncode == 0
                    and observed.stdout.strip().lower().startswith("idle")
                )
                if not state["idle_io_applied"]:
                    state["errors"].append("Idle I/O readback not confirmed")
            if result.returncode:
                state["errors"].append(result.stderr.strip()[:200])
        except (OSError, subprocess.TimeoutExpired) as error:
            state["errors"].append(str(error))
    return state


def cpu_scheduling_context():
    """CPU-only observations; no waits for I/O completion or GPU work."""
    result = dict(
        observed_monotonic_s=time.monotonic(),
        observed_wall_unix_s=time.time(),
        process_cpu_s=time.process_time(),
        logical_host_cpus=os.cpu_count(),
        unavailable=[],
    )
    try:
        result["affinity_cpus"] = len(os.sched_getaffinity(0))
        result["main_thread_nice"] = os.getpriority(
            os.PRIO_PROCESS, os.getpid()
        )
        result["calling_thread_nice"] = os.getpriority(
            os.PRIO_PROCESS, threading.get_native_id()
        )
    except (AttributeError, OSError) as error:
        result["unavailable"].append(str(error))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        result["cgroup_cpu_max"] = [quota, period]
        result["cgroup_quota_cpus"] = (
            None if quota == "max" else int(quota) / int(period)
        )
        result["cgroup_cpu_stat"] = {
            key: int(value)
            for key, value in (
                line.split()
                for line in Path("/sys/fs/cgroup/cpu.stat")
                .read_text()
                .splitlines()
            )
        }
    except (OSError, ValueError) as error:
        result["unavailable"].append(str(error))
    result["scope"] = (
        "Observed process CPU, affinity and mounted cgroup. Unlimited cgroups "
        "may describe the host, not a dedicated job CPU quota."
    )
    return result
