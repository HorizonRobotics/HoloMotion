"""Scheduling background work must not lower the training thread priority."""

import json
import subprocess
import sys

import pytest

from holomotion.src.training.background_io import cpu_scheduling_context


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux nice")
def test_background_thread_priority_does_not_modify_training_main():
    # Isolate this actual scheduling check from the pytest process: lowering
    # nice cannot always be undone without privileges if a regression occurs.
    code = """
import json, os, threading
from holomotion.src.training.background_io import lower_background_io_priority
before = os.getpriority(os.PRIO_PROCESS, os.getpid())
protected = lower_background_io_priority()
assert protected['reason'] == 'Training main thread protected'
result = []
t = threading.Thread(
    target=lambda: result.append(lower_background_io_priority())
)
t.start(); t.join()
assert os.getpriority(os.PRIO_PROCESS, os.getpid()) == before
print(json.dumps(result[0]))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        text=True,
        capture_output=True,
        check=True,
    )
    state = json.loads(result.stdout)
    if "nice_after" not in state:
        pytest.skip("Host prohibits background scheduling: " + str(state))
    assert state["nice_after"] == 19


def test_cpu_observations_keep_raw_quota_and_throttling(monkeypatch):
    from pathlib import Path

    def read(path):
        if str(path) == "/sys/fs/cgroup/cpu.max":
            return "250000 100000\n"
        if str(path) == "/sys/fs/cgroup/cpu.stat":
            return "usage_usec 1234\nnr_throttled 3\nthrottled_usec 600\n"
        raise FileNotFoundError(path)

    monkeypatch.setattr(Path, "read_text", read)
    observed = cpu_scheduling_context()
    assert observed["cgroup_quota_cpus"] == 2.5
    assert observed["cgroup_cpu_stat"]["nr_throttled"] == 3
    assert observed["cgroup_cpu_stat"]["throttled_usec"] == 600
    assert observed["process_cpu_s"] >= 0
