"""Foreground priority, pressure admission and CPU producer lifetimes."""

import copy
import threading

import pytest

from holomotion.src.training.spare_resources import (
    SpareResourceGate,
    resource_sample,
)


def sample(*, usage=0, throttled=0, io=0, missing=()):
    return {
        "monotonic_s": 1 + usage / 1e6,
        "missing": list(missing),
        "cpu.max": "800000 100000",
        "cpu.stat": f"usage_usec {usage}\nnr_throttled {throttled}",
        "cpu.pressure": "some total=999\nfull total=999",
        "io.pressure": f"some total={io}\nfull total=0",
        "memory.pressure": "some total=0\nfull total=0",
        "memory.current": "100",
        "memory.max": "1000",
        "host_memory_available_bytes": 10000,
    }


@pytest.fixture
def gate():
    result = SpareResourceGate(2, memory_reserve_bytes=100, sample=sample())
    result._stop.set()
    result._thread.join()
    result.set_phase("training")
    try:
        yield result
    finally:
        result.close()


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"throttled": 1}, "cpu_quota_throttled"),
        ({"io": 1}, "io.pressure"),
        ({"missing": ["cpu.stat"]}, "resource_observation_missing"),
    ],
)
def test_pressure_or_unknown_resources_pause_producers(gate, changes, reason):
    before, current = sample(), sample(usage=100000, **changes)
    slots, reasons = gate._admission(before, current, 0)
    assert slots == 0
    assert reason in reasons


def test_cpu_pressure_alone_does_not_starve_idle_quota(gate):
    before, current = sample(), sample(usage=100000)
    before["cpu.pressure"] = "some total=0\nfull total=0"
    slots, reasons = gate._admission(before, current, 0)
    assert slots == 2 and not reasons


def test_foreground_bypasses_pause_and_shutdown_drains_nested_worker(gate):
    gate.allowed.value = 0
    with gate.unit():
        assert gate.active.value == 0
    entered = threading.Event()

    def worker():
        with gate.unit(), gate.unit():
            assert gate.active.value == 1
            entered.set()

    thread = threading.Thread(target=worker)
    thread.start()
    assert not entered.wait(0.03)
    gate.close()
    thread.join(1)
    assert entered.is_set() and not thread.is_alive()
    assert gate.active.value == 0


def test_unknown_work_requires_quiet_baseline_and_rate_loss_reduces_work(gate):
    gate.units.value += 1
    gate.observe_foreground((10, 4, 4, False), 1)
    assert gate._rate_limit == 0
    gate.observe_foreground((10, 4, 4, False), 1)
    assert gate._rate_limit == 1
    gate.units.value += 1
    gate.observe_foreground((10, 4, 4, False), 1 / 0.94)
    assert gate._rate_limit == 0
    assert gate.summary()["last_foreground_window"][
        "foreground_rate_ratio"
    ] == pytest.approx(0.94)


def test_compile_windows_cannot_calibrate_training_rate(gate):
    gate.observe_foreground((10, 4, 4, False), 1, compilation_s=0.1)
    assert not gate.foreground_windows()
    assert not gate._baselines


def test_pressure_stays_in_owned_scope_when_accounting_uses_parent(tmp_path):
    accounting, owned = tmp_path / "accounting", tmp_path / "owned"
    accounting.mkdir()
    owned.mkdir()
    for name in (
        "cpu.stat",
        "io.stat",
        "cpu.pressure",
        "io.pressure",
        "memory.pressure",
        "memory.current",
        "memory.max",
        "cpu.max",
    ):
        (accounting / name).write_text("parent")
    for name in ("cpu.pressure", "io.pressure", "memory.pressure"):
        (owned / name).write_text("owned")
    result = resource_sample(accounting, pressure_root=owned)
    assert not result["missing"]
    assert result["cpu.stat"] == "parent"
    assert result["io.pressure"] == result["memory.pressure"] == "owned"


def sample_without_pressure(tmp_path):
    group, block = tmp_path / "group", tmp_path / "block"
    group.mkdir()
    (block / "8:0").mkdir(parents=True)
    values = sample()
    for name in ("cpu.stat", "cpu.max", "memory.current", "memory.max"):
        (group / name).write_text(values[name])
    (group / "io.stat").write_text("8:0 rbytes=1 wbytes=2 rios=1 wios=1")
    (group / "memory.events").write_text("low 0\nhigh 0\nmax 0\noom 0")
    (block / "8:0/stat").write_text("1 0 1 0 1 0 1 0 0 20 30")
    return group, block


def test_no_pressure_files_use_actual_block_and_memory_counters(
    gate, tmp_path
):
    group, block = sample_without_pressure(tmp_path)
    before = resource_sample(group, pressure_root=group, block_root=block)
    assert not before["missing"]
    assert set(before["pressure_unavailable"]) == {
        "cpu.pressure",
        "io.pressure",
        "memory.pressure",
    }
    assert "io.pressure" not in before
    assert before["block_io"]["8:0"]["weighted_io_ms"] == 30
    current = copy.deepcopy(before)
    current["monotonic_s"] += 1
    assert gate._admission(before, current, 0) == (2, [])
    current["block_io"]["8:0"]["in_flight"] = 1
    assert gate._admission(before, current, 0)[0] == 0
    current["block_io"]["8:0"]["in_flight"] = 0
    current["block_io"]["8:0"]["weighted_io_ms"] += 1
    assert gate._admission(before, current, 0)[0] == 0


def test_no_pressure_files_back_off_on_memory_events(gate, tmp_path):
    group, block = sample_without_pressure(tmp_path)
    before = resource_sample(group, pressure_root=group, block_root=block)
    current = copy.deepcopy(before)
    current["monotonic_s"] += 1
    current["memory.events"] = "low 0\nhigh 1\nmax 0\noom 0"
    slots, reasons = gate._admission(before, current, 0)
    assert slots == 0 and "cgroup_memory_event" in reasons


def test_no_pressure_and_no_alternative_observation_stays_closed(
    gate, tmp_path
):
    group, block = sample_without_pressure(tmp_path)
    (block / "8:0/stat").unlink()
    (group / "memory.events").unlink()
    observed = resource_sample(
        group,
        pressure_root=group,
        block_root=block,
        diskstats=tmp_path / "unavailable",
    )
    assert "block_io:8:0" in observed["missing"]
    assert "memory.events" in observed["missing"]
    before = copy.deepcopy(observed)
    observed["monotonic_s"] += 1
    assert gate._admission(before, observed, 0)[0] == 0


def test_block_counters_use_proc_when_sysfs_is_hidden(tmp_path):
    group, block = sample_without_pressure(tmp_path)
    (block / "8:0/stat").unlink()
    proc = tmp_path / "diskstats"
    proc.write_text("8 0 disk 1 0 1 0 1 0 1 0 0 20 30\n")
    observed = resource_sample(
        group,
        pressure_root=group,
        block_root=block,
        diskstats=proc,
    )
    assert not observed["missing"]
    assert observed["io_counter_sources"]["8:0"] == str(proc)
    assert observed["block_io"]["8:0"]["weighted_io_ms"] == 30
