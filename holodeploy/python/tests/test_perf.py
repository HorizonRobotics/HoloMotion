"""CPU accounting, Thor telemetry, and safe sampler lifecycle without any robot."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/perf.py"
spec = importlib.util.spec_from_file_location("perf_monitor", SCRIPT)
perf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(perf)


def test_cpu_guest_is_not_double_counted_and_percent_is_whole_machine():
    before = perf.cpu_counters("cpu 100 0 100 800 0 0 0 0 50 0\ncpu0 50 0 50 400 0 0 0 0 25 0")
    after = perf.cpu_counters("cpu 130 0 120 850 0 0 0 0 60 0\ncpu0 65 0 60 425 0 0 0 0 30 0")
    assert before["cpu"] == (1000, 800)
    assert perf.cpu_usage(before, after) == {"cpu": 50.0, "cpu0": 50.0}


def test_proc_name_parentheses_do_not_shift_pid_identity_or_cpu_fields():
    text = Path("/proc/self/stat").read_text()
    renamed = text[:text.index("(")] + "(process name (with spaces))" + text[text.rindex(")") + 1:]
    a, b = perf.proc_stat(text), perf.proc_stat(renamed)
    assert a == b and a["start_ticks"] > 0 and a["rss_mb"] > 0


def test_thor_power_temperature_and_missing_gpu_are_not_fabricated():
    line = "RAM 5698/125772MB CPU [0%@972] cpu@36.437C tj@37.718C VDD_GPU 0mW/0mW VIN 17570mW/8785mW"
    data = perf.tegra_fields(line)
    assert data["ram_used_mb"] == 5698
    assert data["temperatures_c"]["cpu"] == 36.437
    assert data["power_w"] == {"VDD_GPU": 0, "VIN": 17.57}
    assert "gpu_util_percent" not in data
    assert perf.tegra_fields("GR3D_FREQ 63%@[918,918]")["gpu_util_percent"] == 63


def test_unsupported_unified_gpu_memory_is_null_instead_of_zero():
    data = perf.nvidia_fields("NVIDIA Thor, 0, 0, [N/A], [N/A], [N/A], [N/A]")
    assert data["util_percent"] == 0
    assert data["memory_used_mb"] is None and data["memory_total_mb"] is None
    assert data["temperature_c"] is None


def test_phase_summaries_do_not_mix_idle_with_active_measurements():
    summary = perf.Summary()
    for phase, fsm, cpu in (("guard_only", None, 2), ("teleop_stack", "ACTIVE", 40),
                            ("teleop_stack", "ACTIVE", 60)):
        summary.add({"phase": phase, "fsm": fsm, "cpu_busy_percent": cpu, "gpu_memory_used_mb": None})
    out = summary.result(True)
    assert out["groups"]["teleop_stack/ACTIVE"]["cpu_busy_percent"]["mean"] == 50
    assert out["groups"]["overall"]["cpu_busy_percent"]["max"] == 60
    assert "gpu_memory_used_mb" not in out["groups"]["overall"]


def test_pid_record_cannot_signal_a_different_program():
    record = {"pid": __import__("os").getpid(), "start_ticks": perf.proc_stat(Path("/proc/self/stat").read_text())["start_ticks"],
              "boot_id": perf.read("/proc/sys/kernel/random/boot_id"), "monitor_script": "/unrelated/perf.py"}
    assert not perf.alive(record)


def test_background_sampling_and_stop_only_own_monitor(tmp_path):
    out = tmp_path / "sample"
    cmd = [sys.executable, str(SCRIPT), "--out", str(out), "--interval", "0.1", "--no-tegra", "--no-nvidia"]
    started = subprocess.run(cmd + ["--background"], check=True, capture_output=True, text=True)
    identity = json.loads(started.stdout)
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            summary = out / "summary.json"
            if summary.exists() and json.loads(summary.read_text())["samples"] >= 1:
                break
            time.sleep(0.05)
        rows = [json.loads(s) for s in (out / "samples.jsonl").read_text().splitlines()]
        assert rows and rows[0]["gpu_memory_used_mb"] is None
        assert rows[0]["cpu_busy_percent"] is not None
        stopped = subprocess.run([sys.executable, str(SCRIPT), "--stop", str(out)], check=True, capture_output=True, text=True)
        assert f"pid={identity['pid']}" in stopped.stdout
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            final = json.loads(summary.read_text())
            if final["running"] is False:
                break
            time.sleep(0.05)
        assert final["running"] is False
        assert (out / "samples.csv").is_file()
        assert json.loads((out / "metadata.json").read_text())["read_only"] is True
    finally:
        subprocess.run([sys.executable, str(SCRIPT), "--stop", str(out)], capture_output=True)


@pytest.mark.parametrize("flag,value", [("--interval", "nan"), ("--duration", "-1"), ("--interval", "0")])
def test_invalid_interval_or_duration_is_rejected(flag, value):
    result = subprocess.run([sys.executable, str(SCRIPT), flag, value], capture_output=True)
    assert result.returncode == 2


def test_rust_retarget_is_counted_with_linux_truncated_comm():
    assert perf.role_for("holodeploy-retarget-rs"[:15], ["/workspace/bin/holodeploy-retarget-rs"]) == "retarget"
    assert "holodeploy-retarget-rs"[:15] in perf.ROLES


def test_orin_uppercase_thermal_fields_and_gpu_utilization():
    data = perf.tegra_fields("RAM 5699/15388MB CPU [29%@1984] GR3D_FREQ 0% CPU@64C GPU@62.156C tj@65.031C")
    assert data["temperatures_c"]["CPU"] == 64
    assert data["temperatures_c"]["GPU"] == 62.156
    assert data["gpu_util_percent"] == 0
    assert data["power_w"] == {}
