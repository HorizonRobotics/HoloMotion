#!/usr/bin/env python3
"""Read-only Linux/Jetson telemetry; never starts/stops a robot or changes clocks.

python3 scripts/perf.py --background --out data/perf/session
python3 scripts/perf.py --status data/perf/session
python3 scripts/perf.py --stop data/perf/session
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROLES = {name[:15]: role for name, role in {  # keys: /proc comm names (15 characters)
    "holodeploy-rs": "policy", "holodeploy-guard": "guard", "holodeploy-hand": "hands",
    "holodeploy-collect": "collector", "holodeploy-cam": "camera", "holodeploy-retarget-rs": "retarget"}.items()}
CSV_FIELDS = ("timestamp_utc", "elapsed_s", "phase", "fsm", "controller", "cpu_busy_percent",
              "stack_cpu_percent", "stack_rss_mb", "stack_pss_mb", "pss_processes", "stack_processes",
              "memory_used_mb", "memory_available_mb", "gpu_util_percent", "gpu_memory_used_mb",
              "gpu_memory_total_mb", "gpu_temp_c", "cpu_temp_c", "max_temp_c", "input_power_w",
              "gpu_power_w", "sampling_ms")


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def cpu_counters(text):
    result = {}
    for line in text.splitlines():
        words = line.split()
        if words and re.fullmatch(r"cpu\d*", words[0]):
            # guest/guest_nice are already included in user/nice.
            values = [int(v) for v in words[1:9]]
            result[words[0]] = (sum(values), values[3] + values[4])
    return result


def cpu_usage(before, after):
    result = {}
    for name, (total, idle) in after.items():
        if name in before:
            delta = total - before[name][0]
            result[name] = round(100 * (delta - idle + before[name][1]) / delta, 3) if delta > 0 else None
    return result


def proc_stat(text):
    end = text.rindex(")")
    values = text[end + 2:].split()
    return {"ticks": int(values[11]) + int(values[12]), "start_ticks": int(values[19]),
            "threads": int(values[17]), "rss_mb": int(values[21]) * os.sysconf("SC_PAGE_SIZE") / 2**20}


def role_for(comm, argv):
    if comm in ROLES:
        return ROLES[comm]
    if "holodeploy.retarget" in argv:
        return "retarget"
    return None


def tegra_fields(text):
    result = {"temperatures_c": {}, "power_w": {}}
    ram = re.search(r"\bRAM (\d+)/(\d+)MB", text)
    if ram:
        result.update(ram_used_mb=int(ram[1]), ram_total_mb=int(ram[2]))
    gpu = re.search(r"\bGR3D_FREQ (\d+)%", text)
    if gpu:
        result["gpu_util_percent"] = int(gpu[1])
    for name, val in re.findall(r"([\w-]+)@(-?[\d.]+)C", text):
        result["temperatures_c"][name] = float(val)
    for name, val in re.findall(r"\b([A-Z][A-Z0-9_]*) (\d+)mW/\d+mW", text):
        result["power_w"][name] = int(val) / 1000
    return result


def nvidia_fields(text):
    values = next(csv.reader([text]))
    if len(values) != 7:
        return None
    name, util, memutil, total, used, temp, power = (v.strip() for v in values)
    return {"name": name, "util_percent": number(util), "memory_util_percent": number(memutil),
            "memory_total_mb": number(total), "memory_used_mb": number(used),
            "temperature_c": number(temp), "power_w": number(power)}


class RawFeed:
    """A persistent vendor utility; its IO cannot stall the monitoring loop."""
    def __init__(self, argv, path, parser):
        self.latest = None
        self.error = None
        self.proc = None
        self.path = path
        self.parser = parser
        self.thread = None
        if not argv:
            return
        try:
            self.errors = path.with_suffix(".stderr").open("a")
            self.proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                         stderr=self.errors, text=True, bufsize=1)
            self.thread = threading.Thread(target=self.consume, daemon=True)
            self.thread.start()
        except OSError as error:
            self.error = str(error)

    def consume(self):
        with self.path.open("a") as output:
            for line in self.proc.stdout:
                output.write(line)
                output.flush()
                try:
                    parsed = self.parser(line.strip())
                    if parsed:
                        self.latest = (time.monotonic(), parsed)
                except (ValueError, IndexError):
                    pass

    def snapshot(self):
        if self.latest:
            when, value = self.latest
            age = time.monotonic() - when
            return {"age_s": round(age, 3), "valid": age < 5, "data": value}
        return {"valid": False, "data": {}, "error": self.error,
                "exit_code": self.proc.poll() if self.proc else None}

    def close(self):
        if self.proc:
            if self.proc.poll() is None:
                self.proc.terminate()  # Only the child this monitor created.
                try:
                    self.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=2)
            if self.thread:
                self.thread.join(timeout=2)
            self.proc.stdout.close()
            self.errors.close()


class ProcessSampler:
    def __init__(self):
        self.previous = {}
        self.pss = {}
        self.hz = os.sysconf("SC_CLK_TCK")

    def sample(self, now):
        rows, current = [], {}
        for proc in Path("/proc").iterdir():
            if not proc.name.isdigit():
                continue
            comm = read(proc / "comm")
            if comm not in ROLES and not (comm or "").startswith("python"):
                continue
            try:
                argv = (proc / "cmdline").read_bytes().decode(errors="replace").strip("\0").split("\0")
                role = role_for(comm, argv)
                if not role:
                    continue
                data = proc_stat((proc / "stat").read_text())
                key = (int(proc.name), data["start_ticks"])
                old = self.previous.get(key)
                cpu = max(0, 100 * (data["ticks"] - old[1]) / self.hz / (now - old[0])) if old and now > old[0] else None
                current[key] = (now, data["ticks"])
                cached = self.pss.get(key)
                if cached is None or now - cached[0] >= 10:
                    smaps = read(proc / "smaps_rollup") or ""
                    match = re.search(r"^Pss:\s+(\d+) kB", smaps, re.M)
                    cached = (now, int(match[1]) / 1024 if match else None)
                    self.pss[key] = cached
                io = read(proc / "io") or ""
                rows.append({"pid": key[0], "role": role, "comm": comm, "argv": argv,
                             **data, "cpu_percent": cpu, "pss_mb": cached[1], "pss_age_s": now - cached[0],
                             "io_bytes": {k: int(v) for k, v in re.findall(r"^(read_bytes|write_bytes):\s+(\d+)", io, re.M)}})
            except (OSError, ValueError, IndexError):
                continue  # Processes may exit/restart between procfs reads.
        self.previous = current
        self.pss = {k: v for k, v in self.pss.items() if k in current}
        return rows


def memory():
    values = {k: int(v) / 1024 for k, v in re.findall(r"^(\w+):\s+(\d+) kB", read("/proc/meminfo") or "", re.M)}
    total, available = values.get("MemTotal"), values.get("MemAvailable")
    return {"total_mb": total, "available_mb": available,
            "used_mb": total - available if total is not None and available is not None else None,
            "swap_used_mb": values.get("SwapTotal", 0) - values.get("SwapFree", 0)}


def thermals():
    values = {}
    for directory in Path("/sys/class/thermal").glob("thermal_zone*"):
        name = read(directory / "type") or directory.name
        value = number(read(directory / "temp"))
        if value is not None:
            values[name] = value / 1000
    return values


def gpu_clocks():
    clocks = {}
    for path in Path("/sys/class/devfreq").glob("gpu*/cur_freq"):
        value = number(read(path))
        if value is not None:
            clocks[path.parent.name] = value / 1e6
    return clocks


def runtime_status(port, enabled):
    if not enabled:
        return {}
    try:
        # This module performs GET only. No control or episode events are sent.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/status", timeout=0.2) as response:
            return json.loads(response.read(2**20))
    except (OSError, ValueError, urllib.error.URLError):
        return {}


class Summary:
    def __init__(self):
        self.groups = {}
        self.samples = 0
        self.last = None

    def add(self, row):
        self.samples += 1
        self.last = row
        for group in ("overall", row["phase"] + "/" + (row["fsm"] or "unknown")):
            fields = self.groups.setdefault(group, {})
            for key in CSV_FIELDS[5:]:
                value = row.get(key)
                if value is None or not isinstance(value, (int, float)):
                    continue
                stat = fields.setdefault(key, {"count": 0, "sum": 0, "min": value, "max": value})
                stat.update(count=stat["count"] + 1, sum=stat["sum"] + value,
                            min=min(stat["min"], value), max=max(stat["max"], value))

    def result(self, running):
        return {"running": running, "samples": self.samples, "last": self.last,
                "groups": {g: {k: {"count": v["count"], "mean": v["sum"] / v["count"],
                                    "min": v["min"], "max": v["max"]} for k, v in fields.items()}
                           for g, fields in self.groups.items()}}


def alive(pid_record):
    pid = pid_record.get("pid")
    try:
        argv = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
        return (pid_record["monitor_script"] in argv
                and pid_record["boot_id"] == read("/proc/sys/kernel/random/boot_id")
                and proc_stat(Path(f"/proc/{pid}/stat").read_text())["start_ticks"] == pid_record["start_ticks"])
    except (OSError, ValueError, KeyError):
        return False


def sample_forever(args, out):
    import fcntl

    out.mkdir(parents=True, exist_ok=True)
    with (out / "monitor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "metadata.json").exists():
            raise ValueError("Output already contains a run; choose a new --out directory")
        return collect(args, out)


def collect(args, out):
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    tegra = shutil.which("tegrastats") if not args.no_tegra else None
    nvidia = shutil.which("nvidia-smi") if not args.no_nvidia else None
    feeds = [RawFeed([tegra, "--interval", str(max(100, int(args.interval * 1000)))] if tegra else None,
                     out / "tegrastats.log", tegra_fields),
             RawFeed([nvidia, "--query-gpu=name,utilization.gpu,utilization.memory,memory.total,memory.used,temperature.gpu,power.draw",
                      "--format=csv,noheader,nounits", "-lms", str(max(100, int(args.interval * 1000)))] if nvidia else None,
                     out / "nvidia-smi.log", nvidia_fields)]
    root = next((p for p in Path(__file__).resolve().parents if (p / "configs/robots").is_dir()), Path.cwd())
    metadata = {"format": "holodeploy.perf/1", "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "host": platform.node(), "machine": platform.machine(), "cpu_count": os.cpu_count(),
                "interval_s": args.interval, "monitor_script": str(Path(__file__).resolve()),
                "monitor_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "memory_model": "CPU/GPU unified physical memory on Jetson; no additional VRAM pool",
                "units": {"cpu_busy_percent": "0..100 across all CPUs; iowait counted idle",
                          "stack_cpu_percent": "100 = one logical CPU; may exceed 100",
                          "memory_mb": "MiB", "pss": "proportional resident memory; refreshed every 10 seconds",
                          "rss": "sum of RSS double-counts shared pages; do not add to GPU memory",
                          "gpu_memory": "vendor telemetry; null when unavailable, never inferred from system RAM",
                          "temperatures": "degrees Celsius", "power": "W; rail names retained in JSON"},
                "vendor_tools": {"tegrastats": tegra, "nvidia-smi": nvidia},
                "read_only": True, "runtime_http": f"GET http://127.0.0.1:{args.runtime_port}/status"}
    identity = read(root / "ops/source_identity.json")
    if identity:
        metadata["source_identity"] = json.loads(identity)
    atomic_json(out / "metadata.json", metadata)
    atomic_json(out / "monitor.pid.json", {"pid": os.getpid(), "monitor_script": str(Path(__file__).resolve()), "boot_id": read("/proc/sys/kernel/random/boot_id"),
                                          "start_ticks": proc_stat(Path("/proc/self/stat").read_text())["start_ticks"]})
    sampler, summary = ProcessSampler(), Summary()
    previous = cpu_counters(read("/proc/stat") or "")
    start, next_sample, next_summary = time.monotonic(), time.monotonic() + args.interval, 0
    print(f"perf pid={os.getpid()} out={out} interval={args.interval}s", flush=True)
    try:
        with (out / "samples.jsonl").open("x") as js, (out / "samples.csv").open("x", newline="") as cf:
            writer = csv.DictWriter(cf, fieldnames=CSV_FIELDS)
            writer.writeheader()
            while not stop.wait(max(0, next_sample - time.monotonic())):
                now = time.monotonic()
                began = now
                processes = sampler.sample(now)
                cores = cpu_counters(read("/proc/stat") or "")
                cpu = cpu_usage(previous, cores)
                previous = cores
                roles = {p["role"] for p in processes}
                phase = ("record_stack" if "collector" in roles else "teleop_stack") if "policy" in roles else "guard_only" if "guard" in roles else "not_running"
                status = runtime_status(args.runtime_port, "policy" in roles)
                mem, temps = memory(), thermals()
                ts, ns = (f.snapshot() for f in feeds)
                td, nd = ts["data"] if ts["valid"] else {}, ns["data"] if ns["valid"] else {}
                temps.update(td.get("temperatures_c", {}))
                gpu_temp = nd.get("temperature_c")
                if gpu_temp is None:
                    gpu_temp = temps.get("gpu-thermal", temps.get("gpu", temps.get("GPU")))
                power = td.get("power_w", {})
                row = {"timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "elapsed_s": round(now - start, 3),
                       "phase": phase, "fsm": status.get("fsm"), "controller": status.get("controller"),
                       "cpu_busy_percent": cpu.get("cpu"),
                       "stack_cpu_percent": sum(p["cpu_percent"] for p in processes if p["cpu_percent"] is not None) if processes else 0,
                       "stack_rss_mb": sum(p["rss_mb"] for p in processes),
                       "stack_pss_mb": sum(p["pss_mb"] for p in processes if p["pss_mb"] is not None) if any(p["pss_mb"] is not None for p in processes) else None,
                       "pss_processes": sum(p["pss_mb"] is not None for p in processes), "stack_processes": len(processes),
                       "memory_used_mb": mem["used_mb"], "memory_available_mb": mem["available_mb"],
                       "gpu_util_percent": nd.get("util_percent", td.get("gpu_util_percent")),
                       "gpu_memory_used_mb": nd.get("memory_used_mb"), "gpu_memory_total_mb": nd.get("memory_total_mb"),
                       "gpu_temp_c": gpu_temp, "cpu_temp_c": temps.get("cpu-thermal", temps.get("cpu", temps.get("CPU"))),
                       "max_temp_c": max(temps.values()) if temps else None,
                       "input_power_w": power.get("VIN", power.get("VDD_IN")),
                       "gpu_power_w": power.get("VDD_GPU", nd.get("power_w")),
                       "sampling_ms": round((time.monotonic() - began) * 1000, 3)}
                summary.add(row)
                js.write(json.dumps({**row, "processes": processes, "cpu_per_core_percent": cpu,
                                     "memory": mem, "temperatures_c": temps, "gpu_clock_mhz": gpu_clocks(),
                                     "tegrastats": ts, "nvidia": ns, "runtime": status}, allow_nan=False) + "\n")
                writer.writerow(row)
                js.flush()
                cf.flush()
                if now >= next_summary:
                    atomic_json(out / "summary.json", summary.result(True))
                    print(f"t={row['elapsed_s']:.0f}s {phase} fsm={row['fsm']} CPU={row['cpu_busy_percent']}% "
                          f"stack_CPU={row['stack_cpu_percent']:.1f}% GPU={row['gpu_util_percent']}% "
                          f"RAM={mem['used_mb']:.0f}MiB temp={row['max_temp_c']}C", flush=True)
                    next_summary = now + 5
                if args.duration and time.monotonic() - start >= args.duration:
                    break
                next_sample += args.interval
                if next_sample < time.monotonic():
                    next_sample = time.monotonic() + args.interval
    finally:
        for feed in feeds:
            feed.close()
        atomic_json(out / "summary.json", summary.result(False))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--duration", type=float, default=0, help="seconds; 0 = until stopped")
    ap.add_argument("--runtime-port", type=int, default=18081)
    ap.add_argument("--background", action="store_true")
    ap.add_argument("--no-tegra", action="store_true")
    ap.add_argument("--no-nvidia", action="store_true")
    ap.add_argument("--status", type=Path)
    ap.add_argument("--stop", type=Path)
    args = ap.parse_args()
    if args.stop or args.status:
        path = (args.stop or args.status).expanduser().resolve()
        record = json.loads((path / "monitor.pid.json").read_text())
        running = alive(record)
        if args.stop and running:
            # PID + start-time + boot identity prevent signaling a reused PID.
            os.kill(record["pid"], signal.SIGTERM)
            print(f"Stopping perf monitor pid={record['pid']}; robot processes untouched")
        else:
            result = json.loads((path / "summary.json").read_text())
            result["process_alive"] = running
            print(json.dumps(result, indent=2))
        return 0
    if not math.isfinite(args.interval) or args.interval < 0.1 or not math.isfinite(args.duration) or args.duration < 0:
        ap.error("interval must be finite and >=0.1 seconds; duration must be finite and >=0")
    out = (args.out or Path("data/perf") / dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")).expanduser().resolve()
    if args.background:
        out.mkdir(parents=True, exist_ok=False)
        child = [sys.executable, str(Path(__file__).resolve()), "--out", str(out),
                 "--interval", str(args.interval), "--duration", str(args.duration), "--runtime-port", str(args.runtime_port)]
        child += [flag for flag, enabled in (("--no-tegra", args.no_tegra), ("--no-nvidia", args.no_nvidia)) if enabled]
        with (out / "monitor.log").open("x") as log:
            proc = subprocess.Popen(child, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, close_fds=True)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if (out / "monitor.pid.json").exists():
                print(json.dumps({"pid": proc.pid, "out": str(out), "status": "monitoring"}))
                return 0
            if proc.poll() is not None:
                raise RuntimeError(f"Monitor exited {proc.returncode}; see {out / 'monitor.log'}")
            time.sleep(0.05)
        raise RuntimeError(f"Monitor starting slowly; pid={proc.pid}, check {out / 'monitor.log'}")
    return sample_forever(args, out)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"perf: {error}", file=sys.stderr)
        raise SystemExit(1) from None
