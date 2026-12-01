"""Admit CPU producers under foreground resource and rate pressure."""

import contextlib
import math
import multiprocessing as mp
import os
import signal
import threading
import time
from pathlib import Path


def process_resource_root():
    mount = Path("/sys/fs/cgroup")
    try:
        entry = next(
            line[3:]
            for line in Path("/proc/self/cgroup").read_text().splitlines()
            if line.startswith("0::")
        )
        candidate = mount / entry.lstrip("/")
        if candidate.is_dir():
            return candidate
    except (OSError, StopIteration):
        pass
    return mount


def resource_root():
    """Use the nearest complete accounting scope, including all its work."""
    mount = Path("/sys/fs/cgroup")
    candidate = process_resource_root()
    try:
        while candidate.is_relative_to(mount):
            if all(
                (candidate / name).exists()
                for name in (
                    "cpu.max",
                    "cpu.stat",
                    "io.stat",
                    "memory.current",
                    "memory.max",
                )
            ):
                return candidate
            if candidate == mount:
                break
            candidate = candidate.parent
    except (OSError, StopIteration):
        pass
    return mount


RESOURCE_ROOT = resource_root()
PRESSURE_ROOT = process_resource_root()


def block_device_counters(device, block_root, diskstats):
    path = block_root / device / "stat"
    try:
        fields = [int(v) for v in path.read_text().split()]
        if len(fields) < 11:
            raise ValueError("Incomplete block statistics")
        source = str(path)
    except (OSError, ValueError):
        rows = [line.split() for line in diskstats.read_text().splitlines()]
        row = next(row for row in rows if ":".join(row[:2]) == device)
        fields = [int(v) for v in row[3:]]
        source = str(diskstats)
    return dict(
        in_flight=fields[8], io_ms=fields[9], weighted_io_ms=fields[10]
    ), source


def legacy_accounting(mount, groups=None):
    """Read the process's cgroup v1 controllers, including container-root mounts."""
    try:
        entries = (groups if groups is not None else Path("/proc/self/cgroup").read_text()).splitlines()
    except OSError:
        return {}
    paths = {}
    for entry in entries:
        _, controllers, path = entry.split(":", 2)
        for name in controllers.split(","):
            if name not in ("cpu", "cpuacct", "memory", "blkio"):
                continue
            for directory in (name, controllers, ",".join(sorted(controllers.split(",")))):
                base = mount / directory
                candidate = base / path.lstrip("/")
                if base.is_dir():
                    paths[name] = candidate if candidate.is_dir() and ".." not in candidate.parts else base
                    break
    values = {}
    try:
        cpu = paths["cpu"]
        quota = int((cpu / "cpu.cfs_quota_us").read_text())
        period = int((cpu / "cpu.cfs_period_us").read_text())
        usage = int((paths["cpuacct"] / "cpuacct.usage").read_text()) // 1000
        values["cpu.stat"] = "usage_usec %d\n%s" % (usage, (cpu / "cpu.stat").read_text().strip())
        values["cpu.max"] = f"{quota if quota > 0 else 'max'} {period}"
    except (OSError, KeyError, ValueError):
        pass
    try:
        memory = paths["memory"]
        values["memory.max"] = str(int((memory / "memory.limit_in_bytes").read_text()))
        values["memory.current"] = str(int((memory / "memory.usage_in_bytes").read_text()))
        values["memory.events"] = "failcnt %d" % int((memory / "memory.failcnt").read_text())
    except (OSError, KeyError, ValueError):
        pass
    if "blkio" in paths:
        for filename in ("blkio.throttle.io_service_bytes", "blkio.io_service_bytes_recursive"):
            try:
                lines = (paths["blkio"] / filename).read_text().splitlines()
            except OSError:
                continue
            devices = {line.split()[0] for line in lines if line.split() and ":" in line.split()[0]}
            if devices:
                values["io.stat"] = "\n".join(sorted(devices))
                break
    return values


def resource_sample(
    root=RESOURCE_ROOT,
    *,
    pressure_root=None,
    block_root=Path("/sys/dev/block"),
    diskstats=Path("/proc/diskstats"),
):
    pressure_root = pressure_root or (
        PRESSURE_ROOT if root == RESOURCE_ROOT else root
    )
    result = {
        "monotonic_s": time.monotonic(),
        "missing": [],
        "resource_scope": str(root),
        "pressure_scope": str(pressure_root),
        "pressure_unavailable": [],
    }
    legacy = legacy_accounting(root) if not (root / "cgroup.controllers").exists() and (root / "memory").is_dir() else {}
    if legacy:
        result["accounting_version"] = "cgroup_v1"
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
        try:
            # A parent scope may expose otherwise unavailable accounting.
            # Its pressure includes unrelated descendant limits. Observe
            # this process group's pressure when those files are available.
            path = (
                pressure_root if name.endswith(".pressure") else root
            ) / name
            result[name] = path.read_text().strip()
        except OSError:
            if name in legacy:
                result[name] = legacy[name]
                continue
            if name.endswith(".pressure") and legacy:
                try:
                    result[name] = (Path("/proc/pressure") / name.split(".")[0]).read_text().strip()
                    result.setdefault("host_pressure_sources", []).append(name)
                    continue
                except OSError:
                    pass
            destination = (
                "pressure_unavailable"
                if name.endswith(".pressure")
                else "missing"
            )
            result[destination].append(name)
    if "io.pressure" in result:
        result["io_observation"] = ("host_pressure" if "io.pressure" in result.get("host_pressure_sources", ())
                                    else "owned_scope_pressure")
        if legacy and "io.stat" in result["missing"]:
            # Pressure supplies the I/O admission signal on this mount.
            result["missing"].remove("io.stat")
            result["io_accounting_unavailable"] = True
    else:
        result["io_observation"] = "cgroup_devices_global_block_activity"
        result["block_io"] = {}
        result["io_counter_sources"] = {}
        for row in result.get("io.stat", "").splitlines():
            device = row.split()[0]
            try:
                observed, source = block_device_counters(
                    device, block_root, diskstats
                )
                result["block_io"][device] = observed
                result["io_counter_sources"][device] = source
            except (OSError, ValueError, IndexError, StopIteration):
                result["missing"].append("block_io:" + device)
        if not result["block_io"]:
            result["missing"].append("block_io_devices")
    if "memory.pressure" in result:
        result["memory_observation"] = "owned_scope_pressure_and_headroom"
    else:
        result["memory_observation"] = "cgroup_events_and_headroom"
        try:
            result["memory.events"] = (
                (root / "memory.events").read_text().strip()
            )
        except OSError:
            if "memory.events" in legacy:
                result["memory.events"] = legacy["memory.events"]
            else:
                result["missing"].append("memory.events")
    try:
        memory = dict(
            line.split(":", 1)
            for line in Path("/proc/meminfo").read_text().splitlines()
        )
        result["host_memory_available_bytes"] = (
            int(memory["MemAvailable"].split()[0]) * 1024
        )
    except (OSError, KeyError, ValueError):
        result["missing"].append("host_memory_available_bytes")
    return result


def pressure_totals(text):
    return {
        row.split()[0]: int(
            dict(field.split("=") for field in row.split()[1:])["total"]
        )
        for row in text.splitlines()
        if row.strip()
    }


def cpu_seconds(pid, tid=None):
    suffix = f"task/{tid}/stat" if tid is not None else "stat"
    try:
        fields = (
            Path(f"/proc/{pid}/{suffix}").read_text().rsplit(")", 1)[1].split()
        )
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return 0.0


class SpareResourceGate:
    """Never blocks the training caller; only CPU producers acquire permits.

    Resource admission is not a performance guarantee. Matched foreground
    throughput remains the acceptance test. The five-percent rate limit comes
    from the caller's acceptance contract, not a CPU allocation fraction.
    """

    def __init__(
        self,
        max_units,
        *,
        memory_reserve_bytes=0,
        max_rate_degradation=0.05,
        sample=None,
    ):
        self.owner_pid = os.getpid()
        self.owner_tid = threading.get_native_id()
        self.max_units = max(1, int(max_units))
        self.memory_reserve_bytes = memory_reserve_bytes
        self.minimum_rate_ratio = 1 - max_rate_degradation
        initial = resource_sample() if sample is None else sample
        quota, period = initial.get("cpu.max", "max 100000").split()
        self.period_s = int(period) / 1e6
        self.quota = (
            len(os.sched_getaffinity(0))
            if quota == "max"
            else int(quota) / int(period)
        )
        ctx = mp.get_context("spawn")
        self.condition = ctx.Condition()
        self.allowed = ctx.Value("i", 0, lock=False)
        self.active = ctx.Value("i", 0, lock=False)
        self.units = ctx.Value("Q", 0, lock=False)
        self.closed = ctx.Value("b", False, lock=False)
        self._local = threading.local()
        self._threads = set()
        self._cache = None
        self._process = None
        self._process_stopped = False
        self._phase = "reference_required"
        self._rate_limit = self.max_units
        self._reason_counts = {}
        self._last = initial
        self._previous_background_cpu = 0.0
        self._baselines = {}
        self._window = self.activity()
        self._last_rate = None
        self._history = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._monitor, daemon=True)
        self._thread.start()

    def __getstate__(self):
        return {
            key: getattr(self, key)
            for key in (
                "owner_pid",
                "owner_tid",
                "max_units",
                "period_s",
                "condition",
                "allowed",
                "active",
                "units",
                "closed",
            )
        }

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._local = threading.local()

    def is_foreground(self):
        return (
            os.getpid() == self.owner_pid
            and threading.get_native_id() == self.owner_tid
        )

    def activity(self):
        with self.condition:
            return int(self.units.value), int(self.active.value)

    def attach_cache(self, cache):
        self._cache = cache

    def watch_process(self, process):
        self._process = process

    def set_phase(self, phase):
        self._phase = phase

    @contextlib.contextmanager
    def foreground(self, phase):
        previous = self._phase
        self._phase = phase
        try:
            yield
        finally:
            self._phase = previous

    def _take(self):
        with self.condition:
            while (
                not self.closed.value
                and self.active.value >= self.allowed.value
            ):
                self.condition.wait(self.period_s)
            self.active.value += 1
            self.units.value += 1
        self._local.held = True

    def _release(self):
        if getattr(self._local, "held", False):
            with self.condition:
                self.active.value -= 1
                self.condition.notify_all()
            self._local.held = False

    @contextlib.contextmanager
    def unit(self):
        if self.is_foreground():
            yield
            return
        depth = getattr(self._local, "depth", 0)
        if not depth:
            if os.getpid() == self.owner_pid:
                self._threads.add(threading.get_native_id())
            self._take()
        self._local.depth = depth + 1
        try:
            yield
        finally:
            self._local.depth -= 1
            if not self._local.depth:
                self._release()

    def checkpoint(self):
        """A packing thread yields its permit between immutable CPU pages."""
        if (
            self.is_foreground()
            or self.closed.value
            or not getattr(self._local, "held", False)
        ):
            return
        now = time.monotonic()
        if now < getattr(self._local, "next_check", 0):
            return
        self._local.next_check = now + self.period_s
        if not self.allowed.value:
            self._release()
            self._take()

    def observe_foreground(self, signature, seconds, *, compilation_s=0):
        """Calibrate only quiescent, matching logical-work windows."""
        activity = self.activity()
        quiet = activity == self._window and activity[1] == 0
        self._window = activity
        if compilation_s > 0 or not math.isfinite(seconds) or seconds <= 0:
            return
        key = tuple(signature)
        baseline = self._baselines.get(key)
        if quiet:
            baseline = (
                min(baseline, seconds) if baseline is not None else seconds
            )
            self._baselines[key] = baseline
            self._rate_limit = max(1, self._rate_limit)
        elif baseline is None:
            self._rate_limit = 0
        ratio = None if baseline is None else baseline / seconds
        if not quiet and ratio is not None:
            self._rate_limit = (
                max(0, self._rate_limit - 1)
                if ratio < self.minimum_rate_ratio
                else min(self.max_units, self._rate_limit + 1)
            )
        self._last_rate = dict(
            signature=list(key),
            seconds=seconds,
            quiet_baseline_s=baseline,
            quiet=quiet,
            foreground_rate_ratio=ratio,
            requested_background_units=self._rate_limit,
        )
        self._history.append(self._last_rate)

    def _background_cpu(self):
        value = sum(
            cpu_seconds(self.owner_pid, tid) for tid in tuple(self._threads)
        )
        workers = (
            getattr(getattr(self._cache, "_iterator", None), "_workers", ())
            or ()
        )
        value += sum(
            cpu_seconds(worker.pid) for worker in workers if worker.is_alive()
        )
        process = self._process
        if process is not None and process.poll() is None:
            value += cpu_seconds(process.pid)
        return value

    def _admission(self, before, current, background_cpu):
        elapsed = current["monotonic_s"] - before["monotonic_s"]
        reasons = []
        slots = self.max_units
        if current["missing"]:
            reasons.append("resource_observation_missing")
        try:
            a, b = [
                dict(line.split() for line in r["cpu.stat"].splitlines())
                for r in (before, current)
            ]
            usage = (
                (int(b["usage_usec"]) - int(a["usage_usec"])) / 1e6 / elapsed
            )
            if usage < 0 or elapsed <= 0:
                raise ValueError("Resource counters reset")
            background = (
                max(0, background_cpu - self._previous_background_cpu)
                / elapsed
            )
            foreground = max(0, usage - background)
            slots = min(slots, max(0, math.floor(self.quota - foreground)))
            current["observed_cpu_cores"] = usage
            current["observed_foreground_cpu_cores"] = foreground
            if int(b["nr_throttled"]) > int(a["nr_throttled"]):
                reasons.append("cpu_quota_throttled")
            # CPU PSI can rise in a nested group despite spare quota cores.
            # Record it; use CPU headroom, throttling and foreground rate
            # feedback for CPU admission instead of assuming contention.
            for name in ("io.pressure", "memory.pressure"):
                if name not in current:
                    continue
                old, new = (
                    pressure_totals(before[name]),
                    pressure_totals(current[name]),
                )
                fields = ("some", "full")
                if any(
                    new.get(field, 0) > old.get(field, 0) for field in fields
                ):
                    reasons.append(name)
            if "io.pressure" not in current:
                for device, observed in current["block_io"].items():
                    previous = before["block_io"][device]
                    deltas = [
                        observed[key] - previous[key]
                        for key in ("io_ms", "weighted_io_ms")
                    ]
                    if any(value < 0 for value in deltas):
                        reasons.append("block_io_counter_reset")
                    if observed["in_flight"] or any(deltas):
                        reasons.append("observed_block_device_activity")
            if "memory.pressure" not in current:
                old_events, new_events = [
                    dict(
                        line.split()
                        for line in r["memory.events"].splitlines()
                    )
                    for r in (before, current)
                ]
                if not new_events:
                    raise ValueError("Memory event observation is empty")
                if any(
                    int(value) > int(old_events[key])
                    for key, value in new_events.items()
                ):
                    reasons.append("cgroup_memory_event")
            ceiling = current["memory.max"]
            if ceiling != "max" and (
                int(ceiling) - int(current["memory.current"])
                < self.memory_reserve_bytes
            ):
                reasons.append("foreground_memory_reserve")
            if (
                current["host_memory_available_bytes"]
                < self.memory_reserve_bytes
            ):
                reasons.append("foreground_host_memory_reserve")
        except (KeyError, ValueError, ZeroDivisionError):
            reasons.append("resource_observation_invalid")
        if self._phase == "reference_required":
            return self.max_units, ["required_reference_dependency"]
        if self._phase == "paused":
            return 0, ["foreground_no_reference_work"]
        if reasons:
            return 0, reasons
        return min(slots, self._rate_limit), (
            ["no_spare_cpu"] if not slots else []
        )

    def _monitor(self):
        while not self._stop.wait(self.period_s):
            current = resource_sample()
            background_cpu = self._background_cpu()
            slots, reasons = self._admission(
                self._last, current, background_cpu
            )
            self._previous_background_cpu = background_cpu
            current["admission_reasons"] = reasons
            current["foreground_phase"] = self._phase
            for reason in reasons:
                self._reason_counts[reason] = (
                    self._reason_counts.get(reason, 0) + 1
                )
            self._last = current
            with self.condition:
                self.allowed.value = slots
                self.condition.notify_all()
            process = self._process
            if process is not None and process.poll() is None:
                paused = not slots
                if paused != self._process_stopped:
                    try:
                        os.kill(
                            process.pid,
                            signal.SIGSTOP if paused else signal.SIGCONT,
                        )
                        self._process_stopped = paused
                    except ProcessLookupError:
                        pass

    def summary(self):
        return dict(
            allowed_background_units=int(self.allowed.value),
            active_background_units=int(self.active.value),
            completed_or_started_units=int(self.units.value),
            resource_sample=dict(self._last),
            pause_reasons=dict(self._reason_counts),
            last_foreground_window=self._last_rate,
            minimum_foreground_rate_ratio=self.minimum_rate_ratio,
            acceptance="Requires independent matched off/on measurement",
        )

    def foreground_windows(self):
        return list(self._history)

    def close(self):
        if os.getpid() != self.owner_pid or self.closed.value:
            return
        self._stop.set()
        self._thread.join()
        process = self._process
        if (
            process is not None
            and process.poll() is None
            and self._process_stopped
        ):
            try:
                os.kill(process.pid, signal.SIGCONT)
            except ProcessLookupError:
                pass
            self._process_stopped = False
        # Drain bounded CPU work after foreground work ends.
        with self.condition:
            self.closed.value = True
            self.allowed.value = self.max_units
            self.condition.notify_all()
