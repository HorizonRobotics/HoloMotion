"""Account for rotating compact references before starting v2 workers.

Training reserves retain the existing fixed-reference planner's policy. They
are not new cache ratios. Producer estimates include packed batches, pinned
allocator rounding, spawned process replicas and the actual shared-memory
filesystem limit. Runtime peaks still need qualification with the full learner.
"""

import os
import shutil
from pathlib import Path

from holomotion.src.training.background_io import cpu_scheduling_context

GIB = 1024**3
CPU_PREPARATION_BYTES_PER_FRAME = 1024  # Existing fixed-reference peak bound.


def _linux_bytes(path):
    return {
        line.split(":")[0]: int(line.split()[1]) * 1024
        for line in Path(path).read_text().splitlines()
        if ":" in line and len(line.split()) >= 2 and line.split()[1].isdigit()
    }


def available_reference_memory(device):
    """Resolve current free resources inside this process/container."""
    import torch

    free, total = torch.cuda.mem_get_info(device)
    memory = _linux_bytes("/proc/meminfo")
    available, limit = memory["MemAvailable"], memory["MemTotal"]
    for maximum, current in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        ),
    ):
        try:
            text = Path(maximum).read_text().strip()
            if text != "max":
                ceiling = int(text)
                limit = min(limit, ceiling)
                available = min(
                    available, max(0, ceiling - int(Path(current).read_text()))
                )
        except (FileNotFoundError, ValueError):
            pass
    return dict(
        gpu_free_bytes=int(free),
        gpu_total_bytes=int(total),
        cpu_available_bytes=available,
        cpu_limit_bytes=limit,
        process_rss_bytes=_linux_bytes("/proc/self/status")["VmRSS"],
        shared_memory_available_bytes=shutil.disk_usage("/dev/shm").free,
        gpu_reserve_bytes=28 * GIB,
        cpu_reserve_bytes=max(16 * GIB, int(limit * 0.2)),
        reserve_scope="Existing training/final-evaluation working reserve",
    )


def _pinned_allocation(n):
    # CachingHostAllocator rounds a large request to a power-of-two block.
    return 1 << (n - 1).bit_length() if n else 0


def cpu_memory_snapshot(cache):
    """CPU-only observations; process HWM sums are not a job-wide peak."""
    result, missing = dict(cpu_scheduling=cpu_scheduling_context()), []
    try:
        status = _linux_bytes("/proc/self/status")
        result.update(
            process_rss_bytes=status.get("VmRSS"),
            process_peak_rss_bytes=status.get("VmHWM"),
        )
    except OSError as error:
        missing.append(repr(error))
    workers = getattr(getattr(cache, "_iterator", None), "_workers", ()) or ()
    records = []
    for worker in workers:
        try:
            status = _linux_bytes(f"/proc/{worker.pid}/status")
            records.append(
                dict(
                    pid=worker.pid,
                    rss_bytes=status.get("VmRSS"),
                    peak_rss_bytes=status.get("VmHWM"),
                    nice=os.getpriority(os.PRIO_PROCESS, worker.pid),
                )
            )
        except OSError as error:
            missing.append(repr(error))
    result["observed_dataloader_workers"] = records
    for key, name in (
        ("cgroup_memory_current_bytes", "memory.current"),
        ("cgroup_memory_peak_bytes", "memory.peak"),
        ("cgroup_memory_limit_bytes", "memory.max"),
    ):
        try:
            value = Path("/sys/fs/cgroup", name).read_text().strip()
            result[key] = None if value == "max" else int(value)
        except (OSError, ValueError) as error:
            result[key] = None
            missing.append(repr(error))
    result["scope"] = (
        "OS process RSS/HWM and mounted cgroup; shared pages may occur in "
        "multiple process RSS values. An unlimited host cgroup is not job-only"
    )
    result["unavailable"] = missing
    return result


def reference_memory_estimate(
    source,
    bank_frames,
    lookahead,
    workers,
    *,
    num_envs=4096,
    publication="banks",
    page_preparation="parent",
):
    """Bound supply memory separately from the existing learner reserve."""
    frames = bank_frames - lookahead
    clips = frames // 44
    bins = (bank_frames + 49) // 50 + clips
    # Two pool regions, their source mapping clone and all index/mask tables.
    pool = 632 * bank_frames + 64 * clips + 52 * bins + 8
    coverage = ((source.frames + 31) // 32) * 4
    # Persistent source history is 20 bytes/bin. The measured native sampler
    # peak at the full source population is bounded here by twice that size.
    sampler_peak = 40 * source.bin_count + 16 * 20 * num_envs
    pinned = (
        _pinned_allocation(284 * frames)
        + 3 * _pinned_allocation(8 * frames)
        + 4 * _pinned_allocation(8 * clips)
        + 3 * _pinned_allocation(8 * bins)
        + _pinned_allocation(bins)
    )
    if publication not in ("banks", "pages"):
        raise ValueError("Unknown reference publication mode")
    if page_preparation not in ("parent", "workers") or (
        page_preparation == "workers" and publication != "pages"
    ):
        raise ValueError("Worker page preparation requires page publication")
    worker_pages = page_preparation == "workers"
    # Portable source-prefix serialization retains bytes during spawn. Charge
    # one deserializing copy per worker, plus parent state and pickle output.
    source_pickle = (
        (workers + 2) * 16 * (len(source.dataset.windows) + 1)
        if worker_pages and workers
        else 0
    )
    h5 = 0
    if publication == "pages":
        halo_clips = (lookahead + 43) // 44
        pinned += (
            _pinned_allocation(284 * lookahead)
            + 2 * _pinned_allocation(8 * lookahead)
            + 4 * _pinned_allocation(8 * halo_clips)
            + _pinned_allocation(2 * bins)
        )
        root_reader = hasattr(source.dataset, "_h5_max_open_files")
        open_files = getattr(
            source.dataset,
            "_h5_max_open_files",
            getattr(source.dataset, "_max_open_files", 0),
        )
        if open_files is None:
            raise ValueError("Page publication requires bounded HDF5 handles")
        h5 = (
            ((2 * workers + 2) if worker_pages else (workers + 2))
            * open_files
            * int(
                os.environ.get(
                    "HOLOMOTION_HDF5_RDCC_NBYTES",
                    (4 if root_reader else 256) * 1024**2,
                )
            )
        )
    # Root position/quaternion/joints/fps = 37 FP32 values per packed frame.
    batch_frames = source.max_clip_frames if publication == "pages" else frames
    batch_clips = 1 if publication == "pages" else clips
    raw = 148 * batch_frames + 24 * batch_clips + 8
    # Retain current, completed-next and a preparing batch in addition to the
    # existing two prefetched tasks per worker. No longest-clip padding.
    queued = (2 * workers + 3) * raw
    if worker_pages:
        # Existing worker-prefetch slots now retain raw plus prepared CPU
        # records. Parent ready queues clone these out of shared memory.
        queued += (
            (2 * workers + 3)
            * CPU_PREPARATION_BYTES_PER_FRAME
            * (source.max_clip_frames + lookahead)
        )
    preparation = CPU_PREPARATION_BYTES_PER_FRAME * (
        bank_frames
        + ((2 * workers + 2) if worker_pages else (workers + 2))
        * source.max_clip_frames
        if publication == "pages"
        else (workers + 2) * frames
    )
    return dict(
        gpu_supply_peak_bytes=pool + coverage + sampler_peak,
        gpu_pool_and_mapping_bytes=pool,
        gpu_coverage_bytes=coverage,
        gpu_global_sampler_peak_bytes=sampler_peak,
        host_pinned_capacity_bytes=pinned,
        host_queued_payload_bytes=queued,
        host_preparation_bound_bytes=preparation,
        host_hdf5_cache_bound_bytes=h5,
        host_source_pickle_transient_bytes=source_pickle,
        host_payload_peak_bytes=pinned
        + queued
        + preparation
        + h5
        + source_pickle
        + len(source.dataset.windows),
        shared_payload_peak_bytes=queued if workers else 0,
    )


def plan_reference_capacity(
    source,
    lookahead,
    memory,
    *,
    max_workers,
    num_envs=4096,
    publication="banks",
    page_preparation="parent",
):
    """Maximize complete-frame capacity within observed resource bounds.

    Worker processes duplicate source metadata and consume /dev/shm. When
    those budgets bind, the existing v2 reader can instead run in its CPU
    refill thread (zero spawned workers). Prefer more workers only when they
    do not reduce the admissible frame capacity. This is a storage decision,
    not a change to source sampling or a new difficulty curriculum.
    """
    if type(max_workers) is not int or max_workers < 0:
        raise ValueError("Worker limit must be a nonnegative integer")
    if publication not in ("banks", "pages"):
        raise ValueError("Unknown reference publication mode")
    if page_preparation not in ("parent", "workers") or (
        page_preparation == "workers" and publication != "pages"
    ):
        raise ValueError("Worker page preparation requires page publication")
    ready_minimum = (
        CPU_PREPARATION_BYTES_PER_FRAME * (source.max_clip_frames + lookahead)
        if publication == "pages"
        else 0
    )
    gpu = max(0, memory["gpu_free_bytes"] - memory["gpu_reserve_bytes"])
    host = max(0, memory["cpu_available_bytes"] - memory["cpu_reserve_bytes"])
    shared = memory["shared_memory_available_bytes"]
    minimum = source.max_clip_frames + lookahead
    if publication == "pages":
        metadata_clips = 1 + min(
            (lookahead + 43) // 44, len(source.dataset.windows) - 1
        )
        minimum = max(minimum, 44 * metadata_clips + lookahead)
    upper = min(source.frames + lookahead, gpu // 632)
    candidates = []
    for workers in range(max_workers + 1):
        replicas = workers * memory["process_rss_bytes"]

        def fits(n, workers=workers, replicas=replicas):
            e = reference_memory_estimate(
                source,
                n,
                lookahead,
                workers,
                num_envs=num_envs,
                publication=publication,
                page_preparation=page_preparation,
            )
            return (
                e["gpu_supply_peak_bytes"] <= gpu
                and e["host_payload_peak_bytes"] + replicas + ready_minimum
                <= host
                and e["shared_payload_peak_bytes"] <= shared
            )

        if upper < minimum or not fits(minimum):
            continue
        low, high = minimum, upper
        while low < high:
            mid = (low + high + 1) // 2
            if fits(mid):
                low = mid
            else:
                high = mid - 1
        estimate = reference_memory_estimate(
            source,
            low,
            lookahead,
            workers,
            num_envs=num_envs,
            publication=publication,
            page_preparation=page_preparation,
        )
        estimate["host_process_replica_bound_bytes"] = replicas
        estimate["host_total_peak_bound_bytes"] = (
            estimate["host_payload_peak_bytes"] + replicas
        )
        candidates.append(
            dict(
                bank_frames=low,
                num_workers=workers,
                cache_clips=min(
                    len(source.dataset.windows), (low - lookahead) // 44
                ),
                estimate=estimate,
            )
        )
    if not candidates:
        raise ValueError(
            "Insufficient reference capacity after training and container "
            "reserves; every complete source clip must remain loadable"
        )
    chosen = max(
        candidates, key=lambda p: (p["bank_frames"], p["num_workers"])
    )
    return dict(
        **chosen,
        automatic=True,
        publication=publication,
        page_preparation=page_preparation,
        available=memory,
        source_metadata_identity=source.identity,
        policy="Largest whole-clip capacity, then feasible worker parallelism",
        estimate_scope=(
            "Conservative supply bound; training reserve includes Replay, "
            "physics, learner and evaluation; verify actual runtime peaks"
        ),
    )
