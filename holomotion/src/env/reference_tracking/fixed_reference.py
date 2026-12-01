# ruff: noqa: E501
"""Deterministic, memory-budgeted full-clip reference populations.

This planner reads metadata, not motion arrays. The selected training domain
is immutable; ordinary return-based frame sampling remains unchanged.
"""

from __future__ import annotations
import hashlib
import heapq
import json
from pathlib import Path

MIN_FRAMES = 44
GPU_PEAK_BYTES_PER_FRAME = 2800
CPU_PEAK_BYTES_PER_FRAME = 1024


def compact_capacity(
    total_frames,
    gpu_free_bytes,
    cpu_available_bytes,
    *,
    gpu_reserve_bytes,
    cpu_reserve_bytes,
):
    """Try the full population on GPU, then full mapped RAM, before subsetting.

    71 FP32 values occupy284 bytes/frame. Device index construction has a
    25 bytes/frame includes IDs, bins, visit mask and sampler mapping copy.
    Chunked index construction keeps temporaries in the explicit reserve.
    Training/model/evaluation working storage remains in the explicit reserve.
    """
    gpu = max(0, gpu_free_bytes - gpu_reserve_bytes)
    cpu = max(0, cpu_available_bytes - cpu_reserve_bytes)
    gpu_frames = gpu // (284 + 25)
    host_frames = min(cpu // 284, gpu // 25)
    if total_frames <= gpu_frames:
        return dict(
            residency="gpu", max_frames=total_frames, full_population=True
        )
    if total_frames <= host_frames:
        return dict(
            residency="host", max_frames=total_frames, full_population=True
        )
    if host_frames >= gpu_frames:
        residency, n = "host", host_frames
    else:
        residency, n = "gpu", gpu_frames
    if n < 40 * MIN_FRAMES:
        raise ValueError("Insufficient compact reference budget")
    return dict(residency=residency, max_frames=n, full_population=False)


def available_memory(*, requested_ram_bytes=None):
    """Read real device free bytes and the container's remaining RAM budget."""
    import torch

    gib = 1024**3
    gpu_free, gpu_total = torch.cuda.mem_get_info()
    fields = {
        line.split(":")[0]: int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if ":" in line and len(line.split()) >= 2
    }
    cpu_available = fields["MemAvailable"]
    cpu_limit = fields["MemTotal"]
    for limit_path, current_path in [
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        ),
    ]:
        try:
            text = Path(limit_path).read_text().strip()
            if text != "max":
                limit = int(text)
                current = int(Path(current_path).read_text().strip())
                cpu_limit = min(cpu_limit, limit)
                cpu_available = min(cpu_available, max(0, limit - current))
        except (FileNotFoundError, ValueError):
            pass
    if requested_ram_bytes is not None:
        if type(requested_ram_bytes) is not int or requested_ram_bytes <= 0:
            raise ValueError("Requested RAM must be positive integer bytes")
        status = {
            line.split(":")[0]: line.split(":", 1)[1].strip()
            for line in Path("/proc/self/status").read_text().splitlines()
            if ":" in line
        }
        rss = int(status["VmRSS"].split()[0]) * 1024
        cpu_limit = min(cpu_limit, requested_ram_bytes)
        cpu_available = min(cpu_available, max(0, requested_ram_bytes - rss))
    return dict(
        requested_ram_bytes=requested_ram_bytes,
        gpu_free_bytes=int(gpu_free),
        gpu_total_bytes=int(gpu_total),
        cpu_available_bytes=int(cpu_available),
        cpu_limit_bytes=int(cpu_limit),
        gpu_reserve_bytes=16 * gib,
        cpu_reserve_bytes=max(16 * gib, int(cpu_limit * 0.2)),
        note="Reserve includes training, final scoring and temporary buffers; selection frozen before training",
    )


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frame_budget(
    gpu_free_bytes,
    cpu_available_bytes,
    *,
    gpu_reserve_bytes,
    cpu_reserve_bytes,
):
    values = (
        gpu_free_bytes,
        cpu_available_bytes,
        gpu_reserve_bytes,
        cpu_reserve_bytes,
    )
    if any(type(v) is not int or v < 0 for v in values):
        raise ValueError("Memory budgets must be nonnegative integer bytes")
    n = min(
        (gpu_free_bytes - gpu_reserve_bytes) // GPU_PEAK_BYTES_PER_FRAME,
        (cpu_available_bytes - cpu_reserve_bytes) // CPU_PEAK_BYTES_PER_FRAME,
    )
    if n < 40 * MIN_FRAMES:
        raise ValueError(
            "Insufficient reference budget after training reserve"
        )
    return n


def iter_clips(metadata, root):
    """Stream compact indices without expanding millions of clip dictionaries."""
    clips = metadata.get("clips", {})
    compact = metadata.get("compact_clip_index")
    if clips:
        yield from clips.items()
        return
    if (
        not compact
        or compact.get("schema_version") != "robot_h5_compact_clip_index_v1"
    ):
        raise ValueError("No supported clip population")
    import h5py

    shard_ids = {r["file"]: i for i, r in enumerate(metadata["hdf5_shards"])}
    count = frames = 0
    for part in compact["parts"]:
        with h5py.File(root / part["file"], "r") as f:
            names = f["motion_key"].asstr()[:]
            starts, lengths, rates = (
                f["start"][:],
                f["length"][:],
                f["motion_fps"][:],
            )
            if not (
                len(names)
                == len(starts)
                == len(lengths)
                == len(rates)
                == part["clip_count"]
            ):
                raise ValueError("Compact index count mismatch")
            shard = shard_ids[part["output_shard_file"]]
            for name, start, length, rate in zip(
                names, starts, lengths, rates, strict=True
            ):
                count += 1
                frames += int(length)
                yield (
                    str(name),
                    dict(
                        shard=shard,
                        start=int(start),
                        length=int(length),
                        motion_fps=float(rate),
                    ),
                )
    if count != compact["clip_count"] or frames != compact["frame_count"]:
        raise ValueError("Compact index population mismatch")


def rank(name, seed):
    return int.from_bytes(
        hashlib.sha256(f"{seed}:{name}".encode()).digest()[:16], "big"
    )


def select_population(items, max_frames, *, seed, evaluation_count=40):
    """Uniform hash priority; retain complete clips and pack within frame budget.

    Up to budget/minimum clip length priorities suffice to exhaust any feasible
    greedy packing. Source order cannot affect selection. Quality never filters
    the sample; short/oversize exclusions are reported separately.
    """
    if (
        type(max_frames) is not int
        or max_frames < evaluation_count * MIN_FRAMES
    ):
        raise ValueError(
            "Frame budget cannot contain the evaluation population"
        )
    heap = []
    limit = max_frames // MIN_FRAMES
    seen = frames = short = oversize = short_frames = oversize_frames = 0
    for name, meta in items:
        seen += 1
        n = int(meta["length"])
        frames += n
        fps = float(
            meta.get(
                "motion_fps", meta.get("metadata", {}).get("motion_fps", 50)
            )
        )
        if fps != 50 or n < 1 or int(meta["start"]) < 0:
            raise ValueError("Reference source must be valid 50-Hz clips")
        if n < MIN_FRAMES:
            short += 1
            short_frames += n
            continue
        if n > max_frames:
            oversize += 1
            oversize_frames += n
            continue
        item = (-rank(name, seed), name, seen, meta)
        if len(heap) < limit:
            heapq.heappush(heap, item)
        elif item[0] > heap[0][0]:
            heapq.heapreplace(heap, item)
    chosen = {}
    order = {}
    used = 0
    for _, name, ordinal, meta in sorted(heap, key=lambda r: (-r[0], r[1])):
        if name in chosen:
            raise ValueError("Duplicate source clip identity")
        n = int(meta["length"])
        if used + n <= max_frames:
            chosen[name] = dict(meta)
            order[name] = ordinal
            used += n
    if len(chosen) < evaluation_count:
        raise ValueError(
            "Selected population has too few distinct evaluation clips"
        )
    chosen = {name: chosen[name] for name in sorted(chosen, key=order.get)}
    return chosen, dict(
        source_clips=seen,
        source_frames=frames,
        selected_clips=len(chosen),
        selected_frames=used,
        frame_budget=max_frames,
        short_clips_excluded=short,
        short_frames_excluded=short_frames,
        oversize_frames_excluded=oversize_frames,
        eligible_source_frames=frames - short_frames,
        all_eligible_loaded=used == frames - short_frames,
        oversize_clips_excluded=oversize,
        fixed_selection_seed=seed,
        sampling="Fixed complete-clip population; unchanged random return-based frame sampling",
        source_frame_fraction=used / frames,
        loaded_clip_pct=100 * len(chosen) / seen,
        not_loaded_clip_pct=100 * (seen - len(chosen)) / seen,
        loaded_frame_pct=100 * used / frames,
        not_loaded_frame_pct=100 * (frames - used) / frames,
    )


def evaluation_windows(clips, *, seed, count=40, max_transitions=2000):
    if count < 1 or max_transitions < MIN_FRAMES - 1 or not clips:
        raise ValueError("Invalid evaluation window contract")
    if len(clips) < count:
        # Small sources still get the same number of fixed, distinct windows.
        # Split existing clips; never repeat identical windows or pad data.
        cap = max_transitions
        while True:
            candidates = []
            for name, c in clips.items():
                length = int(c["length"])
                for offset in range(0, length - 1, cap):
                    n = min(cap + 1, length - offset)
                    if n >= MIN_FRAMES:
                        candidates.append((name, offset, n))
            if len(candidates) >= count:
                break
            if cap == MIN_FRAMES - 1:
                raise ValueError(
                    "Not enough distinct eligible evaluation windows"
                )
            cap = max(MIN_FRAMES - 1, cap // 2)
        candidates.sort(
            key=lambda c: (rank(f"{c[0]}:{c[1]}", seed), c[0], c[1])
        )
        first = {}
        extra = []
        for c in candidates:
            if c[0] not in first:
                first[c[0]] = c
            else:
                extra.append(c)
        selected = list(first.values()) + extra[: count - len(first)]
        result = {}
        for name, offset, n in selected:
            meta = dict(clips[name])
            meta.update(
                start=int(meta["start"]) + offset,
                length=n,
                motion_fps=50,
                source_clip=name,
                source_clip_frames=int(clips[name]["length"]),
                source_offset=offset,
                evaluation_window=True,
            )
            result[f"{name}__eval_offset_{offset}"] = meta
        assert len(result) == count
        return result
    keys = sorted(clips, key=lambda k: (rank(k, seed), k))[:count]
    result = {}
    for name in keys:
        meta = dict(clips[name])
        source_length = int(meta["length"])
        n = min(source_length, max_transitions + 1)
        offset = rank(name, seed + 1) % (source_length - n + 1)
        meta.update(
            start=int(meta["start"]) + offset,
            length=n,
            motion_fps=50,
            source_clip=name,
            source_clip_frames=source_length,
            source_offset=offset,
            evaluation_window=True,
        )
        result[name] = meta
    return result


def write_manifest(path, original, clips, source_root):
    shards = [
        dict(r, file=str((source_root / r["file"]).resolve()))
        for r in original["hdf5_shards"]
    ]
    output = dict(
        version=2,
        motion_fps=50,
        root_quaternion_order="xyzw",
        dof_names=original["dof_names"],
        hdf5_shards=shards,
        clips=clips,
        fixed_reference_population=True,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(output, ensure_ascii=False, separators=(",", ":"))
    )
    return fingerprint(path)
