"""Container and producer constraints apply before any motion payload read."""

from types import SimpleNamespace

import pytest

from holomotion.src.algo.supermimic.reference_capacity import (
    GIB,
    available_reference_memory,
    plan_reference_capacity,
    reference_memory_estimate,
)


def source():
    return SimpleNamespace(
        frames=1_228_843_886,
        bin_count=26_453_781,
        max_clip_frames=2998,
        identity="metadata-test",
        dataset=SimpleNamespace(windows=range(4_178_106)),
    )


def memory():
    return dict(
        gpu_free_bytes=32 * GIB,
        gpu_total_bytes=32 * GIB,
        cpu_available_bytes=100 * GIB,
        cpu_limit_bytes=128 * GIB,
        process_rss_bytes=5 * GIB,
        shared_memory_available_bytes=64 * GIB,
        gpu_reserve_bytes=28 * GIB,
        cpu_reserve_bytes=26 * GIB,
    )


def assert_bounds(plan, source, memory):
    e = plan["estimate"]
    assert e["gpu_supply_peak_bytes"] <= (
        memory["gpu_free_bytes"] - memory["gpu_reserve_bytes"]
    )
    assert e["host_total_peak_bound_bytes"] <= (
        memory["cpu_available_bytes"] - memory["cpu_reserve_bytes"]
    )
    assert (
        e["shared_payload_peak_bytes"]
        <= memory["shared_memory_available_bytes"]
    )
    assert plan["bank_frames"] >= source.max_clip_frames + 41


def test_real_size_source_fits_all_budgets_with_original_reserves():
    s, m = source(), memory()
    plan = plan_reference_capacity(s, 41, m, max_workers=4)
    assert_bounds(plan, s, m)
    assert plan["num_workers"] == 4
    assert plan["bank_frames"] < s.frames
    assert plan["available"]["gpu_reserve_bytes"] == 28 * GIB
    next_frame = reference_memory_estimate(
        s, plan["bank_frames"] + 1, 41, plan["num_workers"]
    )
    assert next_frame["gpu_supply_peak_bytes"] > 4 * GIB


def test_small_shared_memory_uses_existing_cpu_refill_thread():
    s, m = source(), dict(memory(), shared_memory_available_bytes=64 * 1024**2)
    plan = plan_reference_capacity(s, 41, m, max_workers=4)
    assert_bounds(plan, s, m)
    assert plan["num_workers"] == 0
    assert plan["estimate"]["shared_payload_peak_bytes"] == 0


def test_worker_pages_charge_prepared_prefetch_and_each_neighbor_reader():
    s, m = source(), memory()
    s.dataset._h5_max_open_files = 16
    parent = plan_reference_capacity(
        s, 41, m, max_workers=4, publication="pages"
    )
    workers = plan_reference_capacity(
        s,
        41,
        m,
        max_workers=4,
        publication="pages",
        page_preparation="workers",
    )
    assert_bounds(workers, s, m)
    assert workers["bank_frames"] == parent["bank_frames"]
    assert workers["num_workers"] == parent["num_workers"] == 4
    for name in (
        "host_hdf5_cache_bound_bytes",
        "host_queued_payload_bytes",
        "host_preparation_bound_bytes",
        "shared_payload_peak_bytes",
        "host_source_pickle_transient_bytes",
    ):
        assert workers["estimate"][name] > parent["estimate"][name]


def test_worker_page_prefetch_respects_small_shared_memory():
    s, m = source(), dict(memory(), shared_memory_available_bytes=1024**2)
    s.dataset._h5_max_open_files = 16
    plan = plan_reference_capacity(
        s,
        41,
        m,
        max_workers=4,
        publication="pages",
        page_preparation="workers",
    )
    assert_bounds(plan, s, m)
    assert plan["num_workers"] == 0
    assert plan["estimate"]["shared_payload_peak_bytes"] == 0
    assert plan["estimate"]["host_source_pickle_transient_bytes"] == 0


def test_process_replicas_cannot_consume_container_training_reserve():
    s = source()
    m = dict(
        memory(),
        cpu_limit_bytes=32 * GIB,
        cpu_available_bytes=20 * GIB,
        cpu_reserve_bytes=16 * GIB,
    )
    plan = plan_reference_capacity(s, 41, m, max_workers=4)
    assert_bounds(plan, s, m)
    assert plan["num_workers"] == 0
    roomier = plan_reference_capacity(s, 41, memory(), max_workers=4)
    assert plan["bank_frames"] < roomier["bank_frames"]


def test_never_shorten_or_exclude_oversized_source_clip():
    s, m = source(), memory()
    s.max_clip_frames = s.frames
    with pytest.raises(ValueError, match="every complete source clip"):
        plan_reference_capacity(s, 41, m, max_workers=4)


def test_pinned_rounding_is_budgeted_not_only_logical_tensor_bytes():
    s = source()
    estimate = reference_memory_estimate(s, 12345, 41, 0)
    frames = 12345 - 41
    assert estimate["host_pinned_capacity_bytes"] > (284 + 24) * frames


def test_estimate_covers_actual_owned_pool_and_sampler_tensors():
    from test_supermimic_async_reference import Dataset, create

    supply = create(Dataset(), "cpu")
    try:
        actual = supply.memory_summary()
        estimate = reference_memory_estimate(
            supply.source, 256, 41, 0, num_envs=2
        )
        assert estimate["gpu_supply_peak_bytes"] >= (
            actual["reference_storage_bytes"] + actual["sampler_tensor_bytes"]
        )
        assert (
            estimate["host_pinned_capacity_bytes"]
            >= actual["host_stage_capacity_bytes"]
        )
    finally:
        supply.close()


def test_real_memory_observer_applies_cgroup_and_existing_policy(monkeypatch):
    from pathlib import Path

    import torch

    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda _: (30 * GIB, 32 * GIB)
    )
    files = {
        "/proc/meminfo": (
            "MemTotal: 134217728 kB\nMemAvailable: 104857600 kB\n"
        ),
        "/proc/self/status": "VmRSS: 5242880 kB\nThreads: 8\n",
        "/sys/fs/cgroup/memory.max": str(32 * GIB),
        "/sys/fs/cgroup/memory.current": str(12 * GIB),
    }
    original = Path.read_text

    def read(path, *args, **kwargs):
        if str(path) in files:
            return files[str(path)]
        if str(path).startswith("/sys/fs/cgroup/"):
            raise FileNotFoundError(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    import shutil

    monkeypatch.setattr(
        shutil, "disk_usage", lambda _: SimpleNamespace(free=64 * 1024**2)
    )
    m = available_reference_memory("cuda:0")
    assert m["cpu_limit_bytes"] == 32 * GIB
    assert m["cpu_available_bytes"] == 20 * GIB
    assert m["cpu_reserve_bytes"] == 16 * GIB
    assert m["process_rss_bytes"] == 5 * GIB
    assert m["shared_memory_available_bytes"] == 64 * 1024**2


def test_supply_uses_adaptive_plan_before_creating_cache(monkeypatch):
    from test_supermimic_async_reference import Dataset, Kinematics

    from holomotion.src.algo.supermimic import reference_capacity
    from holomotion.src.algo.supermimic.async_reference import (
        AsyncCompactReferences,
    )

    monkeypatch.setattr(
        reference_capacity, "available_reference_memory", lambda _: memory()
    )
    dataset = Dataset()
    supply = AsyncCompactReferences(
        dataset,
        Kinematics(),
        "cpu",
        num_envs=2,
        buffer_steps=2,
        gamma=0.99,
        goal_stride=5,
        horizon=24,
        future_frames=4,
        seed=3,
        num_workers=0,
    )
    try:
        plan = supply.state_dict()["capacity_plan"]
        assert plan["automatic"]
        assert plan["bank_frames"] == 192 + 41
        assert plan["cache_clips"] == 3
        assert supply.motion.bank_frames == plan["bank_frames"]
        assert supply.cache.clip_count == 1
    finally:
        supply.close()


def test_page_singletons_do_not_inherit_whole_bank_shared_memory_cost():
    s, m = source(), dict(memory(), shared_memory_available_bytes=64 * 1024**2)
    banks = plan_reference_capacity(s, 41, m, max_workers=4)
    pages = plan_reference_capacity(
        s, 41, m, max_workers=4, publication="pages"
    )
    assert banks["num_workers"] == 0
    assert pages["num_workers"] == 4
    assert pages["bank_frames"] == banks["bank_frames"]
    assert_bounds(pages, s, m)


def test_page_plan_reserves_a_ready_payload_after_fixed_costs():
    from holomotion.src.algo.supermimic.reference_publication import (
        queue_budget,
    )

    s, m = (
        source(),
        dict(
            memory(), cpu_available_bytes=20 * GIB, cpu_reserve_bytes=16 * GIB
        ),
    )
    plan = plan_reference_capacity(
        s, 41, m, max_workers=4, publication="pages"
    )
    supply = SimpleNamespace(
        capacity_plan=plan,
        source=s,
        lookahead=41,
        motion=SimpleNamespace(bank_frames=plan["bank_frames"]),
    )
    budget = queue_budget(supply)
    assert budget["capacity_bytes"] >= 1024 * (s.max_clip_frames + 41)
    assert_bounds(plan, s, m)


def test_tiny_page_plan_includes_neighbor_clip_metadata_capacity():
    s = SimpleNamespace(
        frames=88,
        bin_count=2,
        max_clip_frames=44,
        identity="tiny",
        dataset=SimpleNamespace(windows=range(2)),
    )
    plan = plan_reference_capacity(
        s, 41, memory(), max_workers=0, publication="pages"
    )
    assert (plan["bank_frames"] - 41) // 44 >= 2
