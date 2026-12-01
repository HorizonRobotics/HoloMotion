import pytest

from holomotion.src.env.reference_tracking.fixed_reference import (
    compact_capacity,
    evaluation_windows,
    frame_budget,
    select_population,
    write_manifest,
)


def population(n=100):
    return [
        (
            f"clip_{i}",
            dict(start=i * 200, length=100 + i, shard=0, motion_fps=50),
        )
        for i in range(n)
    ]


def test_selection_is_bounded_complete_and_order_invariant():
    rows = population()
    a, sa = select_population(rows, 9000, seed=7)
    b, sb = select_population(reversed(rows), 9000, seed=7)
    assert a == b and sa == sb
    assert sum(c["length"] for c in a.values()) <= 9000
    assert all(c == dict(rows)[k] for k, c in a.items())
    assert sa["selected_clips"] >= 40


def test_evaluation_is_fixed_within_training_and_never_pads():
    train, _ = select_population(population(), 9000, seed=7)
    a = evaluation_windows(train, seed=8, count=40, max_transitions=99)
    b = evaluation_windows(
        dict(reversed(list(train.items()))),
        seed=8,
        count=40,
        max_transitions=99,
    )
    assert a == b and len(a) == 40
    for k, c in a.items():
        assert c["length"] == 100
        assert c["start"] >= train[k]["start"]
        assert (
            c["start"] + c["length"] <= train[k]["start"] + train[k]["length"]
        )


def test_memory_uses_both_devices_and_preserves_reserve():
    assert (
        frame_budget(
            10_000_000,
            20_000_000,
            gpu_reserve_bytes=1_000_000,
            cpu_reserve_bytes=1_000_000,
        )
        == 9_000_000 // 2800
    )
    assert (
        frame_budget(
            100_000_000,
            4_000_000,
            gpu_reserve_bytes=1_000_000,
            cpu_reserve_bytes=1_000_000,
        )
        == 3_000_000 // 1024
    )
    with pytest.raises(ValueError):
        frame_budget(1, 1, gpu_reserve_bytes=1, cpu_reserve_bytes=1)


def test_metadata_only_filters_are_explicit():
    rows = population() + [
        ("short", dict(start=0, length=3)),
        ("huge", dict(start=0, length=999999)),
    ]
    _, s = select_population(rows, 9000, seed=7)
    assert s["short_clips_excluded"] == 1 and s["oversize_clips_excluded"] == 1


def test_manifest_retains_source_absolute_address(tmp_path):
    src = tmp_path / "source"
    src.mkdir()
    original = dict(dof_names=["j"], hdf5_shards=[dict(file="a.h5")])
    p = tmp_path / "nested/manifest.json"
    checksum = write_manifest(p, original, dict(population(1)), src)
    import json

    result = json.loads(p.read_text())
    assert result["hdf5_shards"][0]["file"] == str(src / "a.h5")
    assert len(checksum) == 64


def test_full_host_population_precedes_subsampling():
    c = compact_capacity(
        20_000,
        5_000_000,
        20_000_000,
        gpu_reserve_bytes=1_000_000,
        cpu_reserve_bytes=1_000_000,
    )
    assert c == dict(residency="host", max_frames=20_000, full_population=True)
    c = compact_capacity(
        20_000,
        20_000_000,
        20_000_000,
        gpu_reserve_bytes=1_000_000,
        cpu_reserve_bytes=1_000_000,
    )
    assert c["full_population"] and c["residency"] == "gpu"
    c = compact_capacity(
        20_000_000,
        20_000_000,
        20_000_000,
        gpu_reserve_bytes=1_000_000,
        cpu_reserve_bytes=1_000_000,
    )
    assert not c["full_population"] and c["max_frames"] < 20_000_000


def test_small_source_gets_distinct_fixed_windows():
    clips = dict(population(23))
    a = evaluation_windows(clips, seed=5, count=40, max_transitions=2000)
    assert len(a) == 40
    assert (
        len({(c["source_clip"], c["source_offset"]) for c in a.values()}) == 40
    )
    assert {c["source_clip"] for c in a.values()} == set(clips)
    assert all(44 <= c["length"] <= 2001 for c in a.values())


def test_coverage_reports_frames_and_clips_separately():
    _, s = select_population(population(), 9000, seed=7)
    assert s["loaded_frame_pct"] + s["not_loaded_frame_pct"] == pytest.approx(
        100
    )
    assert s["loaded_clip_pct"] + s["not_loaded_clip_pct"] == pytest.approx(
        100
    )
