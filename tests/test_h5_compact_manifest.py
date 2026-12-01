"""Read complete clip metadata without opening motion payload arrays."""

import h5py
import numpy as np
import pytest

from holomotion.src.training.h5_manifest import iter_clips


def compact(tmp_path):
    path = tmp_path / "index.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset(
            "motion_key",
            data=np.array(["a", "b"], dtype=object),
            dtype=h5py.string_dtype("utf-8"),
        )
        f["start"] = [0, 44]
        f["length"] = [44, 52]
        f["motion_fps"] = [50.0, 50.0]
    return dict(
        hdf5_shards=[dict(file="payload.h5")],
        compact_clip_index=dict(
            schema_version="robot_h5_compact_clip_index_v1",
            clip_count=2,
            frame_count=96,
            parts=[
                dict(
                    file="index.h5",
                    output_shard_file="payload.h5",
                    clip_count=2,
                )
            ],
        ),
    )


def test_full_compact_population_matches_ordinary_metadata(tmp_path):
    metadata = compact(tmp_path)
    rows = dict(iter_clips(metadata, tmp_path))
    assert rows == dict(
        a=dict(shard=0, start=0, length=44, motion_fps=50.0),
        b=dict(shard=0, start=44, length=52, motion_fps=50.0),
    )
    assert list(iter_clips(dict(clips=rows), tmp_path)) == list(rows.items())
    assert not (tmp_path / "payload.h5").exists()


@pytest.mark.parametrize("field", ["clip_count", "frame_count"])
def test_declared_population_mismatch_fails_instead_of_silent_subsetting(
    tmp_path, field
):
    metadata = compact(tmp_path)
    metadata["compact_clip_index"][field] += 1
    with pytest.raises(ValueError, match="population mismatch"):
        list(iter_clips(metadata, tmp_path))


def test_partial_index_part_fails_before_it_can_become_a_valid_population(
    tmp_path,
):
    metadata = compact(tmp_path)
    metadata["compact_clip_index"]["parts"][0]["clip_count"] = 3
    with pytest.raises(ValueError, match="count mismatch"):
        list(iter_clips(metadata, tmp_path))
