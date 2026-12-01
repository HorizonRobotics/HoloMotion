"""Retain the real v2 reader's reference values and clip domain."""

import json
from pathlib import Path

import numpy as np
import torch

from holomotion.src.env.reference_tracking.compact_motion import (
    CompactMotionLib,
)
from holomotion.src.env.reference_tracking.motion import MotionLib
from holomotion.src.env.reference_tracking.robot import G1_JOINT_NAMES
from holomotion.src.training.data_production.robot_h5 import RobotH5ShardWriter


class RootKinematics:
    def forward(self, p, r, v, w, q, qd):
        return (
            p[..., None, :],
            r[..., None, :, :],
            v[..., None, :],
            w[..., None, :],
        )


def write_fixture(root):
    shard = root / "motions.h5"
    writer = RobotH5ShardWriter(shard, compression=None)
    clips = {}
    offset = 0
    for i, n in enumerate((44, 71)):
        time = np.arange(n, dtype=np.float32) * 0.02
        rotation = np.zeros((n, 4), dtype=np.float32)
        rotation[:, 2] = np.sin(time * 0.1)
        rotation[:, 3] = np.cos(time * 0.1)
        arrays = dict(
            ref_root_pos=np.stack(
                (time * 0.1, np.sin(time) * 0.02, time * 0 + 0.8), -1
            ),
            ref_root_rot=rotation,
            ref_dof_pos=np.sin(
                time[:, None] * np.arange(1, 30, dtype=np.float32)[None] * 0.03
            )
            * 0.1,
        )
        writer.append_motion(
            motion_id=i, arrays=arrays, metadata_json='{"motion_fps": 50.0}'
        )
        clips[f"dataset_{i}/clip"] = dict(
            shard=0, start=offset, length=n, metadata=dict(motion_fps=50.0)
        )
        offset += n
    writer.finalize()
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            dict(
                hdf5_shards=[dict(file="motions.h5")],
                clips=clips,
                dof_names=G1_JOINT_NAMES,
                root_quaternion_order="xyzw",
                motion_fps=50,
                dataset_groups=[
                    dict(name="one", clip_start=0, clip_stop=1),
                    dict(name="two", clip_start=1, clip_stop=2),
                ],
            )
        )
    )
    return manifest


def test_compact_uses_original_hdf5_reader_and_keeps_boundary_values(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOLOMOTION_REFERENCE_ROOT_ONLY", "1")
    manifest = write_fixture(tmp_path)
    urdf = (
        Path(__file__).resolve().parents[1]
        / "assets/robots/unitree/G1/29dof/g1_29dof_rev_1_0.urdf"
    )
    kin = RootKinematics()
    eager = MotionLib.from_hdf5(manifest, kin, urdf, "cpu")
    compact = CompactMotionLib.from_hdf5(
        manifest, kin, urdf, "cpu", target_contract="official"
    )
    eager.goal_stride = compact.goal_stride = 5
    frames = torch.tensor([0, 1, 42, 43, 44, 45, 112, 113, 114])
    assert eager.names == compact.names
    assert eager.num_frames == compact.num_frames == 115
    for name in (
        "clip_id",
        "clip_start",
        "clip_end",
        "frame_bin",
        "bin_clip",
        "bin_start",
    ):
        assert torch.equal(getattr(eager, name), getattr(compact, name)), name
    for a, b in zip(
        eager.ref_state(frames), compact.ref_state(frames), strict=True
    ):
        assert torch.equal(a, b)
    assert torch.equal(eager.goal(frames, 4), compact.goal(frames, 4))
    local, start = compact.local_actor_reference(dict(f=frames), 24, 4)
    span = 24 + 1 + 15 + 2
    global_frames = (frames[:, None] + torch.arange(span)).clamp(
        max=eager.num_frames - 1
    )
    for name in (
        "root_p",
        "root_R",
        "q",
        "qd",
        "body_p",
        "body_R",
        "body_v",
        "body_w",
    ):
        assert torch.equal(
            local[name], getattr(eager, name)[global_frames].flatten(0, 1)
        ), name
    assert torch.equal(start["f"], torch.arange(len(frames)) * span)
    assert compact.dataset_group_names == ["one", "two"]
    assert compact.coverage()["cache_turnover"] is False

    # Dense C8 advances f sequentially in the JAX scan. Future goals clamp
    # to the clip containing that CURRENT imagined frame, which may differ
    # from the clip in which this rollout began.
    offsets = torch.arange(4) * 5 + 1
    for step in range(25):
        native_f = (frames + step).clamp(max=eager.num_frames - 1)
        native_goals = torch.minimum(
            native_f[:, None] + offsets,
            eager.clip_end[eager.clip_id[native_f]][:, None],
        )
        local_f = start["f"] + step
        local_goals = torch.minimum(
            local_f[:, None] + offsets,
            local["clip_end"][local["clip_id"][local_f]][:, None],
        )
        assert torch.equal(local["root_p"][local_f], eager.root_p[native_f])
        assert torch.equal(
            local["root_p"][local_goals], eager.root_p[native_goals]
        ), step

    # The original evaluator indexes a derived rotation using this exact
    # frame-first tuple expression. It must not index quaternion channels.
    for select in (frames, frames.reshape(3, 3), 43, slice(40, 46)):
        for name, tail in (
            ("root_R", (2, 2)),
            ("root_R", (slice(None), 1)),
            ("root_R", (Ellipsis, 2)),
            ("body_p", (slice(None), 2)),
            ("body_R", (slice(None), 1, 2)),
            ("root_v_local", (1,)),
        ):
            actual = getattr(compact, name)[(select, *tail)]
            expected = getattr(eager, name)[(select, *tail)]
            assert torch.equal(actual, expected), (name, tail)


def test_native_target_contract_preserves_dense_fields_and_rng(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOLOMOTION_REFERENCE_ROOT_ONLY", "1")
    manifest = write_fixture(tmp_path)
    urdf = (
        Path(__file__).resolve().parents[1]
        / "assets/robots/unitree/G1/29dof/g1_29dof_rev_1_0.urdf"
    )
    kin = RootKinematics()
    torch.manual_seed(1803)
    before = torch.get_rng_state()
    expected = MotionLib.from_hdf5(manifest, kin, urdf, "cpu")
    expected_rng = torch.get_rng_state()
    torch.set_rng_state(before)
    actual = CompactMotionLib.from_hdf5(manifest, kin, urdf, "cpu")
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert actual.compact_reference is False
    assert actual.coverage()["target_contract"] == "native"
    for name in (
        "root_p",
        "root_R",
        "root_v",
        "root_w",
        "q",
        "qd",
        "root_v_local",
        "root_w_local",
        "root_gz",
        "body_p",
        "body_R",
        "body_v",
        "body_w",
        "clip_id",
        "clip_end",
        "frame_bin",
        "bin_clip",
        "bin_start",
    ):
        assert torch.equal(getattr(actual, name), getattr(expected, name)), (
            name
        )
    frames = torch.tensor([0, 43, 44, 114])
    for actual_body, name in zip(
        actual.body_targets(frames),
        ("body_p", "body_R", "body_v", "body_w"),
        strict=True,
    ):
        assert torch.equal(actual_body, getattr(expected, name)[frames])


def test_native_contract_rejects_unqualified_mapped_reconstruction(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="not numerically qualified"):
        CompactMotionLib.from_hdf5(
            tmp_path / "missing.json", None, None, "cpu", residency="host"
        )
