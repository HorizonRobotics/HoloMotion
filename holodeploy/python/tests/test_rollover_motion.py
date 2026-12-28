"""Validate the original-frame mapping used for long physical motion tests."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def motion_module():
    pytest.importorskip("mujoco")
    pytest.importorskip("onnx")
    pytest.importorskip("torch")
    path = (
        Path(__file__).resolve().parents[2]
        / "scripts/simulate_holomotion_rollover.py"
    )
    spec = importlib.util.spec_from_file_location("rollover_motion", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_clip(path, *, fps=50, valid_quat=True):
    q = np.arange(4, dtype=np.float32)[:, None].repeat(29, axis=1) * 0.01
    tr = np.zeros((4, 1, 3), np.float32)
    tr[:, 0, 0] = np.arange(4) * 0.01
    tr[:, 0, 2] = 0.793
    quat = np.zeros((4, 1, 4), np.float32)
    quat[:, 0, 3] = 1 if valid_quat else 0
    np.savez(
        path,
        ref_dof_pos=q,
        ref_global_translation=tr,
        ref_global_rotation_quat=quat,
        fps=np.float32(fps),
    )
    return q, tr, quat


def test_forward_backward_keeps_original_frames_and_continuous_endpoints(
    tmp_path, motion_module
):
    path = tmp_path / "motion.npz"
    q, tr, quat = source_clip(path)
    original_bytes = path.read_bytes()
    result = motion_module.ping_pong_motion(
        path, 14, [str(i) for i in range(29)]
    )
    out_q, out_tr, out_quat, index, direction, info = result
    assert index.tolist() == [0, 1, 2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0, 1]
    assert np.array_equal(out_q, q[index])
    assert np.array_equal(out_tr, tr[index])
    assert np.array_equal(out_quat, quat[index])
    assert np.max(np.abs(np.diff(out_q, axis=0))) < 0.010001
    assert set(direction.tolist()) == {-1, 1}
    assert info["turnaround_frame_indices"] == [3, 6, 9, 12]
    assert path.read_bytes() == original_bytes


@pytest.mark.parametrize("fps,valid_quat", [(49, True), (50, False)])
def test_invalid_source_is_rejected(tmp_path, motion_module, fps, valid_quat):
    path = tmp_path / "invalid.npz"
    source_clip(path, fps=fps, valid_quat=valid_quat)
    with pytest.raises(ValueError):
        motion_module.ping_pong_motion(path, 14, [str(i) for i in range(29)])
