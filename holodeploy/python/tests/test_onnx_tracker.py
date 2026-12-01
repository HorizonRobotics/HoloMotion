"""Generic ONNX controller + model switching through configuration only."""

import numpy as np
import pytest

from tests.conftest import have

pytestmark = pytest.mark.skipif(not (have("onnx") and have("onnxruntime")), reason="onnx missing")


def _make_model(path, in_dim, out_dim, meta):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    w = numpy_helper.from_array(np.full((in_dim, out_dim), 1e-3, np.float32), "W")
    node = helper.make_node("MatMul", ["obs", "W"], ["actions"])
    g = helper.make_graph([node], "p", [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, in_dim])],
                          [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, out_dim])], [w])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    for k, v in meta.items():
        p = m.metadata_props.add()
        p.key, p.value = k, v
    onnx.save(m, str(path))


def test_onnx_tracker_with_onnx_metadata(tmp_path, g1):
    from holodeploy.controllers.base import create_controller
    from holodeploy.core.types import CommandFrame, RobotState

    legs = g1.joint_names[:12]
    obs = [{"term": "velocity_command", "history": 2}, {"term": "projected_gravity", "history": 2},
           {"term": "dof_pos", "history": 2}, {"term": "last_action", "history": 2},
           {"term": "ref_dof_pos", "frames": [0, 5]}]
    in_dim = 2 * (3 + 3 + 12 + 12) + 24
    _make_model(tmp_path / "p.onnx", in_dim, 12, {
        "joint_names": ",".join(legs), "default_joint_pos": ",".join(["0.1"] * 12),
        "action_scale": ",".join(["0.5"] * 12), "joint_stiffness": ",".join(["80"] * 12),
        "joint_damping": ",".join(["2"] * 12)})
    ctrl = create_controller(g1, {"kind": "onnx_tracker", "model": str(tmp_path / "p.onnx"),
                                  "observations": obs})
    ctrl.load()
    n = 29
    st = RobotState(0, g1.stand_q.copy(), np.zeros(n, np.float32), np.zeros(n, np.float32),
                    np.array([1, 0, 0, 0], np.float32), np.zeros(3, np.float32), np.zeros(3, np.float32))
    ctrl.reset(st)
    cmd = ctrl.step(st, CommandFrame(velocity=np.array([0.5, 0, 0], np.float32)))
    assert cmd.q.shape == (29,) and np.all(cmd.kp[:12] == 80) and np.all(cmd.kd[:12] == 2)
    assert np.allclose(cmd.q[12:], g1.stand_q[12:])  # non-policy joints held
    assert np.all(np.abs(cmd.q[:12] - 0.1) < 0.05)
    with pytest.raises(ValueError):
        bad = create_controller(g1, {"kind": "onnx_tracker", "model": str(tmp_path / "p.onnx"),
                                     "observations": obs[:2]})
        bad.load()


def test_switch_controller_by_config(tmp_path):
    """Same profile, different low-level model: only `controller` changes."""
    from holodeploy.runtime.app import build_system, load_profile

    cfg = load_profile("configs/profiles/sim_holomotion_v2.yaml", ["runtime.verbose=false",
                                                                   "recording.enabled=false"])
    cfg["controller"] = {"kind": "hold", "name": "hold_stand"}
    cfg["hal"] = {"kind": "null"}
    cfg["sources"] = {}
    system = build_system(cfg)
    assert system.controller.info.kind == "hold"
    for _ in range(3):
        system.loop.tick()
