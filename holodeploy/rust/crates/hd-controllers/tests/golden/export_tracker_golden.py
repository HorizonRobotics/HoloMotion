#!/usr/bin/env python3
"""Export golden traces of the Python OnnxTrackerController for the Rust parity test.

Creates two tiny random-weight ONNX policies (one with HoloMotion-style CSV metadata,
term-major history; one without metadata, time-major history, scales/clips/action
clip) and records per step the input state/frame, the observation fed to the
network and the resulting joint command.

Usage (repository root)::

    .venv/bin/python rust/crates/hd-controllers/tests/golden/export_tracker_golden.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
sys.path.insert(0, str(REPO / "python"))

from holodeploy.controllers.base import create_controller  # noqa: E402
from holodeploy.core.types import CommandFrame, RobotState  # noqa: E402
from holodeploy.robots.spec import load_robot  # noqa: E402
from holodeploy.teleop.vr import vr_from_arrays  # noqa: E402

OUT = HERE / "data"


def make_model(path, in_dim, out_dim, meta, seed):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(seed)
    w = numpy_helper.from_array((0.05 * rng.standard_normal((in_dim, out_dim))).astype(np.float32), "W")
    b = numpy_helper.from_array((0.1 * rng.standard_normal(out_dim)).astype(np.float32), "B")
    nodes = [helper.make_node("MatMul", ["obs", "W"], ["h"]), helper.make_node("Add", ["h", "B"], ["z"]),
             helper.make_node("Tanh", ["z"], ["actions"])]
    g = helper.make_graph(nodes, "p", [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, in_dim])],
                          [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, out_dim])], [w, b])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    for k, v in meta.items():
        p = m.metadata_props.add()
        p.key, p.value = k, v
    onnx.save(m, str(path))


def scenarios(g1):
    legs = g1.joint_names[:12]
    meta = {"joint_names": ",".join(legs), "default_joint_pos": ", ".join(["0.1"] * 12),
            "action_scale": ",".join(["0.5"] * 12), "joint_stiffness": ",".join(["80"] * 12),
            "joint_damping": "2"}
    obs_a = [{"term": "velocity_command", "history": 2}, {"term": "projected_gravity", "history": 2},
             {"term": "base_ang_vel", "scale": 0.25, "history": 3},
             {"term": "dof_pos", "history": 2}, {"term": "dof_vel", "scale": 0.05},
             {"term": "last_action", "history": 2},
             {"term": "ref_dof_pos", "frames": [0, 5]}, {"term": "ref_dof_pos_rel", "frames": [1]}]
    in_a = 2 * 3 + 2 * 3 + 3 * 3 + 2 * 12 + 12 + 2 * 12 + 24 + 12
    # time-major requires equal history lengths (the Python stacks hmax frames of every term)
    obs_b = [{"term": "velocity_command", "scale": [2.0, 2.0, 0.25], "history": 3},
             {"term": "projected_gravity", "history": 3}, {"term": "dof_pos", "history": 3, "clip": 0.3},
             {"term": "dof_pos_abs", "history": 3}, {"term": "ref_dof_vel", "frames": [0, 2], "history": 3},
             {"term": "vr_3point", "history": 3}, {"term": "constant", "value": [1.0, -2.0], "history": 3},
             {"term": "last_action", "history": 3}]
    n = 29
    in_b = 3 * (3 + 3 + n + n + 2 * n + 21 + 2 + n)
    return [
        ("tracker_meta", {"kind": "onnx_tracker", "observations": obs_a}, in_a, 12, meta),
        ("tracker_time_major", {"kind": "onnx_tracker", "observations": obs_b,
                                "history_layout": "time_major", "action_clip": 0.8,
                                "action_scale": 0.3}, in_b, 29, {}),
    ]


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    g1 = load_robot("robots/unitree_g1_backpack.yaml")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, cfg, in_dim, out_dim, meta in scenarios(g1):
        mpath = OUT / f"{name}.onnx"
        make_model(mpath, in_dim, out_dim, meta, seed=len(name))
        cfg = dict(cfg, model=str(mpath), name=name)
        ctrl = create_controller(g1, cfg)
        ctrl.load()
        seen = []
        run1 = ctrl.model.run1

        def hook(x, run1=run1, seen=seen):
            seen.append(np.asarray(x, np.float32).reshape(-1).copy())
            return run1(x)

        ctrl.model.run1 = hook
        rng = np.random.default_rng(7)
        ticks = []
        st0 = None
        for k in range(25):
            q = (g1.stand_q + 0.05 * rng.standard_normal(29)).astype(np.float32)
            quat = np.array([1.0, 0.05 * np.sin(k / 3), 0.02, 0.1 * np.cos(k / 5)])
            quat = (quat / np.linalg.norm(quat)).astype(np.float32)
            st = RobotState(k, q, (0.3 * rng.standard_normal(29)).astype(np.float32), np.zeros(29, np.float32),
                            quat, (0.2 * rng.standard_normal(3)).astype(np.float32), np.zeros(3, np.float32))
            if st0 is None:
                st0 = st
                ctrl.reset(st)
            f = CommandFrame(velocity=np.array([0.5, -0.1 * k, 0.2], np.float32))
            fj = {"velocity": [float(v) for v in f.velocity]}
            if k % 3 != 0:
                jr = (g1.stand_q[None] + 0.01 * rng.standard_normal((6, 29))).astype(np.float32)
                f.joint_reference = jr
                fj["joint_reference"] = jr.astype(np.float64).reshape(-1).tolist()
                jv = (0.1 * rng.standard_normal((3, 29))).astype(np.float32)
                f.joint_velocity_reference = jv
                fj["joint_velocity_reference"] = jv.astype(np.float64).reshape(-1).tolist()
            if k % 2 == 0:
                v = rng.standard_normal(21)
                f.vr_3point = vr_from_arrays(v[:9], v[9:])
                fj["vr_3point"] = np.concatenate(
                    [np.asarray(f.vr_3point[k2].pos, np.float64) for k2 in ("left_wrist", "right_wrist", "head")]
                    + [np.asarray(f.vr_3point[k2].quat_wxyz, np.float64) for k2 in ("left_wrist", "right_wrist", "head")]).tolist()
            cmd = ctrl.step(st, f)
            ticks.append({"state": {"q": q.astype(np.float64).tolist(), "dq": st.dq.astype(np.float64).tolist(),
                                    "base_quat": quat.astype(np.float64).tolist(),
                                    "base_gyro": st.base_gyro.astype(np.float64).tolist()},
                          "frame": fj, "obs": seen[-1].astype(np.float64).tolist(),
                          "q": cmd.q.astype(np.float64).tolist(), "kp": cmd.kp.astype(np.float64).tolist(),
                          "kd": cmd.kd.astype(np.float64).tolist()})
        cfg["model"] = mpath.name
        (OUT / f"{name}.json").write_text(json.dumps({"cfg": cfg, "ticks": ticks}))
        print(f"{name}: obs dim {in_dim}, {len(ticks)} ticks")


if __name__ == "__main__":
    main()
