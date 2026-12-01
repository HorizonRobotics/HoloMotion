"""Export model kinematics and SONIC three-point reference data for the Rust source.

Run on the machine that will run the parity tests:
  .venv/bin/python scripts/export_operator_reference.py --sonic-root ../GR00T-WholeBodyControl

The robot executable embeds the kinematic chains; it needs neither MuJoCo nor Python.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from holodeploy.robots.kinematics import MujocoKinematics  # noqa: E402
from holodeploy.robots.spec import load_robot  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sonic-root", type=Path)
    args = parser.parse_args()
    robot = load_robot("robots/unitree_g1_backpack.yaml")
    kin = MujocoKinematics(robot)
    model = kin.model
    targets = ["left_wrist_yaw_link", "right_wrist_yaw_link", "torso_link"]
    offsets = [[0.18, -0.025, 0.0], [0.18, 0.025, 0.0], [0.0, 0.0, 0.35]]
    chains = []
    for target, offset in zip(targets, offsets, strict=True):
        steps = []
        body = model.body(target).id
        base = model.body(kin.base_body).id
        while body != base:
            joints = []
            for j in range(model.body_jntadr[body], model.body_jntadr[body] + model.body_jntnum[body]):
                name = model.joint(j).name
                if name not in robot.joint_names:
                    raise ValueError(f"Unsupported joint in FK chain: {name}")
                joints.append({
                    "index": robot.joint_names.index(name), "axis": model.jnt_axis[j].tolist(),
                    "pivot": model.jnt_pos[j].tolist(),
                })
            steps.append({"pos": model.body_pos[body].tolist(),
                          "quat": model.body_quat[body].tolist(), "joints": joints})
            body = model.body_parentid[body]
        chains.append({"steps": list(reversed(steps)), "offset": offset})
    data = {
        "joint_names": robot.joint_names,
        "model_sha256": hashlib.sha256(robot.mjcf_path().read_bytes()).hexdigest(),
        "chains": chains,
    }
    dest = ROOT / "rust/crates/hd-io/src/operator/g1_fk.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(data, indent=2) + "\n")

    rng = np.random.default_rng(731)
    cases = []
    for q in [np.zeros(29), robot.stand_q, *[rng.uniform(-0.3, 0.3, 29) for _ in range(6)]]:
        poses = kin.body_poses_root_frame(q, targets)
        expected = []
        for target, offset in zip(targets, offsets, strict=True):
            p, quat = poses[target]
            rot = Rotation.from_quat([*quat[1:], quat[0]])
            expected.append({"pos": (p + rot.apply(offset)).tolist(), "quat": quat.tolist()})
        cases.append({"q": np.asarray(q).tolist(), "expected": expected})
    output = {"fk": cases}
    if args.sonic_root:
        manager = args.sonic_root / "gear_sonic/scripts/pico_manager_thread_server.py"
        tree = ast.parse(manager.read_text())
        selected = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in {"_compute_rel_transform", "_process_3pt_pose"}:
                selected.append(node)
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "OFFSETS" for t in node.targets):
                selected.append(node)
        if len(selected) != 3:
            raise ValueError("SONIC manager reference functions changed")
        env = {"np": np, "sRot": Rotation}
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(manager), "exec"), env)
        raw_cases = []
        for _ in range(8):
            body = np.column_stack((rng.uniform(-1, 1, (24, 3)), Rotation.random(24, random_state=rng).as_quat()))
            raw_cases.append({"body": body.tolist(), "expected": env["_process_3pt_pose"](body).tolist()})
        output["raw"] = raw_cases
        output["sonic_manager_sha256"] = hashlib.sha256(manager.read_bytes()).hexdigest()
    fixture = ROOT / "rust/crates/hd-io/tests/data/operator_reference.json"
    fixture.parent.mkdir(parents=True, exist_ok=True)
    fixture.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Exported FK chains and {len(cases)} MuJoCo / {len(output.get('raw', []))} SONIC cases")


if __name__ == "__main__":
    main()
