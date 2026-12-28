"""Export Rust FK and observation fixtures from the HoloMotion v2 URDF.

Run with the HoloMotion training interpreter. Runtime needs neither Torch nor
an asset parser. --check verifies that the embedded fixtures are up to date.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from holomotion.src.core.kinematics.link_fk import SharedLinkFK

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
sys.path[:0] = [str(PROJECT), str(ROOT / "python")]

ASSET = PROJECT / "assets/robots/unitree/G1/29dof/g1_29dof_rev_1_0.urdf"
FK_DEST = ROOT / "rust/crates/hd-adapters/src/holomotion_link_fk.json"
OBS_DEST = ROOT / "rust/crates/hd-controllers/src/holomotion_link_golden.json"


def export_chains(asset: Path, joint_names: list[str]) -> list[dict]:
    from holomotion.src.core.representation.link_observation.link_observation import DEFAULT_COMMAND_LINK_NAMES
    from holomotion.src.core.kinematics.reference_fk import URDFParser

    names, parents, pos, quat, body_joints, _, axes, dofs, _, _ = URDFParser(str(asset)).parse()
    if len(joint_names) != len(dofs) or set(joint_names) != set(dofs):
        raise ValueError("FK asset must exactly cover the robot's joints")
    chains = []
    for target in DEFAULT_COMMAND_LINK_NAMES:
        steps = []
        body = names.index(target)
        while parents[body] >= 0:
            steps.append(
                {
                    "pos": pos[body].tolist(),
                    "quat": quat[body].tolist(),
                    "joints": [
                        {"index": joint_names.index(name), "axis": axes[name]}
                        for name in body_joints[body]
                    ],
                }
            )
            body = int(parents[body])
        if names[body] != "pelvis":
            raise ValueError("FK root must be pelvis")
        chains.append({"steps": steps[::-1], "offset": [0.0, 0.0, 0.0]})
    return chains


def yaw_quat(angle: float) -> torch.Tensor:
    return torch.tensor([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)], dtype=torch.float32)


def observation_case(
    name: str,
    fk: SharedLinkFK,
    links: list[int],
    default: np.ndarray,
    rng: np.random.Generator,
    *,
    moving: bool,
    permuted: bool,
) -> dict:
    from holomotion.src.core.representation.link_observation.link_observation import (
        LinkObservationInput,
        build_link_observation,
        quat_apply_wxyz,
        quat_multiply_wxyz,
    )

    qpos = torch.zeros(13, 36)
    qpos[:, 2] = 0.79
    qpos[:, 3] = 1.0
    qpos[:, 7:] = torch.tensor(default)
    actual = torch.tensor(default)
    robot_quat = yaw_quat(0.0)
    align = yaw_quat(0.0)
    gyro = torch.zeros(3)
    vel = torch.zeros(29)
    last = torch.zeros(29)
    p2r = list(range(29))
    if name != "static_default_pose":
        actual += torch.tensor(rng.uniform(-0.15, 0.15, 29), dtype=torch.float32)
        qpos[:, 7:] += torch.tensor(rng.uniform(-0.1, 0.1, (13, 29)), dtype=torch.float32)
        gyro = torch.tensor(rng.uniform(-0.1, 0.1, 3), dtype=torch.float32)
        vel = torch.tensor(rng.uniform(-1.0, 1.0, 29), dtype=torch.float32)
        last = torch.tensor(rng.uniform(-0.5, 0.5, 29), dtype=torch.float32)
        robot_quat = torch.tensor([0.9603504, 0.0728518, -0.019925, 0.268374], dtype=torch.float32)
        robot_quat /= robot_quat.norm()
    if moving:
        align = yaw_quat(0.7 - (-0.4))
        for frame in range(13):
            offset = frame - 1
            qpos[frame, :3] = torch.tensor(
                [2.3 + 0.03 * offset, -1.4 - 0.015 * offset, 0.79 + 0.004 * offset]
            )
            qpos[frame, 3:7] = yaw_quat(-0.4 + 0.025 * offset)
    if permuted:
        p2r = rng.permutation(29).tolist()
    future = qpos[2:7]
    pos, quat = fk(future[:, 7:])
    pos, quat = pos[:, links], quat[:, links]
    root_quat = future[:, None, 3:7]
    world = future[:, None, :3] + quat_apply_wxyz(root_quat, pos)
    world_quat = quat_multiply_wxyz(root_quat, quat)
    current = qpos[1, :3]
    world = current + quat_apply_wxyz(align, world - current)
    world_quat = quat_multiply_wxyz(align, world_quat)
    actual_pos, actual_quat = fk(actual[None])
    obs = build_link_observation(
        LinkObservationInput(
            reference_link_pos=world[None],
            reference_link_quat_wxyz=world_quat[None],
            reference_root_pos=current[None],
            robot_root_quat_wxyz=robot_quat[None],
            robot_link_pos_local=actual_pos[:, links],
            robot_link_quat_local_wxyz=actual_quat[:, links],
            frame_offsets=torch.arange(1, 6, dtype=torch.float32),
        )
    )
    gravity = quat_apply_wxyz(
        robot_quat * torch.tensor([1.0, -1.0, -1.0, -1.0]), torch.tensor([0.0, 0.0, -1.0])
    )
    default_policy = torch.tensor(default)[p2r]
    packed = torch.cat(
        (
            gravity,
            gyro,
            actual[p2r] - default_policy,
            vel[p2r],
            last,
            obs.reference_height.flatten(),
            obs.link_mask.flatten(),
            obs.time_valid.flatten(),
            obs.target_pos.flatten(),
            obs.position_error.flatten(),
            obs.target_rot6d.flatten(),
            obs.rotation_error6d.flatten(),
            obs.time_offsets.flatten(),
        )
    )
    return {
        "name": name,
        "qpos": qpos.flatten().tolist(),
        "default_q": default_policy.tolist(),
        "actual_q": actual.tolist(),
        "robot_quat": robot_quat.tolist(),
        "yaw_alignment": align.tolist(),
        "robot_gyro": gyro.tolist(),
        "dof_vel": vel.tolist(),
        "last_action": last.tolist(),
        "p2r": p2r,
        "obs": packed.tolist(),
    }


def main() -> None:
    from holodeploy.robots.spec import load_robot

    from holomotion.src.core.kinematics.link_fk import SharedLinkFK
    from holomotion.src.core.representation.link_observation.link_observation import DEFAULT_COMMAND_LINK_NAMES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, default=ASSET)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    asset = args.asset.resolve()
    robot = load_robot("robots/unitree_g1.yaml")
    fk = SharedLinkFK(str(asset), joint_names=robot.joint_names)
    links = [fk.body_names.index(name) for name in DEFAULT_COMMAND_LINK_NAMES]
    rng = np.random.default_rng(731)
    qs = [np.zeros(29), np.asarray(robot.stand_q), *[rng.uniform(-0.3, 0.3, 29) for _ in range(6)]]
    cases = []
    for joints in qs:
        pos, quat = fk(torch.tensor(joints[None], dtype=torch.float32))
        cases.append(
            {
                "q": joints.tolist(),
                "expected": [
                    {"pos": pos[0, link].tolist(), "quat": quat[0, link].tolist()} for link in links
                ],
            }
        )
    provenance = {
        "asset_path": str(asset.relative_to(PROJECT))
        if asset.is_relative_to(PROJECT)
        else asset.name,
        "asset_sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
        "oracle": "SharedLinkFK + build_link_observation",
    }
    data = {
        **provenance,
        "joint_names": robot.joint_names,
        "link_names": list(DEFAULT_COMMAND_LINK_NAMES),
        "chains": export_chains(asset, robot.joint_names),
        "fk": cases,
    }
    gold = {
        **provenance,
        "scenarios": [
            observation_case(name, fk, links, robot.stand_q, rng, moving=moving, permuted=permuted)
            for name, moving, permuted in [
                ("static_default_pose", False, False),
                ("random_pose", False, False),
                ("moving_root_yaw", True, False),
                ("permuted_policy_order", True, True),
            ]
        ],
    }
    for dest, content in [(FK_DEST, data), (OBS_DEST, gold)]:
        text = json.dumps(content, indent=2) + "\n"
        if args.check:
            if dest.read_text() != text:
                raise SystemExit(f"Stale fixture: {dest}")
        else:
            dest.write_text(text)
        print(f"{'Checked' if args.check else 'Exported'} {dest}")


if __name__ == "__main__":
    main()
