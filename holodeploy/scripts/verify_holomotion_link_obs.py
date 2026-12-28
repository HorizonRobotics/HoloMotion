#!/usr/bin/env python
"""Golden v2.0 link observations for the Rust `holomotion_link` controller.

Independently reimplements
`hd_controllers::holomotion_link::build_link_observation`
in numpy (no torch, no mujoco): it reads the FK test vectors from
`rust/crates/hd-adapters/src/holomotion_link_fk.json` and writes two scenarios
(static default pose, random reference/actual with a tilted pelvis) to
`rust/crates/hd-controllers/src/holomotion_link_golden.json`. The Rust unit
test
`golden_observation_parity` loads that file and compares the full 1378-value
observation elementwise.

The quaternion convention is WXYZ and the formulas mirror
`holomotion/src/core/representation/link_observation/link_observation.py` exactly (the same formulas
the Rust port uses), so this is an independent cross-check of the port.

Run (a Python environment has numpy, no torch needed):
    <venv>/bin/python scripts/verify_holomotion_link_obs.py
"""

from __future__ import annotations
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

LINK_N = 14
LINK_FUTURE = 5
NJ = 29
CURRENT_DIM = 113
FUTURE_DIM = 253
OBS_DIM = CURRENT_DIM + LINK_FUTURE * FUTURE_DIM
ROOT_DIM = 7
QPOS_DIM = ROOT_DIM + NJ  # 36
WINDOW_FRAMES = 13
HEIGHT = 0.79


# ---------------------------------------------------------------- quaternions
def qconj(q: np.ndarray) -> np.ndarray:
    """WXYZ conjugate."""
    out = -q.copy()
    out[0] = q[0]
    return out


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of WXYZ quaternions (link_observation.py)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def qapply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate a vector by a WXYZ quaternion (link_observation.py)."""
    w, x, y, z = q
    vx, vy, vz = v
    return np.array(
        [
            (1 - 2 * (y * y + z * z)) * vx
            + 2 * (x * y - w * z) * vy
            + 2 * (x * z + w * y) * vz,
            2 * (x * y + w * z) * vx
            + (1 - 2 * (x * x + z * z)) * vy
            + 2 * (y * z - w * x) * vz,
            2 * (x * z - w * y) * vx
            + 2 * (y * z + w * x) * vy
            + (1 - 2 * (x * x + y * y)) * vz,
        ]
    )


def rot6d_xz(q: np.ndarray) -> np.ndarray:
    """Rotated x then rotated z basis vectors (quat_to_rot6d_xz_wxyz)."""
    w, x, y, z = q
    return np.array(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y + w * z),
            2 * (x * z - w * y),
            2 * (x * z + w * y),
            2 * (y * z - w * x),
            1 - 2 * (x * x + y * y),
        ]
    )


def projected_gravity(q: np.ndarray) -> np.ndarray:
    """float32 projected gravity (holomotion.rs::projected_gravity)."""
    w, x, y, z = q.astype(np.float32)
    return np.array(
        [
            2.0 * (-z * x + w * y),
            -2.0 * (z * y + w * x),
            1.0 - 2.0 * (w * w + z * z),
        ],
        dtype=np.float32,
    )


# ---------------------------------------------------------------- observation
def build_obs(
    *,
    default_q: np.ndarray,  # [29] f64
    actual_q: np.ndarray,  # [29] f64
    robot_quat: np.ndarray,  # [4] f64 wxyz
    robot_gyro: np.ndarray,  # [3] f64
    dof_vel: np.ndarray,  # [29] f64
    last_action: np.ndarray,  # [29] f64
    ref_local: list[tuple[np.ndarray, np.ndarray]],  # 14 x (pos[3], quat[4])
    actual_local: list[
        tuple[np.ndarray, np.ndarray]
    ],  # 14 x (pos[3], quat[4])
) -> np.ndarray:
    out = np.zeros(OBS_DIM, dtype=np.float32)
    # Rust stores the measured orientation as f32 and promotes it to f64 only
    # for the target frame math; mirror that f32 round-trip.
    robot_quat = robot_quat.astype(np.float32).astype(np.float64)
    inv_root = qconj(robot_quat)

    # ---- current terms
    out[0:3] = projected_gravity(robot_quat)
    out[3:6] = robot_gyro.astype(np.float32)
    out[6:35] = actual_q.astype(np.float32) - default_q.astype(np.float32)
    out[35:64] = dof_vel.astype(np.float32)
    out[64:93] = last_action.astype(np.float32)
    out[93] = np.float32(HEIGHT)
    out[94:108] = 1.0
    out[108:113] = 1.0

    # reference link world pose: identity root rotation + [0,0,height] offset
    # cancels, so the target is the reference-local pose rotated into the
    # measured pelvis frame.
    target_pos = [qapply(inv_root, rpos) for rpos, _ in ref_local]
    target_quat = [qmul(inv_root, rquat) for _, rquat in ref_local]

    o = CURRENT_DIM
    pos_stride = LINK_N * 3
    rot_stride = LINK_N * 6
    for f in range(LINK_FUTURE):
        for li in range(LINK_N):
            base = o + f * pos_stride + li * 3
            out[base : base + 3] = target_pos[li].astype(np.float32)
    o += LINK_FUTURE * pos_stride
    for f in range(LINK_FUTURE):
        for li in range(LINK_N):
            apos, _ = actual_local[li]
            base = o + f * pos_stride + li * 3
            out[base : base + 3] = (target_pos[li] - apos).astype(np.float32)
    o += LINK_FUTURE * pos_stride
    for f in range(LINK_FUTURE):
        for li in range(LINK_N):
            base = o + f * rot_stride + li * 6
            out[base : base + 6] = rot6d_xz(target_quat[li]).astype(np.float32)
    o += LINK_FUTURE * rot_stride
    for f in range(LINK_FUTURE):
        for li in range(LINK_N):
            _, aquat = actual_local[li]
            e = qmul(target_quat[li], qconj(aquat))
            base = o + f * rot_stride + li * 6
            out[base : base + 6] = rot6d_xz(e).astype(np.float32)
    o += LINK_FUTURE * rot_stride
    for f in range(LINK_FUTURE):
        out[o + f] = np.float32(f + 1)
    return out


def local_poses(case: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    return [
        (
            np.asarray(e["pos"], dtype=np.float64),
            np.asarray(e["quat"], dtype=np.float64),
        )
        for e in case["expected"]
    ]


def main() -> None:
    fk = json.loads(
        (
            ROOT / "rust/crates/hd-adapters/src/holomotion_link_fk.json"
        ).read_text()
    )
    cases = fk["fk"]
    default_q = np.asarray(cases[1]["q"], dtype=np.float64)  # stand_q
    static_local = local_poses(cases[1])
    ref_local = local_poses(cases[3])
    actual_local = local_poses(cases[2])

    axis = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
    half = 0.2
    robot_quat = np.array(
        [
            math.cos(half),
            axis[0] * math.sin(half),
            axis[1] * math.sin(half),
            axis[2] * math.sin(half),
        ]
    )

    scenarios = [
        {
            "name": "static_default_pose",
            "default_q": default_q.tolist(),
            "ref_q": default_q.tolist(),
            "actual_q": default_q.tolist(),
            "robot_quat": [1.0, 0.0, 0.0, 0.0],
            "robot_gyro": [0.0, 0.0, 0.0],
            "dof_vel": [0.0] * NJ,
            "last_action": [0.0] * NJ,
            "obs": build_obs(
                default_q=default_q,
                actual_q=default_q,
                robot_quat=np.array([1.0, 0.0, 0.0, 0.0]),
                robot_gyro=np.zeros(3),
                dof_vel=np.zeros(NJ),
                last_action=np.zeros(NJ),
                ref_local=static_local,
                actual_local=static_local,
            ).tolist(),
        },
        {
            "name": "random_reference_actual",
            "default_q": default_q.tolist(),
            "ref_q": np.asarray(cases[3]["q"], dtype=np.float64).tolist(),
            "actual_q": np.asarray(cases[2]["q"], dtype=np.float64).tolist(),
            "robot_quat": robot_quat.tolist(),
            "robot_gyro": [0.1, -0.2, 0.05],
            "dof_vel": [0.01 * i - 0.14 for i in range(NJ)],
            "last_action": [0.01 * i for i in range(NJ)],
            "obs": build_obs(
                default_q=default_q,
                actual_q=np.asarray(cases[2]["q"], dtype=np.float64),
                robot_quat=robot_quat,
                robot_gyro=np.array([0.1, -0.2, 0.05]),
                dof_vel=np.array([0.01 * i - 0.14 for i in range(NJ)]),
                last_action=np.array([0.01 * i for i in range(NJ)]),
                ref_local=ref_local,
                actual_local=actual_local,
            ).tolist(),
        },
    ]

    dest = ROOT / "rust/crates/hd-controllers/src/holomotion_link_golden.json"
    dest.write_text(json.dumps({"scenarios": scenarios}, indent=1) + "\n")
    print(f"Wrote {len(scenarios)} golden observations -> {dest}")
    for s in scenarios:
        print(f"  {s['name']}: {len(s['obs'])} values")


if __name__ == "__main__":
    main()
