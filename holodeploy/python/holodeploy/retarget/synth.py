"""Synthetic PICO ``body_poses[24, 7]`` skeletons (numpy only, no SMPL model needed).

The 24 joints follow the PICO body-tracking / SMPL order (pelvis, L/R hip, spine1, ...,
L/R hand). Coordinates are what the Operator SDK / XRoboToolkit hand to HoloRetarget:
right-handed, y up, metres, quaternion ``xyzw``. The joint-frame convention is the one
HoloRetarget's PICO adapter inverts (``holoretarget/_gpu_targets.py``: position
``(x, y, z) -> (x, -z, y)``, rotation ``Rx(+90) * q``; HoloSMPL's
``smpl_to_body_poses.py`` is the forward direction): a joint with global SMPL-frame
rotation ``G`` (SMPL model frame: y up, +z = facing, +x = person's left) is reported as
``G * Ry(180)``.

The skeleton is a generic adult (pelvis 0.93 m) with hand-picked bone offsets, so the
fixture carries no licensed SMPL data. Used for the test fixture, the startup warm-up
and ``scripts/replay_skeleton.py --synthetic``.
"""

from __future__ import annotations

import numpy as np

PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)
JOINT_NAMES = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2",
    "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck",
    "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hand", "right_hand",
)
# bone offsets from the parent joint, SMPL model frame (x left, y up, z forward), metres
OFFSETS = np.array([
    [0.0, 0.0, 0.0],
    [0.06, -0.09, 0.0], [-0.06, -0.09, 0.0], [0.0, 0.11, -0.02],
    [0.04, -0.38, 0.0], [-0.04, -0.38, 0.0], [0.0, 0.13, 0.0],
    [-0.01, -0.40, -0.04], [0.01, -0.40, -0.04], [0.0, 0.05, 0.02],
    [0.02, -0.06, 0.12], [-0.02, -0.06, 0.12], [0.0, 0.21, -0.03],
    [0.08, 0.12, -0.01], [-0.08, 0.12, -0.01], [0.0, 0.09, 0.05],
    [0.12, 0.04, -0.02], [-0.12, 0.04, -0.02],
    [0.26, -0.01, -0.02], [-0.26, -0.01, -0.02],
    [0.25, 0.01, 0.0], [-0.25, 0.01, 0.0],
    [0.08, -0.01, -0.01], [-0.08, -0.01, -0.01],
], dtype=np.float64)
PELVIS_HEIGHT = 0.93
J = {n: i for i, n in enumerate(JOINT_NAMES)}


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of xyzw quaternions."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def qrot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    u = np.array([x, y, z])
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def aa(axis, angle: float) -> np.ndarray:
    """Axis-angle -> xyzw quaternion."""
    axis = np.asarray(axis, np.float64)
    axis = axis / np.linalg.norm(axis)
    s = np.sin(0.5 * angle)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, np.cos(0.5 * angle)])


IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])
RY180 = aa([0, 1, 0], np.pi)


def forward_kinematics(local: np.ndarray, root_pos: np.ndarray, heading: float = np.pi) -> np.ndarray:
    """Local joint rotations [24, 4] (xyzw, SMPL model frame) + root position -> body_poses.

    ``heading`` is the yaw of the whole body about +y (pi = facing -z, OpenXR forward).
    """
    glob = np.zeros((24, 4))
    pos = np.zeros((24, 3))
    yaw = aa([0, 1, 0], heading)
    for j in range(24):
        p = PARENTS[j]
        if p < 0:
            glob[j] = qmul(yaw, local[j])
            pos[j] = root_pos
        else:
            glob[j] = qmul(glob[p], local[j])
            pos[j] = pos[p] + qrot(glob[p], OFFSETS[j])
    out = np.zeros((24, 7), np.float32)
    out[:, :3] = pos
    for j in range(24):
        q = qmul(glob[j], RY180)
        out[j, 3:] = q / np.linalg.norm(q)
    return out


def _smooth(t: float, t0: float, t1: float) -> float:
    """0 before t0, 1 after t1, smoothstep in between."""
    if t <= t0:
        return 0.0
    if t >= t1:
        return 1.0
    s = (t - t0) / (t1 - t0)
    return s * s * (3.0 - 2.0 * s)


def pose_at(t: float, heading: float = np.pi) -> np.ndarray:
    """Scripted motion: A-pose stand (0-1 s), right-arm wave (1-3.5 s), shallow squat
    (3.5-5 s), torso turn and both arms forward (5-6.5 s), back to stand (6.5-7.5 s)."""
    local = np.tile(IDENTITY, (24, 1))
    # A-pose: arms ~70 deg down from the T-pose
    arms_down = np.deg2rad(70.0)
    lsh = aa([0, 0, 1], -arms_down)
    rsh = aa([0, 0, 1], arms_down)
    # right-arm wave
    w = _smooth(t, 1.0, 1.5) * (1.0 - _smooth(t, 3.0, 3.5))
    rsh = qmul(aa([0, 0, 1], -w * np.deg2rad(100.0)), rsh)            # raise to ~30 deg above horizontal
    relb = aa([0, 1, 0], w * np.deg2rad(60.0 + 25.0 * np.sin(2 * np.pi * 1.5 * (t - 1.0))))
    # shallow squat
    s = _smooth(t, 3.5, 4.2) * (1.0 - _smooth(t, 4.4, 5.0))
    hip = aa([1, 0, 0], -s * np.deg2rad(35.0))
    knee = aa([1, 0, 0], s * np.deg2rad(60.0))
    ankle = aa([1, 0, 0], -s * np.deg2rad(25.0))
    # torso turn + both arms forward
    r = _smooth(t, 5.0, 5.6) * (1.0 - _smooth(t, 6.5, 7.5))
    torso = aa([0, 1, 0], r * np.deg2rad(25.0 * np.sin(2 * np.pi * 0.8 * (t - 5.0))))
    fwd = aa([1, 0, 0], -r * np.deg2rad(70.0))                      # shoulder flexion
    local[J["left_shoulder"]] = qmul(fwd, lsh)
    local[J["right_shoulder"]] = qmul(fwd, rsh)
    local[J["right_elbow"]] = relb
    local[J["left_elbow"]] = aa([0, 1, 0], -r * np.deg2rad(30.0))
    local[J["spine2"]] = torso
    for side in ("left", "right"):
        local[J[f"{side}_hip"]] = hip
        local[J[f"{side}_knee"]] = knee
        local[J[f"{side}_ankle"]] = ankle
    # small, smooth sway so no two frames are identical
    sway = np.array([0.01 * np.sin(2 * np.pi * 0.3 * t), 0.0, 0.005 * np.sin(2 * np.pi * 0.2 * t)])
    body = forward_kinematics(local, np.array([0.0, PELVIS_HEIGHT, 0.0]) + sway, heading)
    # keep the lower foot joint on the floor (the squat lowers the pelvis)
    body[:, 1] -= body[[J["left_foot"], J["right_foot"]], 1].min()
    return body


def standing_pose(heading: float = np.pi) -> np.ndarray:
    """A-pose stand (warm-up input)."""
    return pose_at(0.0, heading)


def sequence(duration_s: float = 7.5, rate_hz: float = 72.0, heading: float = np.pi) -> np.ndarray:
    """[T, 24, 7] float32 at ``rate_hz``."""
    n = int(round(duration_s * rate_hz))
    return np.stack([pose_at(k / rate_hz, heading) for k in range(n)]).astype(np.float32)
