"""VR 3-point pose helpers shared by the scripted source and the XR/teleop paths."""
from __future__ import annotations

import numpy as np

from holodeploy.core.types import Pose


def vr_from_arrays(position9: np.ndarray, orientation12: np.ndarray) -> dict[str, Pose]:
    p = np.asarray(position9, np.float32).reshape(3, 3)
    q = np.asarray(orientation12, np.float32).reshape(3, 4)
    return {
        "left_wrist": Pose(p[0], q[0]),
        "right_wrist": Pose(p[1], q[1]),
        "head": Pose(p[2], q[2]),
    }
