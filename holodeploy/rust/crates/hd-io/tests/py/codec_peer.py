"""Decode a Rust-encoded msgpack payload with the Python codec and write one back."""
import json
import sys

import numpy as np

from holodeploy.core.codec import arrays_to_frame, arrays_to_state, frame_to_arrays, packb, state_to_arrays, unpackb
from holodeploy.core.types import CommandFrame, HandCommand, LocomotionCommand, Pose, RemoteState, RobotState

rust_in, py_out = sys.argv[1], sys.argv[2]
d = unpackb(open(rust_in, "rb").read())
f = arrays_to_frame(d["frame"])
s = arrays_to_state(d["state"])
report = {
    "mode": f.mode, "stamp_ns": f.stamp_ns,
    "loco": [float(x) for x in f.locomotion.as_array()],
    "vr_head": [float(x) for x in f.vr_3point["head"].pos],
    "left_closure": f.left_hand.closure, "right_hand": f.right_hand is not None,
    "velocity": f.velocity is not None,
    "joint_reference_shape": list(f.joint_reference.shape), "reference_dt": f.reference_dt,
    "smpl_shape": list(f.smpl_joints.shape),
    "upper_body": [float(x) for x in f.extras["upper_body_position"]],
    "frame_dtypes": {k: v.dtype.str for k, v in d["frame"].items()},
    "state_q": [float(x) for x in s.q], "state_stamp": s.stamp_ns, "base_pos": s.base_pos is not None,
    "misc": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d["misc"].items()},
    "misc_types": {k: type(v).__name__ for k, v in d["misc"].items()},
}
vr = {k: Pose(np.array([1.0 + i, 2.0, 3.0], np.float32), np.array([0, 1, 0, 0], np.float32))
      for i, k in enumerate(("left_wrist", "right_wrist", "head"))}
pf = CommandFrame(stamp_ns=77, mode="smpl", vr_3point=vr,
                  locomotion=LocomotionCommand(3, (0, 1, 0), (1, 0, 0), 1.25, 0.6),
                  right_hand=HandCommand(joints=np.arange(7, dtype=np.float32)),
                  smpl_joints=np.ones((10, 24, 3), np.float32), smpl_root_quat=np.ones((10, 4), np.float32))
pf.extras["upper_body_position"] = np.arange(17, dtype=np.float64)
ps = RobotState(stamp_ns=5, q=np.arange(3, dtype=np.float32), dq=np.zeros(3, np.float32), tau=np.zeros(3, np.float32),
                base_quat_wxyz=np.array([1, 0, 0, 0], np.float32), base_gyro=np.zeros(3, np.float32),
                base_acc=np.zeros(3, np.float32), remote=RemoteState(), base_pos=np.array([1, 2, 3], np.float32))
extra = {"b": np.array([True, False]), "i8": np.array([-3], np.int8), "u8": np.array([200], np.uint8),
         "f64": np.array([[1.5, 2.5]]), "i64": np.int64(9), "s": "hi", "l": [1, 2.5]}
open(py_out, "wb").write(packb({"frame": frame_to_arrays(pf), "state": state_to_arrays(ps), "misc": extra}))
print(json.dumps(report))
