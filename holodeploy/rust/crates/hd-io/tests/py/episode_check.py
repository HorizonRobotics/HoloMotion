"""Read Rust-written episodes with the Python loader + DAgger dataset builder and
compare the key set / dtypes with what Python ControlLoop._record would write."""
import argparse
import json
from pathlib import Path

import numpy as np

from holodeploy.collection.recorder import _flatten, load_episode
from holodeploy.core.codec import frame_to_arrays, state_to_arrays
from holodeploy.core.types import CommandFrame, LocomotionCommand, Pose, RemoteState, RobotState

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root")
parser.add_argument("out")
args = parser.parse_args()
try:
    from holodeploy.dagger.dataset import build_dataset
except ModuleNotFoundError as exc:
    if exc.name not in {"holodeploy.dagger", "holodeploy.dagger.dataset"}:
        raise
    parser.error("Dataset verification requires holodeploy.dagger.dataset, unavailable in this build.")

root, out = args.root, args.out
n = 29
vr = {k: Pose(np.zeros(3, np.float32), np.array([1, 0, 0, 0], np.float32)) for k in ("left_wrist", "right_wrist", "head")}
cmd = CommandFrame(mode="teleop", vr_3point=vr, locomotion=LocomotionCommand(1), joint_reference=np.ones((3, n), np.float32))
pol = CommandFrame(mode="g1", locomotion=LocomotionCommand(0))
st = RobotState(stamp_ns=0, q=np.zeros(n, np.float32), dq=np.zeros(n, np.float32), tau=np.zeros(n, np.float32),
                base_quat_wxyz=np.array([1, 0, 0, 0], np.float32), base_gyro=np.zeros(3, np.float32),
                base_acc=np.zeros(3, np.float32), remote=RemoteState())
tick = {
    "t_ns": np.asarray(0, np.int64), "wall_ns": np.asarray(0, np.int64), "fsm": np.asarray(4, np.int8),
    "state": state_to_arrays(st), "command": frame_to_arrays(cmd),
    "arbiter": {"actor": np.asarray(1, np.int8), "intervention": np.asarray(False, np.bool_),
                "blend_alpha": np.asarray(1.0, np.float32), "policy_available": np.asarray(True, np.bool_)},
    "joint_cmd": {"q": np.zeros(n, np.float32), "kp": np.zeros(n, np.float32), "kd": np.zeros(n, np.float32),
                  "valid": np.asarray(True, np.bool_), "clamped": np.asarray(0, np.int16)},
    "human": frame_to_arrays(cmd), "policy": frame_to_arrays(pol),
    "controller": {"encoder_mode": np.asarray(1), "planner_latency_s": np.asarray(0.01),
                   "token": np.zeros(4, np.float32)},
    # Rust-only diagnostics (additive keys; Python ControlLoop does not write them)
    "loco": {"sent": np.asarray(True, np.bool_), "valid": np.asarray(True, np.bool_),
             "mode": np.asarray(1, np.int32), "movement": np.zeros(3, np.float32),
             "facing": np.zeros(3, np.float32), "speed": np.asarray(-1.0, np.float32),
             "height": np.asarray(-1.0, np.float32)},
    "human_source": {"index": np.asarray(0, np.int8), "active": np.asarray(True, np.bool_),
                     "engaged": np.asarray(False, np.bool_), "stream_mode": np.asarray(5, np.int64),
                     "planner_age_s": np.asarray(0.02, np.float64), "vr_present": np.asarray(1, np.int64),
                     "rx_planner": np.asarray(1, np.int64)},
}
ref = {}
_flatten("", tick, ref)
eps = {}
for d in sorted(Path(root).iterdir()):
    meta, data = load_episode(d)
    eps[d.name] = {
        "meta": meta,
        "keys": {k: [v.dtype.str, list(v.shape)] for k, v in data.items()},
        "policy_loco_30": [float(x) for x in data["policy/locomotion"][30]] if "policy/locomotion" in data else None,
        "policy_valid": data["policy/locomotion_valid"].reshape(-1).astype(int).tolist() if "policy/locomotion_valid" in data else None,
        "events": [json.loads(line)["kind"] for line in open(d / "events.jsonl")],
        "stream_mode_legend": (meta.get("notes", {}).get("legend", {})
                               .get("human_source/stream_mode", {}).get("5")),
        "stream_mode_last": (int(data["human_source/stream_mode"][-1])
                             if "human_source/stream_mode" in data else None),
    }
index = build_dataset([root], out)
ds = {}
for e in index["episodes"]:
    with np.load(Path(out) / f"{e['episode_id']}.npz") as z:
        ds[e["episode_id"]] = {k: [z[k].dtype.str, list(z[k].shape)] for k in z.files}
print(json.dumps({"ref": {k: [v.dtype.str, list(v.shape)] for k, v in ref.items()}, "episodes": eps,
                  "index": index, "dataset": ds}, default=str))
