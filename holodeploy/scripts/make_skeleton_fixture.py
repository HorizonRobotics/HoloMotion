#!/usr/bin/env python
"""Write a synthetic PICO skeleton sequence (body_poses [T, 24, 7]) for the retarget sidecar.

    .venv/bin/python scripts/make_skeleton_fixture.py python/tests/fixtures/retarget/stand_wave_squat_72hz.npz

Motion (python/holodeploy/retarget/synth.py): A-pose stand, right-arm wave, shallow squat,
torso turn with both arms forward, back to stand; generic adult skeleton, raw
Operator/PICO coordinates (y up, quat xyzw, joint frames as HoloSMPL's
smpl_to_body_poses produces them). No licensed SMPL/AMASS data is involved.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from holodeploy.retarget import synth  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--rate", type=float, default=72.0, help="Operator sample rate (Hz)")
    ap.add_argument("--duration", type=float, default=7.5)
    ap.add_argument("--heading", type=float, default=float(np.pi), help="body yaw about +y (pi = facing -z)")
    args = ap.parse_args()
    seq = synth.sequence(args.duration, args.rate, args.heading)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, body_poses=seq, rate_hz=np.float64(args.rate),
                        joint_names=np.array(synth.JOINT_NAMES), coordinate_space=np.uint8(1),
                        description=np.array("synthetic stand / right-arm wave / squat / turn + arms forward"))
    print(f"{args.out}: {seq.shape[0]} frames @ {args.rate:g} Hz ({seq.shape[0] / args.rate:.2f} s)")


if __name__ == "__main__":
    main()
