#!/usr/bin/env python3
"""Render a headless Rust-backend MuJoCo sim run to an MP4 video (offscreen EGL).

The interactive viewer (``holodeploy run`` with ``HOLODEPLOY_VIEWER=true``) needs
an X11/Wayland display; on a headless GPU box we instead render every control tick
offscreen (EGL) and encode it with ffmpeg (bundled via imageio-ffmpeg).

Unlike ``scripts/render_sim_video.py`` (which drives the Python reference runtime
and therefore only the Python controllers), this drives the Rust deployment
runtime (``holodeploy_rs`` + the Python ``MujocoSim`` HAL), so it works for
Rust-only controllers such as ``holomotion_link`` / ``holomotion_v2``.

Example::

    LD_LIBRARY_PATH=~/miniconda3/lib .venv/bin/python scripts/render_rust_video.py \\
        configs/profiles/sim_holomotion_v2.yaml -o ~/holodeploy_data/holomotion.mp4 --duration 8
"""

from __future__ import annotations

import argparse
import os

# Must be set before ``mujoco`` is imported (the MuJoCo HAL imports it).
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402

from holodeploy.rs import build_system  # noqa: E402


def _free_camera(model: mujoco.MjModel) -> mujoco.MjvCamera:
    """A free camera at the robot (side view of a forward motion)."""
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.lookat[:] = (0.0, 0.0, 0.85)
    cam.distance = 3.5
    cam.azimuth = 90.0
    cam.elevation = -10.0
    return cam


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("profile", help="profile yaml, e.g. configs/profiles/sim_holomotion_v2.yaml")
    ap.add_argument("--duration", type=float, default=8.0, help="simulated seconds to render")
    ap.add_argument("-o", "--output", default="~/holodeploy_data/holomotion_render.mp4")
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--fps", type=float, default=50.0, help="output video fps (default: control rate)")
    ap.add_argument("--control-hz", type=float, default=50.0, help="sim control rate (ticks per second)")
    ap.add_argument("--follow", action="store_true", help="camera follows the robot base")
    args = ap.parse_args()

    import imageio

    out = os.path.expanduser(args.output)
    system = build_system(args.profile)
    hal = system.hal

    # The model's default offscreen framebuffer is 640x480; grow it to the
    # requested resolution before creating the GL context.
    hal.model.vis.global_.offwidth = args.width
    hal.model.vis.global_.offheight = args.height
    renderer = mujoco.Renderer(hal.model, height=args.height, width=args.width)
    cam = _free_camera(hal.model)

    n_ticks = max(1, int(round(args.duration * args.control_hz)))
    writer = imageio.get_writer(out, fps=args.fps, quality=8)

    try:
        for _ in range(n_ticks):
            system.tick()
            if args.follow:
                cam.lookat[0] = float(hal.data.qpos[0])
                cam.lookat[1] = float(hal.data.qpos[1])
            renderer.update_scene(hal.data, camera=cam)
            writer.append_data(renderer.render())
    finally:
        writer.close()
        try:
            renderer.close()
        except Exception:
            pass

    st = system.status()
    print(f"wrote {out}: {n_ticks} frames @ {args.fps:g} fps "
          f"(fsm={st['fsm']} episode={st['episode']})")


if __name__ == "__main__":
    main()
