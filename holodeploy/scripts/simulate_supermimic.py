"""Run SuperMimic native controllers in MuJoCo and render a gallery."""

from __future__ import annotations
import argparse
import hashlib
import html
import json
import os
import sys
from pathlib import Path

import numpy as np


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def trajectory_metrics(arrays: dict, clip_duration: float) -> dict:
    tracking = (arrays["time"] >= 3.5) & (arrays["time"] < 3.5 + clip_duration)
    active = tracking & (arrays["fsm"] == "ACTIVE")
    after_start = arrays["time"] >= 3.5
    recovery = arrays["time"] >= 3.5 + clip_duration
    fallen = (arrays["height"] < 0.45) | (arrays["tilt"] > np.pi / 4)
    first_fall = np.flatnonzero(after_start & fallen)
    return {
        "active_coverage": float(
            active.sum() / max(1, round(clip_duration * 50))
        ),
        "joint_rmse_active_rad": float(
            np.sqrt(np.mean(arrays["joint_error"][active] ** 2))
        )
        if active.any()
        else None,
        "minimum_height_m": float(arrays["height"][after_start].min())
        if after_start.any()
        else None,
        "maximum_tilt_deg": float(
            np.rad2deg(arrays["tilt"][after_start]).max()
        )
        if after_start.any()
        else None,
        "minimum_tracking_height_m": float(arrays["height"][tracking].min())
        if tracking.any()
        else None,
        "maximum_tracking_tilt_deg": float(
            np.rad2deg(arrays["tilt"][tracking]).max()
        )
        if tracking.any()
        else None,
        "fell": bool((after_start & fallen).any()),
        "fell_during_tracking": bool((tracking & fallen).any()),
        "fell_during_recovery": bool((recovery & fallen).any()),
        "first_fall_time_s": float(arrays["time"][first_fall[0]])
        if len(first_fall)
        else None,
        "fall_criterion": "root height < 0.45 m or base tilt > 45 deg",
    }


def simulate(
    kind: str,
    clip: Path,
    artifact: Path,
    destination: Path,
    hold_after: float | None = None,
    tail: float = 12.0,
) -> dict:
    from holodeploy.rs import build_system, load_profile

    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((artifact / "manifest.json").read_text())
    prepared = artifact / "clips" / clip.name
    prepared_manifest = json.loads(prepared.with_suffix(".json").read_text())
    if checksum(clip) != prepared_manifest["source_sha256"]:
        raise ValueError(f"Original clip changed: {clip}")
    for name in ("export_parity.json", "native_parity.json"):
        gate = json.loads((artifact / "verification" / name).read_text())
        covered = {
            Path(item["clip"]).stem for item in gate["clips"] if item["passed"]
        }
        if (
            not gate["passed"]
            or gate["model_sha256"] != manifest["model_sha256"]
            or clip.stem not in covered
        ):
            raise ValueError(
                f"Matching parity gate required: {name}, {clip.name}"
            )
    config = load_profile(
        str(root / f"configs/profiles/sim_supermimic_{kind}.yaml")
    )
    if config["hal"]["kind"] != "mujoco":
        raise ValueError("This tool only permits MuJoCo; no hardware or DDS")
    config["controller"]["model"] = str(artifact / "policy.onnx")
    config["controller"]["manifest"] = str(artifact / "manifest.json")
    config["controller"]["sha256"] = manifest["model_sha256"]
    config["controller"]["telemetry_stand_reference"] = True
    config["sources"]["clip"]["clip"] = str(prepared)
    config["sources"]["clip"]["sha256"] = prepared_manifest["prepared_sha256"]
    if hold_after is not None:
        config["sources"]["script"]["steps"].append(
            {"t": 3.5 + hold_after, "events": ["hold"]}
        )
    config["recording"] = {
        "enabled": True,
        "root": str(destination / "episodes"),
        "task": f"{kind}_{clip.stem}",
    }
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "profile.json").write_text(
        json.dumps(config, indent=2) + "\n"
    )
    with np.load(clip, allow_pickle=False) as data:
        reference_joints = data["ref_dof_pos"].copy()
    clip_duration = len(reference_joints) / 50
    tracking_duration = min(clip_duration, hold_after or clip_duration)
    duration = 3.5 + tracking_duration + tail
    system = build_system(config)
    samples = {
        name: []
        for name in (
            "time",
            "qpos",
            "qvel",
            "fsm",
            "height",
            "tilt",
            "joint_error",
        )
    }
    transitions = []
    last_mode = None
    runtime_error = None
    final_status = {}
    stand_trace = {name: [] for name in ("pose", "reference", "tick", "step")}
    try:
        for tick in range(round(duration * 50)):
            mode = system.tick()
            status = system.status()
            if status.get("stand"):
                mode = "STAND"
            telemetry = status.get("controller_telemetry", {})
            if "stand_reference" in telemetry:
                stand_trace["pose"].append(telemetry["stand_pose"])
                stand_trace["reference"].append(telemetry["stand_reference"])
                stand_trace["tick"].append(telemetry["stand_tick"])
                stand_trace["step"].append(telemetry["step_idx"])
            stamp = tick / 50
            quaternion = system.hal.data.qpos[3:7]
            tilt = float(
                np.arccos(np.clip(1 - 2 * np.sum(quaternion[1:3] ** 2), -1, 1))
            )
            samples["time"].append(stamp)
            samples["qpos"].append(system.hal.data.qpos.copy())
            samples["qvel"].append(system.hal.data.qvel.copy())
            samples["fsm"].append(mode)
            samples["height"].append(float(system.hal.data.qpos[2]))
            samples["tilt"].append(tilt)
            reference_index = min(
                max(round((stamp - 3.5) * 50), 0), len(reference_joints) - 1
            )
            state = system.hal.read_state()
            samples["joint_error"].append(
                float(
                    np.sqrt(
                        np.mean(
                            (state.q - reference_joints[reference_index]) ** 2
                        )
                    )
                )
            )
            if mode != last_mode:
                transitions.append(
                    {
                        "time_s": stamp,
                        "fsm": mode,
                        "fault": status.get("last_fault"),
                    }
                )
                print(kind, clip.name, transitions[-1], flush=True)
                last_mode = mode
            final_status = status
    except Exception as error:
        runtime_error = f"{type(error).__name__}: {error}"
    finally:
        stop_summary = system.stop()
    if not samples["time"]:
        raise RuntimeError(runtime_error or "No simulated frames")
    arrays = {name: np.asarray(values) for name, values in samples.items()}
    np.savez_compressed(destination / "states.npz", **arrays)
    if stand_trace["pose"]:
        np.savez_compressed(destination / "stand_trace.npz", **stand_trace)
    metrics = trajectory_metrics(arrays, tracking_duration)
    summary = {
        "model": kind,
        "clip": clip.name,
        "model_sha256": manifest["model_sha256"],
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "source_sha256": prepared_manifest["source_sha256"],
        "prepared_sha256": prepared_manifest["prepared_sha256"],
        "entry": "standup at 0.2s, activate at 3.5s; not a training reset",
        "physics": "HoloDeploy G1 MuJoCo, not training MuJoCo-Warp",
        "control_hz": 50,
        "clip_duration_s": clip_duration,
        "tracking_duration_s": tracking_duration,
        "hold_after_s": hold_after,
        "exit_observation_s": tail,
        "exit_contract": "stand_ramp_v1 / prepare 3s / torque continuity",
        "stand_policy_frames": len(stand_trace["pose"]),
        "static_hold_reached": final_status.get("fsm") == "HOLD",
        "simulated_duration_s": len(arrays["time"]) / 50,
        **metrics,
        "tracking_completed_without_fall": bool(
            metrics["active_coverage"] >= 0.99
            and not metrics["fell_during_tracking"]
            and runtime_error is None
        ),
        "sequence_completed_without_fall": bool(
            metrics["active_coverage"] >= 0.99
            and not metrics["fell"]
            and runtime_error is None
            and final_status.get("fsm") == "HOLD"
        ),
        "runtime_error": runtime_error,
        "last_fault": final_status.get("last_fault"),
        "final_fsm": final_status.get("fsm"),
        "transitions": transitions,
        "stop_summary": stop_summary,
    }
    (destination / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n"
    )
    return summary


def render(destination: Path, summary: dict):
    import imageio.v2 as imageio
    import mujoco
    from holodeploy.rs import make_python_hal
    from PIL import Image, ImageDraw, ImageFont

    config = json.loads((destination / "profile.json").read_text())
    if config["hal"]["kind"] != "mujoco":
        raise ValueError("Only MuJoCo rendering is allowed")
    hal = make_python_hal(config)
    width, height, fps = 960, 544, 25
    hal.model.vis.global_.offwidth = width
    hal.model.vis.global_.offheight = height
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(hal.model, camera)
    camera.distance, camera.azimuth, camera.elevation = 3.1, 135, -15
    font = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20
    )
    renderer = mujoco.Renderer(hal.model, height=height, width=width)
    writer = imageio.get_writer(
        str(destination / "simulation.mp4"),
        fps=fps,
        codec="libx264",
        quality=7,
        macro_block_size=16,
        ffmpeg_params=["-movflags", "+faststart"],
    )
    try:
        with np.load(destination / "states.npz", allow_pickle=False) as states:
            for sample in range(0, len(states["time"]), 2):
                hal.data.qpos[:] = states["qpos"][sample]
                hal.data.qvel[:] = states["qvel"][sample]
                mujoco.mj_forward(hal.model, hal.data)
                camera.lookat[:] = (hal.data.qpos[0], hal.data.qpos[1], 0.65)
                renderer.update_scene(hal.data, camera=camera)
                image = Image.fromarray(renderer.render())
                drawing = ImageDraw.Draw(image)
                drawing.rectangle((0, 0, width, 83), fill=(15, 23, 42))
                drawing.text(
                    (12, 8),
                    f"{summary['model'].upper()} hour 1 | {summary['clip']}",
                    font=font,
                    fill="white",
                )
                drawing.text(
                    (12, 35),
                    f"t={states['time'][sample]:.2f}s  "
                    f"FSM={states['fsm'][sample]}  "
                    f"height={states['height'][sample]:.3f}m  "
                    f"tilt={np.rad2deg(states['tilt'][sample]):.1f}deg",
                    font=font,
                    fill="white",
                )
                drawing.text(
                    (12, 60),
                    "Native HoloDeploy / MuJoCo - not a real-robot result",
                    font=font,
                    fill=(190, 200, 220),
                )
                drawing.rectangle(
                    (0, height - 36, width, height), fill=(15, 23, 42)
                )
                if summary["sequence_completed_without_fall"]:
                    verdict = "NO FALL / FULL ACTIVE COVERAGE - inspect RMSE"
                elif summary["tracking_completed_without_fall"]:
                    verdict = "TRACKING NO FALL; POST-CLIP RECOVERY FELL"
                else:
                    verdict = "TRACKING FELL / INCOMPLETE - see report"
                drawing.text(
                    (12, height - 30),
                    verdict,
                    font=font,
                    fill=(130, 230, 160)
                    if summary["sequence_completed_without_fall"]
                    else (255, 140, 140),
                )
                writer.append_data(np.asarray(image))
    finally:
        writer.close()
        renderer.close()
        hal.stop()


def gallery(output: Path, reports: list[dict]):
    cards = []
    for report in reports:
        relative = f"{report['model']}/{Path(report['clip']).stem}"
        if report["sequence_completed_without_fall"]:
            verdict = "跟踪及退出均未倒地（不等于跟踪精度验收）"
        elif report["tracking_completed_without_fall"]:
            verdict = "跟踪阶段未倒地；结束回站后倒地"
        else:
            verdict = "跟踪阶段倒地或未完整执行"
        cards.append(
            f"<section><h2>{html.escape(report['model'])} · "
            f"{html.escape(report['clip'])}</h2><p>{verdict}；"
            f"ACTIVE 覆盖 {report['active_coverage']:.1%}；"
            f"关节 RMSE：{report['joint_rmse_active_rad']} rad</p>"
            '<video controls preload="metadata" '
            f'src="{html.escape(relative)}/simulation.mp4"></video><p>'
            f'<a href="{html.escape(relative)}/summary.json">'
            "指标与状态切换</a></p></section>"
        )
    document = (
        '<!doctype html><html lang="zh"><meta charset="utf-8">'
        "<title>SuperMimic 首小时仿真</title><style>"
        "body{background:#101827;color:#e2e8f0;"
        "font:16px system-ui;margin:24px}main{display:grid;"
        "grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:20px}"
        "section{background:#1e293b;padding:16px;border-radius:10px}"
        "video{width:100%}h2{font-size:18px}a{color:#93c5fd}</style>"
        "<h1>SuperMimic 首小时：原生 HoloDeploy / MuJoCo</h1>"
        "<p>MLP 与 Transformer 独立接口；先通过逐帧数值检查。"
        "视频包含失败，不代表真机验收。现有 v2.0 结果未覆盖。"
        "50 Hz 控制 / 25 fps 视频；包含站姿准备、力矩交接和退出观察。"
        "倒地判据：根高度低于 0.45 m 或倾角超过 45°；"
        "ACTIVE 覆盖率不等于跟踪精度。</p><main>"
        + "".join(cards)
        + "</main></html>"
    )
    (output / "index.html").write_text(document)
    (output / "summary.json").write_text(
        json.dumps(reports, indent=2, default=str) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path.home() / "holodeploy_data/test_supermimic_holomotion",
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=Path.home() / "holodeploy_data/supermimic_hour1",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--kind", choices=("mlp", "transformer", "both"), default="both"
    )
    parser.add_argument("--clip", action="append")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--hold-after", type=float)
    parser.add_argument("--tail", type=float, default=12.0)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.tail) or args.tail < 10:
        parser.error("--tail must be finite and at least 10 seconds")
    if args.hold_after is not None and (
        not np.isfinite(args.hold_after)
        or args.hold_after <= 0
        or abs(args.hold_after * 50 - round(args.hold_after * 50)) > 1e-6
    ):
        parser.error("--hold-after must be positive and on the 50 Hz grid")
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path.insert(0, str(args.artifacts.resolve() / "bindings"))
    from holodeploy.rs import extension_staleness

    if extension_staleness():
        raise RuntimeError(extension_staleness())
    output = (args.output or args.data / "supermimic_hour1_hold_v2").resolve()
    output.mkdir(parents=True, exist_ok=True)
    clips = sorted(args.data.glob("*.npz"))
    if args.clip:
        clips = [
            clip
            for clip in clips
            if clip.name in args.clip or clip.stem in args.clip
        ]
    if not clips:
        raise ValueError("No matching input NPZ clips")
    for kind in (
        ("mlp", "transformer") if args.kind == "both" else (args.kind,)
    ):
        for clip in clips:
            destination = output / kind / clip.stem
            if args.resume and (destination / "summary.json").is_file():
                summary = json.loads(
                    (destination / "summary.json").read_text()
                )
                artifact = args.artifacts.resolve() / kind
                manifest = json.loads((artifact / "manifest.json").read_text())
                prepared = artifact / "clips" / clip.name
                if (
                    summary.get("model_sha256")
                    != checksum(artifact / "policy.onnx")
                    or summary.get("model_sha256") != manifest["model_sha256"]
                    or summary.get("source_sha256") != checksum(clip)
                    or summary.get("prepared_sha256") != checksum(prepared)
                    or "sequence_completed_without_fall" not in summary
                    or summary.get("exit_contract")
                    != ("stand_ramp_v1 / prepare 3s / torque continuity")
                    or summary.get("hold_after_s") != args.hold_after
                    or summary.get("exit_observation_s") != args.tail
                ):
                    raise ValueError(
                        "Stale simulation result; use a new --output: "
                        f"{destination}"
                    )
            else:
                summary = simulate(
                    kind,
                    clip,
                    args.artifacts.resolve() / kind,
                    destination,
                    args.hold_after,
                    args.tail,
                )
            if (
                not args.no_video
                and not (destination / "simulation.mp4").is_file()
            ):
                render(destination, summary)
            reports = [
                json.loads(path.read_text())
                for path in sorted(output.glob("*/*/summary.json"))
            ]
            gallery(output, reports)
            print(json.dumps(summary, default=str), flush=True)
    print("Gallery:", output / "index.html")


if __name__ == "__main__":
    main()
