"""MuJoCo-only validation of SuperMimic stick walking and mode transitions."""

from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml


def retime_gait(library: dict, time_scale: float) -> dict:
    if not np.isfinite(time_scale) or time_scale <= 0:
        raise ValueError("gait time scale must be finite and positive")
    result = copy.deepcopy(library)
    for clip in result["clips"]:
        clip["period_s"] *= time_scale
        clip["velocity"] = [value / time_scale for value in clip["velocity"]]
    return result


def reference_traces(output: Path) -> tuple[np.ndarray, np.ndarray]:
    windows = []
    references = []
    for path in sorted((output / "episodes").rglob("ticks_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            if "controller/walk_window" not in data:
                continue
            window = data["controller/walk_window"]
            reference = data["controller/stand_reference"]
            valid = np.isfinite(window).all(axis=1) & np.isfinite(
                reference
            ).all(axis=1)
            windows.extend(window[valid].reshape(-1, 22, 36))
            references.extend(reference[valid])
    return np.asarray(windows), np.asarray(references)


def simulate(
    artifact: Path,
    output: Path,
    velocity: list[float],
    switching: bool,
    gait_time_scale: float = 1.0,
    shared_joystick: bool = False,
) -> dict:
    if not np.isfinite(gait_time_scale) or gait_time_scale <= 0:
        raise ValueError("gait time scale must be finite and positive")
    from holodeploy.rs import load_profile

    manifest = json.loads((artifact / "manifest.json").read_text())
    kind = manifest["kind"].removeprefix("supermimic_")
    if kind not in {"mlp", "transformer"}:
        raise ValueError(f"Unsupported model kind: {kind}")
    model = artifact / "policy.onnx"
    if (
        hashlib.sha256(model.read_bytes()).hexdigest()
        != manifest["model_sha256"]
    ):
        raise ValueError("Model checksum mismatch")
    root = Path(__file__).resolve().parents[1]
    config = load_profile(
        str(root / f"configs/profiles/sim_supermimic_{kind}_walk.yaml")
    )
    if config["hal"]["kind"] != "mujoco":
        raise ValueError("Only MuJoCo is permitted; no real-robot HAL")
    clip = artifact / "clips/arm_wave.npz"
    config["controller"].update(
        model=str(model),
        manifest=str(artifact / "manifest.json"),
        providers="cpu",
        telemetry_stand_reference=True,
    )
    if shared_joystick:
        walking = load_profile(
            str(root / "configs/controllers/joystick_transformer.yaml")
        )
        walking.update(providers="cpu", telemetry_stand_reference=True)
        config["controller"]["joystick"] = walking
    config["sources"]["clip"].update(
        clip=str(clip),
        sha256=hashlib.sha256(clip.read_bytes()).hexdigest(),
    )
    return simulate_config(
        config,
        output,
        velocity,
        switching,
        gait_time_scale,
        {"artifact": str(artifact), "model_sha256": manifest["model_sha256"]},
    )


def simulate_config(
    config: dict,
    output: Path,
    velocity: list[float],
    switching: bool,
    gait_time_scale: float = 1.0,
    metadata: dict | None = None,
) -> dict:
    from holodeploy.core.config import resolve_path
    from holodeploy.rs import build_system

    if config["hal"]["kind"] != "mujoco":
        raise ValueError("Only MuJoCo is permitted; no real-robot HAL")
    if not np.isfinite(velocity).all():
        raise ValueError("velocity must be finite")
    if not np.isfinite(gait_time_scale) or gait_time_scale <= 0:
        raise ValueError("gait time scale must be finite and positive")
    kind = config["controller"]["kind"]
    shared_joystick = bool(config["controller"].get("joystick"))
    config["sources"]["script"] = {
        "kind": "scripted",
        "role": "human",
        "steps": [
            {"t": 0.2, "events": ["standup"]},
            {"t": 3.5, "events": ["stand"]},
            {"t": 5.0, "velocity": velocity},
            {"t": 9.0, "velocity": [0.0, 0.0, 0.0]},
            {"t": 11.0, "events": ["hold"]},
        ],
    }
    duration = 18.0
    if switching:
        config["sources"]["script"]["steps"] = [
            {"t": 0.2, "events": ["standup"]},
            {"t": 3.5, "events": ["activate"]},
            {"t": 5.5, "events": ["stand"]},
            {"t": 7.0, "velocity": velocity},
            {"t": 11.0, "velocity": [0.0, 0.0, 0.0]},
            {"t": 13.0, "events": ["activate"]},
            {"t": 15.0, "events": ["hold"]},
        ]
        duration = 22.0
    config["announce"] = {"enabled": False}
    config["recording"] = {
        "enabled": True,
        "root": str(output / "episodes"),
        "task": f"{kind}_walk_validation",
    }
    config["sources"]["script"]["steps"][0]["events"].append("episode_start")
    output.mkdir(parents=True, exist_ok=False)
    if gait_time_scale != 1.0:
        walking_controller = config["controller"].get(
            "joystick", config["controller"]
        )
        walk = walking_controller["stand_walk"]
        library = yaml.safe_load(resolve_path(walk["library"]).read_text())
        retimed_path = output / "gait.yaml"
        retimed_path.write_text(
            yaml.safe_dump(
                retime_gait(library, gait_time_scale), sort_keys=False
            )
        )
        walk["library"] = str(retimed_path.resolve())
    (output / "profile.json").write_text(json.dumps(config, indent=2) + "\n")
    system = build_system(config)
    samples = []
    modes = []
    transitions = []
    previous_mode = None
    error = None
    final_status = {}
    try:
        for tick in range(round(duration * 50)):
            mode = system.tick()
            status = system.status()
            if status.get("stand"):
                mode = "STAND"
            position = system.hal.data.qpos.copy()
            quaternion = position[3:7]
            tilt = float(
                np.arccos(np.clip(1 - 2 * np.sum(quaternion[1:3] ** 2), -1, 1))
            )
            yaw = float(
                np.arctan2(
                    2
                    * (
                        quaternion[0] * quaternion[3]
                        + quaternion[1] * quaternion[2]
                    ),
                    1 - 2 * (quaternion[2] ** 2 + quaternion[3] ** 2),
                )
            )
            samples.append([tick / 50, *position[:3], tilt, yaw])
            modes.append(mode)
            if mode != previous_mode:
                transitions.append(
                    {
                        "time_s": tick / 50,
                        "mode": mode,
                        "fault": status.get("last_fault"),
                    }
                )
                print(transitions[-1], flush=True)
                previous_mode = mode
            final_status = status
    except Exception as exception:
        error = f"{type(exception).__name__}: {exception}"
    finally:
        system.stop()
    trace = np.asarray(samples)
    np.savez_compressed(
        output / "trace.npz",
        trace=trace,
        modes=modes,
    )
    walk_windows, walk_references = reference_traces(output)
    np.savez_compressed(
        output / "walk_trace.npz",
        windows=walk_windows,
        references=walk_references,
    )
    start, end = (7.0, 11.0) if switching else (5.0, 9.0)
    walking = trace[(trace[:, 0] >= start) & (trace[:, 0] < end)]
    displacement = (
        walking[-1, 1:3] - walking[0, 1:3] if len(walking) else np.zeros(2)
    )
    yaw_change = (
        float(np.unwrap(walking[:, 5])[-1] - np.unwrap(walking[:, 5])[0])
        if len(walking)
        else 0.0
    )
    active = trace[np.isin(modes, ["ACTIVE", "STAND"])]
    translation = np.asarray(velocity[:2])
    movement_ok = (
        bool(displacement @ translation > 0.01)
        if np.linalg.norm(translation)
        else True
    )
    if abs(velocity[2]) > 0.0:
        movement_ok = movement_ok and yaw_change * velocity[2] > 0.01
    coverage = sum(
        mode == "STAND"
        for stamp, mode in zip(trace[:, 0], modes, strict=True)
        if start <= stamp < end
    ) / ((end - start) * 50)
    tracking_reentered = not switching or any(
        row["mode"] == "ACTIVE" and 13.0 <= row["time_s"] < 13.1
        for row in transitions
    )
    passed = bool(
        error is None
        and not final_status.get("last_fault")
        and modes[-1] == "HOLD"
        and len(active)
        and active[:, 3].min() > 0.60
        and active[:, 4].max() < np.deg2rad(25)
        and movement_ok
        and coverage == 1.0
        and tracking_reentered
    )
    summary = {
        **(metadata or {}),
        "primary_kind": kind,
        "velocity": velocity,
        "switching": switching,
        "gait_time_scale": gait_time_scale,
        "shared_joystick": shared_joystick,
        "passed": passed,
        "min_active_height_m": float(active[:, 3].min())
        if len(active)
        else None,
        "max_active_tilt_deg": float(np.rad2deg(active[:, 4].max()))
        if len(active)
        else None,
        "walking_displacement_xy_m": displacement.tolist(),
        "walking_yaw_change_rad": yaw_change,
        "walking_coverage": coverage,
        "transitions": transitions,
        "error": error,
        "final_status": final_status,
        "validation": "MuJoCo only; not a real-robot acceptance result",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: value
                for key, value in summary.items()
                if key != "final_status"
            },
            indent=2,
        )
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--artifact", type=Path)
    selection.add_argument("--profile", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--velocity", type=float, nargs=3, default=[0.2, 0.0, 0.0]
    )
    parser.add_argument("--switching", action="store_true")
    parser.add_argument("--shared-joystick", action="store_true")
    parser.add_argument(
        "--gait-time-scale",
        type=float,
        default=1.0,
        help="MuJoCo only; >1 slows cadence while preserving library stride",
    )
    arguments = parser.parse_args()
    if not np.isfinite(arguments.velocity).all():
        parser.error("velocity must be finite")
    if (
        not np.isfinite(arguments.gait_time_scale)
        or arguments.gait_time_scale <= 0
    ):
        parser.error("gait time scale must be finite and positive")
    if arguments.profile:
        from holodeploy.rs import load_profile

        if not arguments.shared_joystick:
            parser.error("--profile requires --shared-joystick")
        config = load_profile(str(arguments.profile.resolve()))
        if config["hal"]["kind"] != "mujoco":
            parser.error("Only MuJoCo is permitted; no real-robot HAL")
        config["controller"].update(
            providers="cpu", require_pinned_sha256=True
        )
        root = Path(__file__).resolve().parents[1]
        walking = load_profile(
            str(root / "configs/controllers/joystick_transformer.yaml")
        )
        walking.update(providers="cpu", telemetry_stand_reference=True)
        config["controller"]["joystick"] = walking
        result = simulate_config(
            config,
            arguments.output.resolve(),
            arguments.velocity,
            arguments.switching,
            arguments.gait_time_scale,
            {
                "profile": str(arguments.profile.resolve()),
                "model_sha256": config["controller"].get("sha256"),
            },
        )
    else:
        result = simulate(
            arguments.artifact.resolve(),
            arguments.output.resolve(),
            arguments.velocity,
            arguments.switching,
            arguments.gait_time_scale,
            arguments.shared_joystick,
        )
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
