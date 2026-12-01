"""Validate live SuperMimic in paced MuJoCo with loopback-only input."""

from __future__ import annotations
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

CONTROL_HZ = 50
ACTIVATE_S = 3.5
REFERENCE_DELAY_S = 0.4


def trajectory_metrics(arrays, clip_duration, runtime_error, final_fsm):
    start = ACTIVATE_S + REFERENCE_DELAY_S
    tracking = (arrays["time"] >= start) & (
        arrays["time"] < start + clip_duration
    )
    active = tracking & (arrays["fsm"] == "ACTIVE")
    fallen = (arrays["height"] < 0.45) | (arrays["tilt"] > np.pi / 4)
    after_activation = arrays["time"] >= ACTIVATE_S
    coverage = float(active.sum() / max(1, round(clip_duration * CONTROL_HZ)))
    tracking_ok = (
        coverage >= 0.99
        and not bool((tracking & fallen).any())
        and runtime_error is None
    )
    sequence_ok = (
        tracking_ok
        and not bool((after_activation & fallen).any())
        and final_fsm == "HOLD"
    )
    return {
        "active_coverage": coverage,
        "fell_during_tracking": bool((tracking & fallen).any()),
        "fell_after_activation": bool((after_activation & fallen).any()),
        "joint_rmse_active_rad": float(
            np.sqrt(np.mean(arrays["joint_error"][active] ** 2))
        )
        if active.any()
        else None,
        "tracking_completed_without_fall": tracking_ok,
        "sequence_completed_without_fall": sequence_ok,
        "passed": sequence_ok,
    }


def simulate(
    kind: str,
    clip: Path,
    artifact: Path,
    destination: Path,
    tail: float = 12.0,
):
    import zmq
    from holodeploy.rs import build_system, extension_staleness, load_profile
    from holomotion_zmq_publish import load_clip, message
    from simulate_supermimic import checksum

    if extension_staleness():
        raise RuntimeError(extension_staleness())
    if not np.isfinite(tail) or tail < 7.0:
        raise ValueError(
            "tail must be >= 7 s to observe reference loss, "
            "STAND preparation and guard STANDUP -> HOLD"
        )
    root = Path(__file__).resolve().parents[1]
    model_root = artifact / kind
    manifest = json.loads((model_root / "manifest.json").read_text())
    prepared = json.loads(
        (model_root / "clips" / clip.with_suffix(".json").name).read_text()
    )
    if checksum(clip) != prepared["source_sha256"]:
        raise ValueError(f"Original clip changed: {clip}")
    for name in ("export_parity.json", "native_parity.json"):
        report = json.loads((model_root / "verification" / name).read_text())
        covered = {
            Path(item["clip"]).stem
            for item in report["clips"]
            if item["passed"]
        }
        if (
            not report.get("passed")
            or report.get("model_sha256") != manifest["model_sha256"]
            or clip.stem not in covered
        ):
            raise ValueError(f"Matching model parity required: {name}")
    qpos, fps = load_clip(clip)
    if fps != CONTROL_HZ or len(qpos) < 2 or not np.isfinite(qpos).all():
        raise ValueError(
            "Expected finite 50 Hz reference with at least two frames"
        )
    if not np.allclose(np.linalg.norm(qpos[:, 3:7], axis=1), 1.0, atol=1e-3):
        raise ValueError("Reference quaternions must be normalized")
    config = load_profile(
        str(root / f"configs/profiles/sim_supermimic_{kind}_live.yaml")
    )
    if config["hal"]["kind"] != "mujoco":
        raise ValueError("Only MuJoCo is permitted; no hardware or DDS")
    config["controller"].update(
        model=str(model_root / "policy.onnx"),
        manifest=str(model_root / "manifest.json"),
        sha256=manifest["model_sha256"],
        providers="cpu",
    )
    destination.mkdir(parents=True, exist_ok=False)
    config["recording"] = {
        "enabled": True,
        "root": str(destination / "episodes"),
        "task": f"{kind}_{clip.stem}",
    }
    clip_duration = len(qpos) / CONTROL_HZ
    publish_end = ACTIVATE_S + clip_duration + REFERENCE_DELAY_S
    duration = publish_end + tail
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
    runtime_error = None
    final_fsm = None
    system = None
    context = zmq.Context()
    publisher = context.socket(zmq.PUB)
    publisher.setsockopt(zmq.LINGER, 0)
    publisher.bind("tcp://127.0.0.1:*")
    config["sources"]["live"]["endpoint"] = publisher.getsockopt_string(
        zmq.LAST_ENDPOINT
    )
    (destination / "profile.json").write_text(
        json.dumps(config, indent=2) + "\n"
    )
    try:
        system = build_system(config)
        started = time.monotonic()
        for tick in range(round(duration * CONTROL_HZ)):
            stamp = tick / CONTROL_HZ
            time.sleep(max(0.0, started + stamp - time.monotonic()))
            if stamp < publish_end:
                published_index = min(
                    max(round((stamp - ACTIVATE_S) * CONTROL_HZ), 0),
                    len(qpos) - 1,
                )
                publisher.send(
                    message(
                        qpos[published_index],
                        tick,
                        CONTROL_HZ,
                        b"reference_qpos",
                    )
                )
            mode = system.tick()
            status = system.status()
            if status.get("stand"):
                mode = "STAND"
            quaternion = system.hal.data.qpos[3:7]
            reference_index = min(
                max(
                    round(
                        (stamp - ACTIVATE_S - REFERENCE_DELAY_S) * CONTROL_HZ
                    ),
                    0,
                ),
                len(qpos) - 1,
            )
            state = system.hal.read_state()
            samples["time"].append(stamp)
            samples["qpos"].append(system.hal.data.qpos.copy())
            samples["qvel"].append(system.hal.data.qvel.copy())
            samples["fsm"].append(mode)
            samples["height"].append(float(system.hal.data.qpos[2]))
            samples["tilt"].append(
                float(
                    np.arccos(
                        np.clip(1 - 2 * np.sum(quaternion[1:3] ** 2), -1, 1)
                    )
                )
            )
            samples["joint_error"].append(
                float(
                    np.sqrt(
                        np.mean((state.q - qpos[reference_index, 7:]) ** 2)
                    )
                )
            )
            if mode != final_fsm:
                transitions.append(
                    {
                        "time_s": stamp,
                        "fsm": mode,
                        "fault": status.get("last_fault"),
                    }
                )
                print(kind, clip.name, transitions[-1], flush=True)
            final_fsm = mode
    except Exception as error:
        runtime_error = f"{type(error).__name__}: {error}"
    finally:
        try:
            if system is not None:
                system.stop()
        finally:
            publisher.close()
            context.term()
    arrays = {name: np.asarray(values) for name, values in samples.items()}
    np.savez_compressed(destination / "states.npz", **arrays)
    summary = {
        "model": kind,
        "clip": str(clip),
        "clip_sha256": checksum(clip),
        "model_sha256": manifest["model_sha256"],
        "clip_duration_s": clip_duration,
        "reference_delay_s": REFERENCE_DELAY_S,
        "runtime_error": runtime_error,
        "final_fsm": final_fsm,
        "transitions": transitions,
        **trajectory_metrics(arrays, clip_duration, runtime_error, final_fsm),
    }
    (destination / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kind", choices=("mlp", "transformer"), required=True
    )
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tail", type=float, default=12.0)
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    clip = args.clip.expanduser().resolve(strict=True)
    summary = simulate(
        args.kind,
        clip,
        args.artifacts.expanduser().resolve(),
        args.output.expanduser().resolve() / args.kind / clip.stem,
        args.tail,
    )
    raise SystemExit(0 if summary["passed"] else 1)


if __name__ == "__main__":
    main()
