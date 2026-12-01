"""MuJoCo-only replay -> joystick -> menu selection -> replay regression."""

import argparse
import importlib.util
import json
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def simulate(artifacts, output, policies, clip):
    from holodeploy.rs import build_system, load_profile

    specification = importlib.util.spec_from_file_location(
        "session_menu", ROOT / "ops/runtime/supermimic_session.py"
    )
    helper = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(helper)
    output.mkdir(parents=True, exist_ok=False)
    catalog = helper.catalog(
        artifacts.parent,
        list(dict.fromkeys(policies)),
        clip,
        str(artifacts.parent),
    )
    catalog_path = output / "catalog.json"
    catalog_path.write_text(json.dumps(catalog, indent=2) + "\n")
    config = load_profile("profiles/sim_supermimic_transformer.yaml")
    if config["hal"]["kind"] != "mujoco":
        raise ValueError("only MuJoCo is permitted")
    config["controller"] = {
        "kind": "supermimic_session",
        "catalog": str(catalog_path),
        "initial_policy": policies[0],
        "providers": "cpu",
        "require_pinned_sha256": True,
        "joystick": load_profile("controllers/joystick_transformer.yaml"),
    }
    config["controller"]["joystick"].update(
        model=str(artifacts / "transformer/policy.onnx"),
        manifest=str(artifacts / "transformer/manifest.json"),
        providers="cpu",
    )
    steps = [{"t": 0.2, "events": ["standup"]}]
    selections = {}
    cycles = []
    start = 3.5
    for index, policy in enumerate(policies):
        entry = next(row for row in catalog["policies"] if row["id"] == policy)
        with np.load(entry["clip"]["clip"], allow_pickle=False) as motion:
            length = len(motion["ref_dof_pos"]) / 50
        if index:
            selections[round((start - 0.5) * 50)] = policy
        steps.append({"t": start, "events": ["activate"]})
        end = start + length
        steps.extend(
            [
                {"t": end + 2, "velocity": [0.15, 0.0, 0.0]},
                {"t": end + 4, "velocity": [0.0, 0.0, 0.0]},
            ]
        )
        cycles.append({"policy": policy, "start": start, "end": end})
        start = end + 7
    steps.append({"t": start, "events": ["hold"]})
    config["sources"]["script"]["steps"] = steps
    config["runtime"].update(auto_record_on_activate=True, verbose=False)
    config["recording"].update(root=str(output / "episodes"))
    samples = []
    transitions = []
    with tempfile.TemporaryDirectory(prefix="sm-sim-") as directory:
        socket_path = Path(directory) / "menu.sock"
        config["sources"]["clip"] = {
            "kind": "supermimic_session_clip",
            "catalog": str(catalog_path),
            "initial_policy": policies[0],
            "menu_socket": str(socket_path),
        }
        (output / "profile.json").write_text(
            json.dumps(config, indent=2) + "\n"
        )
        system = build_system(config)
        try:
            for tick in range(round((start + 8) * 50)):
                if tick in selections:
                    helper.request(socket_path, "select", selections[tick])
                mode = system.tick()
                status = system.status()
                if status.get("stand"):
                    mode = "STAND"
                state = helper.request(socket_path, "status")
                position = system.hal.data.qpos.copy()
                tilt = float(
                    np.arccos(
                        np.clip(1 - 2 * np.sum(position[4:6] ** 2), -1, 1)
                    )
                )
                samples.append(
                    {
                        "time": tick / 50,
                        "mode": mode,
                        "policy": state["selected_policy"],
                        "position": position[:3].tolist(),
                        "tilt": tilt,
                        "yaw": float(
                            np.arctan2(
                                2
                                * (
                                    position[3] * position[6]
                                    + position[4] * position[5]
                                ),
                                1 - 2 * (position[5] ** 2 + position[6] ** 2),
                            )
                        ),
                    }
                )
                identity = (mode, state["selected_policy"])
                if not transitions or identity != transitions[-1]["identity"]:
                    transitions.append(
                        {"time": tick / 50, "identity": identity}
                    )
                    print(transitions[-1], flush=True)
                if status.get("last_fault"):
                    raise RuntimeError(status["last_fault"])
        finally:
            system.stop()
    active = [row for row in samples if row["mode"] in ("ACTIVE", "STAND")]
    coverage = []
    for cycle in cycles:
        replay = [
            row
            for row in samples
            if cycle["start"] + 0.2 <= row["time"] < cycle["end"] - 0.1
        ]
        walking = [
            row
            for row in samples
            if cycle["end"] + 2 <= row["time"] < cycle["end"] + 4
        ]
        coverage.append(
            {
                "policy": cycle["policy"],
                "replay": bool(replay)
                and all(
                    row["mode"] == "ACTIVE"
                    and row["policy"] == cycle["policy"]
                    for row in replay
                ),
                "auto_walking": bool(walking)
                and all(row["mode"] == "STAND" for row in walking),
                "forward_m": float(
                    (
                        np.asarray(walking[-1]["position"][:2])
                        - walking[0]["position"][:2]
                    )
                    @ np.asarray(
                        [np.cos(walking[0]["yaw"]), np.sin(walking[0]["yaw"])]
                    )
                )
                if walking
                else 0.0,
            }
        )
    controlled = [row for row in samples if row["time"] >= cycles[0]["start"]]
    result = {
        "passed": bool(
            active
            and samples[-1]["mode"] == "HOLD"
            and min(row["position"][2] for row in controlled) > 0.60
            and max(row["tilt"] for row in controlled) < np.deg2rad(25)
            and all(
                row["replay"]
                and row["auto_walking"]
                and row["forward_m"] > 0.03
                for row in coverage
            )
        ),
        "min_height_m": min(row["position"][2] for row in active),
        "max_tilt_deg": float(np.rad2deg(max(row["tilt"] for row in active))),
        "final_height_m": samples[-1]["position"][2],
        "max_controlled_tilt_deg": float(
            np.rad2deg(max(row["tilt"] for row in controlled))
        ),
        "cycles": coverage,
        "transitions": transitions,
    }
    (output / "samples.json").write_text(json.dumps(samples) + "\n")
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=Path.home() / "holodeploy_data/supermimic_final",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clip", default="arm_wave.npz")
    parser.add_argument(
        "--policies", nargs="+", default=["transformer", "mlp", "transformer"]
    )
    args = parser.parse_args()
    result = simulate(
        args.artifacts.resolve(),
        args.output.resolve(),
        args.policies,
        args.clip,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
