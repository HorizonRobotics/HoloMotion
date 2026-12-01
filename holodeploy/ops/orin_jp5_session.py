#!/usr/bin/env python3
"""Body-only Orin JP5 preparation and explicitly authorized controller start."""

from __future__ import annotations

import ctypes
import grp
import json
import os
import pwd
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path("/workspace")
BASE = Path("/holodeploy")
SITE = BASE / "site"
BINS = ("holodeploy-rs", "holodeploy-guard", "holodeploy-retarget-rs", "holodeploy-voice")
ACTIONS = (
    "prepare",
    "run",
    "record",
    "start",
    "policy-check",
    "retarget-check",
    "retarget-bench",
    "retarget-compare",
)


def call(args, **kwargs):
    return subprocess.run([str(arg) for arg in args], check=True, **kwargs)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n")
    temp.replace(path)


def recording_operator():
    try:
        value = (yaml.safe_load((BASE / "operator.yaml").read_text()) or {}).get("operator", "")
    except (OSError, ValueError, AttributeError):
        value = ""
    return {"operator": value.strip()} if isinstance(value, str) and value.strip() else {}


def blueprint_enabled():
    value = os.environ.get("HOLODEPLOY_OPERATOR_BLUEPRINT", "on").strip().lower()
    if value not in ("on", "off", "true", "false", "1", "0"):
        raise ValueError("HOLODEPLOY_OPERATOR_BLUEPRINT must be on|off (or true|false|1|0)")
    return value in ("on", "true", "1")


def operator_source_overrides(profile):
    from holodeploy.core.config import load_yaml

    operator = {
        "blueprint": {"enabled": blueprint_enabled(), "collection": "off"},
        "session": {"video_feeds": []},
    }
    sources = load_yaml(profile).get("sources", {})
    if "operator" in sources.get("live", {}):
        return {"live": {"operator": operator}}
    if "operator" in sources:
        return {"operator": operator}
    return {}


def deployment_plan(profile, env):
    return json.loads(
        call(
            [ROOT / "bin/holodeploy-rs", "plan", profile], env=env, capture_output=True, text=True
        ).stdout
    )


def materialize(mode="run"):
    if mode not in ("run", "record"):
        raise ValueError("mode must be run or record")
    if os.environ.get("HOLODEPLOY_BRAIN", "").strip():
        raise ValueError(
            "Brain/calibration/MCAP replay services were removed; use body VR or a clip profile"
        )
    for name in ("HOLODEPLOY_HAND", "HOLODEPLOY_COLLECT"):
        if os.environ.get(name, "off") not in ("auto", "off"):
            raise ValueError(f"{name}: external hand/camera collection services were removed")
    env = dict(os.environ)
    env.update(
        HOLODEPLOY_ENV_PRELOADED="true",
        HOLODEPLOY_UNIFIED_MODE="run",  # v2 body-only: "record" forces the removed collector; recording.enabled below still records episodes
        HOLODEPLOY_COLLECT="off",
        HOLODEPLOY_HAND="off",
        HOLODEPLOY_HAND_ARM="false",
        HOLODEPLOY_RETARGET="auto",
        HOLODEPLOY_RETARGET_READY_TIMEOUT_S="900",
        HOLODEPLOY_BODY_PROFILE=str(SITE / "body.json"),
        HOLODEPLOY_DRYRUN_PROFILE=str(
            ROOT
            / os.environ.get(
                "HOLODEPLOY_OPERATOR_SHADOW_PROFILE",
                "configs/profiles/real_g1_holomotion_v2_operator_shadow.yaml",
            )
        ),
    )
    recording = mode == "record"
    profile = ROOT / os.environ.get(
        "HOLODEPLOY_OPERATOR_PROFILE",
        "configs/profiles/orin_jp5_holomotion_v2_operator.yaml",
    )
    write(
        SITE / "body.json",
        {
            "defaults": [str(profile)],
            "runtime": {"auto_record_on_activate": recording},
            "recording": {"enabled": recording, **recording_operator()},
            "sources": operator_source_overrides(profile),
        },
    )
    write(SITE / "deployment-plan.json", deployment_plan(SITE / "body.json", env))
    return env, []


def clock_diagnostics():
    """Wall-clock status is metadata; body control uses host monotonic time."""
    result = {"control_clock": "CLOCK_MONOTONIC", "utc_sync_required": False}
    try:
        ntp = subprocess.run(
            ["timedatectl", "show", "-p", "NTPSynchronized", "--value"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        result["ntp_synchronized"] = (
            ntp.stdout.strip() if ntp.returncode == 0 else "unknown"
        )
    except (OSError, subprocess.SubprocessError):
        result["ntp_synchronized"] = "unknown"
    # Keep the prior UTC audit as evidence without making its marker a body
    # startup gate. It concerns wall-clock labels, not frame age or watchdogs.
    for name in ("clock-check.json", "clock-blocked.json"):
        path = SITE / name
        if not path.exists():
            continue
        try:
            audit = json.loads(path.read_text())
            if not isinstance(audit, dict):
                raise ValueError("UTC audit must be an object")
            result["utc_audit"] = {
                key: audit[key]
                for key in ("ok", "offset_s", "checked_utc")
                if key in audit
            }
        except (OSError, ValueError, TypeError):
            result["utc_audit"] = "unreadable"
        break
    return result


def check_container_identity():
    uid, gid = os.getuid(), os.getgid()
    try:
        user = pwd.getpwuid(uid)
        group = grp.getgrgid(gid)
    except KeyError as exc:
        raise RuntimeError(
            f"container NSS identity missing for uid={uid} gid={gid}; "
            "use the updated orin_jp5_session.sh launcher"
        ) from exc
    home = BASE / "home"
    if uid == 0 or gid == 0 or user.pw_gid != gid or user.pw_dir != str(home):
        raise RuntimeError(f"container NSS identity must be non-root with home={home}: {user}")
    if os.environ.get("HOME") != str(home) or not home.is_dir() or not os.access(home, os.W_OK):
        raise RuntimeError(f"container home is missing, mismatched or unwritable: {home}")
    print(
        f"Container NSS: {user.pw_name} uid={uid} gid={gid} "
        f"group={group.gr_name} home={user.pw_dir}",
        flush=True,
    )


def preparation(mode="run"):
    env, errors = materialize(mode)
    try:
        check_container_identity()
    except RuntimeError as exc:
        errors.append(str(exc))
        return env, errors
    checksums = ROOT / "binaries.sha256"
    if (
        not checksums.is_file()
        or subprocess.run(["sha256sum", "--check", "--status", str(checksums)], cwd=ROOT).returncode
    ):
        errors.append("binary checksum manifest missing or changed: resync the cross-built payload")
    for name in BINS:
        path = ROOT / "bin" / name
        call([path, "--help"], stdout=subprocess.DEVNULL)
        result = call(["ldd", path], capture_output=True, text=True)
        if "not found" in result.stdout:
            errors.append(f"{name}: missing runtime library: {result.stdout}")
    libc = ctypes.CDLL(None)
    libc.gnu_get_libc_version.restype = ctypes.c_char_p
    print("Python", sys.version, "glibc", libc.gnu_get_libc_version().decode())
    trt = ctypes.CDLL("libnvinfer.so.8")
    if trt.getInferLibVersion() != 8502:
        errors.append("TensorRT must be 8.5.2")
    print(
        json.dumps(
            {
                "prepared": not errors,
                "errors": errors,
                "clock": clock_diagnostics(),
            },
            indent=2,
        ),
        flush=True,
    )
    return env, errors


def main():
    action = sys.argv[1] if len(sys.argv) > 1 else "prepare"
    if action not in ACTIONS:
        raise ValueError(f"unsupported body-only session action: {action}")
    if action == "start":
        action = "run"
    if action in ("policy-check", "retarget-check"):
        call(["bash", ROOT / f"ops/runtime/orin_jp5_{action.replace('-', '_')}.sh"])
    elif action == "retarget-compare":
        call(
            [
                ROOT / "ops/runtime/orin_jp5_retarget.sh",
                ROOT / "scripts/retarget_ab.py",
                "replay",
                "--npz",
                BASE / "data/retarget/stand_wave_squat_72hz.npz",
                "--config",
                ROOT / "configs/retarget/holoretarget.yaml",
                "--rust-bin",
                ROOT / "bin/holodeploy-retarget-rs",
                "--out",
                BASE / "data/retarget/rust-ab",
            ]
        )
    elif action == "retarget-bench":
        env = dict(
            os.environ,
            HOLODEPLOY_RETARGET_PROBE_REPLAY=str(BASE / "data/retarget/stand_wave_squat_72hz.npz"),
        )
        call(["bash", ROOT / "ops/runtime/orin_jp5_retarget_check.sh"], env=env)
    else:
        mode = os.environ.get("MODE", "run") if action == "prepare" else action
        env, errors = preparation(mode)
        if errors:
            return 2
        call(["bash", ROOT / "ops/runtime/orin_jp5_retarget_check.sh"], env=env)
        if action == "prepare":
            call([ROOT / "bin/holodeploy-rs", "preflight", env["HOLODEPLOY_BODY_PROFILE"]], env=env)
        call(["bash", ROOT / "ops/runtime/holodeploy_runtime.sh", "ensure"], env=env)
        if action in ("run", "record"):
            call(
                [
                    "bash",
                    ROOT / "ops/scripts/authorize.sh",
                    "Release Unitree built-in motion control (may remove active support), "
                    f"then {mode}: Orin HoloMotion v2 body only",
                ]
            )
            env.update(UNITREE_V14_ALLOW_START="true", UNITREE_V14_DRY_RUN="false")
            os.execve(
                "/bin/bash", ["bash", str(ROOT / "ops/runtime/holodeploy_runtime.sh"), "body"], env
            )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
        print(f"orin-jp5: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
