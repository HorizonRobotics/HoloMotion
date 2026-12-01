English | [简体中文](README.md)

# HoloMotion user documentation

This directory covers installation, simulation and operation for the current body deployment. Design notes and historical records are in [claw/](../claw/CLAW.md).

## Installation and operation

| Document | Contents |
| --- | --- |
| [Quickstart](quickstart.en.md) | Workstation environment, models, no-action checks and MuJoCo simulation |
| [Rust runtime](rust.md) | Current Rust workspace, builds, CLI and guard/policy boundaries |
| [HoloMotion-2 deployment from scratch](controller/holomotion_v2_deploy_from_scratch.en.md) | Orin JP5 installation, build and synchronization |
| [HoloMotion-2 body deployment](controller/holomotion_v2_deploy.en.md) | Models, FK, state transitions, preflight and acceptance boundaries |
| [Orin body runtime](controller/holomotion_orchestration.md) | Current session entrypoints, process management, authorization and shutdown |
| [SuperMimic HEFT controller](controller/supermimic_heft.md) | Export, model checks and simulation for HoloMotion-1.5 and earlier HEFT policies |
| [SuperMimic original baselines](controller/supermimic_hour1.en.md) | MLP/Transformer export, offline and live-reference interfaces and validation boundaries |
| [HoloMotion-1 (release 1.4.1) controller](controller/holomotion_v141.md) | Retained no-payload controller interface and reference simulation; HoloMotion-2 remains the default deployment |

## Teleoperation

| Document | Contents |
| --- | --- |
| [Operator XR](teleop/operator_xr.md) | Headset input, state and interface |
| [HoloMotion VR](teleop/holomotion_vr_teleop.md) | Body references, interaction and HoloMotion modes |
| [HoloRetarget sidecar](teleop/holoretarget_sidecar.md) | Reference-motion production and retargeting |

Legacy or compatibility interfaces in teleoperation do not imply that the corresponding services are enabled by the current HoloMotion-2 entrypoint. The body deployment guide and actual session profile define the supported operating scope.

## Boundaries

- Robot deployment uses [Makefile.operator-holomotion-g1](../ops/makefiles/Makefile.operator-holomotion-g1); the workstation uses [Makefile.workspace](../ops/makefiles/Makefile.workspace). See the [Makefile guide](../ops/makefiles/README.md).
- `record` records runtime state.
- Offline motion uses a clip profile.

[Walk and replay](controller/joystick_replay.md): R1 walks; center the sticks and press A to replay.
