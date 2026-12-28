# HoloMotion deployment runtime

English | [简体中文](README-zh.md)

This directory contains the HoloMotion deployment runtime for the
Unitree G1 29-DoF robot. The default path is a no-payload G1 with Orin JP5;
workstation MuJoCo uses the Rust controller through a Python simulator HAL.

## Supported models

- **HoloMotion-2:** use the [HoloMotion-2 quickstart](docs/quickstart.en.md) and [deployment guide](docs/controller/holomotion_v2_deploy.en.md).
- **HoloMotion-2.1 (Flow-BFM):** `kind: holomotion_v21_flow` (`configs/controllers/holomotion_v21.yaml`); see the [v2.1 deployment guide](docs/controller/holomotion_v21_deploy.en.md) and [model interface](../docs/v2.1/deployment.md).
- **HoloMotion-1.5:** use the [1,024-expert model export and check guide](docs/controller/holomotion_1_5_deployment.md).

## Supported workflow

- HoloMotion-2 link-policy control with explicit model identity and reference checks.
- Offline motion clips, or Operator XR → HoloRetarget → `reference_qpos` teleoperation.
- Independent guard and policy processes, activation gates, watchdogs and remote emergency stop.
- Runtime state episodes and status diagnostics.
- Retained HoloMotion-1 (release 1.4.1) no-payload controller documentation for reference and simulation, not the default robot path.


## Documentation

| Task | Start here |
| --- | --- |
| Workstation setup and simulation | [Quickstart](docs/quickstart.en.md) |
| Orin installation from scratch | [English](docs/controller/holomotion_v2_deploy_from_scratch.en.md) / [中文](docs/controller/holomotion_v2_deploy_from_scratch.md) |
| HoloMotion-2 deployment and validation boundaries | [English](docs/controller/holomotion_v2_deploy.en.md) / [中文](docs/controller/holomotion_v2_deploy.md) |
| HoloMotion-2.1 startup, model replacement and link selection | [English](docs/controller/holomotion_v21_deploy.en.md) / [中文](docs/controller/holomotion_v21_deploy.md) |
| Body process lifecycle | [Orin runtime](docs/controller/holomotion_orchestration.md) |
| Build and CLI | [Rust runtime](docs/rust.md) |
| Model files | [Models](models/README.md) |
| All user documentation | [Documentation index](docs/README.en.md) |
| Wire contracts | [Contracts](contracts/README.md) |

## Safety and validation

`make prepare` is non-actuating preparation. Robot-side `make run` starts body VR;
`make start` aliases `run`.
Actuating sessions require on-site confirmation, interactive START, the matching
model/reference, complete preflight and the independent guard. Control release
can itself remove the robot's built-in support.

The source-tree and robot-side Makefiles are different; follow the relevant guide.
Do not treat successful compilation, no-action checks or simulation as robot
acceptance. The current HoloMotion-2 and SuperMimic models have passed local software and MuJoCo
checks; target-device and physical validation remain open.

Models, local robot configuration and runtime data are not committed.
