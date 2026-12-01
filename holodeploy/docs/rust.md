English | [简体中文](rust.zh-CN.md)

# Rust runtime

The Rust workspace is the deployment runtime for HoloMotion body control.
Current robot entrypoints select v2 `holomotion_link`; the v1.4.1
`holomotion_motion` implementation remains available for reference and simulation.
The Python control loop is a frozen reference, not an alternative v2 deployment
backend. MuJoCo uses `hd-py` to run Rust control with a Python simulator HAL.

Paths below are relative to `holodeploy`.

## Retained workspace

The authoritative member list is [rust/Cargo.toml](../rust/Cargo.toml).

| Crate | Responsibility |
| --- | --- |
| `hd-core` | Robot/configuration types, action contracts and generic math |
| `hd-adapters` | Explicit representation adapters and model-specific reference handling |
| `hd-infer` | ONNX Runtime loading and inference provider handling |
| `hd-controllers` | Hold, generic ONNX tracker, HoloMotion v1.4.1 and v2 controllers |
| `hd-guard` | Robot FSM, safety, activation gates and guard/policy IPC; no model inference |
| `hd-runtime` | Source arbitration, control loop and policy/guard coordination |
| `hd-io` | Operator XR, remote/keyboard input, reference transport, state recorder and HTTP status |
| `hd-protocol` | Shared wire schemas and codecs |
| `hd-hal-unitree` | Unitree SDK2 DDS HAL, writer watchdog and remote emergency stop |
| `hd-app` | Configuration composition and `holodeploy-rs` CLI |
| `hd-py` | `holodeploy_rs` Python extension used for simulation |
| `hd-retarget` | Rust HoloRetarget solver |
| `hd-retarget-sidecar` | `holodeploy-retarget-rs` reference producer |

## Build

Use the [workstation setup](quickstart.en.md) to select the local Makefile and `.venv`.
The default build needs Rust/Cargo, a C/C++ toolchain, the Unitree SDK2 checkout
or install prefix, and the repository's Operator XR source dependency.

```bash
make rust-build
make rust-py
```

`rust-build` builds binaries from `hd-app`, `hd-guard`, `hd-retarget-sidecar` and
`hd-hal-unitree` in release mode with `--locked`. `rust-py` rebuilds the extension
and checks its source freshness; it is required for MuJoCo, not for running a
native policy binary. Do not substitute an old installed binary for a rebuilt
one when validating source changes.

`hd-app` defaults to `unitree,xr,onnx,holomotion`. For a deliberately smaller
build, from `rust/`:

```bash
cargo build -p hd-app --no-default-features
cargo build -p hd-app --no-default-features --features holomotion
```

The first build excludes ONNX, XR and Unitree support; the second adds HoloMotion
inference but not XR or Unitree. These do not produce a complete robot payload.

| Variable | Meaning |
| --- | --- |
| `UNITREE_SDK2_ROOT` | SDK checkout/install prefix for `hd-hal-unitree`; otherwise `rust/third_party/unitree_sdk2` |
| `ORT_DYLIB_PATH` | ONNX Runtime shared library; otherwise the local `.venv` wheel, then the system loader |
| `HOLODEPLOY_TRT_CACHE` | TensorRT cache directory; default `~/.cache/holodeploy/trt` |
| `HOLODEPLOY_RS_BIN` | Native CLI selected by the Python wrapper |
| `HOLODEPLOY_ROOT` | Root used to resolve deployment assets/configuration |

Target inference libraries and caches must match the model, architecture and
runtime. CPU is valid for workstation simulation; current real-robot profiles
require their configured GPU provider and disallow CPU fallback.

## CLI and no-action checks

The CLI is declared in `rust/crates/hd-app/src/main.rs`.

| Command | Purpose |
| --- | --- |
| `config PROFILE` | Resolve and print configuration |
| `profile-info PROFILE` | Inspect HAL/actuation and profile identity |
| `plan PROFILE --format json` | Resolve deployment declarations without starting services |
| `validate PROFILE` | Validate profile composition |
| `model-check CONFIG --robot ROBOT --print-sha` | Load/check models and report identity/inference results |
| `preflight PROFILE` | Check profile readiness without actuating the robot |
| `episodes ROOT` | List runtime state episodes |
| `run PROFILE` | Run the selected runtime; a real profile requires explicit authorization |

For example, after preparing the v2 model and clip:

```bash
rust/target/release/holodeploy-rs validate configs/profiles/sim_holomotion_v2.yaml
rust/target/release/holodeploy-rs model-check configs/controllers/holomotion_v2.yaml --robot robots/unitree_g1.yaml --print-sha
rust/target/release/holodeploy-rs preflight configs/profiles/sim_holomotion_v2.yaml
```

Pass the no-payload robot explicitly to `model-check`; do not rely on historical
CLI defaults. `plan`/`validate` do not prove that model files, GPU libraries,
reference input or hardware are ready. Native `run` is not the direct MuJoCo
entrypoint: use `holodeploy run --backend rust` with a MuJoCo profile and rebuilt
`hd-py`, as in [quickstart](quickstart.en.md).

## Guard and policy

Real-robot profiles use `guard.mode: process`. The guard owns LowCmd and the
hardware-facing watchdog; the policy process owns HoloMotion inference, reference
sources and state recording. Policy commands pass through the guard's IPC,
activation epoch and safety checks before reaching the HAL. Simulation uses the
same guard abstraction in embedded mode.

Startup must retain interactive START, `--confirm-real`, pinned model hashes,
static preflight before authorized control release, full DDS preflight afterward,
reference readiness, and guard-before-policy ordering. See
[Orin body runtime](controller/holomotion_orchestration.md) rather than assembling
a real-robot launch from individual binary examples.

Do not weaken heartbeat/command timeouts, the HAL watchdog, emergency stop or
activation gates. A normal v2 HOLD uses the configured bounded STAND preparation;
faults, emergency stop and damping retain their immediate protection paths.
See [architecture](../claw/architecture/details.md) and
[v2 deployment](controller/holomotion_v2_deploy.en.md).

## Status, recording and validation

Runtime episodes use `meta.json`, `ticks_*.npz` and `events.jsonl`
(`holodeploy.episode/2`). The implementations are `hd-io/src/recorder.rs` and
`python/holodeploy/collection/recorder.py`. HTTP status and source/controller
telemetry are diagnostic interfaces, not a replacement for physical observation.
`make record` on Orin records body state.

For a code change, choose tests matching the affected layer. `make rust-test`
runs workspace tests and clippy (clippy excludes `hd-py`); `make test` runs Python
tests. Some tests require models, a built extension or platform dependencies.
Do not build or launch robot software merely to validate Markdown edits.

Orin JP5 cross-build, image and payload instructions are in the
[from-scratch guide](controller/holomotion_v2_deploy_from_scratch.en.md).
Historical platform timings are not benchmarks of the current revision.
Configuration checks, software tests, simulation and user-confirmed robot results
must be reported separately.
