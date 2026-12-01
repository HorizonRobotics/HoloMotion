# HoloMotion body runtime architecture

English | [简体中文](details.zh-CN.md)

This describes the retained HoloMotion implementation in `holodeploy`. Operational limits are defined by
[the v2 deployment guide](../../docs/controller/holomotion_v2_deploy.en.md).

## Composition and references

`hd-app` resolves configuration and constructs the controller, sources, guard
connection and I/O. `validate` checks composition; `plan` describes the deployment
graph. Neither proves artifact availability, provider readiness or physical safety.
Explicit adapters and action contracts prevent silent padding or reinterpretation
of an incompatible reference.

The default controller is `holomotion_link` (v2). `holomotion_motion` (v1.4.1),
`hold` and `onnx_tracker` remain in the factory. The shipped v2 path uses:

```text
motion NPZ -> holomotion_clip -----------+
Operator XR -> HoloRetarget -> qpos ZMQ --+-> 13-row reference window
                                             -> HoloMotion inference
                                             -> guard-filtered joint command
```

Reference arrays use robot joint order and wxyz root quaternions. File and XR
wire formats may use xyzw; conversion belongs to their loader/adapter, not an
implicit change to controller conventions. Shape, finiteness, frame identity,
sampling and readiness checks are part of the boundary.

For v2, the 1378-dimensional observation uses the checked-in training-FK export
and motion-entry yaw alignment. v1.4.1 builds a different 604-dimensional
observation. Model metadata, weights and recurrent-state layouts must match the
selected controller. See [v1.4.1](../../docs/controller/holomotion_v141.md) and
[v2](../../docs/controller/holomotion_v2_deploy.en.md).

## Runtime ownership and supported paths

| Layer | Responsibility |
| --- | --- |
| Policy (`holodeploy-rs`) | Sources, arbitration, reference handling, model inference, state recording and status |
| Guard (`holodeploy-guard`) | Robot FSM, activation epoch, readiness gate, safety filtering and HAL ownership |
| Unitree HAL | LowState reception, LowCmd writer, transport watchdog and remote emergency stop |
| HoloRetarget sidecar | Convert XR skeleton input into the timed reference stream |
| Python / `hd-py` | MuJoCo HAL and Rust bindings for simulation; not a replacement deployment policy loop |

Real-robot profiles require `guard.mode: process`; the policy process does not
write LowCmd directly. The guard has no model-inference dependency. Embedded
simulation uses the same `GuardCore` through `GuardPort`.

The Python controller loop remains a frozen reference for supported null/MuJoCo
cases. It does not implement the HoloMotion v1.4.1/v2 controller registry. Use
`holodeploy run --backend rust` and a rebuilt extension for HoloMotion MuJoCo.

## Guard IPC and failure boundaries

The guard and policy exchange framed messages over a Unix-domain socket.
A state message includes sequence/time, FSM state and activation epoch. The
policy reply carries the matching identity, readiness/events and optional joint
command; replies also provide the policy heartbeat. Commands from the wrong
epoch or an unhealthy policy must not become hardware targets.

The guard checks stale/invalid robot state, tilt and joint speed and filters
command finiteness, joint limits and gains. Independent timeout layers cover:

- Policy connection and heartbeat loss.
- Missing or stale accepted policy commands.
- HAL writer command freshness if the control thread stalls.
- Remote emergency stop at the hardware-facing writer.

Policy-loss handling distinguishes ACTIVE from standing states: ACTIVE must
enter the configured protection path; STANDUP/HOLD can retain the standing
command while latching the failure and blocking activation. No historical
measured latency is a guarantee for the current hardware. If the guard process
itself dies, motor-board behavior still requires physical validation.

Keep all timeouts, watchdogs, activation gates and remote stop paths intact.
Do not change safety limits to make a model or a documentation example pass.

## v2 STAND and HOLD

STAND is a policy reference mode, not a stopped policy. A normal HOLD request in
the current v2 profiles uses `runtime.hold_prepare_s: 3.0`, then hands control to
the guard with `guard.hold_torque_continuity: true`. Guard transition timing and
limits remain explicit in configuration.

The torque-continuity transition derives the starting target from the preceding
valid PD torque and the new standing gains, with effort and position limits
still applied. It does not modify ONNX weights or the final HOLD posture.
Emergency stop, damping, faults and watchdog paths do not wait for ordinary HOLD
preparation. Generic defaults and the v1.4.1 profiles are not silently changed to
v2 behavior. See the HOLD record.

## Startup and shutdown

The Orin session resolves the body profile, validates payload/container identity,
clock, artifacts, providers and retarget readiness. An actuating start requires
on-site authorization and START. Static preflight precedes authorized control
release; full DDS preflight follows it. Releasing built-in control can remove
physical support, so the fixture and emergency stop must already be ready.
The reference sidecar and guard/policy startup remain supervised.

Stopping uses owned-process identities, not broad process-name matches. The
operator must first make the robot safe; process teardown alone is not a safe
standing strategy. The current sequence and commands are documented in
[Orin runtime](../../docs/controller/holomotion_orchestration.md).

## Recording and compatibility limits

The remaining recorder stores runtime episodes (`holodeploy.episode/2`):
`meta.json`, chunked `ticks_*.npz` and `events.jsonl`. Rust and Python recorder code
remain in `hd-io/src/recorder.rs` and `python/holodeploy/collection/recorder.py`.
The body session's `record` mode enables state recording on activation.

The body runtime supports the documented control and reference path. The old
MCAP replay CLI deliberately fails; offline motion clips remain supported. Generic action/asset/UI schemas may still contain legacy
fields. Their presence is not a supported service and does not justify enabling
old launcher branches. Documentation cleanup does not change wire versions.

## Validation

Separate configuration checks, model checks, unit tests, simulation, no-writer
hardware checks and user-confirmed real-robot results. A clean process exit or
`last_fault=None` does not prove physical stability. Do not present historical
v1.4.1 or platform measurements as v2 deployment acceptance.

Build instructions are in [Rust runtime](../../docs/rust.md); preserved evidence
is indexed in records. This documentation update does not
claim any new software-runtime, simulation or robot validation result.
