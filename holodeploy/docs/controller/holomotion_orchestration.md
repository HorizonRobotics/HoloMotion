English | [简体中文](holomotion_orchestration.zh-CN.md)

# HoloMotion v2 Orin body runtime

This page describes the retained Orin JP5 launcher and its body-only process
lifecycle. It replaces the historical dual-machine collection-orchestrator
procedure. Initial installation is covered by the
[from-scratch guide](holomotion_v2_deploy_from_scratch.en.md); controller semantics
and validation limits are in the [v2 deployment guide](holomotion_v2_deploy.en.md).

## Entrypoints and ownership

Paths below are relative to `holodeploy` in the source tree, or the
active `current` payload on the robot.

```text
ops/makefiles/Makefile.operator-holomotion-g1
  -> ops/runtime/orin_jp5_session.sh
  -> ops/orin_jp5_session.py
  -> ops/runtime/holodeploy_runtime.sh body
       -> HoloRetarget sidecar
       -> holodeploy-guard: FSM, safety, Unitree HAL / LowCmd ownership
       -> holodeploy-rs: Operator XR, reference window, v2 inference, state recording
```

The deployment base (normally `~/ws/holodeploy`) contains `current` and its local
Makefile. Source-tree `Makefile.workspace` and robot-side
`Makefile.operator-holomotion-g1` are different entrypoints; do not substitute one
for the other. Both use the current body-only session implementation for Orin.

| Command in the robot deployment base | Scope |
| --- | --- |
| `make prepare` | Preparation, retarget check, read-only preflight and runtime dependency checks; no body actuation |
| `make prepare MODE=record` | Preparation for state-recording mode; still no body actuation |
| `make policy-check` | Controlled shadow/no-writer policy check with its PASSIVE gate |
| `make retarget-check` | Reference-side check; does not start body control |
| `make status` / `make version` | Inspect the owned session / deployed identity |
| `make run` | **Real-robot body VR**, requires on-site confirmation and interactive START |
| `make record` | **Real-robot body VR plus runtime state episodes**, with the same authorization |
| `make start` | Compatibility alias for `make run` |
| `make stop` | Stop the owned session after the operator makes the robot safe |

`run` and `record` are alternatives, not stacks to run concurrently. The current entrypoint starts only the services required for body control.

## Profile construction

`ops/orin_jp5_session.py` generates a body overlay based on
`configs/profiles/orin_jp5_holomotion_v2_operator.yaml`. The model is selected by
`configs/controllers/holomotion_v2.yaml` and the deployed environment. The normal
policy period is 20 ms and the output contains 29 joint targets.

The session explicitly disables external hand/collection services and video
feeds. In record mode it enables `recording.enabled` and
`runtime.auto_record_on_activate`; it does not enable the old collection graph.
Do not reintroduce old environment overrides to make removed services start.

The live path is Operator XR body input → HoloRetarget → 50 Hz `reference_qpos`
→ the motion window → v2 controller. The runtime waits for the configured sidecar
readiness and applies reference/activation gates. An unavailable or stale source
must be diagnosed, not bypassed.

## Startup gates

1. Check the payload/binary identity, required configuration and model artifacts,
   container environment, inference providers and retarget readiness.
2. Before an actuating session, the operator must confirm the exact robot, model,
   reference source, supporting fixture, control ownership and emergency stop.
   The launcher requires interactive `START`.
3. The body runtime performs `preflight --skip-dds` before control release. This
   static check cannot replace the later complete preflight.
4. Authorized `prepare-control --confirm-real` releases built-in motion control.
   **That can remove active support before policy motion starts.**
5. Complete read-only DDS preflight must then succeed, including the foreign
   LowCmd check. The supervisor starts the required reference sidecar and the
   guard/policy pair in order, with the guard ready before the policy runs.

Never run control-release or real-robot startup commands just to test a document.
Do not bypass START, `--confirm-real`, pinned model hashes, reference readiness,
watchdogs or the independent guard.

The current body deployment keeps the XR receiver, retarget sidecar, policy and guard on one host. Control periods, reference age and watchdog deadlines use monotonic time. NTP status and UTC audit results are diagnostic metadata and do not block body startup or runtime state recording. Unsynchronized UTC shifts wall-clock labels in logs; it does not change the 50 Hz policy clock.

## Stop and fault boundaries

`holodeploy-guard` owns the robot FSM and the HAL writer. `holodeploy-rs` sends
policy outputs through the guard IPC, not directly to hardware. Model failure,
IPC/heartbeat failure, stale commands and the hardware-facing watchdog remain
separate protection paths. See [runtime architecture](../../claw/architecture/details.md).

For an ordinary v2 HOLD request, the configured bounded STAND preparation runs
before the guard takes over. STAND still uses policy inference; Guard HOLD does
not. Emergency stop, damping and failures do not wait for that normal transition.

The supervisor tracks owned processes and verifies process identity before
stopping them. `stop-owned` is the lower-level body-runtime cleanup operation;
`make stop` is the session-level entry. Stopping a process is not a substitute for
putting the physical robot in a safe, supported state.

## Data and diagnosis

State episodes contain `meta.json`, `ticks_*.npz` and `events.jsonl`; they are not
camera videos. Keep runtime output, models and local
robot configuration out of source control.

When startup fails, locate the first failing gate: payload/container identity,
model/provider, retarget/reference, control ownership, preflight, then
runtime readiness. Use `make status` and the owned session logs. Do not repeatedly
restart a failing controller or use historical machine-specific IPs and paths.

Offline motion uses the v2 clip profiles in the [deployment guide](holomotion_v2_deploy.en.md).
The old MCAP `holodeploy replay` entrypoint deliberately fails. Historical fields
or branches left in launcher code are not supported deployment procedures.
