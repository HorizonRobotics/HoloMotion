# Operator XR HoloMotion mode — holodeploy.holomotion_vr/6

English | [简体中文](holomotion_vr.zh-CN.md)

`kind: operator_xr`, `mode: holomotion` (`rust/crates/hd-io/src/operator/holo.rs`,
`state.rs::poll_holomotion`). Shared input rules follow [holodeploy.operator_xr/7](operator_xr.md).
Details and tables: [docs/teleop/holomotion_vr_teleop.md](../docs/teleop/holomotion_vr_teleop.md).

* Input: Operator SDK 1.0 snapshots / input events as in operator_xr/7 (same session,
  epoch, input-group, neutral re-arm and freshness rules).
* Skeleton out: HoloMotion numpy-over-ZMQ packet, topic `body_poses`, fields in this
  order: `body_poses` f32[24,7] (raw pos xyz + quat xyzw), `frame_seq` i64[1],
  `sample_t_ns` i64[1] (CLOCK_REALTIME estimate), `mono_ns` i64[1] (host CLOCK_MONOTONIC
  receive), `coordinate_space` u8[1] (0 godot_world, 1 openxr_stage, 2 xr_origin),
  `tracking_valid` u8[1], `grip_left`/`grip_right`/`trigger_left`/`trigger_right` f32[1],
  `controller_analog` f32[2,4]. Published from the worker thread only; heartbeats with
  `tracking_valid = 0` at `heartbeat_hz` while invalid. Analogs (all of them, valid packets
  and heartbeats) come only from a connected frame younger than `timeout_s` whose
  controller input is present; otherwise 0 (v2). Decoder: `holo::SkeletonMsg::decode`.
* Reference in: B2 `reference_qpos` format; `hd_io::holomotion_ref` stream rules.
* Output: CommandFrame with the 13-frame `joint_reference` / `root_reference` window,
  `reference_dt = 1/fps`, `extras.reference_stale = [1]` when not fresh; `velocity`
  `[vx, vy, wz]` from the sticks (`mapper.velocity`: left y forward, left x sideways,
  right x turn; `[0, 0, 0]` while both stick clicks are held; absent on an input fault),
  consumed only by the controller's stand-sub-mode walking; no locomotion, VR targets or
  hand commands. `active` = fresh or FSM ACTIVE; `engaged` = false.
* Readiness: connected, valid controller input, valid & fresh body tracking, ready and
  non-stale window.
* Left stick click switches mode on release: PASSIVE/DAMPING/ESTOP -> `standup` (guard
  standup gates apply; also clears the guard latch like the remote start), HOLD -> `activate` (readiness gate), ACTIVE -> `hold`, STANDUP -> no-op. No walking
  controller is included in this motion-only profile. All digital controls must first
  be neutral after connection/fault; existing guard activation and safety gates apply.
* Both stick clicks continuously held for **more than 0.3 s** -> `estop`, once until
  neutral re-arm. As soon as both are pressed, the pending left mode click is cancelled,
  including short chords. Fresh, progressing controller input is required; partial
  input groups or stale samples cannot carry the timer. Body tracking loss does not
  suppress an otherwise valid stop. ESTOP takes priority over mode/recording gestures.
* Right A rising edge -> `collect_toggle` (robot_stream/2 code 7): start, stop pending
  outcome, then confirm success. Right B -> `collect_failure` (code 8): confirm failure
  of a stopped episode only. No grip modifier; one-second shared button debounce.
  The collector accepts outcome confirmation at least one second after stop completes.
  These events are ignored by the runtime's own control-log recorder. An explicit
  ESTOP request exports code 9 even if the body FSM is already PASSIVE.
* Tracking / input / session / reference faults in ACTIVE freeze and request `hold`
  after `freeze_timeout_s`; they never damp.
* Blend-in (`blend_in_s`, default 1.0): window pinned to the measured robot pose outside
  ACTIVE, smoothstep ramp per window row at activation and after a freeze; 0 = frames
  unchanged.
* `info.contract_version = holodeploy.holomotion_vr/6`.
* v5 -> v6 (2026-10-17, stand-walk): frames carry the stick `velocity` (stand sub-mode
  walking, controller `stand_walk`). Gestures, wire format and event names unchanged.
* v4 -> v5 (2026-10-15, user decision: headset-only operation): the left click released in PASSIVE/DAMPING/ESTOP emits `standup` again (v3 behaviour), so preparation, activation and switching all work from the headset. STANDUP re-arms the HAL and clears the guard latch like the remote start; the guard standup gates (motor errors, battery, foreign lowcmd) are unchanged. Wire format and event names unchanged.
* v3 -> v4 (2026-10-15, safety): the headset never stands the robot up. A left click released in PASSIVE/DAMPING/ESTOP emits no event, only the notice "stand up with the remote start"; stand-up and guard latch release (HAL re-arm) stay on the Unitree remote start. Event names and wire format are unchanged (the event is just no longer emitted).
* v2 -> v3 (2026-10-13): left mode click, A start/stop/confirm and B failure, dual-stick
  >0.3 s ESTOP. Skeleton layout and trigger axes unchanged.
* v1 -> v2 (2026-10-11): episode gestures became `collect_*` events (v1: `episode_toggle` /
  `episode_discard`); analogs zeroed when the frame is stale / disconnected / input absent.

Changes to the skeleton fields, the reference rules, readiness, gestures, freeze/hold or
blend semantics require a version bump and test updates
(`operator/holo_tests.rs`, `hd-app/tests/operator_holomotion.rs`).

Raw skeleton transport uses the shared operator_teleop/1 contract, unchanged on
wire. Retarget/reference handling remains HoloMotion-specific.
