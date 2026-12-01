English | [简体中文](holomotion_vr_teleop.zh-CN.md)

# HoloMotion whole-body VR teleoperation

Current v2 deployment uses an Operator XR headset, the HoloRetarget sidecar and the `holomotion_link` controller. The retained v1.4.1 `holomotion_motion` controller shares the reference transport but has a different observation contract. This guide describes the shared input/mode behavior; [v2 deployment](../controller/holomotion_v2_deploy.en.md) defines the robot acceptance boundary. The SuperMimic live wrapper has separate window and loss behavior: see [SuperMimic](../controller/supermimic_hour1.en.md).

```text
headset <-> Operator SDK <-> holodeploy-rs (operator_xr, mode: holomotion)
  worker PUB :6003 body_poses -> HoloRetarget sidecar at 50 Hz
  sidecar PUB :6002 reference_qpos -> RefStream -> 13-frame QposRing
  -> blend-in -> CommandFrame.joint_reference/root_reference -> controller
```

Implementation: `rust/crates/hd-io/src/operator/holo.rs` (skeleton publisher and HoloState), `operator/state.rs` (`poll_holomotion`), `operator/mod.rs` (sockets/worker), and `hd-io/src/holomotion_ref.rs` (codec, RefStream, receiver and blend). Contract: [holodeploy.holomotion_vr/6](../../contracts/holomotion_vr.md).

## Skeleton output

Both streams use one ZMQ frame containing topic bytes, a 1280-byte NUL-padded compact JSON header and little-endian arrays in field order. The header identifies version 1, `endian: le`, count and each field's name/dtype/shape. The Rust packer is byte-identical to HoloMotion `pack_numpy_message`; the golden fixture is `rust/crates/hd-io/tests/data/holomotion_skeleton_packet.bin`.

Skeleton PUB **binds** `tcp://127.0.0.1:6003`, topic `body_poses`, with SNDHWM 1 and CONFLATE. Only the worker publishes. Each advancing valid body sample produces one message. Disconnected, stale (> `timeout_s`), invalid or non-advancing body tracking produces `tracking_valid=0` heartbeats at `heartbeat_hz` (default 10 Hz). Valid tracking requires active `pico_bd_24`, 24 unique tracked joints, the required 6DoF flag masks (`flags & 0xA`, `flags & 0x5`), finite valid poses, unit quaternions and the configured coordinate space.

| Field | Type/shape | Meaning |
| --- | --- | --- |
| `body_poses` | f32 `[24,7]` | SDK/SMPL-order xyz metres + **xyzw** quaternion, no upstream basis conversion; zeros in heartbeats |
| `frame_seq` | i64 `[1]` | SDK receive sequence for each new sample, restarts with the SDK session; heartbeats repeat the last value |
| `sample_t_ns` | i64 `[1]` | Estimated CLOCK_REALTIME sample time: now − SDK receive age − (frame timestamp − body sample timestamp); heartbeat zero |
| `mono_ns` | i64 `[1]` | Host CLOCK_MONOTONIC receipt time (now − receive age), heartbeat publication time; sidecar freshness uses this same-host clock |
| `coordinate_space` | u8 `[1]` | 0 godot_world, 1 openxr_stage, 2 xr_origin |
| `tracking_valid` | u8 `[1]` | 1 sample, 0 heartbeat/reset request |
| `grip_left`, `grip_right` | f32 `[1]` | Grip analog; zero when unknown, stale, absent or heartbeat |
| `trigger_left`, `trigger_right` | f32 `[1]` | Trigger analog with the same validity rule; compatibility hand input |
| `controller_analog` | f32 `[2,4]` | Left/right rows: trigger, grip, primary_x, primary_y |

The packet is 2036 bytes including the ten-byte topic. Analog fields do not start a hand driver in this body-only deployment.

## Reference input and timing

Reference SUB **connects** to `tcp://127.0.0.1:6002`, topic `reference_qpos`. `reference_qpos` is f32 `[36]`: root xyz, root **wxyz**, and 29 robot-order joint angles. `frame_index` is an i64 sidecar 50 Hz slot. Optional `timestamp_realtime`, `timestamp_monotonic`, `retarget_ms` and `source_frame_seq` provide telemetry; unconsumed fields such as `source_age_ms` are ignored.

The shared RefStream ignores duplicates, fills gaps up to `max_gap_fill` (5), and restarts the ring after larger gaps, backward indices or packets following a stale period. Thirteen fresh frames are then required. No new frame for `stale_after_s` (0.6 s) marks the source stale. The sidecar stops output on invalid tracking or skeleton age above 0.2 s while its slot index keeps advancing, so recovery after a sufficient gap rebuilds rather than splices the window.

The 13 rows are previous, current, ten future frames and derivative tail. At 50 Hz the current row trails the newest input by 11 slots (220 ms); the ten future rows occupy offsets 1…10 from current, and the tail provides the last central difference. Queue delay is separate from headset, retargeting, optional skeleton interpolation and network latency. v2 consumes its configured subset of future rows; this transport window does not change model history length.

## Modes and protection

| Situation | Behavior |
| --- | --- |
| HOLD, reference unready | Activation refused with disconnected/tracking/priming/stale reason; window flagged `reference_stale` |
| Fresh tracking/input and complete fresh window | Source activation allowed; controller and guard apply their own gates |
| Teleop loses tracking, controller input or reference | Mark reference stale and freeze the controller on its last current pose; inference and cache continue |
| Recovery within `freeze_timeout_s` (2 s) | Resume only from a rebuilt fresh window, using blend-in |
| Freeze lasts at least the timeout | Default `on_freeze_timeout: keep` latches KEEP; `stand` instead requests STAND |
| Both sticks held >0.3 s | ESTOP, including tracking loss/blend; cancels same-tick mode gestures |
| Remote select or L2+R2 | HAL emergency stop; remote L1 damp and B HOLD remain available |

STAND uses the controller's default-pose reference without a headset. The guard FSM remains ACTIVE while runtime/source status identifies the stand submode. From HOLD, remote A or left-click requests STAND through guard activation gates including leg error. From STAND, left-click enters teleop through normal source/controller gates. From teleop, remote A or left-click returns to STAND. Remote B returns to HOLD. STANDUP ignores mode clicks until its ramp completes.

The built-in reference uses repeated default joints and upright root at configured `stand_height` (0.79 m for the retained v1.4.1 default). Transition duration is controller-specific. v1.4.1 uses its configured `stand_blend_s`; current v2 also provides bounded STAND preparation and torque-continuous handover for ordinary HOLD. Each stand/teleop switch recaptures yaw alignment against robot heading while retaining KV state. STAND continues policy inference; Guard HOLD stops policy. Fault, emergency stop and damping retain immediate protective paths.

Current no-backpack profiles provide shared joystick walking: R1 selects the independent walking Transformer. In v2 operator mode, remote A requests STAND; headset left-stick click returns to fresh tracking after stopping. Offline clip mode uses A to activate playback. Same-tracker v2 gait tracking is experimental; see [walking and replay](../controller/joystick_replay.md).

HTTP `stand` is a motion event and requires `allow_motion_events`; unsupported controllers refuse it. Stand/teleop changes segment automatic runtime recording according to the configured recording policy. State recording does not enable an external dataset collector.

## KEEP after interrupted teleoperation

KEEP remains ACTIVE under HoloMotion control on the held pose. Even when tracking returns, reference remains stale until deliberate re-entry. Headset text is `Keep: waiting for tracking` or `Keep: L-click = teleop`. Left-click requires fresh tracking and a complete window; otherwise it reports `teleop refused in KEEP: ...`. Remote A still enters STAND; B HOLD, L1 damp and emergency stops retain their normal behavior.

Re-entry uses `RefBlend::enter_from_held`, including when `blend_in_s: 0`. If the largest joint distance is at most `entry_close_rad` (0.2 rad), ramp for `entry_close_s` (0.3 s). Otherwise use distance / `entry_rate_rad_s` (1 rad/s), clamped between max(blend_in_s, entry_close_s) and `entry_max_s` (3 s). The log reports the distance and ramp. Telemetry includes `human_source/keep` and `keeps`; robot-stream `reference_stale` remains true during KEEP.

## Blend-in

`holomotion.blend_in_s` defaults to 1.0 s (zero disables ordinary blending). `BlendIn` / `RefBlend` avoid abrupt activation/recovery references:

- Outside ACTIVE, pin joints and IMU roll/pitch to measured robot pose. Base height is unknown, so preserve live reference height. Recorded HOLD reference therefore reflects measured pose.
- The first ACTIVE tick uses the pinned frame and starts the ramp from that anchor.
- Recovery anchors on the last fresh output's current row, matching the held pose.
- Row k represents now + (k−1)·dt and uses `alpha=smoothstep((t_k−t_start)/blend_in_s)`. Future rows lead while the same reference instant keeps its alpha across windows.
- Joint angles and root height blend linearly; roll/pitch slerp from anchor while preserving live yaw and its controller alignment. Root xy is unchanged; the policy observes finite-difference velocity.
- Blending completes when the oldest row reaches alpha 1. With zero duration, output is bit-identical to the raw window (covered by `blend_off_is_bitwise_the_raw_window_even_with_robot_state`).

`kind: zmq_reference` supports the same mechanism, with default zero duration. Its HOLD output is pinned and it ramps on activation or recovery when enabled. The SuperMimic live adapter requires zero blend because its derived features require separate consistent reconstruction.

## Configuration

```yaml
sources:
  operator:
    kind: operator_xr
    mode: holomotion
    coordinate_space: godot_world
    timeout_s: 0.2
    holomotion:
      skeleton_endpoint: tcp://127.0.0.1:6003
      skeleton_mode: bind
      skeleton_topic: body_poses
      heartbeat_hz: 10
      reference_endpoint: tcp://127.0.0.1:6002
      reference_mode: connect
      reference_topic: reference_qpos
      fps: 50
      stale_after_s: 0.6
      max_gap_fill: 5
      rcvhwm: 1000
      freeze_timeout_s: 2.0
      blend_in_s: 1.0
```

The current v2 fragment is `configs/profiles/operator_holomotion_v2.yaml`. Use `sim_holomotion_v2_operator.yaml`, `real_g1_holomotion_v2_operator.yaml` or its `_shadow` counterpart as appropriate. `HOLOMOTION_SKELETON_ENDPOINT`, `HOLOMOTION_ZMQ_ENDPOINT` and `OPERATOR_COORDINATE_SPACE` override configured endpoints/space. Update the sidecar consistently. Preflight also checks the skeleton PUB port.

For workstation simulation, build `hd-py`, start the [sidecar](holoretarget_sidecar.md), then use:

```bash
HOLODEPLOY_VIEWER=true .venv/bin/holodeploy run configs/profiles/sim_holomotion_v2_operator.yaml --backend rust
```

Robot startup uses the [Orin session workflow](../controller/holomotion_orchestration.md), with immediate authorization before actuation. A loopback headset is a development fixture, and its results do not validate a physical headset.

### Development loopback headset

With the sidecar and MuJoCo profile above running, a third workstation terminal can use a synthetic headset:

```bash
cargo run --release --manifest-path rust/Cargo.toml -p hd-app --example operator_loopback_headset -- \
  --left-click-at 6 --left-click-at 8 --wave-at 10 \
  --tracking-off-at 20 --tracking-off-for 3 --left-click-at 26 --duration 35
```

The two initial clicks request STAND and then teleop after the simulation's scripted standup. The fixture starts waving, interrupts tracking for three seconds, then requests re-entry after KEEP. Actual gates still apply; timing alone does not guarantee activation. `--host` / `--port` select the source endpoint (defaults 127.0.0.1:63901). `--replay /path/to/skeleton.npz` substitutes looping `body_poses` float32 `[N,24,7]` with an explicit `rate_hz`. `--coordinate-space openxr_stage` requires a matching source `OPERATOR_COORDINATE_SPACE=openxr_stage`. `--estop-at T` produces a 400 ms dual-stick chord. These commands are for the MuJoCo/null-HAL development setup only; do not point them at a real robot session.

## Telemetry and tests

In addition to [Operator diagnostics](operator_xr.md), `human_source/<key>` exposes `skeleton_fps`, `skeleton_sent`, `skeleton_heartbeats`, `skeleton_send_drops`, `ref_fps`, `ref_age_s`, `ref_ready`, `ref_stale`, `ref_frames`, `ref_dup`, `ref_gap_frames`, `ref_resets`, `ref_rx`, `ref_bad`, `ref_overflow`, `ref_discarded`, `ref_frame_index`, `ref_source_frame_seq`, `retarget_ms`, `frozen`, `freeze_s`, `freezes`, `hold_requests`, `recoveries`, `blend_active`, `blend_alpha` and `blends`. `info.input_status` gives live/frozen/refusal reasons. The historical `hold_requests` name also counts freeze-timeout stand requests.

```bash
cd rust
cargo test -p hd-io
cargo test -p hd-app --test operator_holomotion
cargo test -p hd-app --test operator_profiles
```

These cover wire golden data, publishing, gates, freezing, KEEP, recovery, ESTOP and blending, plus a loopback SDK headset/fake-sidecar/null-HAL integration. Historical v1.4.1 measurements and gantry observations apply only to their recorded revision and profile.

## Remaining validation boundaries

- Actual body sampling can be slower than advertised frame delivery. The 2026-10-14 investigation found a 30 Hz upstream limiter quantized to 24 Hz at 72 Hz or 48 Hz session delivery. The worker deduplicates by body sample timestamp, avoiding receive-sequence relabeling. Exact deployed APK and real sampling cadence require confirmation; see reference-quality investigation.
- Recovery resets sidecar ground calibration, step limiting and root-quaternion continuity. Root pose may jump; large yaw drift is not automatically realigned merely by reference recovery.
- Base-height anchoring is unavailable during activation; live height is retained.
- Frozen policy inference, KEEP, STAND and HOLD are different control states. Historical simulation or a fault-free status does not establish ground stability or hardware acceptance.
- Runtime episodes do not automatically preserve all raw skeleton/reference packets. Reproduction needs the correct model, profile and reference artifacts; keep those artifacts outside Git and respect source-data distribution restrictions.
