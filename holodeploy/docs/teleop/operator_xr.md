English | [简体中文](operator_xr.zh-CN.md)

# Operator XR integration for HoloMotion

The Rust runtime provides a native `operator_xr` human-input source. Current HoloMotion deployment selects `mode: holomotion`: headset skeletons go to HoloRetarget, and `reference_qpos` returns as a motion window. See [HoloMotion VR](holomotion_vr_teleop.md) for the wire format, modes, freezing and recovery. Python provides the MuJoCo HAL and developer tools; the robot-side input source runs natively.

## Install Operator on Pico

We use Operator on Pico for real-robot teleoperation testing.

Enable Developer Mode and USB debugging on the headset. Connect it to your workstation by USB and accept the debugging prompt. Download the `-pico.apk` from [Operator Releases](https://github.com/lovemoon-ai/operator/releases), then install it with Android Platform-Tools. The filename below is an example.

```bash
adb devices
adb install ./Operator-v0.1.3-pico.apk
```

If you need to build the app from source, follow the [Operator build and install guide](https://github.com/lovemoon-ai/operator/blob/main/claw/develop/build-app.md). The public APK link is an installation source. For a qualified deployment, use the headset build validated with that deployment.

## SDK dependency

The SDK package is `operator-xr` 1.0.0, imported as `operator_xr`. The pinned source commit is `7a932917b0b6ffb249c337e4b7f9ff6d7f33ebd2`. It includes the Blueprint `menu_select` primitive (merge `ce90c64`). The recorded headset APK is v1.0.1; the upstream VERSION remains 1.0.0 and has no v1.0.1 tag. The source pin identifies the consumed SDK independently of those version labels.

Relative to the prior pin `b971ba224a44a7beb58b0e425254f8c0425186b7`, changes were limited to `teleop-protocol/src/blueprint.rs` and generated `blueprint_spec.rs` (spec sha256 prefix `5df3bac1`). The other 38 runtime files, XR state/input/session code and command mapping were unchanged. `SOURCE.json` preserves previous-pin review provenance. Rust, Python and C/C++ share the upstream core; this integration consumes its Rust API: `XrSession`, `BridgeConfig`, `FrameSnapshot`, `InputEvent` and `SessionStats`.

Review evidence and remaining device gaps are in Operator validation. Documentation and delivery metadata cannot replace the SDK source pin.

## Profiles and startup

| Profile | Purpose |
| --- | --- |
| `sim_holomotion_v2_operator.yaml` | MuJoCo, Rust runtime through rebuilt `hd-py` |
| `real_g1_holomotion_v2_operator.yaml` | No-backpack G1 live body control, process guard |
| `real_g1_holomotion_v2_operator_shadow.yaml` | Real state input with a non-actuating shadow HAL |
| `orin_jp5_holomotion_v2_operator.yaml` | Body-only Orin session base, collection UI off and no video feeds |

Profiles compose the Operator source with the relevant controller/HAL. They inherit guard, watchdog, remote emergency stop, model pinning, state recording and HTTP motion permissions. Use the Rust backend; the frozen Python controller loop has no native Operator source.

After workstation setup, build the extension and check the simulation configuration:

```bash
make rust-py
.venv/bin/holodeploy validate configs/profiles/sim_holomotion_v2_operator.yaml
.venv/bin/holodeploy preflight configs/profiles/sim_holomotion_v2_operator.yaml
```

Simulation needs a separately running reference sidecar; the Python simulation CLI does not launch it automatically. Connect a compatible headset to the advertised session (`$HD_ROBOT_NAME`, default `holodeploy`), enable body tracking, and release all digital buttons before using controls. Preflight checks source configuration, G1 joint order and input-port availability; it does not establish physical headset tracking or reference readiness.

Use [Orin body runtime](../controller/holomotion_orchestration.md) and [v2 deployment](../controller/holomotion_v2_deploy.en.md) for robot preparation, control release and guard/policy startup. Any actuating command requires explicit authorization immediately before execution.

## Input and protection

| Input | HoloMotion effect |
| --- | --- |
| Left-stick click/release in PASSIVE, DAMPING or ESTOP | Request standup; releases the emergency-stop latch subject to guard gates |
| Left-stick click/release in HOLD | Enter the controller's STAND reference |
| Left-stick click/release in STAND | Enter teleoperation after reference/activation gates pass |
| Left-stick click/release in teleoperation | Return to STAND |
| Both stick clicks held >0.3 s | ESTOP; cancel pending mode/record gestures |
| Remote `start`, `A`, `B`, `L1` | Standup, STAND, HOLD, damp |
| Remote `select` or `L2+R2` | Emergency stop |
| Index triggers | Analog values retained in the skeleton stream |

Current no-backpack profiles provide [shared joystick walking](../controller/joystick_replay.md): R1 selects walking. In v2 operator mode, remote A requests STAND; headset left-stick click returns to fresh tracking after stopping. Offline clip mode uses A to activate playback. Headset A/B collection gestures and hand analog fields remain compatibility interfaces; the current body-only session does not start a separate collection service or hand driver. Runtime state episodes use `make record`.

All digital controls must be neutral after connection, input loss or a protective transition. Complete SDK input groups preserve short clicks and give ESTOP priority. Left-click mode changes occur on release so that a dual-stick chord can cancel them; even a short chord cancels a pending single click. A valid emergency stop remains available during body-tracking loss.

Both controllers need known input membership, nonzero input timestamps, and explicit `ax_button`, `by_button`, `primary_click` levels before neutral re-arm. Missing controllers/keys, explicit-empty inputs and unknown presence never count as neutral. During temporary unknown input, the SDK retains its known baseline without inventing releases. The application clears held/chord state immediately and requires neutral input again. Baseline exhaustion invalidates readiness until inference recovers on reconnection. Input failure cancels pending activation; recovered tracking alone cannot activate.

For Python raw/offline parsing, `{}` means a present controller with default pose/input; absent or null remains `None`. Presence alone proves neither tracking nor input validity: check `pose.valid` and SDK presence metadata. Plain parsers lack receipt metadata; preserve original per-side input-object membership before canonical defaults. The Rust source consumes snapshot/event metadata directly.

## Coordinates, timestamps and freshness

HoloMotion requires an active valid `pico_bd_24` skeleton with 24 unique tracked joints, finite poses, normalized quaternions, the configured coordinate space and advancing body samples. Wire poses use xyz metres and **xyzw** quaternions. Runtime robot vectors use robot joint order and **wxyz**. HoloRetarget performs the basis conversion; the Operator skeleton publisher preserves SDK poses.

`mode: holomotion` accepts the configured `godot_world`, `openxr_stage` or `xr_origin` space. Unknown/mismatched spaces are rejected. This source does not establish arbitrary skeleton compatibility. Body, bone and controller timestamps must be nonzero and monotonic where required. Repeated frame IDs alone do not prove sample freshness.

A worker thread owns SDK socket waits and locks, snapshots and the bounded digital-event queue. The control thread tries its own cache lock without waiting. Age comes from public `snapshot_age_ns` / `frame_age_ns` APIs, with SDK instance/run clock-domain checks. Trusted event receipt is compared only in its matching snapshot domain; event/stat timestamps are never subtracted from an unrelated external clock. The control cache advances SDK-computed age using local elapsed time even if the worker stalls. `FrameSnapshot.age_ns` alone is the age at capture.

Linux monotonic time excludes suspend. A bracketed CLOCK_BOOTTIME versus CLOCK_MONOTONIC offset check invalidates readiness after resume, accounting for local clock preemption through offset bounds. Cached tracking cannot resume motion after host suspend. Client clocks detect individually frozen samples, but v1 timestamps do not independently prove advancing hardware sampling. Default source timeout is 0.2 s.

Disconnect, stale/frozen or invalid tracking, queue loss, or changed SDK/connection generation clear readiness. HoloMotion uses its reference-freeze/KEEP path; the SuperMimic wrapper instead requests HOLD and requires fresh-window reactivation. Protective events in the same tick take precedence over standup, hold or activate.

## Headset Blueprint UI

Contract: [holodeploy.operator_blueprint/1](../../contracts/operator_blueprint.md). Implementation: `rust/crates/hd-io/src/operator/ui/`. Configuration: `sources.operator.blueprint` in [Operator source](../../configs/sources/operator_xr.yaml).

The retained UI displays robot state, mode, policy rate and refusal alerts. It has no runtime handle and cannot emit standup/activate/hold/damp/estop. Existing gestures, remote controls, guard and HTTP permissions retain motion ownership. The current Orin body profile uses `collection: off`; its right lamp shows `No rec`, and no collection outcome prompt or Task menu is offered. `make record` records runtime state independently of that historical collection UI.

| Element | Behavior/data |
| --- | --- |
| Left controller lamp | Guard FSM, source mode, frozen state and the left-click action for the current state; E-STOP flashes red; no control tick for 1 s displays `Control ?` |
| Right controller lamp | `No rec` in the current body-only session |
| Status bar | Mode and measured policy tick rate; `--Hz` outside ACTIVE, `?Hz` during initial measurement or a stalled loop |
| Rate warning | One-second rounded ACTIVE tick rate; below `rate_low_hz` (45 Hz) turns the status bar red, as does ESTOP |
| Alert | Nonblocking guard/source refusal reason; normally displayed for 5 s |

Blueprint publication, HTTP polling and headset events run in a separate `<source>-ui` thread. Each control tick writes only a few atomics; refusal notices use `try_lock` and are dropped if unavailable. Discrete changes publish with a minimum 0.1 s interval; continuous values at most `publish_hz` (default 2 Hz); unchanged state is not republished.

Before publication, SDK `Blueprint::retain_supported` removes unsupported primitives/properties/bindings and their state keys, with one log message. No `blueprint_v1` capability means no UI delivery while input operation continues. Publication failure retries every 2 s without disconnecting the command source. Historical task-menu compatibility supports `select` (`menu_select`) and `rows` (`menu_item`, default at most 12 rows); it does not enable a collection service in this distribution.

```yaml
sources:
  operator:
    blueprint:
      enabled: true
      collection: "off"
      publish_hz: 2.0
      rate_low_hz: 45
```

The UI uses English text. Font/layout and physical APK interaction require device validation; loopback does not establish those properties. Video-feed metadata in the SDK is an interface; the current body profile supplies no camera feeds.

## Diagnostics and verification

Episode/HTTP diagnostics include `connected`, `calibrated`, `stream_mode`, `frame_age_s`, SDK/session generations, `receive_sequence`, frame/error counts, lost-input counts, `left_input_present/right_input_present`, `input_baseline_exhausted/input_baseline_overflows` and `input_status`. HoloMotion-specific reference/freeze counters are documented in [HoloMotion VR](holomotion_vr_teleop.md). The mapping contract is [holodeploy.operator_xr/7](../../contracts/operator_xr.md); existing CommandFrame and episode codecs remain in use.

```bash
cd rust
cargo test --locked -p hd-io operator
cargo test --locked -p hd-runtime --test source_activation
cargo test --locked -p hd-app --test operator_profiles
cargo clippy --locked --workspace --exclude hd-py --all-targets -- -D warnings
```

Tests cover SDK wire handshake, short presses, disconnect/reconnect, port release, invalid/frozen samples, queue overflow, held keys, chord precedence, activation gates, UI rate/alert behavior and inherited profile safety. Loopback/software results do not establish physical headset or robot acceptance. Historical validation remains scoped to the exact SDK, controller, profile and machine recorded in its evidence.
