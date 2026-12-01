# Operator source contract — holodeploy.operator_xr/7

English | [简体中文](operator_xr.zh-CN.md)

This versions the native source's XR-to-CommandFrame mapping. Input is
Operator SDK 1.0 `XrStateFrame.schema_version = 1`, `FrameSnapshot` and ordered
`InputEvent`; output reuses [CommandFrame](command_frame.md) and `holodeploy.episode/2`.
The shared raw transport follows [operator_teleop/1](operator_teleop.md) and reuses
the existing skeleton codec. The current v2 body session uses `mode: holomotion`.
Compatibility modes and fields remain implemented in source; they are not additional
supported deployment entrypoints.

* `kind: operator_xr`, `role: human`; public SDK `BridgeConfig` under `session`.
* Requested streams must include `controllers` and `body`.
* Use the exact configured coordinate space and active `pico_bd_24` skeleton with
  24 unique tracked joints. The raw transport preserves position xyz and quaternion
  xyzw; the HoloMotion reference path performs the required robot representation conversion.
* `controls: collection` selects the shared gestures in `operator/controls.rs`:
  right A emits `collect_toggle` (start / stop pending / confirm success), B emits
  `collect_failure` (confirm failure); no grip modifier. A/B share a one-second
  debounce. A stopped outcome is armed after one second. These gestures do not
  affect runtime control-log episodes; the current body session disables external collection.
* Left click changes mode on release: PASSIVE/DAMPING/ESTOP -> `standup` (guard
  standup gates apply and the guard latch clears like remote start), HOLD ->
  `activate` (readiness gate), ACTIVE -> `hold`, STANDUP -> no-op.
* Both stick clicks held strictly >0.3 seconds emit ESTOP once. A dual-stick chord
  immediately cancels a pending mode click, even when shorter than 0.3 seconds.
  Fresh progressing controller samples and complete SDK event contexts are required.
  ESTOP dominates mode and recording events. Valid controller input is checked
  independently so the emergency gesture can work without body tracking.
* Ordered SDK press/release edges execute once. Groups require SDK receive sequence,
  complete event index/count and matching immutable context/presence, independently
  of enumeration order. Partial groups are bounded to 256 edges and have no effects
  until complete; duplicate/inconsistent/legacy/stale groups fail closed.
  Input/session faults and DAMPING/ESTOP/PASSIVE clear held controls. All digital
  buttons must be neutral before a fresh HOLD activation click counts.
* `teleop_stream` publishes the shared skeleton/controller stream; HoloMotion starts
  the reference SUB. Its wire compatibility fields do not start extra services.
* `snapshot.input_present` must be `Some([true,true])`; both inputs require nonzero
  timestamps and explicit `ax_button`, `by_button`, `primary_click` keys.
  Missing/empty/legacy unknown inputs cannot arm controls. Unknown input immediately
  invalidates local held/chord state without inventing release events. SDK baseline
  exhaustion or increased overflow diagnostics invalidates readiness; reconnect,
  neutral input and the explicit HOLD activation sequence are required for recovery.
* Host receive age comes from public SDK age APIs with matching instance/run domains.
  Cached durations continue aging locally; no SDK receipt timestamp is compared to
  an external clock. Host suspend/resume invalidates readiness. Non-decreasing,
  advancing sub-sample timestamps determine readiness. Default timeout is 0.2 seconds.
  For HoloMotion, ACTIVE tracking/input/session/reference faults freeze and request
  `hold` after `freeze_timeout_s`; they never request damping. Recovery follows
  [holomotion_vr/6](holomotion_vr.md), including explicit activation and blend-in.
* All activation paths consult source readiness. Input faults are not queued for
  automatic activation on recovery. Same-tick protective events dominate motion events.
* Output info includes `contract_version: holodeploy.operator_xr/7` and `input_status`;
  telemetry names/stream modes are in [Operator XR](../docs/teleop/operator_xr.md).

Implementation: `rust/crates/hd-io/src/operator`; activation integration:
`hd-runtime/src/control.rs`. Native wire tests verify the mapping;
`hd-runtime/tests/source_activation.rs` and `hd-app/tests/operator_profiles.rs`
verify activation/profile behavior. Changes to bone layout, coordinate transforms,
control gestures or readiness semantics require a contract version bump and
corresponding reference/wire test updates.

Version 2 migrates the source to reviewed candidate SDK b971ba2 metadata and public
age APIs; wire schema, CommandFrame and episode codecs remain unchanged. Static
PICO WRIST/HAND names, omitted zero-flag joints, sample clock provenance and actual
device support still require upstream device QA evidence.

Version 3 makes protective transitions disarm held controls as well as calibration.
A complete neutral sample and a fresh HOLD chord are required before reactivation.
SDK wire schema, CommandFrame and episode codecs are unchanged; state and public-SDK
wire tests exercise the recovery sequence.

Version 4 shares collection/stop gestures and raw input transport without changing
the SDK wire schema or activation/guard/watchdog timeouts. Shared control tests:
`operator/collection_tests.rs`.

v6 -> v7 (2026-10-20): adds the retained buttons-only compatibility mode. It emits
no CommandFrame or skeleton and has no body-tracking activation gate; the current
HoloMotion profile continues to use `mode: holomotion`. Wire format and event names
are unchanged.

v5 -> v6 (2026-10-15, headset-only operation): the left click released in
PASSIVE/DAMPING/ESTOP emits `standup` again, so preparation, activation and mode
switching work from the headset. STANDUP re-arms HAL and clears the guard latch
like remote start; guard standup gates (motor errors, battery, foreign lowcmd),
wire format and event names are unchanged.

v4 -> v5 (2026-10-15, historical safety behavior): the headset did not stand the robot
up; left release in PASSIVE/DAMPING/ESTOP emitted only the notice "stand up with the
remote start". Stand-up and HAL re-arm stayed on Unitree remote start. This behavior
was superseded by v6; event names and wire format were unchanged.
