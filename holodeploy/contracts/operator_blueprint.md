# Operator headset UI contract — holodeploy.operator_blueprint/1

English | [简体中文](operator_blueprint.zh-CN.md)

The current HoloMotion body session sets `sources.operator.blueprint.collection: off`
and does not start external collection or video feeds. This document describes the
body-session UI. Compatibility task/collection fields remain defined in source;
they do not establish a supported collection workflow. This scope clarification
changes neither the wire format nor its version.

The native `operator_xr` source publishes the robot-side Operator Blueprint.
Wire formats: Operator SDK `operator.blueprint.v1` / `operator.blueprint_state.v1` /
`operator.blueprint_event.v1`; capability `blueprint_v1`.
Implementation: `rust/crates/hd-io/src/operator/ui/`; configuration:
`sources.operator.blueprint` ([operator_xr.yaml](../configs/sources/operator_xr.yaml)).
User documentation: [Operator XR headset UI](../docs/teleop/operator_xr.md).

## Scope and safety

* The UI displays state. Its thread holds no runtime handle and cannot post FSM,
  episode or collection start/stop events. Stand-up, activation, mode switching,
  e-stop and recording control remain on existing headset gestures
  ([operator_xr.md](operator_xr.md)), remote, guard and HTTP paths.
* Publication uses a dedicated `<source>-ui` thread, never the control thread.
  Control writes `ControlShared` using relaxed atomics; refusal alerts use
  `try_lock` and drop an alert on contention. The control thread calls no SDK,
  HTTP or blocking lock.
* Discrete changes (control lamp, status bar or prompts) publish immediately,
  subject to `min_interval_s` (0.1 s). Continuous values (measured rate) publish
  at most at `publish_hz` (2 Hz). Unchanged state is not republished.

## Blueprint

`blueprint_id: holodeploy.operator`; `revision` starts at process-start Unix seconds
and increases on republication, including rebuild after a rejected state update.

| id | type | anchor | bindings |
| --- | --- | --- | --- |
| `control_lamp` | status_lamp | left_controller | `state`=`control.lamp_state`, `text`=`control.lamp_text` |
| `collect_lamp` | status_lamp | right_controller | `state`=`collect.lamp_state`, `text`=`collect.lamp_text` |
| `alert_prompt` | label | head | `text`=`control.alert_text`, `visible`=`control.alert_visible` |

`video_panel: false` omits the video panel. `collection: off` omits the outcome
prompt and task menu. The retained collection lamp does not start a collector.

## Compatibility and degradation

`Blueprint::retain_supported` limits the candidate to the linked SDK's specification.
Dropped entries log once, and their state keys are never published: the SDK rejects
unbound state. A headset without `blueprint_v1` receives no Blueprint through SDK
negotiation, while the command source keeps working. Older specifications drop
unknown entries. Failed publication retries after 2 seconds without affecting commands.
Task-menu compatibility is implemented in source but is outside the current body UI.

## Body-session state

| key | values |
| --- | --- |
| `control.lamp_state` | `unknown`, `passive`, `damping`, `standup`, `hold`, `teleop`, `frozen`, `estop`; `unknown` after no control tick for `stale_after_s` (1 s) |
| `control.lamp_text` | mode plus its left-click gesture, e.g. `Hold: L-click = activate` |
| `ui.status_text` | `<mode> \| <rate> \| <collection>`; whole-Hz ACTIVE control rate in 1 s windows; `--Hz` means policy stopped, `?Hz` means unknown (first ACTIVE second or stale loop) |
| `ui.status_state` | `error` for ESTOP or rate < `rate_low_hz` (45); other implemented values include `ready`, `recording`, `finishing`, `not_ready`, `connecting`, `not_recording` |
| `collect.lamp_state` / `_text` | with collection off: `off` / `No rec`; no collector status polling |
| `control.alert_visible` / `_text` | visible for `alert_s` (5 s) after refused/cancelled FSM requests (`CommandSource::notify_refused`) or notices containing `ignored` / `refused`; text ≤ 120 characters |

Collection-off mode never contacts an external collector. Task-selection compatibility
events do not authorize actuation or enable external collection in this deployment.
Changes to component IDs, state keys, vocabularies or accepted actions require a
version bump and corresponding tests in `hd-io/src/operator/ui/{tests,wire_tests}.rs`.
