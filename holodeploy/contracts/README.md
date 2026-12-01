# Contracts

English | [简体中文](README.zh-CN.md)

These documents describe retained data layouts. The current deployment scope is
HoloMotion body control; a protocol field or generic type does not enable a
removed service. This documentation cleanup changes neither schemas nor versions.
Actual layout changes require matching code, codec/tests and a version update.

| Contract | Version | Retained implementation / scope |
| --- | --- | --- |
| [SuperMimic session](supermimic_session_menu.md) | catalog/menu `1` | Opt-in preloaded model catalog and private local status/selection socket; no remote activation |
| [CommandFrame](command_frame.md) | `holodeploy.frame/5` | Core types/codecs; the current controller consumes only its declared channels |
| [Operator XR](operator_xr.md) | `holodeploy.operator_xr/7` | `rust/crates/hd-io/src/operator`, `hd-runtime/src/control.rs` |
| [Operator Blueprint](operator_blueprint.md) | `holodeploy.operator_blueprint/1` | `hd-io/src/operator/ui`; body sessions disable external collection UI |
| [HoloMotion VR](holomotion_vr.md) | `holodeploy.holomotion_vr/6` | `hd-io/src/operator`, HoloRetarget reference path |
| [Raw Operator teleop](operator_teleop.md) | `holodeploy.operator_teleop/1` | `hd-protocol/src/teleop.rs`, `hd-io/src/operator/teleop.rs` |
| [Model assets](model_assets.md) | `holodeploy.model_assets/1` | `hd-core/src/assets.rs`, `python/holodeploy/core/assets.py` |
| [Deployment plan](deployment_plan.md) | `holodeploy.deployment_plan/2` | `hd-app/src/deployment.rs`; inspection is not runtime authorization |

Two retained formats are documented directly by source rather than a separate
Markdown specification:

- `holodeploy.episode/2`: [Rust recorder](../rust/crates/hd-io/src/recorder.rs) and
  [Python recorder](../python/holodeploy/collection/recorder.py), for runtime state episodes.
- `holodeploy.robot_stream/9`: [shared codec](../rust/crates/hd-protocol/src/robot_stream.rs),
  for robot-state telemetry used by retained consumers.

Historical manuals outside the current HoloMotion scope are not current
contract entrypoints. Compatibility fields in the listed schemas do not imply
deployment support beyond the documented HoloMotion workflow.
