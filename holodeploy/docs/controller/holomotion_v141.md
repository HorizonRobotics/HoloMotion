English | [简体中文](holomotion_v141.zh-CN.md)

# HoloMotion v1.4.1 motion tracking

This page documents the retained `holomotion_motion` controller and the official
no-payload G1 simulation profile. The current deployment entrypoints default to
HoloMotion v2 (`holomotion_link`); use the [v2 deployment guide](holomotion_v2_deploy.en.md)
for robot operation. The two controllers have different observation layouts and
must not exchange model files or validation results.

## Implementation and scope

Paths below are relative to `holodeploy`.

| Component | Implementation |
| --- | --- |
| Controller | `rust/crates/hd-controllers/src/holomotion.rs` |
| Reference window | `rust/crates/hd-adapters/src/holomotion.rs` |
| Offline clip | `rust/crates/hd-app/src/holomotion_clip.rs` |
| Live ZMQ reference | `rust/crates/hd-app/src/zmq_reference.rs`, `rust/crates/hd-io/src/holomotion_ref.rs` |
| Controller configuration | `configs/controllers/holomotion_v141.yaml` |
| No-payload simulation | `configs/profiles/sim_holomotion_v141.yaml` |

Use the Rust runtime. MuJoCo runs through `hd-py` with a Python simulator HAL;
the frozen Python controller registry does not implement `holomotion_motion`.
Historical payload-specific profiles may still exist in the source tree, but
are not the deployment procedure described here.

## Model and ONNX contract

The official no-payload checkpoint is `model_16200.onnx`. Its configured path is
`models/holomotion_v141/model_16200.onnx`, overridable by `HOLOMOTION_V141_MODEL`.
The pinned SHA256 in `configs/controllers/holomotion_v141.yaml` is:

```text
2aabb53bd86b1860dd07b24d02710f4b988f9c201655becb45a2378604599ad7
```

Weights are not committed. `HOLOMOTION_V141_DIR` selects a release directory
containing `exported/model_16200.onnx` for `make models`; see [model assets](../../models/README.md).
The controller enables `require_pinned_sha256`; the checked-in simulation profile
disables that repeated load-time check. This simulation override is not a robot
validation procedure.

| Direction | Name | Type / shape |
| --- | --- | --- |
| Input | `obs` | float32 `[1, 604]` |
| Input | `past_key_values` | float32 `[1, 2, 1, 32, 4, 64]` |
| Input | `step_idx` | int64 `[1]` |
| Output | `actions` | float32 `[1, 29]` |
| Output | `present_key_values` | Same shape as the input cache |

The MoE diagnostic outputs are not used for control. Required ONNX metadata
includes `joint_names`, `default_joint_pos`, `action_scale`, `joint_stiffness`,
`joint_damping` and `rope_max_seq_len`. Joint names must be a permutation of the
robot's 29 joints. Model order is mapped explicitly to robot order; metadata
supplies the default pose, action scales and PD gains.

## Reference window

Every valid window has 13 rows in robot joint order:

```text
row 0: previous | row 1: current | rows 2..11: ten future frames | row 12: derivative tail
joint_reference: 13 x 29, radians
root_reference:  13 x 7, world xyz in metres followed by quaternion wxyz
reference_dt:    0.02 seconds
```

The tail supplies the central difference for the last observed future frame.
Missing one array, an incorrect shape, non-finite data or a timestep inconsistent
with `reference_fps` is an error, not a request for padding.

A missing or stale reference after tracking starts freezes all rows at the last
current pose. Policy inference continues; the cache is retained. This is not
Guard HOLD, damping or a switch to a separate velocity policy. Activation without
a valid reference is refused.

A live `QposRing` needs 13 frames before it can supply a window. Its current row
is 11 samples behind the newest input at 50 Hz. The ZMQ receiver checks packet
layout and frame indices, handles bounded gaps and restarts the window after
large gaps or producer restarts. The producer and consumer must agree on timing
and joint order; see [HoloRetarget](../teleop/holoretarget_sidecar.md).

### Offline clip

The current loader accepts these motion NPZ fields:

| Field | Layout |
| --- | --- |
| `ref_dof_pos` | `[T, 29]`, robot joint order |
| `ref_global_translation` | `[T, Nb, 3]`, body 0 is the root |
| `ref_global_rotation_quat` | `[T, Nb, 4]`, file quaternions are **xyzw** |
| `fps` | Optional scalar; must match the configured 50 Hz |

The loader converts the root quaternion to the runtime's wxyz convention.
Windows clamp to the first/last sample. Before activation the source serves the
first frame; activation starts playback; leaving ACTIVE rewinds it. With
`loop: false`, reaching the end holds the last pose. This is not the removed
MCAP replay command.

## Observation and recurrent state

The 604-dimensional observation is `134 current + 10 × 47 future` in float32.
Future terms are **term-major**, not frame-major.

| Offsets | Terms |
| --- | --- |
| 0–38 | Current reference gravity, local root velocities, 29 joint positions and root height |
| 39–46 | Reference/robot yaw error sin/cos, robot projected gravity and gyro |
| 47–133 | Joint positions relative to the model default, joint velocities and previous raw action |
| 134–423 | Ten future reference joint vectors |
| 424–523 | Future height, gravity and local root linear/angular velocities |
| 524–543 | Future/current reference yaw delta sin/cos |
| 544–603 | Future root orientation in the robot frame, rotation-6D |

Reference derivatives use the uniformly spaced window. Motion-entry yaw alignment
is captured from the robot and current reference; it is not recaptured merely
because the RoPE cache resets. `present_key_values` feeds the next inference.
Before an inference with `step_idx >= rope_max_seq_len - rope_reset_margin`, the
cache and step index are reset. Activation resets the cache,
previous action and reference/alignment state without reloading the model.

Targets are `action * action_scale + default_joint_pos`, mapped back to robot
order. The independent guard still applies its configured state checks, position
limits and gain limits. Do not change those limits to reproduce historical runs.

The v1.4.1 controller also retains its `stand_walk` gait-library implementation.
That is not a separate velocity-policy checkpoint and is not supported by the
v2 link controller. Do not transfer its joystick or gait settings into v2.

## Workstation verification

First complete the [workstation setup](../quickstart.md), build the native runtime
and rebuild `hd-py`. From `holodeploy`, with the matching model and clip:

```bash
rust/target/release/holodeploy-rs validate configs/profiles/sim_holomotion_v141.yaml
rust/target/release/holodeploy-rs model-check configs/controllers/holomotion_v141.yaml --robot robots/unitree_g1.yaml --print-sha
rust/target/release/holodeploy-rs preflight configs/profiles/sim_holomotion_v141.yaml
.venv/bin/holodeploy run configs/profiles/sim_holomotion_v141.yaml --backend rust --duration 6
```

The first three commands are configuration/model/preflight checks; the final
command is MuJoCo simulation. The profile scripts standup and activation inside
simulation. A successful run is not proof of physical stability or robot safety.
Use the [current v2 guide](holomotion_v2_deploy.en.md) for the supported robot path,
not old v1.4.1 hardware procedures or historical performance measurements.
