# CommandFrame (`holodeploy.frame/5`)

English | [简体中文](command_frame.zh-CN.md)

The command carrier between sources and controllers. The table lists current
HoloMotion channels; other compatibility fields remain defined in code. The table lists current
HoloMotion channels; other compatibility fields remain defined in code. The table lists current
HoloMotion channels; other compatibility fields remain defined in code. The current body deployment
uses VR/reference input, offline clips and remote events. Its HoloMotion
controller consumes the declared reference channels, not arbitrary joint outputs
or latent arrays. Generic fields retained below describe the existing schema;
they do not enable services outside the current HoloMotion scope.
This documentation cleanup does not change field layouts or the schema version.

Conventions: robot joint order (`RobotSpec.joint_names`), quaternions `wxyz`,
metres/radians, `stamp_ns` in the runtime clock.

| Channel | Shape | Meaning | Consumed by |
| --- | --- | --- | --- |
| `velocity` | 3 | `vx, vy, yaw_rate`, heading frame | velocity policies |
| `joint_reference` | T×N | future joint targets, `reference_dt` spacing | HoloMotion / hold |
| `root_reference` | T×7 | future root pose (xyz + wxyz) in a reference world | HoloMotion |

Flattened form (`core/codec.frame_to_arrays`): each fixed-size channel is always
present with a `<name>_valid` flag so per-tick records stack into dense arrays.


v2 adds optional current-row provenance: Rust `reference_identity.{frame_index,
source_frame_seq}` and Python `reference_frame_index` / `reference_source_frame_seq`.
Each is an exact signed int64, absent for clips and legacy references. The Python
array codec stores int64 values plus boolean `<name>_valid`; legacy arrays decode
as absent. QposRing keeps identity per slot and copies the current row (index 1,
11 slots behind newest). Gap fill retains the repeated packet's actual ID;
freeze retains the last used ID. Blend/pin may modify pose values but does not
claim to create a new sidecar packet. IDs describe source provenance, not equality
to raw qpos after blending. No control, readiness or stale rules change.
Tests: test_codec_protocol.py; hd-io holomotion_ref identity_tests; controller freeze.


v2 -> v3 adds boolean `reference_gap_filled` (Rust
`reference_identity.gap_filled`) to both array codecs. Missing legacy values
decode false; live RefStream sets this locally per ring slot, not from a sidecar
claim. It is audit metadata and does not change control or stale handling.
DAgger preserves IDs, this flag, and their `*_valid` under `audit/*`; they never become
`action/*` labels. NPZ container contract remains episode/2.


v4 adds an optional versioned `action` envelope. Legacy frames remain readable.
Typed producer and controller contracts compare schema/version, robot identity,
joint names and order, coordinate frame, units, required components, shape,
sample interval, maximum age and model identity before hardware starts. A numeric
size match never authorizes a semantic conversion; custom schemas require explicit
controller support or an injected `ActionAdapter`.

The flat wire/NPZ keys are:

| Key | Dtype / shape | Meaning |
| --- | --- | --- |
| `action_valid` | bool[1] | false or absent means a legacy frame |
| `action_spec` | uint8[L] | UTF-8 JSON ActionSpec; sorted object keys |
| `action_spec_len` | int64[1] | actual JSON byte length, before recording padding |
| `action_stamp_ns` | int64[1] | production stamp in runtime clock |
| `action_valid_until_ns` | int64[1] | exclusive validity bound in runtime clock |
| `action_payload` | float32[spec.shape] | velocity, joint targets, reference positions or custom numeric values |
| `action_velocities` | float32[T,N] | present exactly when declared by reference components |
| `action_root` | float32[T,7] | present exactly when declared; xyz + normalized wxyz |

ActionSpec JSON contains `schema`, `version`, `robot`, `joint_names`,
`coordinate_frame`, `units`, `channels`, `shape`, `sample_dt_ns`,
`max_age_ns`, nullable `reference_dt_ns`, and nullable `model_sha256`.
The command cadence `sample_dt_ns` is independent of row spacing
`reference_dt_ns`; joint references require an explicit positive row interval,
while other schemas leave it null. Known schema version is 1:
`humanoid.velocity` uses heading frame, [m/s,m/s,rad/s], component velocity;
`humanoid.joint_targets` uses robot_joint, rad, component positions;
`humanoid.joint_reference` uses world_xyz_wxyz_robot_joint, units
[rad,rad/s,m,quaternion_wxyz], required positions and optional velocities/root.
Custom schemas declare component values and require explicit consumer support
or an adapter.

Ragged action recordings preserve the original numeric dtype. Payload, velocity
and root arrays also record `<key>_length` int64[1] per tick, allowing a decoder to
remove padding and recover shape from ActionSpec. JSON bytes are never coerced to
float, and timestamps never pass through a float representation. Both checked
decoders reject a declared envelope with missing fields, invalid dtype/shape,
nonfinite values or inconsistent components. Stream expiry is checked again
against the runtime clock before execution.

The HoloMotion 13-frame algorithm now lives in Rust
`hd_adapters::holomotion`; the former `hd_core::motion_ref` path is removed
in this 0.1 API migration. Public generic types remain in `hd_core`.

DAgger exports keep typed numeric payloads and validity in `action/*`. The
contract JSON, contract byte length, envelope timestamps and ragged array lengths
are retained under `audit/{command,human,policy}/*`, never as numeric training
targets. Learners must select compatible schemas and components explicitly.


## v5: rigid-body targets and chunk context

Existing v4 envelopes and legacy frames remain readable. Existing action schemas
retain their own version 1. New `humanoid.rigid_body_trajectory` version 1 uses
`shape: [T,L,7]`, `channels: [poses]`, and units `[m, quaternion_wxyz]`. Each pose
is xyz followed by a normalized wxyz quaternion; all values must be finite.
`reference_dt_ns` is null: explicit offsets describe the window.

Its required `ActionSpec.trajectory` contains ordered `link_names`, ordered
`sample_offsets_ns` (nonnegative, strictly increasing int64), one `control_modes`
entry per link (`pose`, `position`, `orientation`, `disabled`), and `anchor`:

- `world`: absolute poses in the configured robot's world convention.
- `execution_root`: poses in the live root frame; the controller performs the
  state-dependent transformation at execution and fails if required state is absent.

`coordinate_frame` must equal the anchor. Offsets are relative to the envelope's
`stamp_ns`, **not** its most recent poll time. Model-specific body padding,
masking, IK, quaternion conversion and joint mappings belong in explicit model
processors/controllers. Disabled links still have valid poses; core never
synthesizes them. Compatibility checks compare the complete link order, anchor,
modes and exact offsets, even when numeric shapes match. A new model's mode enum
is converted explicitly to this contract or uses its own versioned schema.

Contextual network producers negotiate policy/3. Their frames also have optional
`action_context: uint8[L]` canonical JSON and `action_context_len: int64[1]`.
The JSON is `ActionContext` version 1:

```text
{version:1, generation:int64, request_seq:int64, observation_stamp_ns:int64,
 task:null|{version:1,id:str,revision:int64,instruction:str},
 sample_index:integer, chunk_len:integer}
```

`chunk_len` is 1..1024, `sample_index` is in range. Context requires a typed
action. Context is source provenance and survives per-frame adapters; it is not
a hardware acknowledgement. Missing context means an older producer; padded
recording rows use length zero for absence. Recorders preserve exact integers
and uint8 JSON without floating-point conversion. The episode/2 NPZ container
remains unchanged; its command rows use frame/5.
