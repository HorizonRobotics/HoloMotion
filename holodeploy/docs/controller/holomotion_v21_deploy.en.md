English | [简体中文](holomotion_v21_deploy.md)

# HoloMotion v2.1 deployment guide

This guide covers the 29-DoF Unitree G1 running Prior6 + Flow5 with the Rust controller `holomotion_v21_flow`.

- [Run MuJoCo on a workstation](#sim) · [Connect Operator XR](#xr)
- [Select 14, 5, 3, 1 or a custom set of links](#links)
- [Replace the ONNX model](#model) · [Run on Orin JP5](#orin)

**One sparse-input model supports all four presets.** Switching links changes the reference mask without requiring another export. The controller reads the configuration at initialization. After changing weights or links, end the previous session safely, repeat preflight and restart. Changing an environment variable has no effect on a running controller.

<a id="sim"></a>
## 1. Run an offline clip in MuJoCo

Start at the HoloMotion repository root. Run the examples in the same Bash session unless directed otherwise.

```bash
cd holodeploy
# First install requires uv, Python 3.10, Rust, a C/C++ toolchain and native dependencies.
make -f ops/makefiles/Makefile.workspace setup
make -f ops/makefiles/Makefile.workspace rust-build
make -f ops/makefiles/Makefile.workspace rust-py
```

Skip setup if the environment is ready. Rebuild the native binaries and Python extension after changing Rust code. See [Rust runtime](../rust.md) for dependencies.

See [model downloads and file layouts](../../../docs/v2.1/models.md). The default path is `models/holomotion_v21/flow5.onnx`. For other weights, set the model variables in [section 4](#model) first.

```bash
export HOLODEPLOY_RS_BIN="$PWD/rust/target/release/holodeploy-rs"
HD=.venv/bin/holodeploy
SIM=configs/profiles/sim_holomotion_v21.yaml
export HOLOMOTION_PROVIDERS=cpu
export HOLOMOTION_V21_COMMAND_MODE=WholeBody-14

# Generate stand and wave clips in a fresh directory to preserve existing files.
CLIPS=$(mktemp -d)
.venv/bin/python scripts/holomotion_make_clip.py --out "$CLIPS"
export HOLOMOTION_CLIP="$CLIPS/stand.npz"
```

Start with a headless standing test. Inspect the resolved configuration, validate the profile, check the model and run preflight. Resolve any failure before continuing.

```bash
"$HD" config "$SIM" | grep -E 'kind: holomotion_v21_flow|model:|sha256:|command_mode:|providers:|clip:'
"$HD" validate "$SIM" &&
"$HD" model-check "$SIM" --print-sha &&
"$HD" preflight "$SIM" &&
"$HD" run "$SIM" --duration 10
```

`validate` checks profile composition without loading weights. Review the file hashes, inference provider and latency reported by `model-check`. At 50 Hz the controller has 20 ms per frame. CPU simulation checks the workflow. Measure latency again on the target hardware.

To inspect tracking visually, switch to the wave clip. Omit `HOLODEPLOY_VIEWER=true` on a headless machine.

```bash
export HOLOMOTION_CLIP="$CLIPS/arm_wave.npz"
"$HD" preflight "$SIM" &&
HOLODEPLOY_VIEWER=true HOLODEPLOY_REALTIME=true "$HD" run "$SIM" --duration 15
```

<a id="links"></a>
## 2. Select which links the policy sees

**The point count is the number of reference bodies visible to the policy.** The output always contains 29 joint actions. In pelvis-only mode, the policy generates limb motion from the pelvis target and its observations. A wave in the reference clip will not directly constrain the wrists.

| Points | `HOLOMOTION_V21_COMMAND_MODE` | Visible links | Zero-based mask indices |
| --- | --- | --- | --- |
| 14 (default) | `WholeBody-14` | All links listed below | 0–13 |
| 5 | `VR-5` | Pelvis, both ankles and both wrists | 0, 3, 6, 10, 13 |
| 3 | `VR-3` | Pelvis and both wrists | 0, 10, 13 |
| 1 | `Pelvis-1` | Pelvis | 0 |

### Switch presets

In the shell from section 1, enable one export and restart the simulation. The example selects five points. Names are case-sensitive.

```bash
# export HOLOMOTION_V21_COMMAND_MODE=WholeBody-14
export HOLOMOTION_V21_COMMAND_MODE=VR-5
# export HOLOMOTION_V21_COMMAND_MODE=VR-3
# export HOLOMOTION_V21_COMMAND_MODE=Pelvis-1

"$HD" config "$SIM" | grep 'command_mode:'
"$HD" preflight "$SIM" && "$HD" run "$SIM" --duration 15
```

Run `unset HOLOMOTION_V21_COMMAND_MODE` to restore the 14-point default. Switching between standing, walking and teleoperation does not change the mask. Keep the full reference format for both clips and XR. Do not truncate the input to three or five rows.

### Select custom links

To expose only the pelvis and right wrist, apply the following overrides to each command. Use the same arguments for preflight and launch.

```bash
LINKS=(--set controller.command_mode=custom
       --set 'controller.active_links=[pelvis,right_wrist_yaw_link]')
"$HD" config "$SIM" "${LINKS[@]}" | grep -A3 -E 'command_mode:|active_links:'
"$HD" preflight "$SIM" "${LINKS[@]}" &&
"$HD" run "$SIM" "${LINKS[@]}" --duration 15
```

To save this combination, inherit the base profile in a separate file. For example, save the following as `configs/profiles/sim_v21_pelvis_right_wrist.yaml` and set `SIM` to that path.

```yaml
defaults:
  - profiles/sim_holomotion_v21.yaml
controller:
  command_mode: custom
  active_links: [pelvis, right_wrist_yaw_link]
```

Use `active_links` only with `custom`. Supply at least one name, with no duplicates or unknown names. To return to a preset, restore the original profile and remove both `--set` arguments. A valid configuration alone does not establish tracking performance for a custom combination.

| Index | Trunk | Left index | Left link | Right index | Right link |
| --- | --- | --- | --- | --- | --- |
| 0 | `pelvis` | 1 | `left_hip_roll_link` | 4 | `right_hip_roll_link` |
| 7 | `torso_link` | 2 | `left_knee_link` | 5 | `right_knee_link` |
| | | 3 | `left_ankle_roll_link` | 6 | `right_ankle_roll_link` |
| | | 8 | `left_shoulder_roll_link` | 11 | `right_shoulder_roll_link` |
| | | 9 | `left_elbow_link` | 12 | `right_elbow_link` |
| | | 10 | `left_wrist_yaw_link` | 13 | `right_wrist_yaw_link` |

The controller always builds `commands [1,5,143]`. For each future frame, it zeros the position, rotation features and mask bit of each hidden link. See `COMMAND_LINK_NAMES` and `resolve_command_mask` in the [Rust controller](../../rust/crates/hd-controllers/src/holomotion_v21_flow.rs) for the exact order.

<a id="xr"></a>
## 3. Simulate Operator XR teleoperation

The headset streams body poses. HoloRetarget converts them to robot references, then the controller applies the link mask from section 2. Follow the [XR setup guide](../teleop/holomotion_vr_teleop.md) to connect and calibrate the device.

**Terminal A.** Start the retargeting service from `holodeploy/`.

```bash
cargo run --release --manifest-path rust/Cargo.toml -p hd-retarget-sidecar -- \
  --config configs/retarget/holoretarget_v21.yaml
```

**Terminal B.** Reuse the environment and model settings from section 1. This example selects three points. Connect the headset to the default session `holodeploy-v21-sim`.

```bash
XR=configs/profiles/sim_holomotion_v21_operator.yaml
export HOLOMOTION_V21_COMMAND_MODE=VR-3
"$HD" config "$XR" | grep -E 'command_mode:|holomotion_v21_flow|holoretarget_v21'
"$HD" validate "$XR" && "$HD" model-check "$XR" --print-sha &&
"$HD" preflight "$XR" && HOLODEPLOY_VIEWER=true "$HD" run "$XR"
```

Once the reference stream is stable, click and release the left thumbstick to enter policy STAND. Click and release again to enter teleoperation. Another click returns to STAND. The policy continues to run in STAND. Guard HOLD stops policy inference.

<a id="model"></a>
## 4. Replace the model

For the official policy, download only `exported/flow5.onnx` from [HoloMotion v2.1.0](https://huggingface.co/HorizonRobotics/HoloMotion_models/tree/main/HoloMotion_motion_tracking_model_v2.1.0). It contains the weights. Follow the [model setup guide](../../../docs/v2.1/models.md) and verify the file against `onnx_sha256` in `exported/manifest.json`.

For a custom policy, follow the [Flow5 export and parity guide](../../../docs/v2.1/models.md#export-flow5) and use `onnx_sha256` from the generated `manifest.json`. The controller cannot load `.pt` files directly. Use the checksum for your own export.

Keep each model in a separate directory such as `models/holomotion_v21/split/`. Preserve the exported filenames and relative paths. Choose one of the two layouts below. Compare each `sha256sum` result with the release record or export manifest before setting the variables.

### Single ONNX file

```bash
MODEL="$PWD/models/holomotion_v21/flow5.onnx"
sha256sum "$MODEL"
```

After verifying the hash, clear any external-weight settings left over from a split model.

```bash
unset HOLOMOTION_V21_EXTERNAL_DATA HOLOMOTION_V21_EXTERNAL_DATA_SHA256
export HOLOMOTION_V21_MODEL="$MODEL"
export HOLOMOTION_V21_SHA256="$(sha256sum "$MODEL" | cut -d ' ' -f1)"
```

### Other exports with external weights

```bash
DIR="$PWD/models/holomotion_v21/split"
MODEL="$DIR/original_flow5.onnx"
sha256sum "$MODEL" "$MODEL.data"
```

Verify both hashes and switch the files together. Never pair a graph with weights from another checkpoint.

```bash
export HOLOMOTION_V21_MODEL="$MODEL"
export HOLOMOTION_V21_SHA256="$(sha256sum "$MODEL" | cut -d ' ' -f1)"
export HOLOMOTION_V21_EXTERNAL_DATA="$MODEL.data"
export HOLOMOTION_V21_EXTERNAL_DATA_SHA256="$(sha256sum "$MODEL.data" | cut -d ' ' -f1)"
```

### Verify the replacement

Keep the clip and link selection unchanged for the first test. Inspect the resolved paths, SHA-256 values and `command_mode` to confirm the new version, then repeat the simulation from section 1.

```bash
"$HD" config "$SIM" | grep -E 'model:|sha256:|external_data:|command_mode:'
"$HD" model-check configs/controllers/holomotion_v21.yaml \
  --robot robots/unitree_g1.yaml --print-sha &&
"$HD" preflight "$SIM" && "$HD" run "$SIM" --duration 10
```

For a hash mismatch, check the paths, export manifest and stale environment variables. For a shape mismatch, verify the inputs `history [1,10,93]`, `commands [1,5,143]`, `noise [1,5,228]` and output `actions [1,29]`. The point count does not change these shapes. See the [controller configuration](../../configs/controllers/holomotion_v21.yaml) and [model interface](../../../docs/v2.1/deployment.md).

<a id="orin"></a>
## 5. Run v2.1 on Orin JP5

These steps assume the v2.1 binaries, images and configuration are already installed on the Orin. Set environment variables separately on the workstation and Orin. Verify that `~/ws/holodeploy/current` points to the intended release. Check the network interface and variable assignments in `site/robot.env`. The session script sources this file, so it can override shell settings.

### 5.1 Select the model and links

Copy the official single-file model into the host directory mounted at `/models`. A symlink pointing outside the mount will not resolve inside the container. Stop if verification fails. For split weights see section 4.

```bash
cd ~/ws/holodeploy &&
REL=holomotion_v21/flow5.onnx &&
SHA256=ada7c569abf8705d85e0fd02d550ba1ab4be36cfac7154cae5215a07739b0cc1 &&
printf '%s  %s\n' "$SHA256" "models/$REL" | sha256sum -c - &&
unset HOLOMOTION_V21_EXTERNAL_DATA HOLOMOTION_V21_EXTERNAL_DATA_SHA256 &&
export HOLOMOTION_V21_MODEL="/models/$REL" &&
export HOLOMOTION_V21_SHA256="$SHA256" &&
export HOLOMOTION_V21_COMMAND_MODE=VR-5
```

To change presets, edit the last line. For custom links, prepare matching live and shadow profiles before packaging. Inherit the corresponding v2.1 profiles below and set the same `controller.command_mode` and `controller.active_links` in both as shown in section 2. Leave the verified deployment package intact.

### 5.2 Operator XR session

Set both profiles explicitly. The session script defaults to v2.0. For custom links, point both variables to the corresponding custom files in the deployment package.

```bash
export HOLODEPLOY_OPERATOR_PROFILE=configs/profiles/orin_jp5_holomotion_v21_operator.yaml
export HOLODEPLOY_OPERATOR_SHADOW_PROFILE=configs/profiles/real_g1_holomotion_v21_operator_shadow.yaml
SESSION=./current/ops/runtime/orin_jp5_session.sh
bash "$SESSION" status
bash "$SESSION" prepare && bash "$SESSION" policy-check
```

**The next command can enable physical robot motion.** First complete simulation, hardware preflight and a shadow check with no command writer. Verify the robot, network interface, model, link selection and inference latency. Confirm gantry support, a working emergency stop, an on-site operator and exclusive control of the robot. Stop on any failed check. The on-site operator must confirm readiness before each launch and authorize it at the interactive prompt.

```bash
bash "$SESSION" run
```

Before switching models or links, follow the site procedure to bring the robot to a safe stop and support it. End the current session using the commands below in another Orin terminal, then repeat section 5.1.

```bash
cd ~/ws/holodeploy
bash ./current/ops/runtime/orin_jp5_session.sh stop
bash ./current/ops/runtime/orin_jp5_session.sh status
```

### 5.3 Offline clip session

Run either the clip session or XR at a time. Configure the same model and links as in section 5.1. The default host path is `~/ws/holodeploy/data/clip_tests/clip.npz`. Place a 50 Hz clip verified in simulation in that directory. This example selects `stand.npz`.

```bash
cd ~/ws/holodeploy
CLIP=./current/ops/runtime/orin_jp5_clip_models.sh
export HOLODEPLOY_RAW_CLIP_NAME=stand.npz
bash "$CLIP" v21 model-check &&
bash "$CLIP" v21 walk-check &&
bash "$CLIP" v21 preflight
```

The offline launcher uses the [v2.1 clip profile](../../configs/profiles/real_g1_holomotion_v21_clip.yaml). It forwards the preset mode variable and does not accept workstation `--set` arguments. For custom links, configure both the clip and [shadow profile](../../configs/profiles/real_g1_holomotion_v21_shadow.yaml) before packaging and repeat validation.

**All on-site conditions in section 5.2 apply.** Complete the no-writer check with the offline shadow profile. Set the variables from sections 5.1 and 5.3 in both terminals. Match the model, links, clip and network interface. Start Guard first and wait for readiness before starting Policy.

```bash
# Terminal A
bash "$CLIP" v21 guard
```

```bash
# Terminal B
bash "$CLIP" v21 run
```

In the offline profile, press `Start` to stand up, `A` to play the clip, `R1` for standing and walking, `B` for HOLD and `L1` for damping. Use `Select` or `L2 + R2` for emergency stop. Exiting the software does not replace an emergency stop.
