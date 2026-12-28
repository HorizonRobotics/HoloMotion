# HoloMotion v2.1 Real-World Deployment (`holodeploy`)

HoloMotion v2.1 (Prior6 + Flow5) runs in `holodeploy` via the Rust controller
`kind: holomotion_v21_flow` (`holodeploy/rust/crates/hd-controllers/src/holomotion_v21_flow.rs`).
It reuses the Guard, Unitree G1 HAL, built-in `stand_walk` stick locomotion (`holomotion_stand_walk_v21.yaml`), offline clips, and
Operator XR + HoloRetarget teleoperation without modifying watchdogs or safety gates.

See [v2.1 pretrained models](models.md) for Hugging Face availability, file formats and local setup.

## 1. Controller Contract (`holomotion_v21_flow`)

- **Controller configuration:** `holodeploy/configs/controllers/holomotion_v21.yaml`
- **ONNX inputs & output (50 Hz):**
  - `history`: `float32 [1, 10, 93]` (10-frame oldest-to-current proprioceptive ring: projected gravity 3, root gyro 3, `q - default_q` 29, `dq` 29, clipped `last_action` 29)
  - `commands`: `float32 [1, 5, 143]` (5 future frames at offsets `1..=5` in measured pelvis axes: 14-link `pos3 + rot6d_xz6` 126, 14-link spatial mask 14, offset 1, validity 1, trailing channel 1)
  - `noise`: `float32 [1, 5, 228]` (`fixed` per reset, `per_step` seeded, or `zero`)
  - `actions`: `float32 [1, 29]` (clamped to `[-clip_actions, clip_actions]` and mapped via `default_joint_pos + action_scale * action` to robot joint order)
- **Spatial modes (`command_mode`):** `WholeBody-14` (default), `VR-5`, `VR-3`, `Pelvis-1`, or `custom` (`active_links` list). Hidden links have both mask bits and pose channels zeroed.
- **Model files:** supports either a single inline-weights `.onnx` file (`model` + `sha256`) or a split `.onnx` + `.onnx.data` bundle (`external_data` + `external_data_sha256`).

## 2. Profiles

| Stage | Profile (`holodeploy/configs/profiles/`) | Description |
| --- | --- | --- |
| Simulation (offline clip) | `sim_holomotion_v21.yaml` | MuJoCo closed-loop simulation with offline clip |
| Simulation (VR teleop) | `sim_holomotion_v21_operator.yaml` | MuJoCo simulation with Operator XR + HoloRetarget |
| Shadow (offline clip) | `real_g1_holomotion_v21_shadow.yaml` | Live G1 state input, no-writer shadow HAL |
| Shadow (VR teleop) | `real_g1_holomotion_v21_operator_shadow.yaml` | Live G1 + Operator XR shadow verification |
| Real robot (offline clip) | `real_g1_holomotion_v21_clip.yaml` | Two-process Guard + Policy gantry/clip run + built-in stick walking |
| Real robot (VR teleop) | `real_g1_holomotion_v21_operator.yaml` | Live Operator XR + HoloRetarget (auto leg-chain norm) + built-in stick walking |
| Orin JP5 session | `orin_jp5_holomotion_v21_operator.yaml` | Body-only Orin JP5 container session (`HOLODEPLOY_OPERATOR_PROFILE`) |

The v2.0 and v2.1 Operator profiles share `configs/retarget/holoretarget_v21.yaml`.
Use the same file when starting the Rust sidecar separately for simulation.
It enables leg-chain normalization in Rust only. The Python backend and
the legacy `holoretarget.yaml` remain unchanged.

## 3. Non-Actuating Preflight & Model Check

For [custom Flow5 exports](models.md#export-flow5), replace the two release
values below with the absolute path to your `flow5.onnx` and the matching
`onnx_sha256` from its `manifest.json`.

Before any hardware run, verify composition, SHA-256 pins, execution provider,
and latency without publishing `LowCmd`:

```bash
cd holodeploy
# After following the v2.1 model setup, use the pinned single-file release.
unset HOLOMOTION_V21_EXTERNAL_DATA HOLOMOTION_V21_EXTERNAL_DATA_SHA256
export HOLOMOTION_V21_MODEL="$PWD/models/holomotion_v21/flow5.onnx"
export HOLOMOTION_V21_SHA256=ada7c569abf8705d85e0fd02d550ba1ab4be36cfac7154cae5215a07739b0cc1

# 1. Pure composition check
holodeploy-rs validate configs/profiles/real_g1_holomotion_v21_clip.yaml

# 2. Model I/O, SHA-256, warm-up, and 500-step latency check
HOLOMOTION_PROVIDERS=tensorrt \
  holodeploy-rs model-check configs/controllers/holomotion_v21.yaml \
  --robot robots/unitree_g1.yaml --print-sha

# 3. Non-actuating DDS / joint-limit / foreign-publisher preflight
UNITREE_NIC=eth0 \
  holodeploy-rs preflight configs/profiles/real_g1_holomotion_v21_clip.yaml

# 4. Built-in lateral walking and replay check (no HAL or DDS)
holodeploy-rs walk-check configs/profiles/real_g1_holomotion_v21_clip.yaml
```

## 4. Shadow & Real-Robot Launch

1. Run shadow mode first (`real_g1_holomotion_v21_shadow.yaml` or `real_g1_holomotion_v21_operator_shadow.yaml`) and confirm `watch-lowcmd` sees zero published commands while inference stays within the 20 ms budget.
2. Place the G1 in a safe gantry fixture, verify emergency-stop readiness (`L1` damp, `select` or `L2+R2` e-stop), and obtain explicit operator confirmation immediately before starting `holodeploy-guard` and `holodeploy-rs` with `--confirm-real`.
3. For Orin JP5 container sessions, set:
   - `HOLODEPLOY_OPERATOR_PROFILE=configs/profiles/orin_jp5_holomotion_v21_operator.yaml`
   - `HOLODEPLOY_OPERATOR_SHADOW_PROFILE=configs/profiles/real_g1_holomotion_v21_operator_shadow.yaml`
   or pass `v21` to `ops/runtime/orin_jp5_clip_models.sh`.
