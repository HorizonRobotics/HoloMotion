English | [简体中文](holomotion_v2_deploy.md)

# HoloMotion-2 body deployment

This migration retains G1 29-DoF body control, offline clips, Operator XR → HoloRetarget → `reference_qpos` VR, and runtime state episodes.

> **Real-robot ground deployment has not completed acceptance.** The bounded STAND preparation and torque-continuous handover added on 2026-10-27 kept six no-backpack MuJoCo HOLD timings stable through 30 s; see the validation record. This does not guarantee stability for arbitrary motion, payload or hardware. STAND still runs policy; Guard HOLD stops policy. `last_fault=None` does not establish that the robot stayed upright. Real-robot validation must proceed in stages under gantry support.

For live teleoperation, first [install Operator on the Pico headset](../teleop/operator_xr.md#install-operator-on-pico).

## FK and coordinates

- Controller: `configs/controllers/holomotion_v2.yaml`, `kind: holomotion_link`.
- Input: 13 × 36 reference window; current row 1, observation uses future rows 2–6; actor observation has 1378 dimensions.
- Observation FK comes from `assets/robots/unitree/G1/29dof/g1_29dof_rev_1_0.urdf` in the HoloMotion repository root, matching standard HoloMotion-2 training FK.
- `scripts/export_holomotion_link_fk.py` uses official `URDFParser` to export static chains and `SharedLinkFK` / `build_link_observation` to generate independent numerical references. JSON records asset path and SHA256.
- MuJoCo physics assets remain unchanged. Observation FK and collision/inertia assets have different roles; the simulation MJCF cannot substitute for training FK.
- Motion entry captures `yaw(robot) - yaw(reference_current)` and locks it during activation. Reset and entering/leaving STAND recapture it, rather than following every tick. If reference is stale on STAND→live, freeze the last reference actually used, including an incomplete standing transition, rather than jumping to default standing.
- Alignment is centered on the current reference root: `target_pos = inv(robot_quat) * yaw_alignment * (future_world_link - current_ref_root)`; `target_quat = inv(robot_quat) * yaw_alignment * future_world_link_quat`.
- This establishes standard HoloMotion-2 FK. The original training-run configuration for this ONNX has not been obtained, so it does not establish complete model lineage.

## STAND transitions

`stand_blend_s: 1.0` controls ACTIVE→STAND reference transition duration and must be finite and positive. Save the complete preceding 13-frame window. Smoothstep blends root position, tilt and joints; quaternion interpolation is normalized and takes the shortest arc. Future rows enter the transition ahead according to `reference_fps`, while duration advances at `control_hz`. Removing current-reference yaw also rotates future root displacement/orientation, preserving relative motion inside the window.

First entry from HOLD has no executed reference, so it uses default standing directly. Repeated STAND does not restart the transition. Switching retains KV cache; actor clipping and relaxed safety limits are not used to remove jumps.

## Continuous RoPE history

HoloMotion-2 rebases coordinates at `rope_max_seq_len - rope_reset_margin`: position 8128 for the current model, with a 32-frame cache. The new position is `32 + step % 32`. Only cached K is rotated; V, the ring write slot, reference, previous action, and runtime mode are retained. `rope_theta: 10000.0` matches the currently pinned export. Actual activation/reset still initializes policy state normally.

Recordings expose `rope_rollovers`, `rope_position_shift`, and `rope_rollover_s`. The existing `rope_resets` counter is retained; periodic HoloMotion-2 boundaries no longer increment it. A different model or RoPE layout requires new validation. See the numerical and long-simulation record.

## Normal HOLD exit on the ground

HoloMotion-2 simulation and real deployment profiles explicitly set `runtime.hold_prepare_s: 3.0` and `guard.hold_torque_continuity: true`. Generic defaults remain 0 / false; HoloMotion-1 (release 1.4.1) retains its original switching.

1. An ordinary `hold` first uses the policy's STAND reference to converge toward standing; logs explicitly identify that preparation still runs policy.
2. After a fixed three seconds, send HOLD to the independent Guard, enter its existing STANDUP interpolation and stop policy inference.
3. The original standing transition lasts another three seconds by default, then reaches static HOLD: completion is usually about six seconds after the request.

Repeated HOLD does not extend the deadline. Successful teleop recovery or explicit STAND can cancel preparation; a refused activate cannot cancel the stop request. Emergency stop, damp, zero_torque, model failure, IPC disconnect and watchdog keep immediate protection and do not wait for preparation. Controllers without STAND use the original Guard HOLD directly and log why.

High-stiffness standing PD cannot safely reuse a low-stiffness policy's position targets or simply reset targets to measured positions when gains change: those approaches can respectively amplify or remove supporting torque. Guard computes the previous valid command's PD torque at current state, clamps to motor effort, and converts it into an interpolation start under standing gains:

```text
tau_previous = clamp(kp_previous * (q_previous - q)
                     + kd_previous * (dq_previous - dq) + tau_ff, -effort, effort)
q_start = q + (tau_previous + kd_stand * dq) / kp_stand
```

Use this conversion only for positive `kp_stand`; other joints retain measured position. Subsequent joint/gain/standing-torque limits and safety-state checks remain active and take priority over continuity. ONNX weights and final HOLD pose are unchanged.

Both `sim_holomotion_v2.yaml` and official `sim_holomotion_v141.yaml` use the no-backpack robot. Historical `_backpack` profiles are outside this no-payload acceptance.

## Workstation no-action checks

```bash
cd <HoloMotion>/holodeploy
make rust-build
.venv/bin/holodeploy validate configs/profiles/sim_holomotion_v2.yaml
.venv/bin/holodeploy preflight configs/profiles/sim_holomotion_v2.yaml
.venv/bin/holodeploy model-check configs/controllers/holomotion_v2.yaml --robot robots/unitree_g1.yaml --print-sha
```

`validate`, HoloMotion-2 `model-check` and HoloMotion-2 `preflight` forward to the native Rust CLI, bypassing the frozen Python controller registry. Select the new binary with `HOLODEPLOY_RS_BIN`; missing native programs fail rather than fall back to an unsupported implementation. `validate` cannot replace `preflight`. Preflight uses the production clip loader to check each file's readability, arrays, finite values, FPS and joint count. Motion amplitude, joint-order meaning and physical feasibility still need separate review.

Simulation permits CPU. Real hardware profiles reject CPU-only providers, missing GPU libraries and CPU fallback. HoloMotion-2 `providers` accepts `cpu` / `cuda` / `tensorrt` string aliases; invalid list/map/numeric types fail explicitly.

Default model is `models/model_10500.onnx`, with SHA256 pin and `require_pinned_sha256`. If Linux lacks `CXXABI_1.3.15` or the linker cannot find `libstdc++`, select an installed newer C++ library directory through `LD_LIBRARY_PATH` / `LIBRARY_PATH` in the current shell rather than modifying system libraries.

## MuJoCo

Rebuild the Python extension after Rust source changes; old extensions cannot validate new code:

```bash
make rust-py
HOLODEPLOY_DATA=/tmp/holodeploy-v2-sim .venv/bin/holodeploy run configs/profiles/sim_holomotion_v2.yaml --duration 6
```

`make sim` / `make sim-smoke` default to HoloMotion-2. `make session` accepts only MuJoCo/null HAL and never adds `--confirm-real`. Visual appearance alone does not establish observation parity or hardware acceptance.

### Live teleoperation simulation

`configs/profiles/sim_holomotion_v2_operator.yaml` reuses the no-backpack HoloMotion-2 model and HOLD fix, replacing offline clips with Operator XR → HoloRetarget → reference window. HAL is fixed to MuJoCo without robot DDS; simulation follows wall time. The script stands up but never automatically enters teleop. No `--confirm-real` is needed.

Start Rust retarget first; it exchanges references without actuating a robot:

```bash
cargo run --release --manifest-path rust/Cargo.toml -p hd-retarget-sidecar -- \
  --config configs/retarget/holoretarget.yaml
```

In another terminal, preflight and start simulation, then connect the headset to workstation session `holodeploy-v2-sim`:

```bash
.venv/bin/holodeploy preflight configs/profiles/sim_holomotion_v2_operator.yaml
HOLODEPLOY_VIEWER=true .venv/bin/holodeploy run configs/profiles/sim_holomotion_v2_operator.yaml
```

Left-stick click/release enters policy STAND, then teleop; another click returns to STAND. STAND still runs policy and differs from Guard HOLD. Default reference loss freezes and then enters KEEP, also distinct from Guard HOLD. Without a headset, use a [development loopback headset](../teleop/holomotion_vr_teleop.md#development-loopback-headset) with this HoloMotion-2 profile. Synthetic input cannot establish real-device acceptance.

To check exit into actual HOLD separately, replace the simulation launch with:

```bash
HOLODEPLOY_VIEWER=true .venv/bin/holodeploy run configs/profiles/sim_holomotion_v2_operator.yaml \
  --set 'sources.script.steps=[{t: 0.2, events: [standup]}, {t: 20.0, events: [hold]}]' \
  --duration 35
```

Actually enter teleop before 20 s. Ordinary HOLD completes policy stopping and Guard interpolation about six seconds after the request. Observe through 35 s, checking actual state, pelvis height and tilt rather than only `last_fault` or ACTIVE episode end. Also test reference interruption, recovery and ESTOP. Passing simulation still requires shadow and gantry stages before ground operation. The 2026-10-28 simulation record covers synthetic headset/HOLD results, not physical-device acceptance.

## Orin JP5

```bash
bash ops/build/orin_jp5_cross.sh
HOLODEPLOY_BIN_DIR=.tools/orin-jp5-bin \
HOLODEPLOY_MODELS=models/model_10500.onnx \
bash ops/runtime/sync_payload.sh unitree@<ORIN_IP>
```

Only retained runtime, guard, retarget and voice are built/synchronized. Container model path defaults to `/models/model_10500.onnx`, overridable by `HOLOMOTION_V2_MODEL`.

`ops/runtime/orin_jp5_container.sh` model-check/preflight/shadow also select HoloMotion-2. DDS checks resolve the interface from the control IP rather than fixing eth0. Its `compare` helper explicitly refuses: HoloMotion-2 TensorRT golden comparison is not implemented, and success of the older HoloMotion-1 (release 1.4.1) checker cannot establish HoloMotion-2 acceptance. Cross-build/sync no longer includes that checker. Helpers default to the same teleop image as sessions; existing machines need rebuilt/synchronized payload and images, not reuse of old tags as new-code evidence.

Install/update the deployment Makefile on Orin:

```bash
cd ~/ws/holodeploy
cp current/ops/makefiles/Makefile.operator-holomotion-g1 Makefile
make prepare
```

`prepare` checks binary checksums, container identity, TensorRT, retarget and native read-only preflight. NTP status and prior UTC audit results are diagnostic metadata. The current single-host body runtime and state recording do not require UTC alignment; playback, reference freshness, guard IPC and watchdogs use monotonic time. `make policy-check` retains shadow/no-writer classification and PASSIVE checks using the HoloMotion-2 profile.

**The following actuate the real robot and require on-site confirmation of gantry, control ownership and emergency stop immediately before execution:** `make run` starts body VR; `make record` adds runtime state episodes; `make start` aliases run. All retain interactive START, control handover, guard, watchdog, remote emergency stop and `--confirm-real`. Failed preparation/authorization prevents body startup. `make stop` stops only the owned session. This code work does not establish real-robot validation and executed no robot-motion command.

Authorized body startup first runs static `preflight --skip-dds`, then permits prepare-control. Complete read-only DDS preflight must still follow, confirming no foreign LowCmd before guard/policy startup. Static preflight does not replace it; `--skip-dds` never waives the full check for real motion. Even a passing static check does not prevent control release from removing factory support; prepare the physical gantry and emergency stop first.

Workstation repair evidence is in the deployment reliability record. Ground actuation must wait for Orin/TensorRT, no-output shadow, gantry ESTOP/watchdog and load-bearing checks.

Offline profiles are `real_g1_holomotion_v2_clip.yaml` / `real_g1_holomotion_v2_shadow.yaml`; VR profiles are `real_g1_holomotion_v2_operator.yaml` / `real_g1_holomotion_v2_operator_shadow.yaml`.

## Regenerate numerical references

From the HoloMotion root using the training interpreter:

```bash
source train.env
"$Train_CONDA_PREFIX/bin/python" holodeploy/scripts/export_holomotion_link_fk.py
"$Train_CONDA_PREFIX/bin/python" holodeploy/scripts/export_holomotion_link_fk.py --check
cd holodeploy/rust
cargo test --offline -p hd-adapters -p hd-controllers --lib
```

References cover random joints, nonzero reference/robot yaw, moving future roots and ONNX joint-order permutations. Changing training FK assets requires explicit `--asset`, regenerated references and rebuilt runtime/extension. Merely replacing MuJoCo MJCF is insufficient.

For walking before offline playback, use the [short operator guide](joystick_replay.md), including HEFT 8/64-frame and HoloMotion-2 models.
