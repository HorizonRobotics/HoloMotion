English | [简体中文](supermimic_hour1.md)

# Separate SuperMimic first-hour MLP / Transformer adapters

These adapters correspond to the two original baselines handed over on 2026-10-29, before the later AMP models. The training source commit is `271c8995e5c6fabfe2ac81e0515065ec868b84c4`. Training `.pt` files cannot be passed directly to the original `holomotion_link` / v2.0 controller.

The additions are `supermimic_mlp` and `supermimic_transformer` controllers and the `supermimic_clip` offline source. The original v2.0 implementation, configuration, weights, safety gates and installed binaries remain intact. Existing factories, capability declarations, composition checks and CLI gain the new type registrations. The Python/native bridge adds one in-process reference-feature field; the Frame/5 network protocol is unchanged.

**The initial delivery is for offline checks and MuJoCo simulation; it has not passed real-robot acceptance.** Run results and failures are recorded in simulation records.

## Model and input contracts

| Item | MLP | Transformer |
| --- | --- | --- |
| Proprioceptive observation | 93 dimensions, 32 raw history frames | 604-dimensional `original_moe` |
| Reference | 10 × 73 = 730 dimensions | Future reference within the original MoE observation |
| Streaming state | `[1,32,93]` history | `[1,2,1,32,4,64]` KV and position index |
| Output | 29 raw actions | 29 raw actions |

Both models run at 50 Hz for G1, in Unitree SDK 29-joint order. Sample future targets at offsets `1,3,...,19` from the complete 50 Hz timeline; this differs from the v2 13-frame window. Export strictly loads the checkpoint's `pi`, including actor and normalization state. Transformer inference is genuinely streaming; it does not use the compatibility `forward(obs_hist, goal)` path that repeats the current target.

ONNX inputs:

- `proprio`: float32 `[1,65]`, ordered q29, dq29, body-frame gyro3, wxyz4.
- `reference`: float32 `[1,1334]`, comprising the 730-dimensional goal and 604-dimensional canonical template.
- `previous_action`: float32 `[1,29]`, the previous raw policy action before Guard target limiting.
- `memory`: model-specific history or KV; `step`: int64 `[1]`.
- Outputs: `actions`, `present_memory`, `observation`.

Observation assembly, coordinate conversion, normalization, policy inference and history update happen inside the graph. After reset, MLP fills its entire history with the first frame; Transformer clears KV and resets the position index to zero. Preserve streaming state throughout each episode. Transformers rebase cached K at position 8128, preserving retained KV history without periodic reset. See the continuous RoPE validation.

Joint targets are `default_q + action_scale * action`. The adapter follows the original **noise-free evaluation contract: zero joint-calibration offsets and no extra clipping of actor outputs**. Training collection used ±20 action clipping and randomized calibration; those are not noise-free evaluator behavior. Runtime calibration overrides are rejected. Existing Guard joint limits, freshness checks and emergency-stop logic remain active.

## Local artifacts

Default artifact root: `$HOME/holodeploy_data/supermimic_hour1`.

| File | SHA-256 |
| --- | --- |
| Input `mlp_checkpoint_hour_1.pt` | `56e433ade3a34eb7b87c13b29537922091f88c15470b1ae7af47f23425df33cc` |
| Input `Transformer_checkpoint_hour_1.pt` | `efa0e06585c4116f02a744ba9e884e83d3d7b352e12348dc4ebb5c3999addca0` |
| `mlp/policy.onnx` | `cda4add8b3f2efae96b9e67ccd35859788a147497e7748ef034530685308ec76` |
| `transformer/policy.onnx` | `2158a369c6f930792c66d0c6d923e597248cc84129f3fd05a3737b1d7e67b4d2` |

Each model directory contains `manifest.json`, `clips/` and `verification/`. The manifest records training provenance, joint order, default pose, PD parameters, scales, state shapes and model hashes. Its contract is also embedded in ONNX. The runtime checks both and rejects disagreement or artifacts without pinned hashes. Changing a checkpoint, ONNX or reference motion requires a new export and new validation; old reports cannot be reused. Large models, training snapshots, internal storage addresses and video stay outside Git.

## Export and per-frame checks

From the HoloMotion repository root, use the interpreter selected by `train.env`. `training_dir` must be the matching training job's local read-only directory containing `specification.json` and `source_snapshot`; a `.pt` alone is insufficient. Before export, hashes are checked for the checkpoint, complete snapshot inventory and two additional specification source files. Select the matching training directory separately for MLP and Transformer.

```bash
source train.env
kind=mlp
checkpoint="$HOME/holodeploy_data/mlp_checkpoint_hour_1.pt"
expected=56e433ade3a34eb7b87c13b29537922091f88c15470b1ae7af47f23425df33cc
training_dir=/path/to/matching/training
artifact="$HOME/holodeploy_data/supermimic_hour1/$kind"
clips="$HOME/holodeploy_data/test_supermimic_holomotion"
"$Train_CONDA_PREFIX/bin/python" holodeploy/scripts/export_supermimic.py \
  --kind "$kind" --checkpoint "$checkpoint" --expected-sha256 "$expected" \
  --training-dir "$training_dir" --output "$artifact" --clips-dir "$clips"
"$Train_CONDA_PREFIX/bin/python" holodeploy/scripts/verify_supermimic.py export \
  --artifact "$artifact" --clips-dir "$clips" --output "$artifact/verification"
```

For Transformer, run separately after changing `kind=transformer`, checkpoint, expected hash and training directory. Use a new artifact directory for re-export to preserve verified versions. Generic unrestricted pickle deserialization is not used.

Reference NPZ requires explicit `fps=50`, `ref_dof_pos=[T,29]`, `ref_global_translation=[T,1,3]`, and `ref_global_rotation_quat=[T,1,4]` (xyzw). Non-finite values, unnormalized quaternions and declared joint orders that do not match are rejected. The seven motions used here lack joint-name fields; the existing Unitree SDK order is therefore explicitly assumed and recorded in sidecars. That assumption does not extend to other data. Derivatives and endpoint handling follow the training source implementation. Preprocessing preserves the original NPZ.

## Isolated build and runtime checks

Run from `holodeploy`:

```bash
export SUPERMIMIC_ARTIFACTS="$HOME/holodeploy_data/supermimic_hour1"
export LD_LIBRARY_PATH="$HOME/miniconda3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$HOME/miniconda3/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
bash scripts/build_supermimic.sh
export PYTHONPATH="$SUPERMIMIC_ARTIFACTS/bindings${PYTHONPATH:+:$PYTHONPATH}"
export HOLODEPLOY_RS_BIN="$SUPERMIMIC_ARTIFACTS/build-target/release/holodeploy-rs"
for kind in mlp transformer; do
  artifact="$SUPERMIMIC_ARTIFACTS/$kind"
  .venv/bin/python scripts/verify_supermimic.py native \
    --artifact "$artifact" --output "$artifact/verification" \
    --bindings "$SUPERMIMIC_ARTIFACTS/bindings"
  "$HOLODEPLOY_RS_BIN" model-check "configs/controllers/supermimic_$kind.yaml" \
    --robot configs/robots/unitree_g1.yaml --print-sha
done
```

The build uses a separate `CARGO_TARGET_DIR` and does not overwrite `bin/`, the original `rust/target/` or the extension in `.venv`. The `miniconda3/lib` above provides this machine's C++ library dependency; other machines must use their own matching runtime libraries. Adding registrations in source may trigger the old extension's source-fingerprint freshness check. Explicitly select the new bindings for this feature. These environment variables apply only to the current shell.

No-action preflight requires the prepared motion's hash:

```bash
export SUPERMIMIC_CLIP="$SUPERMIMIC_ARTIFACTS/mlp/clips/arm_wave.npz"
export SUPERMIMIC_CLIP_SHA256=$(sha256sum "$SUPERMIMIC_CLIP" | cut -d' ' -f1)
"$HOLODEPLOY_RS_BIN" preflight configs/profiles/sim_supermimic_mlp.yaml --skip-dds
```

For Transformer, use its own `clips/` and `sim_supermimic_transformer.yaml`. These checks and the reported runs use CPU ONNX Runtime. Orin JP5, CUDA, TensorRT and quantization have not been validated by them. Static-input timings from `model-check` check local structure; they do not measure the target device's complete control cycle.

## Closed-loop simulation and visualization

Still in `holodeploy`:

```bash
.venv/bin/python scripts/simulate_supermimic.py --kind mlp --clip arm_wave
.venv/bin/python scripts/simulate_supermimic.py --resume
```

The second command runs all seven motions for both models, reusing completed results whose hashes match. If the default directory already contains these results, add `--resume` to the first command too, or choose a new `--output`. The runner automatically selects bindings from the artifact directory and requires passing export/native parity reports covering the current clip. Only `hal.kind=mujoco` is allowed; real DDS is never started.

Default visualization entrypoint: `$HOME/holodeploy_data/test_supermimic_holomotion/supermimic_hour1/index.html`. Each `mlp|transformer/<clip>/` contains:

- `simulation.mp4`: 25 fps, 960×544, showing model, time, FSM, height, tilt and outcome.
- `states.npz`: 50 Hz state trajectory and joint errors; `profile.json`: resolved configuration for this run.
- `summary.json`: original/model/prepared hashes, ACTIVE coverage, joint RMSE, falling phase, exceptions and state transitions.
- `episodes/`: native recorder output. Full reproduction additionally requires the hash-pinned prepared NPZ and profile.

The user's original root `index.html`, `previews/` and old v2 videos are preserved. The new reference feature is an in-process extension and is absent from the Frame/5 recording wire format. Episode files alone cannot reconstruct the reference source.

## Validation boundaries and exit risks

Simulation uses HoloDeploy's G1 43DOF MuJoCo assets and PD HAL. These differ from the training MuJoCo-Warp / Unitree actuator model and the training evaluator's reference-state reset. This entrypoint requests standup at 0.2 s and activation at 3.5 s. At the end it requests the original HOLD and observes another four seconds. SuperMimic has no extra standing policy; HOLD follows the existing FSM's `STANDUP -> HOLD` return-to-standing process.

Reports distinguish falls during tracking from falls during exit. The offline diagnostic criterion is root height below 0.45 m or base tilt above 45°; runtime safety thresholds are unchanged. `tracking_completed_without_fall` means ACTIVE coverage of at least 99%, no tracking-phase fall under that criterion, and no runtime exception. `sequence_completed_without_fall` additionally requires no fall during exit observation. Neither is an accuracy acceptance criterion, proof of matching dynamics, or real-robot safety evidence.

Training dynamics, initial state, calibration, standing policy and safe exit behavior require independent checks, followed by new simulation under pinned configuration and separate target-device latency acceptance. Any real-robot action still requires explicit authorization immediately before execution. This delivery starts no real robot.

## Real-robot deployment: offline clips aligned with the v2.0 real_g1 workflow

This section follows the real_g1 deployment chain in `holomotion_v2_deploy.md`, adding gantry and shadow (no-output) offline-clip paths for SuperMimic. It covers offline playback only. The 1334-dimensional prepared reference features (730 goal + 604 canonical template) are generated offline by `export_supermimic.py`. Live references are described below; the v2 13-frame window cannot be passed directly to SuperMimic.

### Prerequisite: export the final three-hour checkpoint

Real-robot deployment selects final `checkpoint_final.pt` rather than first-hour `checkpoint_hour_1.pt`. The two training directories are downloaded locally into the repository root:

- `mlp_training/`: `checkpoint_final.pt`, `specification.json`, `source_snapshot`.
- `transformer_training/`: the same files.

These local artifacts remain excluded from version control. Export and per-frame verification follow the first-hour procedure with different checkpoint paths and SHA-256 values:

```bash
# MLP
checkpoint="$HOME/holomotion/mlp_training/checkpoint_final.pt"
expected=f60252f60c8a8c415553d036a4ed3d6b89414ebd50a066ff9e0677e8fe0d9a2a
# Transformer
checkpoint="$HOME/holomotion/transformer_training/checkpoint_final.pt"
expected=5d8c9976bff80cf78915abb175f82a4271b301a12307e68879e92068583ba187
```

Artifact root: `$HOME/holodeploy_data/supermimic_final`, with `mlp` / `transformer` subdirectories. The `model` / `manifest` defaults in `configs/controllers/supermimic_{mlp,transformer}.yaml` point to `supermimic_final`. Override them with `SUPERMIMIC_{MLP,TRANSFORMER}_MODEL` / `_MANIFEST` if needed.

Final ONNX SHA-256 values:

| Model | `policy.onnx` SHA-256 |
| --- | --- |
| MLP | `8b97edccf9aae4e20fdc8d65b8d85542d0cc2801bc048352648675057d6d806d` |
| Transformer | `bc866f1cd963b265867eaad14fbeea567307ac97084bcfd3eefb9ee91cf2d997` |

### Real-robot profiles

Four profiles follow the v2 real_g1 structure: process-mode guard, remote `select` / `L2+R2` emergency stop, standing hold gains, pinned model, robot_stream and episode server 18081.

| Profile | Purpose |
| --- | --- |
| `real_g1_supermimic_mlp_clip.yaml` | MLP gantry offline clip, real `unitree_hg` HAL |
| `real_g1_supermimic_transformer_clip.yaml` | Transformer gantry offline clip |
| `real_g1_supermimic_mlp_shadow.yaml` | MLP no-output shadow, `shadow: true` |
| `real_g1_supermimic_transformer_shadow.yaml` | Transformer no-output shadow |

Compared with v2, `sources.clip` uses `supermimic_clip`; `clip` points to `supermimic_final/{mlp,transformer}/clips/arm_wave.npz`. Explicit `SUPERMIMIC_CLIP_SHA256` is mandatory and fails closed; use the prepared clip's SHA-256. Current no-backpack profiles enable shared joystick walking: R1 selects the independent walker, and A returns to the chosen tracker after stopping. See [walking and replay](joystick_replay.md).

### Workstation no-action checks

```bash
cd <HoloMotion>/holodeploy
.venv/bin/holodeploy validate configs/profiles/real_g1_supermimic_mlp_clip.yaml
HOLODEPLOY_RS_BIN=.../build-target/release/holodeploy-rs \
  .venv/bin/holodeploy model-check configs/controllers/supermimic_mlp.yaml \
    --robot configs/robots/unitree_g1.yaml --print-sha
```

`model-check` passed for both final models on CPU ONNX Runtime: MLP step 0.60 ms, Transformer step 0.33 ms, against a 20 ms budget. Target-device latency (Orin JP5 / TensorRT) needs separate acceptance; local CPU results do not establish its control-cycle timing.

### Gantry robot startup order

The following are actuating commands; execute only after explicit authorization immediately before the action:

```bash
# 1) 机器人挂吊架，双脚离地，遥控器 debug 模式（L2+R2）
# 2) 预检（只读，不发送动作）
holodeploy-rs preflight configs/profiles/real_g1_supermimic_mlp_clip.yaml

# 3) 终端 A：guard 拥有 lowcmd
holodeploy-guard run configs/profiles/real_g1_supermimic_mlp_clip.yaml --confirm-real

# 4) 终端 B：SuperMimic 运行，播放离线 clip
SUPERMIMIC_CLIP=~/holodeploy_data/supermimic_final/mlp/clips/arm_wave.npz \
SUPERMIMIC_CLIP_SHA256=$(sha256sum ~/holodeploy_data/supermimic_final/mlp/clips/arm_wave.npz | cut -d' ' -f1) \
holodeploy-rs run configs/profiles/real_g1_supermimic_mlp_clip.yaml --confirm-real
```

Remote controls: `start` = stand up; `A` = activate SuperMimic (clip begins at frame 0); `B` = hold; `L1` = damp; `select` or `L2+R2` = emergency stop. Playback holds its last frame at the end; leaving ACTIVE rewinds it.

### No-output shadow validation

```bash
UNITREE_NIC=enP2p1s0 holodeploy-rs preflight configs/profiles/real_g1_supermimic_mlp_shadow.yaml
holodeploy-guard run configs/profiles/real_g1_supermimic_mlp_shadow.yaml          # 终端 A
UNITREE_NIC=enP2p1s0 holodeploy-rs run configs/profiles/real_g1_supermimic_mlp_shadow.yaml --duration 60
curl -XPOST localhost:18081/events -d '{"event":"standup"}'   # 然后 "activate"
```

The shadow HAL creates no lowcmd publisher. Commands are recorded under `joint_cmd/*`.

### Real-robot safety boundaries

- The user confirmed that SuperMimic offline NPZ and v2 teleoperation worked on hardware. This fix did not rerun those workflows, and those earlier results do not establish acceptance of the new live SuperMimic chain below.
- Both gantry and shadow stages must pass. Before actuating, confirm the gantry, control ownership and emergency stop on site.
- `--confirm-real`, guard, watchdog and remote emergency stop remain active. Static preflight does not replace complete DDS preflight; `--skip-dds` does not waive it for actuating startup.
- See “Validation boundaries and exit risks” for HOLD return-to-standing risks. SuperMimic has no separate standing policy; the FSM uses `STANDUP -> HOLD`. Torque-continuous handover plus three seconds of preparation mitigates this, but some longer first-hour simulation clips still fell during return-to-standing. Re-simulate the final models before hardware operation.
- Any real-robot action requires explicit authorization immediately before execution.

## Live-reference teleoperation deployment

This new chain does not inherit acceptance from offline NPZ or v2 hardware success. Use new Rust binaries and bindings that include the fix; older installed extensions are insufficient.

### Implementation and key differences

```text
Operator XR → body_poses :6003 → HoloRetarget → reference_qpos :6002
  └─追踪状态/按钮/急停监督                    ↓
                              SuperMimic 22 帧窗口 → 1334 维规范参考 → ONNX
```

`sources.live.operator` embeds the existing `operator_xr` `holomotion` mode to manage headset sessions, skeleton publishing, tracking validity, buttons and emergency stop. Its 13-frame reference is supervisory only and **never enters the SuperMimic policy**. The separate `supermimic_live` receiver subscribes to the same endpoint and rebuilds a 22-frame window.

- The **604-dimensional template** matches offline `reference_features()`: identity robot pose, zero velocity/action and canonical default-joint template. Reference yaw and future rotations remain in world coordinates; robot orientation is applied once, inside ONNX.
- The **730-dimensional goal** uses ten future frames at offsets 1,3,...,19. Linear and joint velocities use central differences; angular velocity uses the shortest relative-quaternion rotation, avoiding a full-turn spike across ±180°.
- Only 50 Hz is accepted. `blend_in_s` must be zero: blending joints/root without recomputing all 1334 features is incorrect. An old-window blend-in cannot hide activation failures. Existing activation-error gates remain active.

### Teleoperation latency

The window contains one past frame, the current frame, 19 future frames and a central-difference tail: **22 frames** total. The current frame trails the newest received frame by **20 frames = 400 ms**, correcting the old 380 ms description. Headset, retargeting and network latency are additional. After startup or tracking recovery, XR window gates must pass before the SuperMimic window fills; 400 ms is not a startup preparation estimate.

### Real-robot profiles

| Profile | Purpose |
| --- | --- |
| `real_g1_supermimic_mlp_operator.yaml` | MLP gantry live teleoperation |
| `real_g1_supermimic_transformer_operator.yaml` | Transformer gantry live teleoperation |
| `real_g1_supermimic_mlp_operator_shadow.yaml` | MLP real state input without lowcmd output |
| `real_g1_supermimic_transformer_operator_shadow.yaml` | Transformer real state input without lowcmd output |

`SUPERMIMIC_LIVE_ENDPOINT` configures both supervision and reference source, defaulting to `tcp://127.0.0.1:6002`. Update the sidecar configuration too if the endpoint changes. Deployment planning identifies embedded XR and declares `operator-xr` / `holoretarget` dependencies. Direct `holodeploy-rs run` does not automatically start the sidecar.

### No-action validation and simulation

```bash
holodeploy-rs validate configs/profiles/real_g1_supermimic_mlp_operator.yaml
holodeploy-rs plan configs/profiles/real_g1_supermimic_mlp_operator.yaml

# 先按上文隔离构建并设置 PYTHONPATH，使用新的 bindings。
.venv/bin/python scripts/simulate_supermimic_live.py \
  --kind mlp \
  --clip "$HOME/holodeploy_data/test_supermimic_holomotion/arm_wave.npz" \
  --artifacts "$HOME/holodeploy_data/supermimic_final" \
  --output "$HOME/holodeploy_data/supermimic_live_validation"
```

Run Transformer separately with a changed `--kind`. The simulation script permits only MuJoCo; its PUB uses a random loopback port rather than the actual sidecar's :6002. Manual ticks follow wall-clock 50 Hz timing and account for the 400 ms reference delay. At the end, reference publication stops and the script checks return to HOLD. The output directory must not already exist, preserving prior evidence. `summary.json` requires ACTIVE coverage, no exception, no fall and eventual HOLD. Remaining in HOLD without ever activating cannot pass.

On the target, run complete preflight first, then use a separate shadow session to validate headset input, inference, tracking loss and recovery. Shadow preserves the original activation-error gates; the reference must be close to the current robot pose. Before any actuating session, confirm control release, gantry and emergency stop, and obtain separate immediate authorization. This document grants no startup authorization.

### Teleoperation safety boundaries

- On invalid tracking, reference timeout or window reset, old features stop reaching the policy. ACTIVE requests the existing HOLD path and latches out automatic recovery. HOLD preparation may run policy in STAND before handing over to guard; it does not imply immediate zero torque.
- The SuperMimic controller additionally rejects `reference_stale` even with a current timestamp. Protective emergency stop/damp is never filtered.
- Recovery requires a refilled window and explicit operator reactivation. The headset left-stick click retains HOLD→STAND→teleop switching; dual-stick held emergency stop, remote B/HOLD and L1/damp protections remain active.
- The implementation exits teleoperation on loss rather than reusing v2 short-freeze and KEEP behavior.
- Tests and remaining unaccepted items are in the validation record. Software tests and simulation do not establish acceptance of a physical headset, target timing or real-robot safety.
- Any actuating teleoperation requires explicit authorization immediately before execution.
