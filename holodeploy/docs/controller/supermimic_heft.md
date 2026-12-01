English | [简体中文](supermimic_heft.zh-CN.md)

# SuperMimic HEFT-style Transformer

This adapter targets a shared Transformer using `heft_style` observations,
four consecutive future frames at 50 Hz, and a streaming key/value cache. It
is separate from the existing SuperMimic 604-dimensional controller. The
history length and model hash come from the exported checkpoint manifest.

## Export and prepare a clip

Use the exact training source snapshot associated with the checkpoint. Export
checks every recorded source hash, the checkpoint hash, architecture, input
layout, history and joint order. The checkpoint and exported artifacts stay
outside the repository.

```bash
python holodeploy/scripts/export_supermimic_heft.py \
  --checkpoint /path/to/checkpoint_final.pt \
  --expected-sha256 <checkpoint-sha256> \
  --source-root /path/to/pinned/training-source \
  --clips-dir /path/to/50hz-motion-npz \
  --output /path/to/artifact
```

The clip must have 29 SDK-ordered joints, root xyz and xyzw quaternion, and
an explicit 50 Hz rate. If joint names are present they must match the model.
The export writes `policy.onnx`, `manifest.json` and prepared clips. Pin the
prepared clip's SHA-256 when configuring the source. Do not substitute a
604-dimensional reference or change the frame spacing.

## No-action checks and simulation

After the workspace runtime and Rust bindings are built, set
`SUPERMIMIC_HEFT_MODEL`, `SUPERMIMIC_HEFT_MANIFEST`, `SUPERMIMIC_CLIP` and
`SUPERMIMIC_CLIP_SHA256` to the exported files. Use the following no-action
checks before starting the simulation profile:

```bash
cd holodeploy
.venv/bin/holodeploy validate configs/profiles/sim_supermimic_heft.yaml
.venv/bin/holodeploy model-check configs/controllers/supermimic_heft.yaml --robot robots/unitree_g1.yaml
.venv/bin/holodeploy preflight configs/profiles/sim_supermimic_heft.yaml
```

The clip and live simulation profiles are `sim_supermimic_heft.yaml` and
`sim_supermimic_heft_live.yaml`. The live source retains the existing 22-frame
supervision window and emits the four consecutive future frames separately.
A stale source requests HOLD; reactivation requires a fresh reference. The
existing model identity, guard and emergency-stop checks remain in force.

Model export and software tests do not establish target-device or robot
acceptance. Validate the selected checkpoint, motion and reference source in
simulation and on the target runtime before any robot action. Real clip, shadow and operator profiles are provided as `real_g1_supermimic_heft_*`.
Use the [walking/replay guide](joystick_replay.md) for the shared joystick mode;
the experimental same-tracker walking profiles are simulation entries.

The Linux MuJoCo Python binding was validated with ONNX Runtime 1.23.2.
ONNX Runtime 1.22.1 crashed at process shutdown in the tested environment.
Set `ORT_DYLIB_PATH` to the intended runtime library.

## HoloMotion-1.5 final policy

Download the [HoloMotion-1.5 release files](https://huggingface.co/HorizonRobotics/HoloMotion_models/tree/main/HoloMotion_motion_tracking_model_v1.5.0). For deployment, use `exported/policy.onnx` and `exported/manifest.json` together. Verify both files against `SHA256SUMS`. The commands below are for exporting the original PyTorch policy yourself.

The gated 1,024-expert model uses the `holomotion_1_5` controller.
Export the evaluated `checkpoint_final.policy.pt` and verify the result.

```bash
python holodeploy/scripts/export_supermimic_heft.py --holomotion-1-5 \
  --checkpoint "$policy" --expected-sha256 "$policy_sha256" \
  --source-root "$PWD" --output "$artifact_dir" --clips-dir "$clips_dir"

python holodeploy/scripts/verify_supermimic_heft.py \
  --checkpoint "$policy" --source-root "$PWD" --artifact "$artifact_dir"
```

Set `HOLOMOTION_1_5_MODEL` and `HOLOMOTION_1_5_MANIFEST` to the
exported files. For offline playback, use a clip packed by this export.
The four future offsets are +1, +6, +11 and +16 frames. The reference key
`holomotion_1_5_reference_v1` identifies that layout. The live source
provides the same offsets. The policy uses an eight-frame cache and selects
two residual experts from reference motion at every step.

Use `configs/controllers/holomotion_1_5.yaml` for model checks and the
`sim_holomotion_1_5*` and `real_g1_holomotion_1_5_*` profiles for replay and teleoperation.


### Pico Operator

For Orin JP5, follow the [clean build and install guide](../../ops/hdeploy/README.md)
and run its model and shadow checks. Operator sends
the `pico_bd_24` body skeleton. HoloRetarget publishes the 50 Hz G1
`reference_qpos` trajectory. The Rust live source packs only
`holomotion_1_5_reference_v1` using the same four offsets as the training
pipeline. The exported actor assembles its observation from this packet,
robot proprioception and the previous action. The four offsets reach
320 ms ahead of the selected reference frame. Live reference buffering
and inference timing are measured separately.

## Jetson TensorRT qualification

Check that the target `holodeploy-rs` registers `holomotion_1_5` before
starting deployment. If `model-check` reports an unknown controller, install
a runtime built from a revision that supports this controller.

Generate a verified CPU replay fixture by adding
`--fixture-output "$artifact_dir/replay.npz"` to the verification command above.
Copy the ONNX, manifest and fixture to the target. Build the engine on that
device. The following flags match the native JetPack 5 TensorRT 8.5 engine
builder's FP32 mode and workspace limit:

```bash
trtexec --onnx="$artifact_dir/policy.onnx" --noTF32 --memPoolSize=workspace:512 \
  --saveEngine="$artifact_dir/policy.fp32.trt" --buildOnly
python3 holodeploy/scripts/benchmark_supermimic_heft_tensorrt.py \
  "$artifact_dir/policy.fp32.trt" "$artifact_dir/replay.npz" --atol 1e-4
```

Run the replay with the target's TensorRT Python bindings, NumPy and
`libcudart`. It reports action, observation and final KV-state errors against
the CPU fixture and P50/P95/P99 for a warmed engine step. Timing includes
host transfers and KV feedback. The replay uses fixed synthetic inputs and
does not start a robot controller.

Build a separate engine with `--fp16` only for an explicit precision comparison.
Evaluate the errors against the same fixture before considering that engine
for control. A successful build or `trtexec` timing is performance evidence
only. To verify the controller with the native engine, use `model-check` with
`HOLODEPLOY_TRT_BACKEND=native` and a HEFT controller configured with the
`tensorrt` provider.
