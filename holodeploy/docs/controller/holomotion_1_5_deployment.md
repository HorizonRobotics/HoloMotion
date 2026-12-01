English | [简体中文](holomotion_1_5_deployment.zh-CN.md)

# Deploy HoloMotion-1.5

## Live teleoperation with Pico Operator

[Install Operator on the Pico headset](../teleop/operator_xr.md#install-operator-on-pico) before running the read-only teleoperation check.

Follow the [Orin installation and configuration guide](holomotion_1_5_orin.md). From the installed directory on the robot, run the preflight, model check, and read-only teleoperation check before starting the live session.

```bash
./holodeploy-teleop --check
./holodeploy-teleop --model-check
./holodeploy-teleop --shadow
# Start the live session after completing the on-site checks.
./holodeploy-teleop
```

## HoloMotion-1.5 final policy

Download the [HoloMotion-1.5 release files](https://huggingface.co/HorizonRobotics/HoloMotion_models/tree/main/HoloMotion_motion_tracking_model_v1.5.0). For deployment, use `exported/policy.onnx` and `exported/manifest.json` together. Verify both files against `SHA256SUMS`. The commands below are for exporting the original PyTorch policy yourself.

The gated 1,024-expert model uses the `holomotion_1_5` controller.
Export the evaluated `checkpoint_final.policy.pt` and verify the result.

```bash
python holodeploy/scripts/export_holomotion_1_5.py --holomotion-1-5 \
  --checkpoint "$policy" --expected-sha256 "$policy_sha256" \
  --source-root "$PWD" --output "$artifact_dir" --clips-dir "$clips_dir"

python holodeploy/scripts/verify_holomotion_1_5.py \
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

For Orin JP5, follow the [clean build and install guide](holomotion_1_5_orin.md)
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
python3 holodeploy/scripts/benchmark_holomotion_1_5_tensorrt.py \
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
