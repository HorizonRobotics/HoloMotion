[English](holomotion_1_5_deployment.md) | 简体中文

# HoloMotion-1.5 部署

## 使用 Pico Operator 真机遥操

只读遥操检查前，先[在 Pico 上安装 Operator](../teleop/operator_xr.zh-CN.md#在-pico-上安装-operator)。

按 [Orin 安装与配置指南](holomotion_1_5_orin.md)准备部署目录。在机器人上进入该目录后，先运行预检、模型检查和只读遥操，再按指南启动正式会话。

```bash
./holodeploy-teleop --check
./holodeploy-teleop --model-check
./holodeploy-teleop --shadow
# Start the live session after completing the on-site checks.
./holodeploy-teleop
```

## HoloMotion-1.5 最终策略

从 [HoloMotion-1.5 模型目录](https://huggingface.co/HorizonRobotics/HoloMotion_models/tree/main/HoloMotion_motion_tracking_model_v1.5.0)下载发布文件。部署时配套使用 `exported/policy.onnx` 和 `exported/manifest.json`，并用 `SHA256SUMS` 校验。如果需要从原始 PyTorch 权重自行导出，使用下方命令。

论文的 1,024 专家模型使用 `holomotion_1_5` 控制器。使用报告评测所用的
`checkpoint_final.policy.pt`，运行以下命令生成 ONNX 和部署清单。

```bash
python holodeploy/scripts/export_holomotion_1_5.py --holomotion-1-5 \
  --checkpoint "$policy" --expected-sha256 "$policy_sha256" \
  --source-root "$PWD" --output "$artifact_dir" --clips-dir "$clips_dir"

python holodeploy/scripts/verify_holomotion_1_5.py \
  --checkpoint "$policy" --source-root "$PWD" --artifact "$artifact_dir"
```

将 `HOLOMOTION_1_5_MODEL` 和 `HOLOMOTION_1_5_MANIFEST` 指向新产物。
模型检查使用 `configs/controllers/holomotion_1_5.yaml`，仿真、离线回放和遥操作
使用 `sim_holomotion_1_5*` 和 `real_g1_holomotion_1_5_*` profiles。离线回放使用这次
导出的动作包。新模型的四个未来参考点为 +1、+6、+11、+16 帧，参考包键为
`holomotion_1_5_reference_v1`。实时源按同一组步距取样。模型使用 8 帧
缓存和参考动作路由，每步计算两个被选中的专家及共享通才。


### Pico Operator

Orin JP5 请按[干净构建和安装指南](holomotion_1_5_orin.md)部署，
完成模型和只读检查。Operator 发送 `pico_bd_24` 人体骨架。
HoloRetarget 发布 50 Hz G1 `reference_qpos` 轨迹。Rust 实时源只打包
`holomotion_1_5_reference_v1`，四个偏移与训练相同。导出的 Actor 将
该参考包、本体感知和上一帧动作组装为训练所用的观测。最远引用是当前
参考帧之后 320 ms。实时参考缓冲与单步推理时延分别测量。

## Jetson TensorRT 验证

部署前先用 `model-check` 确认目标设备上的 `holodeploy-rs` 已注册
`holomotion_1_5`。若提示 unknown controller，请安装支持该控制器的运行时。

在上面的验证命令中追加 `--fixture-output "$artifact_dir/replay.npz"`，
生成经过数值校验的 CPU 回放。将 ONNX、manifest 和回放文件复制到目标设备，
在目标设备上构建 engine。下面对应 JetPack 5 自带 TensorRT 8.5 的 FP32
配置与工作区上限。

```bash
trtexec --onnx="$artifact_dir/policy.onnx" --noTF32 --memPoolSize=workspace:512 \
  --saveEngine="$artifact_dir/policy.fp32.trt" --buildOnly
python3 holodeploy/scripts/benchmark_holomotion_1_5_tensorrt.py \
  "$artifact_dir/policy.fp32.trt" "$artifact_dir/replay.npz" --atol 1e-4
```

回放需要目标设备上的 TensorRT Python 绑定、NumPy 和 `libcudart`。
它对比 CPU 基准的动作、观测和末帧 KV 缓存，并报告预热后的单步
P50/P95/P99。计时包含主机传输和 KV 缓存回传。回放使用固定合成输入，
不会启动机器人控制器。

如需比较 FP16，用 `--fp16` 另建 engine，使用同一份回放先验证精度。
构建通过和 `trtexec` 耗时仅提供性能证据。验证原生控制器时，设置
`HOLODEPLOY_TRT_BACKEND=native`，使用 HEFT 的 `tensorrt` provider
执行 `model-check`。
