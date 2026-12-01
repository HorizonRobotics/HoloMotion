[English](supermimic_heft.md) | 简体中文

# SuperMimic HEFT 风格 Transformer

此适配器面向使用 `heft_style` 观测、50 Hz 连续四个未来帧和流式 key/value cache 的共享 Transformer。它与已有 SuperMimic 604 维控制器分别实现。历史长度与模型哈希来自导出 checkpoint 的 manifest。

## 导出并准备 clip

使用与 checkpoint 关联的精确训练源码快照。导出会检查全部已记录源码哈希、checkpoint 哈希、架构、输入布局、历史长度及关节顺序。Checkpoint 和导出产物存放在仓库外。

```bash
python holodeploy/scripts/export_supermimic_heft.py \
  --checkpoint /path/to/checkpoint_final.pt \
  --expected-sha256 <checkpoint-sha256> \
  --source-root /path/to/pinned/training-source \
  --clips-dir /path/to/50hz-motion-npz \
  --output /path/to/artifact
```

Clip 必须含 SDK 顺序的 29 个关节、root xyz、xyzw 四元数和显式 50 Hz 采样率。若提供关节名，必须与模型匹配。导出写出 `policy.onnx`、`manifest.json` 和预处理 clip。配置参考源时固定 prepared clip 的 SHA-256。不能替换成 604 维参考或改变帧间隔。

## 无动作检查与仿真

构建工作站运行时和 Rust bindings 后，将 `SUPERMIMIC_HEFT_MODEL`、`SUPERMIMIC_HEFT_MANIFEST`、`SUPERMIMIC_CLIP`、`SUPERMIMIC_CLIP_SHA256` 指向导出文件。启动仿真 profile 前执行以下无动作检查：

```bash
cd holodeploy
.venv/bin/holodeploy validate configs/profiles/sim_supermimic_heft.yaml
.venv/bin/holodeploy model-check configs/controllers/supermimic_heft.yaml --robot robots/unitree_g1.yaml
.venv/bin/holodeploy preflight configs/profiles/sim_supermimic_heft.yaml
```

Clip 与实时仿真 profile 分别为 `sim_supermimic_heft.yaml`、`sim_supermimic_heft_live.yaml`。实时源保留现有 22 帧监督窗口，并单独输出连续四个未来帧。源过期时请求 HOLD；重新激活要求新鲜参考。已有模型身份、guard 和急停检查继续生效。

模型导出与软件测试不构成目标设备或真机验收。任何机器人动作前，应针对所选 checkpoint、动作与参考源分别完成仿真和目标运行时验证。真机 profile 的存在不代表现场动作已经验收。

Linux MuJoCo Python binding 已在 ONNX Runtime 1.23.2 上验证。测试环境中的 ONNX Runtime 1.22.1 在进程退出时崩溃。将 `ORT_DYLIB_PATH` 设为预期运行库。

实际 clip、shadow 和 operator 入口为 `real_g1_supermimic_heft_*`。公共摇杆模式见[行走与 replay 说明](joystick_replay.zh-CN.md)；同一 tracker 的步态跟踪仍使用独立实验仿真入口。

## HoloMotion-1.5 最终策略

从 [HoloMotion-1.5 模型目录](https://huggingface.co/HorizonRobotics/HoloMotion_models/tree/main/HoloMotion_motion_tracking_model_v1.5.0)下载发布文件。部署时配套使用 `exported/policy.onnx` 和 `exported/manifest.json`，并用 `SHA256SUMS` 校验。如果需要从原始 PyTorch 权重自行导出，使用下方命令。

论文的 1,024 专家模型使用 `holomotion_1_5` 控制器。使用报告评测所用的
`checkpoint_final.policy.pt`，运行以下命令生成 ONNX 和部署清单。

```bash
python holodeploy/scripts/export_supermimic_heft.py --holomotion-1-5 \
  --checkpoint "$policy" --expected-sha256 "$policy_sha256" \
  --source-root "$PWD" --output "$artifact_dir" --clips-dir "$clips_dir"

python holodeploy/scripts/verify_supermimic_heft.py \
  --checkpoint "$policy" --source-root "$PWD" --artifact "$artifact_dir"
```

将 `HOLOMOTION_1_5_MODEL` 和 `HOLOMOTION_1_5_MANIFEST` 指向新产物。
模型检查使用 `configs/controllers/holomotion_1_5.yaml`，仿真、离线回放和遥操作
使用 `sim_holomotion_1_5*` 和 `real_g1_holomotion_1_5_*` profiles。离线回放使用这次
导出的动作包。新模型的四个未来参考点为 +1、+6、+11、+16 帧，参考包键为
`holomotion_1_5_reference_v1`。实时源按同一组步距取样。模型使用 8 帧
缓存和参考动作路由，每步计算两个被选中的专家及共享通才。


### Pico Operator

Orin JP5 请按[干净构建和安装指南](../../ops/hdeploy/README.md)部署，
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
python3 holodeploy/scripts/benchmark_supermimic_heft_tensorrt.py \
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
