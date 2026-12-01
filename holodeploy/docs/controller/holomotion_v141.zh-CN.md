[English](holomotion_v141.md) | 简体中文

# HoloMotion v1.4.1 动作跟踪

本页介绍保留的 `holomotion_motion` 控制器与官方无负载 G1 仿真 profile。当前部署入口默认使用 HoloMotion v2（`holomotion_link`）；机器人操作见 [v2 部署](holomotion_v2_deploy.md)。两者观测布局不同，不能互换模型或验证结果。

## 实现与范围

以下路径相对于 `holodeploy`。

| 组件 | 实现 |
| --- | --- |
| 控制器 | `rust/crates/hd-controllers/src/holomotion.rs` |
| 参考窗口 | `rust/crates/hd-adapters/src/holomotion.rs` |
| 离线 clip | `rust/crates/hd-app/src/holomotion_clip.rs` |
| 实时 ZMQ 参考 | `rust/crates/hd-app/src/zmq_reference.rs`、`rust/crates/hd-io/src/holomotion_ref.rs` |
| 控制器配置 | `configs/controllers/holomotion_v141.yaml` |
| 无负载仿真 | `configs/profiles/sim_holomotion_v141.yaml` |

使用 Rust 运行时。MuJoCo 通过 `hd-py` 和 Python 仿真器 HAL 运行；冻结的 Python controller registry 未实现 `holomotion_motion`。源码中可能仍有历史负载 profile，但它们不属于本文的部署流程。

## 模型与 ONNX 契约

官方无负载 checkpoint 为 `model_16200.onnx`。配置路径是 `models/holomotion_v141/model_16200.onnx`，可用 `HOLOMOTION_V141_MODEL` 覆盖。`configs/controllers/holomotion_v141.yaml` 固定的 SHA256 为：

```text
2aabb53bd86b1860dd07b24d02710f4b988f9c201655becb45a2378604599ad7
```

权重不进入 Git。`HOLOMOTION_V141_DIR` 为 `make models` 选择含 `exported/model_16200.onnx` 的发布目录，见[模型资产](../../models/README.md)。控制器启用 `require_pinned_sha256`；仓库内仿真 profile 关闭重复的加载时检查。该仿真覆盖不能用作真机验证流程。

| 方向 | 名称 | 类型/形状 |
| --- | --- | --- |
| 输入 | `obs` | float32 `[1, 604]` |
| 输入 | `past_key_values` | float32 `[1, 2, 1, 32, 4, 64]` |
| 输入 | `step_idx` | int64 `[1]` |
| 输出 | `actions` | float32 `[1, 29]` |
| 输出 | `present_key_values` | 与输入 cache 相同 |

MoE 诊断输出不用于控制。必需 ONNX 元数据包括 `joint_names`、`default_joint_pos`、`action_scale`、`joint_stiffness`、`joint_damping`、`rope_max_seq_len`。关节名必须是机器人 29 个关节的排列。模型顺序显式映射到机器人顺序；元数据提供默认姿态、动作缩放和 PD gains。

## 参考窗口

每个有效窗口按机器人关节顺序包含 13 行：

```text
row 0: previous | row 1: current | rows 2..11: ten future frames | row 12: derivative tail
joint_reference: 13 x 29, radians
root_reference:  13 x 7, world xyz in metres followed by quaternion wxyz
reference_dt:    0.02 seconds
```

尾帧为最后一个被观测未来帧的中心差分提供样本。缺数组、形状错误、非有限值或与 `reference_fps` 不符的时间步长都直接报错，不能要求自动补齐。

跟踪开始后若参考缺失或过期，所有行冻结在最后当前姿态。策略继续推理并保留 cache；这不会进入 Guard HOLD、damping 或独立速度策略。没有有效参考时拒绝激活。

实时 `QposRing` 需要 13 帧才能提供窗口。在 50 Hz 下，其当前行比最新输入落后 11 个样本。ZMQ 接收器检查报文布局和帧索引、补齐有限间隙，并在大间隙或 producer 重启后重建窗口。Producer 与 consumer 必须对齐时序和关节顺序，见 [HoloRetarget](../teleop/holoretarget_sidecar.zh-CN.md)。

### 离线 clip

当前 loader 接受以下 motion NPZ 字段：

| 字段 | 布局 |
| --- | --- |
| `ref_dof_pos` | `[T, 29]`，机器人关节顺序 |
| `ref_global_translation` | `[T, Nb, 3]`，body 0 为 root |
| `ref_global_rotation_quat` | `[T, Nb, 4]`，文件四元数为 **xyzw** |
| `fps` | 可选标量；必须与配置的 50 Hz 一致 |

Loader 将 root 四元数转换为运行时的 wxyz。窗口在首尾样本处截断。激活前提供首帧；激活开始播放；离开 ACTIVE 会倒带。`loop: false` 时到达末尾保持最后姿态。该流程不使用已移除的 MCAP replay 命令。

## 观测与循环状态

604 维 float32 观测为 `134 current + 10 × 47 future`。未来项按 **term-major** 排列。

| 偏移 | 项 |
| --- | --- |
| 0–38 | 当前参考重力、局部 root 速度、29 关节角与 root 高度 |
| 39–46 | 参考/机器人 yaw 误差 sin/cos、机器人投影重力和 gyro |
| 47–133 | 相对模型默认姿态的关节角、关节速度及上一原始动作 |
| 134–423 | 十个未来参考关节向量 |
| 424–523 | 未来高度、重力及局部 root 线/角速度 |
| 524–543 | 未来/当前参考 yaw 差 sin/cos |
| 544–603 | 机器人系中的未来 root 朝向，rotation-6D |

参考导数来自均匀窗口。进入动作时从机器人与当前参考捕获 yaw 对齐；仅 RoPE cache 重置不会重新捕获。`present_key_values` 输入下一次推理。在 `step_idx >= rope_max_seq_len - rope_reset_margin` 的推理前，重置 cache 与位置索引。激活重置 cache、上一动作及参考/对齐状态，不重新加载模型。

目标为 `action * action_scale + default_joint_pos`，再映射回机器人顺序。独立 guard 继续执行状态检查、位置限制和 gain 限制。不要为重现历史运行而修改限制。

v1.4.1 控制器还保留 `stand_walk` 步态库实现。它不是独立速度策略 checkpoint，v2 默认摇杆入口使用独立行走模型；同一 v2 tracker 的步态跟踪另有实验仿真入口。不要把历史 v1 仿真当作 v2 验收。

## 工作站验证

先完成[工作站准备](../quickstart.md)，构建原生运行时并重建 `hd-py`。从 `holodeploy` 使用匹配模型和 clip：

```bash
rust/target/release/holodeploy-rs validate configs/profiles/sim_holomotion_v141.yaml
rust/target/release/holodeploy-rs model-check configs/controllers/holomotion_v141.yaml --robot robots/unitree_g1.yaml --print-sha
rust/target/release/holodeploy-rs preflight configs/profiles/sim_holomotion_v141.yaml
.venv/bin/holodeploy run configs/profiles/sim_holomotion_v141.yaml --backend rust --duration 6
```

前三条分别检查配置、模型和 preflight；最后一条运行 MuJoCo 仿真。Profile 在仿真中脚本化执行 standup 和 activation。成功运行不能证明实体稳定性或真机安全。支持的机器人流程见[当前 v2 部署](holomotion_v2_deploy.md)，不能使用旧 v1.4.1 硬件流程或历史性能值代替验收。
