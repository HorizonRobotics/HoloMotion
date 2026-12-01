# HoloMotion 本体运行时架构

[English](details.md) | 简体中文

本文描述 `holodeploy` 中保留的 HoloMotion 实现。操作边界以 [v2 部署指南](../../docs/controller/holomotion_v2_deploy.md)为准。

## 组合与参考

`hd-app` 解析配置，构造 controller、source、guard 连接和 I/O。`validate` 检查组合；`plan` 描述部署图。两者均不能证明产物可用、provider 就绪或物理安全。显式 adapter 和 action contract 防止对不兼容参考静默补零或重新解释。

默认 controller 为 `holomotion_link`（v2）。工厂还保留 `holomotion_motion`（v1.4.1）、`hold` 和 `onnx_tracker`。随仓库提供的 v2 路径为：

```text
motion NPZ -> holomotion_clip -----------+
Operator XR -> HoloRetarget -> qpos ZMQ --+-> 13-row reference window
                                             -> HoloMotion inference
                                             -> guard-filtered joint command
```

参考数组使用机器人关节顺序，根四元数为 wxyz。文件与 XR wire 格式可能使用 xyzw；转换应在 loader/adapter 中完成，不能隐式更改 controller 约定。形状、有限数、帧身份、采样与就绪检查都属于此边界。

v2 的 1378 维观测使用仓库中的训练 FK 导出与动作入口 yaw 对齐。v1.4.1 构造的是不同的 604 维观测。模型 metadata、权重与递归状态布局必须匹配所选 controller。参见 [v1.4.1](../../docs/controller/holomotion_v141.zh-CN.md) 和 [v2](../../docs/controller/holomotion_v2_deploy.md)。

## 运行时所有权与支持路径

| 层 | 职责 |
| --- | --- |
| Policy（`holodeploy-rs`） | source、仲裁、参考处理、模型推理、状态记录与状态报告 |
| Guard（`holodeploy-guard`） | 机器人 FSM、激活 epoch、就绪门控、安全过滤与 HAL 所有权 |
| Unitree HAL | LowState 接收、LowCmd 写入、传输 watchdog 与遥控急停 |
| HoloRetarget sidecar | 将 XR 骨架输入转换为带时间的参考流 |
| Python / `hd-py` | MuJoCo HAL 和仿真 Rust binding；不替代部署 policy 循环 |

真机 profile 要求 `guard.mode: process`，policy 不直接写 LowCmd。guard 不依赖模型推理。嵌入式仿真通过 `GuardPort` 使用同一个 `GuardCore`。

Python controller 循环保留为支持的 null/MuJoCo 场景的冻结参考，不实现 HoloMotion v1.4.1/v2 controller registry。HoloMotion MuJoCo 使用 `holodeploy run --backend rust` 与重新构建的 extension。

## Guard IPC 与故障边界

guard 与 policy 通过 Unix-domain socket 交换带帧消息。状态消息包含序号/时间、FSM 状态与激活 epoch；policy 回复携带匹配身份、就绪/事件和可选关节命令，同时提供 policy 心跳。错误 epoch 或不健康 policy 的命令不得成为硬件目标。

guard 检查过期/无效机器人状态、倾斜与关节速度，并过滤命令有限数、关节限位和增益。独立超时层覆盖：

- policy 连接与心跳丢失。
- 缺失或过期的已接受 policy 命令。
- 控制线程卡顿时 HAL writer 命令新鲜度。
- 面向硬件 writer 的遥控急停。

policy 失联时区分 ACTIVE 与站立状态：ACTIVE 必须进入配置的保护路径；STANDUP/HOLD 可保留站立命令，同时锁存故障并阻止激活。历史实测延迟不保证适用于当前硬件。guard 进程自身死亡后的电机板行为仍需物理验证。

保留所有超时、watchdog、激活门控和遥控急停路径。不得为了让模型或文档示例通过而放宽安全限值。

## v2 STAND 与 HOLD

STAND 是策略参考模式，策略仍在运行。当前 v2 profile 的普通 HOLD 请求先使用 `runtime.hold_prepare_s: 3.0` 准备，再以 `guard.hold_torque_continuity: true` 交给 guard。guard 切换时序和限值在配置中显式声明。

力矩连续切换按上一条有效 PD 力矩和新站立增益计算起始目标，继续应用 effort 与位置限值。不修改 ONNX 权重或最终 HOLD 姿态。急停、阻尼、故障和 watchdog 不等待普通 HOLD 准备。通用默认值和 v1.4.1 profile 不会静默改成 v2 行为。参见 HOLD 记录。

## 启动与停止

Orin 会话解析 body profile，验证 payload/container 身份、时钟、产物、provider 与 retarget 就绪。会动作的启动需要现场授权和 START。静态 preflight 在授权控制权释放前执行，完整 DDS preflight 在释放后执行。释放内置控制可能撤掉物理支撑，因此支架与急停必须提前就绪。参考 sidecar 和 guard/policy 启动仍被监督。

停止使用所属进程身份，不使用宽泛的进程名匹配。操作员应先让机器人处于安全状态；单纯结束进程不是安全站立策略。当前顺序与命令见 [Orin 运行时](../../docs/controller/holomotion_orchestration.zh-CN.md)。

## 记录与兼容边界

保留的 recorder 保存运行时 episode（`holodeploy.episode/2`）：`meta.json`、分块 `ticks_*.npz` 和 `events.jsonl`。Rust/Python recorder 分别位于 `hd-io/src/recorder.rs` 与 `python/holodeploy/collection/recorder.py`。body 会话的 `record` 模式在激活时启用状态记录。

本体运行时支持文档中的控制与参考路径。旧 MCAP replay CLI 明确报错；离线动作 clip 仍受支持。通用 action/asset/UI schema 可能保留旧字段；字段存在不代表服务受支持，也不能据此启用旧启动器分支。文档清理不改变 wire 版本。

## 验证

配置检查、模型检查、单测、仿真、无 writer 硬件检查和经用户确认的真机结果应分别报告。正常退出或 `last_fault=None` 不能证明物理稳定。不能把历史 v1.4.1 或平台测量视为 v2 部署验收。

构建说明见 [Rust 运行时](../../docs/rust.zh-CN.md)；保留证据见记录索引。本次文档更新不宣称新增软件运行时、仿真或真机验证结果。
