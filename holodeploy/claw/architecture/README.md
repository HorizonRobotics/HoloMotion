# HoloMotion 本体部署架构

[English](README.en.md) | 简体中文

本目录对应 HoloMotion v2 本体迁移版。支持范围与现场操作以
[v2 部署说明](../../docs/controller/holomotion_v2_deploy.md) 为准；实现细节见
[详细架构](details.md)。历史审查不等于当前功能清单或验收结果。

## 主链路

```text
离线 clip ────────────────────────────┐
Operator XR → HoloRetarget → qpos 流 ─┤
                                    ↓
参考窗口 → HoloMotion controller → Guard → Unitree HAL → G1 本体
                  ↓
             状态 episode / 诊断
```

- 默认控制器为 `holomotion_link`，使用无负载 G1 v2 profile。
- 参考窗口使用机器人关节顺序；根四元数在运行时采用 wxyz。
- 原生 Rust policy 负责参考、推理与记录；独立 guard 持有真机 HAL 和 LowCmd 写入权。
- MuJoCo 使用 `hd-py` 与 Python HAL，复用 Rust 控制器和 guard 抽象。
- v1.4.1 控制器保留用于参考；模型和观测不能与 v2 混用。
- SuperMimic 实时入口使用独立 22 帧规范参考及内嵌 XR 监督，不复用 v2 的策略窗口；
  参考丢失后走有界 HOLD 并要求重新激活，见 [RFC 0006](../rfc/0006-supermimic-live-reference.md)。
- 无背包 real v2/SuperMimic profile 在公共 Controller 工厂包装 joystick controller：
  主模型继续跟踪原参考，STAND 使用独立 Transformer 行走模型，正常 tick 仅执行一个模型；
  不交接 Unitree 原生控制权，见 [RFC 0008](../rfc/0008-shared-joystick-controller.md)。

## 当前边界

本体入口只启动当前 HoloMotion 控制与参考链路。
保留的协议字段和历史配置只说明源码兼容结构，不证明已裁剪模块可运行。
`make record` 记录本体运行状态，旧 MCAP replay 命令明确停用。

控制权释放、真机启动和停止均有独立安全边界。普通 v2 HOLD 会先进行有界 STAND 准备；
STAND 仍运行策略，Guard HOLD 才停止策略。急停、damp、故障和 watchdog 不等待准备阶段。

## 进一步阅读

- [Rust 构建与 CLI](../../docs/rust.md)
- [Orin 会话与进程管理](../../docs/controller/holomotion_orchestration.md)
- [HoloRetarget 实现](hd_retarget.md)
- [现存契约索引](../../contracts/README.md)
- [guard/policy 分工](../rfc/0001-rust-guard-policy.md)
- [v2 有界 HOLD 准备](../rfc/0005-bounded-hold-preparation.md)
- 验证与变更记录

文档更新不构成仿真或真机验证。现有证据的配置、模型、硬件和时间范围必须分别保留。
