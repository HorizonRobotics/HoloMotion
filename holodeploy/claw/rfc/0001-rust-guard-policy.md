# 0001 Rust guard / policy 分工

[English](0001-rust-guard-policy.en.md) | 简体中文

- 状态：Implemented（现有实现追记）
- 整理日期：2026-10-15；不代表原始决策日期
- 来源：[架构](../architecture/details.md)、[Rust 运行时](../../docs/rust.md)、
  [仓库规则](../../AGENTS.md)

## 背景

模型推理可能崩溃、阻塞或超时。真机安全控制、HAL 命令刷新和遥控急停
需要独立于推理进程继续工作。

## 已落地结论

- 真机部署使用 Rust，guard 与 policy 分进程；真机 profile 必须使用 process guard。
- Guard 拥有 HAL、FSM、状态检查、安全过滤、激活门控与 latch。
  Policy 执行来源仲裁和控制器，通过 Unix socket 交换状态、命令与心跳。
- HAL writer 保留独立 watchdog 与低层遥控急停，不依赖 policy 控制循环及时执行。
- Policy 失联时按 FSM 状态处理：ACTIVE / DAMPING 阻尼并锁存；
  STANDUP / HOLD 保持站立并锁存。重连本身不能自动恢复激活。
- 仿真使用同一 GuardCore 的 embedded 实现；Python 继续承担仿真、工具和 parity 参考职责。

## 取舍与约束

双进程需要 IPC、会话校验和健康监测；收益是策略崩溃与安全进程隔离。
Unix socket 的 EOF 能暴露进程退出，且策略不能直接损坏 guard 内存。
本条总结现有实现所体现的取舍，不补造历史讨论或投票记录。

## 验证与维护

相关实现和测试位于 `rust/crates/hd-guard`、`hd-runtime`、
`hd-hal-unitree`，详细失败矩阵见来源文档。
本次只整理文档，没有重新执行故障注入或真机验证。

不得为修复运行问题放宽超时、watchdog、急停、激活门控或模型 pinning。
会驱动真机的验证仍须按 AGENTS.md 获得执行前确认。
