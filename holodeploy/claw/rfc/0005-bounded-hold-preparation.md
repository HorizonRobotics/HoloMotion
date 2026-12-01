# 0005：v2 有界 HOLD 准备与力矩连续交接

[English](0005-bounded-hold-preparation.en.md) | 简体中文

状态：Proposed（2026-10-27，针对本次修复需求的方案代码已实现并通过工作站回归与仿真；未获独立设计确认，未真机验收）。

## 问题与证据

v2 默认入口无背包。原版 HOLD 从实测关节位置重新起步，切入高刚度站立 PD 时会撤掉支撑力矩：4.5 s 右踝从约 15.65 Nm 变为 0.18 Nm。
只保持切换瞬间力矩解决了该时刻，但 5.5、6.5、8.5 s 的动态姿态仍会倒地，不能把单点通过当成修复。
先发 `stand`，3 s 后再发 `hold`，配合力矩连续交接，三个动态场景均稳定到 30 s；最终实际进入 Guard HOLD，模型没有永久留在 ACTIVE。

## 方案与边界

- v2 profile 显式启用 `runtime.hold_prepare_s: 3.0` 与 `guard.hold_torque_continuity: true`；通用默认值为 0 / false，保留 v1.4.1 及其他控制器的原版切换行为。
- 普通 `hold` 在 ACTIVE 时先进入控制器 STAND，日志明确说明策略仍在运行；固定期限后发送原 Guard HOLD，继续原 STANDUP 插值，最终停止策略推理。
- 重复 HOLD 不延长期限；成功恢复 teleop、显式 stand 或保护事件取消待执行 HOLD。被拒绝的 activate 不会取消停止请求。新保护事件优先于到期 HOLD。
- 急停、damp、zero_torque、模型异常、IPC 断连与 watchdog 始终使用原保护路径，不进入准备阶段。
- 不支持 STAND 时直接使用原 Guard HOLD，不假装已经进入静态 HOLD。
- Guard 依据最近有效命令在当前状态的 PD 力矩，换算新站立增益下的插值起点；先约束到电机 effort，后续仍走原关节、增益、站立力矩限幅。
- 不更改 wire contract，不添加新的 Guard FSM 模式，不关闭模型 SHA 校验或安全限值。
- 真机未验收；准备阶段不是急停，不保证任意运动或负载都能无支撑安全停止。

## 验证结果

Guard 回归覆盖不同增益、速度/前馈、effort 限制和关闭配置；Runtime 回归覆盖固定期限、重复请求、取消、拒绝 activate、保护优先、模型失败和无 STAND 支持。最终 Guard/Runtime 共 123 项通过。
无背包 v2 在 3.6、4.0、4.5、5.5、6.5、8.5 s 请求 HOLD，各运行 30 s，均实际结束于 Guard HOLD 且未倒地；策略推理在交接后停止。v1.4.1 保留原路径并回归。Python 共 31 项通过，包含四组自动 MuJoCo 回归。
详情和未验收边界见验证记录。
