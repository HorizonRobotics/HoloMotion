# 0007 SuperMimic 摇杆行走

- 状态：Proposed
- 提出日期：2026-10-30
- 需求：用户要求在 SuperMimic 离线动作与摇杆行走之间切换。

## 背景与边界

原 clip profile 禁用 remote locomotion；SuperMimic STAND 只有回站参考。
普通 HOLD 的准备阶段也会进入 STAND，通用“进入摇杆控制模式”语音造成误导。
本变更不交还 Unitree 内置控制、不创建第二个 LowCmd 写入者，也不修改模型、
Guard、watchdog、激活误差或急停权限。

## 建议方案

- 同一个 SuperMimic 控制器使用已有 gait library 生成 22 帧参考，再按现有
  SuperMimic 1334 维契约编码。步态在 robot order 生成，按 manifest 映射模型顺序。
- STAND 的回站渐变完成后才响应速度；限制线速度、角速度、加速度和参考领先角。
- 新的可选 walk profile：R1 进入 STAND/行走（替代本 teleop profile 不使用的
  DAgger takeover），A 返回 clip；要求先松杆、
  指令速度归零。B 保持 HOLD 语义，准备阶段强制零速度，包括收到 B 的同一 tick。
- HOLD_PREPARE 独立播报“正在回站”，不再混称摇杆模式。原 clip profile 仍不行走。
- `stand_walk` 未配置或禁用时保持原行为；profile composition 仅在明确启用时
  允许 SuperMimic 接收 remote/keyboard 速度。

## 备选方案

切回 Unitree 原生行走需要独立的控制权交接协议，不能和现有 Guard 并行发布；
本次不实现此方案。仅修改 locomotion 为 true 缺少步态与参考适配，不是可用方案。

## 验证与落地条件

单元检查、真实模型推理、规范参考对照、MuJoCo 的前后/侧移/转向、松杆停止与
clip 切换分别记录。目标 TensorRT 无动作检查与真实机器人验收是独立门禁。
不得因一种模型或方向通过就默认开启所有变体；已有 MLP 侧移响应不足的仿真
结果需要明确保留。真机动作需要执行前现场确认。

## 讨论结论

用户确认需要切到行走控制；实现选择同控制器生成参考。是否将某个模型设为
真机默认行走入口仍取决于逐模型验证与现场验收，当前不宣称已经完成实机验证。
