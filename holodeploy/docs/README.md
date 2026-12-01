[English](README.en.md) | 简体中文

# HoloMotion 用户文档

本目录只提供当前本体部署的安装、仿真和操作入口。设计与历史记录见 [claw/](../claw/CLAW.md)。

## 安装与运行

| 文档 | 内容 |
| --- | --- |
| [quickstart.md](quickstart.md) | 工作站环境、模型、无动作检查与 MuJoCo 仿真 |
| [rust.md](rust.zh-CN.md) | 当前 Rust workspace、构建、CLI 与 guard/policy 边界 |
| [HoloMotion-2 从零部署](controller/holomotion_v2_deploy_from_scratch.md) / [English](controller/holomotion_v2_deploy_from_scratch.en.md) | Orin JP5 安装、构建与同步 |
| [HoloMotion-2 本体部署](controller/holomotion_v2_deploy.md) / [English](controller/holomotion_v2_deploy.en.md) | 模型、FK、状态切换、预检与验收边界 |
| [Orin 本体运行时](controller/holomotion_orchestration.zh-CN.md) | 当前会话入口、进程管理、授权与停止 |
| [SuperMimic HEFT 控制器](controller/supermimic_heft.zh-CN.md) | HoloMotion-1.5 与早期 HEFT 策略的导出、模型检查和仿真 |
| [SuperMimic 原始基线](controller/supermimic_hour1.md) | MLP/Transformer 导出、离线/实时参考接口与验证边界 |
| [HoloMotion-1（1.4.1 版） 控制器](controller/holomotion_v141.zh-CN.md) | 保留的无负载控制器接口与参考仿真，不是默认 HoloMotion-2 部署 |

## 遥操作

| 文档 | 内容 |
| --- | --- |
| [Operator XR](teleop/operator_xr.zh-CN.md) | 头显输入、状态与接口说明 |
| [HoloMotion VR](teleop/holomotion_vr_teleop.zh-CN.md) | 身体参考、交互与 HoloMotion 模式 |
| [HoloRetarget sidecar](teleop/holoretarget_sidecar.zh-CN.md) | 参考动作生成与重定向 |

遥操作接口中保留的旧版/兼容功能不代表当前 HoloMotion-2 入口启用了相应服务。
HoloMotion-2 操作范围以本体部署说明和实际 session profile 为准。

## 边界

- 机器人部署入口选择 [Makefile.operator-holomotion-g1](../ops/makefiles/Makefile.operator-holomotion-g1)，
  工作站选择 [Makefile.workspace](../ops/makefiles/Makefile.workspace)；见 [Makefile 说明](../ops/makefiles/README.md)。
- `record` 用于运行时状态记录。
- 离线动作使用 clip profile。

[行走与 replay 操作](controller/joystick_replay.zh-CN.md)：R1 行走、松杆站稳后 A 播放动作。
