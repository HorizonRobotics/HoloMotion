# HoloMotion 部署运行时

[English](README.md) | 简体中文

本目录提供 HoloMotion 的 G1 29-DoF 部署运行时。默认路线为无背包 G1 + Orin JP5；
工作站 MuJoCo 通过 Python 仿真 HAL 使用 Rust 控制器。

## 模型支持

- **HoloMotion-2：**参见[快速开始](docs/quickstart.md)和[HoloMotion-2 部署指南](docs/controller/holomotion_v2_deploy.md)。
- **HoloMotion-2.1：**参见 [v2.1 启动、换模型与切换跟踪点](docs/controller/holomotion_v21_deploy.md) 和 [模型接口说明](../docs/v2.1/deployment.md)（`kind: holomotion_v21_flow`）。
- **HoloMotion-1.5：**参见 [1,024 专家模型导出与检查指南](docs/controller/holomotion_1_5_deployment.zh-CN.md)。

## 当前支持范围

- HoloMotion-2 link-policy 控制，显式检查模型身份与参考动作。
- 离线 motion clip，以及 Operator XR → HoloRetarget → `reference_qpos` 遥操作。
- 独立 guard/policy 进程、激活门槛、watchdog 和遥控急停。
- 运行时状态 episode 和状态诊断。
- HoloMotion-1（1.4.1 版） 无负载控制器作为参考和仿真实现保留，不是默认真机入口。


## 文档入口

| 任务 | 文档 |
| --- | --- |
| 工作站安装与仿真 | [快速开始](docs/quickstart.md) |
| Orin 从零安装 | [中文](docs/controller/holomotion_v2_deploy_from_scratch.md) / [English](docs/controller/holomotion_v2_deploy_from_scratch.en.md) |
| HoloMotion-2 部署与验收边界 | [中文](docs/controller/holomotion_v2_deploy.md) / [English](docs/controller/holomotion_v2_deploy.en.md) |
| HoloMotion-2.1 启动、换模型与切换跟踪点 | [中文](docs/controller/holomotion_v21_deploy.md) / [English](docs/controller/holomotion_v21_deploy.en.md) |
| 本体进程生命周期 | [Orin 运行时](docs/controller/holomotion_orchestration.zh-CN.md) |
| 构建与 CLI | [Rust 运行时](docs/rust.zh-CN.md) |
| 模型文件 | [模型目录](models/README.zh-CN.md) |
| 全部用户文档 | [文档索引](docs/README.md) |
| 协议与契约 | [契约](contracts/README.zh-CN.md) |

## 安全与验证

`make prepare` 是无动作准备；机器人部署目录的 `make run` 启动本体 VR，`make start` 是 `run` 的别名。
真机启动必须有现场确认、交互 START、匹配的模型与参考、完整预检和独立 guard。
控制权释放本身也可能撤掉原厂支撑。

工作站和机器人使用不同 Makefile，应按各自指南操作。编译、无动作检查、仿真通过都不等于
真机验收。当前 HoloMotion-2 与 SuperMimic 模型已完成本地软件和 MuJoCo 检查，目标设备与真机验证仍未完成。

模型、机器人本地配置和运行数据不提交。
