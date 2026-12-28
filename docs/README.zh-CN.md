# HoloMotion 文档

[English](README.md) | 简体中文

从[项目 README](../README.zh-CN.md)开始。除另有说明外，请在 HoloMotion 仓库根目录运行命令。
HoloMotion-1.5、HoloMotion-2 v2.0（PPO / IsaacLab）与 HoloMotion-2 v2.1（Prior6 + Flow / MJLab）使用不同的运行环境、checkpoint 格式与 ONNX 接口，请按目标版本查阅对应指南。

| 流程 | 指南 |
| --- | --- |
| 源码与配置结构 | [源码分层](source_layout.md)、[配置目录说明](../holomotion/config/README.md) |
| 动作准备 | [HoloSMPL](../holosmpl/README.zh-CN.md)、[HoloRetarget](../holoretarget/README.zh-CN.md)、[重定向流程](motion_retargeting.zh-CN.md)、[文件格式](holomotion_motion_file_spec.zh-CN.md) |
| HoloMotion-2 v2.1（Prior6 + Flow，MJLab） | [预训练模型](v2.1/models.md)、[环境安装](v2.1/environment.md)、[数据准备](v2.1/data.md)、[BC / DAgger / RL 训练](v2.1/training.md)、[HumanTracker 评测与 Flow5 ONNX](v2.1/evaluation.md)、[部署](v2.1/deployment.md) |
| HoloMotion-2 v2.0（PPO，IsaacLab） | [环境安装](environment_setup.zh-CN.md)、[训练](train_motion_tracking.zh-CN.md)、[仿真与评测](evaluate_motion_tracking.zh-CN.md)、[Sim2Sim](mujoco_sim2sim.zh-CN.md)、[HoloDeploy 部署](../holodeploy/docs/controller/holomotion_v2_deploy.md) |
| HoloMotion-1.5 | [三阶段训练](holomotion_1_5_training.zh-CN.md)、[三套榜单评测](../holomotion/scripts/evaluation/official_benchmarks.md)、[部署](../holodeploy/docs/controller/holomotion_1_5_deployment.zh-CN.md) |
| 部署运行时 | [HoloDeploy](../holodeploy/README-zh.md)、[部署概览](realworld_deployment.zh-CN.md)、[运行时用户指南](../holodeploy/docs/README.md) |
| 拳击 | [HoloBoxing](../holoboxing/README.zh-CN.md) |
| 维护者检查 | [开源发布检查](open_source_release_check.md) |

## 语言约定与原文保留范围

英文页显示 `English | 简体中文`，中文页显示 `English | 简体中文`（`docs/v2.1/` 指南目前提供英文版）。命令、标识符、协议字段、哈希和实测数值在两版中保持相同技术含义。按各指南声明的验证边界使用；翻译不会新增仿真或真机验收结果。

- `AGENTS.md`、其 `CLAUDE.md` 软链接和 `.agents/skills/**`：规范的机器/Agent 工作流指令。另建翻译指令可能造成工具行为冲突。
- 第三方 `SOURCE.md`、`THIRD_PARTY_NOTICES.md`、许可和 `holodeploy/rust/third_party/**`：来源追溯与法律原文，非官方翻译不能替代权威措辞。
- 协议 schema、配置文件与源码：可执行机器契约，不做正文翻译；面向用户的契约说明另设双语文档。

当前支持的部署操作与契约说明见 [HoloDeploy 用户文档](../holodeploy/docs/README.md)与[契约说明](../holodeploy/contracts/README.zh-CN.md)。

模型和动作数据集均为外部产物。使用各指南链接的 Hugging Face 来源，并遵守来源的访问和再分发条款。不要将模型、开源动作数据集或 1 MB 及以上文件加入本 Git 仓库。
