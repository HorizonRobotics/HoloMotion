# HoloMotion 文档

[English](README.md) | 简体中文

从[项目 README](../README.zh-CN.md)开始。下表链接当前用户指南；各页顶部均提供 `English | 简体中文` 语言切换。

| 流程 | 指南 |
| --- | --- |
| 工作站依赖 | [环境安装](environment_setup.zh-CN.md) |
| 动作准备 | [HoloSMPL](../holosmpl/README.zh-CN.md)、[HoloRetarget](../holoretarget/README.zh-CN.md)、[重定向流程](motion_retargeting.zh-CN.md)、[文件格式](holomotion_motion_file_spec.zh-CN.md) |
| HoloMotion-1.5 | [三阶段训练](holomotion_1_5_training.zh-CN.md)、[三套榜单评测](../holomotion/scripts/evaluation/official_benchmarks.md)、[部署](../holodeploy/docs/controller/supermimic_heft.zh-CN.md#holomotion-15-最终策略) |
| HoloMotion-2 指令跟随 | [训练](train_motion_tracking.zh-CN.md)、[仿真与评测](evaluate_motion_tracking.zh-CN.md)、[部署](../holodeploy/docs/controller/holomotion_v2_deploy.md) |
| 部署 | [HoloDeploy](../holodeploy/README-zh.md)、[部署概览](realworld_deployment.zh-CN.md)、[运行时用户指南](../holodeploy/docs/README.md) |
| 拳击 | [HoloBoxing](../holoboxing/README.zh-CN.md) |

## 语言约定与原文保留范围

英文页显示 `English | 简体中文`，中文页显示 `English | 简体中文`。语言链接指向对应完整指南。命令、标识符、协议字段、哈希和实测数值在两版中保持相同技术含义。按各指南声明的验证边界使用；翻译不会新增仿真或真机验收结果。

当前用户指南、组件 README、部署契约和版本概览均提供中英文对应页。以下来源保留原始语言和措辞：

- `AGENTS.md`、其 `CLAUDE.md` 软链接和 `.agents/skills/**`：规范的机器/Agent 工作流指令。另建翻译指令可能造成工具行为冲突。
- 第三方 `SOURCE.md`、`THIRD_PARTY_NOTICES.md`、许可和 `holodeploy/rust/third_party/**`：来源追溯与法律原文，非官方翻译不能替代权威措辞。
- 协议 schema、配置文件与源码：可执行机器契约，不做正文翻译；面向用户的契约说明另设双语文档。

开发知识与决策见 [HoloDeploy claw](../holodeploy/claw/CLAW.md)。保留的上游历史可能描述本 HoloMotion 抽取版之外的组件；当前支持的操作以 [HoloDeploy 用户文档](../holodeploy/docs/README.md)为准。

模型和动作数据集均为外部产物。使用各指南链接的 Hugging Face 来源，并遵守来源的访问和再分发条款。不要将模型、开源动作数据集或 1 MB 及以上文件加入本 Git 仓库。
