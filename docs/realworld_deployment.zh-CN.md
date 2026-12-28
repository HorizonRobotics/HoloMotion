# HoloDeploy：HoloMotion-1.5 与 HoloMotion-2

[English](realworld_deployment.md) | 简体中文

部署实现位于仓库根目录的 [holodeploy/](../holodeploy/README-zh.md)。它提供 G1 29 自由度运行时、参考源、控制器检查、guard、工作站仿真和 Orin 部署流程。

- **HoloMotion-1.5：**使用 [1,024 专家模型导出与检查指南](../holodeploy/docs/controller/holomotion_1_5_deployment.zh-CN.md)。
- **HoloMotion-2（v2.0 PPO）：**先阅读[工作站快速入门](../holodeploy/docs/quickstart.md)，再阅读 [HoloMotion-2 中文部署指南](../holodeploy/docs/controller/holomotion_v2_deploy.md)或[英文版](../holodeploy/docs/controller/holomotion_v2_deploy.en.md)。
- **HoloMotion-2（v2.1 Prior6 + Flow）：**关于 Flow5 ONNX 接口边界与部署状态，参见 [v2.1 真机部署说明](v2.1/deployment.md)。
- **实时遥操：**阅读 [Orin 进程与参考流指南](../holodeploy/docs/controller/holomotion_orchestration.zh-CN.md)。

模型、checkpoint 和动作数据集均存放在 Git 外。使用对应 manifest 记录的模型和动作哈希，先完成无动作检查与仿真，再开展目标设备验证。
