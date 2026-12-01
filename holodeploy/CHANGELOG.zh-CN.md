# 变更记录

[English](CHANGELOG.md) | 简体中文

本页描述仓库内仅供 HoloMotion 使用的抽取版。保留的上游变更记录记录早期上游版本；这些版本不能定义本抽取版的功能范围或真机验收状态。

## [0.2.0] — 未发布的 HoloMotion 抽取版

### 运行时与模型

- 部署实现位于仓库根目录 `holodeploy/`，包含 G1 29 自由度本体运行时、独立 guard、Unitree HAL 和工作站 MuJoCo 路径。
- HoloMotion v2.0 使用 link-policy 部署路径。保留的 v1.4.1 控制器单独说明，用于参考和仿真。
- SuperMimic HEFT 适配器提供校验源码哈希的导出流程、模型/参考检查和配套训练配方。精确参考产物与验证范围见[控制器指南](docs/controller/holomotion_1_5_deployment.zh-CN.md)。
- 当前运行时提供离线 clip，以及 Operator XR → HoloRetarget → 参考窗口链路的文档。运行时状态记录与历史采集/重放服务有不同范围。

### 文档与产物

- 当前用户文档提供中英文对应页，使用 `English | 简体中文` 切换。
- 模型权重、checkpoint 和动作数据集存放在 Git 外。数据来源通过 Hugging Face 链接；在对应 manifest/配置中用哈希固定模型身份。
- 历史证据和第三方 notices 保留原文与适用范围。翻译覆盖和原文保留规则见[文档索引](../docs/README.zh-CN.md)。

### 安全与验证

guard、watchdog、激活门槛和急停要求仍是运行时契约的一部分。静态检查、CPU 推理、MuJoCo、目标设备检查和真机验收是不同阶段。请使用当前[部署指南](docs/controller/holomotion_v2_deploy.md)与各模型文档；本变更记录不新增任何验收结论。
