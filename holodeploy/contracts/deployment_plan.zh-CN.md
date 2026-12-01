# 部署计划（`holodeploy.deployment_plan/2`）

[English](deployment_plan.md) | 简体中文

读取配置后，`holodeploy-rs plan` 解析声明，不打开模型产物、驱动或套接字，也不启动服务。
版本 2 保留已有组件、依赖、端点、启停顺序、启动决策及平台／安全字段，并新增
`model_assets`：元素为 `{owner, manifest, verified:false, verification_owner}` 的列表。
每份清单遵循 [model_assets/1](model_assets.zh-CN.md)。所有者为 `controller` 或
`source.<name>`；计划记录校验责任，但不验证文件。
后端要求属于声明，不是可用性证明。

当前 Orin 会话选择 v2 身体配置，并关闭外部采集／手部服务。
其记录模式启用运行时状态记录，而非旧版采集图。通用计划中的兼容字段不会授权
已移除的服务，也不会使旧配置成为受支持部署。
启动器应使用已解析字段，不应根据模型名称推断依赖。
检查计划不代表授权驱动机器人，也不能替代完整预检。
