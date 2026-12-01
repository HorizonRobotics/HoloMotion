# 接口约定

[English](README.md) | 简体中文

这些文档描述保留的数据布局。当前部署范围是 HoloMotion 身体控制；
协议字段或通用类型不意味着启用了范围之外的服务。
此次文档清理不改变数据结构或版本。
实际布局变更必须同步代码、编解码器／测试并更新版本。

| 约定 | 版本 | 保留的实现／范围 |
| --- | --- | --- |
| [CommandFrame](command_frame.zh-CN.md) | `holodeploy.frame/5` | 核心类型／编解码器；当前控制器仅使用其声明的通道 |
| [Operator XR](operator_xr.zh-CN.md) | `holodeploy.operator_xr/7` | `rust/crates/hd-io/src/operator`、`hd-runtime/src/control.rs` |
| [Operator Blueprint](operator_blueprint.zh-CN.md) | `holodeploy.operator_blueprint/1` | `hd-io/src/operator/ui`；身体会话关闭外部采集 UI |
| [HoloMotion VR](holomotion_vr.zh-CN.md) | `holodeploy.holomotion_vr/6` | `hd-io/src/operator`、HoloRetarget 参考路径 |
| [原始 Operator 遥操作](operator_teleop.zh-CN.md) | `holodeploy.operator_teleop/1` | `hd-protocol/src/teleop.rs`、`hd-io/src/operator/teleop.rs` |
| [模型资源](model_assets.zh-CN.md) | `holodeploy.model_assets/1` | `hd-core/src/assets.rs`、`python/holodeploy/core/assets.py` |
| [部署计划](deployment_plan.zh-CN.md) | `holodeploy.deployment_plan/2` | `hd-app/src/deployment.rs`；计划检查不构成运行时授权 |

另外两种保留格式直接由源码描述，不另设 Markdown 规范：

- `holodeploy.episode/2`：[Rust 记录器](../rust/crates/hd-io/src/recorder.rs)和
  [Python 记录器](../python/holodeploy/collection/recorder.py)，用于运行时状态片段。
- `holodeploy.robot_stream/9`：[共享编解码器](../rust/crates/hd-protocol/src/robot_stream.rs)，
  用于保留消费者使用的机器人状态遥测。

当前 HoloMotion 范围之外的历史手册不属于现行约定入口。
所列结构中的兼容字段不代表支持文档所述 HoloMotion 流程之外的部署。
