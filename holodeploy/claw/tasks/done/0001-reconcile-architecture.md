# 0001 核对架构文档与当前实现

- 状态：已完成
- 优先级：待评估
- 完成日期：2026-10-16
- 创建日期：2026-10-15
- 来源：本次 claw 初始化时的文档核对

## 目标与背景

任务登记时的 [架构文档](../../architecture/details.md) 的 Runtime ownership 中仍将
Rust 相机采集列为未移植；当前已有 `hd-collect`、`hd-video` 和
独立采集设计。
读者需要分清旧运行时 recorder 的限制与现行独立采集能力。

## 范围与下一步

逐项核对架构和 Rust crate 地图中的“当前行为 / 未实现”描述。
先对照源码、当前 profile 和专题文档，再修订陈旧段落或注明其仅适用的旧路径。
保留历史验证证据；本任务不修改机器人运行逻辑，也不要求真机动作。

## 验收条件

- [x] 相机采集、独立 collector 与旧 recorder 的边界明确，移植计划不误导当前能力。
- [x] Rust crate 地图与当前工作区一致，相关专题文档可从架构页到达。
- [x] 修订依据链接到源码或现有设计，Markdown 链接与 diff 检查通过。

## 完成记录

已按当前实现同步以下文档：

- [详细架构](../../architecture/details.md)：端到端图、装配、任务/chunk 生命周期、未来轨迹、资产、数据路径、扩展限制和测试来源。
- [中文架构入口](../../architecture/README.md)：当前边界与导航；区分独立相机/MCAP 采集和原生 NPZ recorder。
- [Rust crate 地图](../../../docs/rust.md)：补齐 `hd-protocol`、`hd-adapters` 的职责以及 hand/video/collect 等现有组件。

本轮只修改文档和索引；核对相对链接、锚点、源码引用、Cargo 工作区与 crate 地图，并执行 `git diff --check`。
上一轮模型/软件测试不计为本轮新验证；本轮未执行仿真、模型或真机检查。
通用 typed MCAP、RTC、具体新模型后端和 LeRobot v3 writer 仍保留为未实现边界。
交付随 `feat: add task-aware brain chunks and trajectory contracts` 提交；具体提交与本地合并记录以 Git 历史为准。
