# RFC 与重要决策

[English](README.en.md) | 简体中文

跨模块架构、协议、安全边界或长期工作流变更，先用 [模板](template.md) 记录问题、选项和验证计划。
讨论形成结论后，在原 RFC 中补齐结论、理由、证据与状态，保留未采纳方案及开放问题。

状态使用：`Proposed`、`Accepted`、`Implemented`、`Rejected`、`Superseded`。
提案没有获确认前保持 Proposed；实现完成后补验证证据。
编号采用 `0001-short-title.md`，新编号取当前最大编号加一，不复用已有编号。

| RFC | 状态 | 结论 |
| --- | --- | --- |
| [0009 SuperMimic 多模型会话](0009-supermimic-session.md) | Implemented（本机） | 独立入口，预加载模型池与持续行走策略，正常 EOF 自动回摇杆；旧启动脚本不变 |
| [0008 通用摇杆行走](0008-shared-joystick-controller.md) | Implemented（本机） | 公共主策略/行走策略切换；15 项仿真通过，目标机与现场动作验收待完成 |
| [0007 SuperMimic 摇杆行走](0007-supermimic-stick-walk.md) | Proposed | 同控制器步态参考、独立行走按键、HOLD 零速度；逐模型验证与实机验收分开 |
| [0006 SuperMimic 实时参考](0006-supermimic-live-reference.md) | Implemented | 22 帧规范参考、XR 组合监督、掉线 HOLD；目标设备与真机另行验收 |
| [0005 v2 有界 HOLD 准备](0005-bounded-hold-preparation.md) | Proposed | 修复地面退出：先策略 STAND，再有界交接到独立 Guard HOLD；不改变急停与 watchdog |
| [0001 Rust guard / policy 分工](0001-rust-guard-policy.md) | Implemented（追记） | 真机 Rust 双进程部署，模型推理与安全控制分离 |
| [0003 版本管理与发版流程](0003-versioning-and-release.md) | Implemented | 整仓 SemVer tag，rc 上分级门禁（L0–L4），P0/P1 为 0 才发版 |

已删除的采集与相机标定 RFC 不再作为本体部署入口；保留现有编号，不重新编号。

以上是从仓库已有设计、实现及验证文档提炼的结论，并非本次新发起或新批准的决策；
整理日期为 2026-10-15，原始讨论与验证细节以各条来源为准。
