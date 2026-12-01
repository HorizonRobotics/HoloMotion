# holodeploy 项目知识库

[English](CLAW.en.md) | 简体中文

`claw/` 是人和 Agent 查阅项目知识、决策、实践与待办的统一入口。
参考 `~/ws/conductor/claw` 的分类方式，内容以当前项目为准。

## 从这里开始

1. 先读根目录 [AGENTS.md](../AGENTS.md)，遵守机器人安全规则及仓库约定。
2. 读 [架构说明](architecture/README.md)，定位模块、数据流和详细设计。
3. 修改前查 [RFC 与决策结论](rfc/README.md)、[SOP](sop/README.md) 和 [Lessons](lessons/README.md)。
4. 在 [任务目录](tasks/README.md) 查看和维护待办、验收条件与完成记录。

## 目录职责

| 目录 | 保存什么 | 入口 |
| --- | --- | --- |
| `architecture/` | 当前架构、模块边界、数据流、详细设计；`history/` 保存被替代的方案 | [架构说明](architecture/README.md) |
| `rfc/` | 重要方案、讨论结论、取舍、状态及后续替代关系 | [RFC 索引](rfc/README.md) |
| `sop/` | Agent 可重复执行的开发、审查、诊断实践 | [SOP 索引](sop/README.md) |
| `lessons/` | 有证据的故障复盘、根因与预防方法 | [Lesson 索引](lessons/README.md) |
| `tasks/todo/` | 待办的目标、范围、依赖、验收条件 | [待办列表](tasks/todo/README.md) |
| `tasks/done/` | 已完成任务及验证、交付记录 | [完成记录](tasks/done/README.md) |
| `notes-before-release/` | 发版前必须处理的风险提醒，发版时须清空 | [说明](notes-before-release/README.md) |

## 维护方式

- `docs/` 只面向 holodeploy 用户：安装、部署、操作、配置与数据导出手册。
  设计、实现细节、验证记录等开发文档放在 `claw/`；`contracts/` 继续定义版本化协议。优先链接，不整篇复制。
- 新的项目知识按上述分类写入 `claw/`；改动实现时同步更新相关说明和索引。
- 架构描述当前行为；RFC 区分提案和已形成的结论；任务描述将来要做的事。
  不把建议写成已批准决定，也不把历史测试结果当作本次验证。
- 结论注明来源与适用范围；被新结论替代时保留历史记录并链接替代项。
- SOP 不改变根目录安全规则。静态检查、仿真、真机无驱动和真机动作的结果分别报告。
- 不提交模型、私有站点配置、凭据、完整视频或大体积运行产物；文档记录必要的校验值与证据位置。
