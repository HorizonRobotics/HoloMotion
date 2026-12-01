# Lessons

[English](README.en.md) | 简体中文

记录真实问题得到的可复用经验。事实、假设、修复和验证范围分开，
没有证据的推测不写成根因。

- [真机部署问题与解决方案汇总](2026-10-15-real-robot-deployment-pitfalls.md)：
  汇总两个 Conductor 任务的 20 条平台、外设、网络、时钟与运行时经验，注明适用范围及待验收项。
- [Rust 遥操参考重采样回跳与历史隔离](2026-10-30-retarget-interpolation-continuity.md)：
  修复插值时钟就绪时的回跳，以及坐标切换、短暂丢追踪后的旧数据混用；仅完成离线验证。
- [模板](template.md)：新增时使用 `YYYY-MM-DD-short-title.md`，
  并更新本索引。

形成稳定操作步骤后链接到 SOP；形成长期架构结论后链接到 RFC，
避免同一结论在多个文件中分别维护。
