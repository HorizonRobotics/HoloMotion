# notes-before-release

English | [简体中文](#简体中文)

<a id="english"></a>

## English

Reminders that must be handled before release, following the reference conductor
directory; see the [release SOP](../sop/05-release.en.md).

- One topic per file, `{topic}-{YYYYMMDD}.md`. State what needs confirmation or risk
  reduction before release: contract/data compatibility, upgrade steps, on-site
  considerations, safety-parameter changes, rollback, and so on.
- Create a file as soon as a risk is discovered, for example a review finding or
  a QA result of "pass with known P2 issues".
- An rc tag cannot be created while files other than this README remain. Resolve
  each item, have the release owner accept it with reasons, or migrate it to a
  task/lesson/RFC, then delete the note.
- An empty directory is normal.

## 简体中文

[English](#english) | 简体中文

发版前必须处理的提醒，参考 conductor 的同名目录；流程见[发版 SOP](../sop/05-release.md)。

- 一个主题一个文件：`{topic}-{YYYYMMDD}.md`，写清楚发版前要确认什么或要降低什么风险：
  合同或数据兼容、升级步骤、现场注意事项、安全参数变化、回滚方式等。
- 发现风险就立即新建文件，例如 Reviewer 标记了问题，或 QA 结论为“通过（含已知 P2）”。
- 发版时目录里除本 README 外还有文件，就不能打 rc。每个文件要么已解决，
  要么由 Release owner 接受并写明理由，要么迁移到 task / Lesson / RFC，然后删除。
- 目录为空是常态。
