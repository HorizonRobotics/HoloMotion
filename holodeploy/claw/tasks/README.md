# 任务与 To do

[English](README.en.md) | 简体中文

沿用参考项目的 `tasks/todo/` 与 `tasks/done/`，让待办与完成记录可在 Git 中追溯。

- [待办列表](todo/README.md)
- [完成记录](done/README.md)
- [任务模板](template.md)

新任务复制模板为 `todo/NNNN-short-title.md`，编号全目录唯一，不因完成而复用。
待办状态可为待排期、可执行、进行中、阻塞；注明依赖与可检查的验收条件，
不要虚构负责人、工期或外部 issue。

完成后补实际验证结果及交付 commit / PR，再原编号移入 `done/`，
更新两个索引和引用。有关联外部工单时记录链接；本目录初始化不自动创建外部工单。
