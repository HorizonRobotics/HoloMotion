# Tasks and to do

English | [简体中文](README.md)

Use `tasks/todo/` and `tasks/done/` as in the reference project so pending work and
completion records remain traceable in Git.

- [To do](todo/README.en.md)
- [Completed](done/README.en.md)
- [Task template](template.en.md)

Copy the template to `todo/NNNN-short-title.md` for a new task. Numbers are unique
across the directory and are not reused after completion. Pending statuses may be
unscheduled, ready, in progress or blocked; record dependencies and verifiable
acceptance criteria without inventing owners, schedules or external issues.

After completion, add actual validation results and delivery commit/PR, move the
file to `done/` with its original number, and update both indexes and references.
Link related external tickets when they exist; initializing this directory does
not automatically create external tickets.
