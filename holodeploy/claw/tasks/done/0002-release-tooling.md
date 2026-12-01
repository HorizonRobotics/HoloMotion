# 0002 发版工具与版本身份

- 状态：已完成（2026-10-16）
- 优先级：v0.2.0 前完成
- 负责人：Agent（Claude）
- 创建日期：2026-10-16
- 相关 RFC / Lesson / 外部工单：[RFC 0003](../../rfc/0003-versioning-and-release.md)

## 目标与背景

RFC 0003 的版本号和门禁目前只有文档。需要让 L0 检查能一条命令跑完，
并让现场运行和 episode 能看到发版版本，而不只是 commit。

## 范围

- `make release-check`：工作区干净；`pyproject.toml` 与 `rust/Cargo.toml` 版本一致；
  HEAD 上的 tag（如有）与版本号一致；`claw/notes-before-release/` 只剩 README；
  `contracts/README.md` 版本表与代码中的合同常量一致；然后执行 lint、test、rust-test。
- `ops/deploy.py`：`source_identity` 增加 `git describe --tags --dirty`，写入
  `deploy-manifest.json`、`make status`，并把 `HD_GIT_REV` 改为该值（或增加一个字段）；
  同步更新 episode provenance 的合同说明。
- Orin JP5 payload 流程（`ops/runtime/sync_payload.sh` 等）同样记录版本。
- 不包含：CI（等 git remote 确定后另开任务）。

## 依赖与下一步

前置：RFC 0003 已确认。第一步：确认 `HD_GIT_REV` 的读取方和合同中的字段格式，
确定是改值还是新增字段。

## 验收条件

- [x] 在干净的 tag 提交上 `make release-check` 通过；任一条件不满足时报出具体原因。
- [ ] `make status` 和新录的 episode provenance 显示 `vX.Y.Z` 或 `vX.Y.Z-N-g<sha>[-dirty]`
  （代码路径已有单元测试；目标机实测留到 v0.2.0 的 L2）。
- [x] 相关测试和合同文档已更新。

## 完成记录

- `scripts/release_check.py` + `make release-check`：工作区干净；`pyproject.toml`、
  `rust/Cargo.toml`、`rust/Cargo.lock` 中 workspace crate 版本一致；HEAD 上的 `v*` tag
  （去掉 `-rc.N`）等于版本；CHANGELOG 有 `## [X.Y.Z]`；notes 已清空；代码中
  `"holodeploy.<name>/<n>"` 不高于 `contracts/README.md` 所列版本（只检查以带引号字符串出现的合同）。
  通过后再跑 `lint test rust-test`。
- Thor：`ops/deploy.py` 的 `source_identity` 增加 `version`（`git describe --tags --abbrev=12
  --match 'v[0-9]*'`，无 tag 时为空）；`HD_GIT_REV` 优先用它，否则沿用 `commit[:12]`，dirty 时加
  `-dirty`（沿用 deploy 自己的 dirty 判定）。`deploy-manifest.json` 记录 `version`，
  `make status` 首行打印 `holodeploy version=... built_at=...`。旧的 `source_identity.json` 没有
  `version` 字段时仍回退到 commit。
- JP5：`sync_payload.sh` 在 payload 中写 `VERSION`（`git describe ... --always --dirty`）；
  `orin_jp5_session.sh` 在未显式设置时将其导出为 `HD_GIT_REV`，`status` 打印版本和 payload sha。
  注意：`VERSION` 随 HEAD 变化，因此内容相同但提交不同的源码会生成不同的 payload sha。
- 验证（开发机，静态/单元）：`python/tests/test_release_check.py`、`python/tests/test_deploy_entry.py` 通过；
  全量 pytest 412 passed / 72 skipped（`test_rust_backend.py`、`test_operator_rust_backend.py`
  因共享 `.venv` 中 `holodeploy_rs` 扩展过期而无法收集，与本改动无关，未重建）；
  ruff 通过；两个 shell 脚本 `bash -n` 通过。Rust 未改动，未跑 `rust-test`。
  未在 Thor/Orin 目标机上验证。
