# 发版 SOP

[English](05-release.en.md) | 简体中文

版本规则、门禁和“能发”的标准见 [RFC 0003](../rfc/0003-versioning-and-release.md)；
QA 流程见 [04 发版 QA](04-qa.md)。打 tag、push 和真机步骤都需要 Release owner 明确授权。

## 日常开发（每个 PR）

- 改了用户可见的行为，就在 `CHANGELOG.md` 的 `## [Unreleased]` 下追加一行；
  合同版本、模型 sha256、安全相关改动和升级步骤写进对应栏目。纯文档或纯测试改动可以不写。
- 发现需要在发版前处理或确认的风险（迁移、兼容、现场注意事项），在
  `claw/notes-before-release/` 下新建 `{topic}-{YYYYMMDD}.md`。
- 改了合同的，按 AGENTS.md 同时升合同版本和 codec/测试。

## 发版流程

1. **冻结范围**：Release owner 确定要发的 `main` 提交和版本号（规则见 RFC 0003 第 1 节）。
2. **处理 notes**：逐个处理 `claw/notes-before-release/` 中的文件：解决；或由 Release owner
   接受并写明理由；或迁移到 task / Lesson / RFC，然后删除。目录只剩 README 才能继续。
   QA 期间新增的 note 也一样处理，处理完要重新打 rc（只改 notes 时只需重跑 L0）。
3. **发版提交**（在 `main` 上）：
   - `python/pyproject.toml` 的 `version` 和 `rust/Cargo.toml` 的 `workspace.package.version`
     都改为 `X.Y.Z`，更新 `rust/Cargo.lock`（`cargo update -w`）；
   - CHANGELOG 中 `[Unreleased]` 改为 `[X.Y.Z] - YYYY-MM-DD`，补齐固定栏目，
     并新建一个空的 `[Unreleased]`；
   - 提交信息：`release: vX.Y.Z`。
4. **L0**：在发版提交上执行
   ```bash
   git diff --check HEAD~1
   make release-check   # 无未提交的已跟踪改动、版本/Cargo.lock/tag/CHANGELOG 一致、notes 已清空、合同表不落后；重建 release 二进制与 Python 扩展后跑 lint、test、rust-test
   ```
5. **打 rc**：`git tag -a vX.Y.Z-rc.1 -m "vX.Y.Z-rc.1"`。
6. **QA**：按 [04 发版 QA](04-qa.md) 在 rc 上执行本版要求的门禁。不通过 → 在 `main` 修复
   → 如有需要更新发版提交 → 打 `rc.N+1` → 重跑。
7. **发版记录**：写 仿真记录（结构见下），与 QA 报告中的结论一致。
   这份记录在 tag 之后另起一个提交，不影响 tag 的 SHA。
8. **打正式 tag**：在 rc 的同一个提交上执行 `git tag -a vX.Y.Z -m "vX.Y.Z"`。
   有 remote 时执行 `git push origin main vX.Y.Z-rc.N vX.Y.Z`。
9. **部署到现场机器**：从 tag 构建 Orin JP5 payload（`make orin-jp5-cross`），
   通过 `ORIN_HOST=<host> make orin-sync` 同步；目标机 `make status`
   显示 `vX.Y.Z` 且不带 dirty。

## 发版记录模板（仿真记录）

```markdown
# vX.Y.Z

- 结论：通过（P0 0 / P1 0 / P2 n）
- 提交：<sha>（rc：vX.Y.Z-rc.N）；上一版：vA.B.C
- Release owner / QA / 现场安全员：
- 门禁：L0 ✓ L1 ✓ L2 ✓ L3 ✓ L4 ✓（未执行的写原因）
- 平台与机器人：Orin JP5 <host>，G1 <编号>，image <tag>
- 二进制 sha256：见 deploy-manifest.json 摘录
- 模型 sha256：
- 时序基线：控制周期 p50/p99/max，参考帧龄 p99，……
- 已知问题（P2）：
- 证据位置（不提交的原始数据所在机器与路径）：
```

## 热修复

现场 P0 → 在 `main` 上修复（如果 `main` 已有不适合发的改动，就从 tag 开
`release/vX.Y`，修复同时合入 `main`）→ `vX.Y.(Z+1)-rc.1` → L0 + 受影响门禁 + 主流程冒烟 → 发版。

## 回滚

```bash
git checkout vA.B.C
make orin-jp5-cross
ORIN_HOST=<host> make orin-sync
```

如果版本之间合同或数据布局有变化，回滚前查看 CHANGELOG 的升级步骤，
确认旧版本能否读取新版本录制的数据。

## 禁止事项

- 不在 dirty 工作区或功能分支上打 tag，不把 tag 移到其他提交，不删除已发布的 tag。
- 不为了通过门禁放宽 guard、watchdog、`safety.py`、`--confirm-real` 或 sha256 校验。
- 正式状态录制不使用非 tag 版本。
