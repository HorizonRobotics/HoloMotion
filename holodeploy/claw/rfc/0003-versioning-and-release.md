# 0003 版本管理与发版流程

- 状态：Implemented（2026-10-16，首个走完整流程的版本 v0.2.0）
- 提出日期：2026-10-16
- 负责人 / 讨论参与者：Release owner（项目负责人）确认
- 相关：[QA SOP](../sop/04-qa.md)、[发版 SOP](../sop/05-release.md)、
  [notes-before-release](../notes-before-release/README.md)、[CHANGELOG](../../CHANGELOG.md)、
  [任务 0002](../tasks/done/0002-release-tooling.md)；
  参考 `~/ws/conductor/claw/sop/05_qa.md`、`06_release.md`

## 背景与目标

现状（2026-10-16，`main` = `7adc2b4`）：

- 没有 tag、没有 CHANGELOG、没有 git remote；`pyproject.toml` 和
  `rust/Cargo.toml` 中 `workspace.package.version` 都是 `0.1.0`，一直没改过。
- 能追溯的只有提交级身份：`ops/deploy.py` 的 `source_identity`
  （commit、dirty、`worktree_sha256`）、`deploy-manifest.json` 里的二进制 sha256，
  以及写进 episode provenance 的 `HD_GIT_REV`（`commit[:12]`，可能带 `-dirty`）。
- 已有独立的版本维度：`contracts/` 下每个协议有自己的版本号（`holodeploy.frame/5` 等），
  模型权重在 config 里固定 sha256。
- 验证靠每次单独写的测试计划（如 仿真记录）和
  仿真记录 下的证据，没有统一的“能不能发”标准。

目标：给代码一个人能记住的版本号；明确每个版本发布前测什么、谁拍板、
达到什么标准才能发；现场运行和采集数据能对应到具体版本。

不包含：CI 自动化（目前没有 remote）；合同和模型各自的版本规则（保持现状）。

## 备选方案与取舍

| 方案 | 收益 | 代价 |
| --- | --- | --- |
| A. 只用 commit SHA（现状） | 零成本，provenance 已有 | 人记不住；没法说“回到上一个好版本”；QA 没有基线 |
| B. 每个组件独立版本（Python 包、各 crate、各 image） | 粒度细 | 这些组件总是一起 `make sync && make build` 部署，独立版本只会产生无意义的组合 |
| **C. 整仓一个产品版本 + SemVer tag（推荐）** | 与实际部署单元（整棵源码树）一致；tag 即基线，QA 范围 = `上一个 tag..HEAD` | 需要发版纪律，每版都要过一次门禁 |
| D. 日期版本（CalVer，如 2026.10.1） | 一眼看出时间 | 看不出兼容性，合同或配置的破坏性变化要另外标注 |

## 建议方案

### 1. 版本号

- 整仓一个版本 `MAJOR.MINOR.PATCH`，用 annotated tag `vX.Y.Z` 打在 `main` 上。
- 唯一真值：`python/pyproject.toml` 的 `version` 必须等于 `rust/Cargo.toml` 的
  `workspace.package.version`，在发版提交里一起改。
- 发版候选：`vX.Y.Z-rc.N`，打在准备发布的 `main` 提交上。QA 和上机测试都针对 rc tag；
  rc 通过后在**同一个提交**上打 `vX.Y.Z`。rc 之后如有修复，打 `rc.N+1`，重跑受影响的门禁。
- 1.0 之前（`0.y.z`）：

  | 变化 | 升级 |
  | --- | --- |
  | 新能力、新策略/机器人/硬件支持；任何 `contracts/` 版本号变化；profile/config 布局变化（旧 config 必须修改才能用）；安全参数或 guard/watchdog/FSM 行为变化；模型 sha256 变化 | MINOR |
  | 不改合同、不改 config 布局的 bug 修复、性能修复、文档 | PATCH |

- 1.0 之后，MAJOR 用于操作方式或数据层面的不兼容：删除或改名 CLI/make 入口、
  旧 profile 不再可用、采集数据或合同不再向后可读。
- 进入 1.0 的条件：SONIC 和 HoloMotion 两条主线在 Thor 背包和 Orin JP5 上
  各自连续两个版本通过 L4，且采集合同在一个版本周期内没有破坏性变化。

### 2. 分支与现场身份

- 主干开发：功能分支 → review → 合入 `main`。QA 只测 `main` 上的 rc tag，
  不测功能分支（同 conductor QA 的 branch rule）。
- 只有给旧版本打补丁时才开 `release/vX.Y`，从对应 tag 拉出；修复先合 `main`，
  再 cherry-pick 并打 `vX.Y.(Z+1)`。平时不保留长期 release 分支。
- 现场身份：在现有 `source_identity` / `HD_GIT_REV` 中加入 `git describe --tags --dirty`
  （例如 `v0.2.0`、`v0.2.0-3-gabc1234-dirty`），写入 `deploy-manifest.json`、
  `make status` 和 episode provenance。**正式采集和对外交付的数据必须来自干净的发版 tag**；
  开发时可以跑任意提交，provenance 会如实显示为非发版版本。

### 3. 版本内容记录

- 根目录 `CHANGELOG.md`：每个功能 PR 顺手往 `## [Unreleased]` 追加条目
  （conductor 用 changeset；这里人少，直接改 CHANGELOG 更简单），发版时改为 `## [X.Y.Z] - 日期`。
- 每版 CHANGELOG 的固定栏目：新增/变更/修复、**合同版本变化**、**模型 sha256 变化**、
  **安全相关变化**、**升级步骤**（需要改哪些 robot.env / profile，是否需要重建 image
  或 TensorRT 引擎）、已知问题。
- 每版一份精简的发版记录 仿真记录：结论、SHA、各级门禁结果、
  测试用的机器人和平台、二进制与模型 sha256、证据位置。原始日志、视频和 QA 草稿用
  `tmp_` 前缀，不提交（同 conductor 的 Artifact rule）。

### 4. 角色与协作

沿用 conductor 的 Developer → Reviewer → QA → Release 分工，按真机安全规则调整：

| 角色 | 负责 | 不负责 |
| --- | --- | --- |
| Developer | 实现、L0 白盒检查、更新 CHANGELOG、在 `notes-before-release` 记录风险 | 判定能否发版 |
| Reviewer | 按 [02 代码审查](../sop/02-review.md) 审查；判断改动等级和所需门禁 | 跑真机 |
| QA | 在 rc tag 上按 [QA SOP](../sop/04-qa.md) 黑盒执行 L1–L2，组织 L3–L4 现场测试，给出通过/不通过 | 读源码推断预期、修 bug |
| 现场安全员 | 遥控器急停、吊架看护，随时可以叫停 | — |
| Release owner（人） | 确认门禁结论，批准真机步骤和打 tag | — |

Agent 可以执行 L0–L2 并起草报告；L3/L4 的每一步都要现场人员在执行前当场明确同意（AGENTS.md）。
打 tag 和 push 需要 Release owner 明确授权。

### 5. 门禁分级（每版测什么）

| 等级 | 在哪 | 动机器人 | 内容 |
| --- | --- | --- | --- |
| L0 静态/白盒 | 开发机 | 否 | `git diff --check`、ruff、pytest、`make rust-test`（含 clippy）、版本一致、合同表与代码一致、notes-before-release 为空 |
| L1 仿真/回环 | 开发机 | 否 | `make sim-smoke`、`make test-lerobot`、`make test-collection-e2e`、`make test-collection-vr-e2e`、每个发布 controller 的 `holodeploy-rs model-check`、每个 real profile 的 `holodeploy-rs plan`、golden 脚本（有权重时） |
| L2 目标机非驱动 | Thor / Orin JP5 | 否 | 从 rc tag 执行 `sync`/`build`，`preflight`/`prepare`，shadow profile 连续 10 min，时序统计（`analyze_timing`），相机/手/VR 设备检查 |
| L3 吊架 | 真机 | **是** | 站立、激活、策略运行、遥控急停、guard/policy 进程被杀后的行为、电量阈值 |
| L4 着地/采集 | 真机 | **是** | 行走或 VR 遥操作、正式录制 N 段 episode、导出 LeRobot 并校验 |

按改动范围确定最少门禁（Reviewer 判定，QA 可以要求加测）：

| 本版包含的改动 | 最少门禁 |
| --- | --- |
| 仅文档、仅测试 | 不单独发版，随下一版发布 |
| 离线工具、导出、分析脚本 | L0 + L1 |
| 采集、相机、手、VR 链路，不改控制 | L0–L2 + L4 采集部分（可以不行走，但要录制并导出） |
| 控制器、模型、HAL、guard、watchdog、FSM、安全参数、合同 | L0–L4 全部 |
| PATCH 热修复 | L0 + 受影响的门禁 + 主流程冒烟（L2 shadow；涉及控制时加 L3） |

### 6. 能发版的标准

沿用 conductor 的结论规则：报告第一行只能是 `通过` 或 `不通过`，随后列出 P0/P1/P2 的数量。
严重级别按机器人场景重新定义：

- **P0（禁止发版）**：任何安全问题（急停/阻尼无效、guard 不接管或不锁存、非预期动作、
  非操作原因跌倒、超限但保护没有触发）；激活或主流程不可用；采集数据丢失、损坏或
  provenance 错误；真机运行中进程崩溃。
- **P1（禁止发版，除非 Release owner 书面接受并在 notes 中记录）**：时序超出预算、
  相机丢帧或帧龄超过录制门槛、导出数据校验失败但可以重录、preflight 误报或漏报、
  缺少升级步骤。
- **P2（可以发，记入已知问题）**：显示、日志问题，或低频且有明确规避方法的问题。

发版条件（必须全部满足）：

1. 本版要求的门禁全部执行，结论为 `通过`（P0 = 0、P1 = 0）；无法执行的用例写明原因，
   阻塞类用例为 inconclusive 时视为不通过。
2. QA 测的是 rc tag 对应的 SHA，正式 tag 打在同一个 SHA 上。
3. `claw/notes-before-release/` 只剩 README。
4. CHANGELOG 和发版记录已写好，升级步骤已在一台目标机上照着做过一遍。
5. 上一版仍能部署（回滚：`git checkout v<上一版>` → `make sync` → `make build`；
   涉及数据或合同变化时写明旧数据如何处理）。

时序、帧率的具体阈值以当前 profile 和[部署说明](../../docs/controller/holomotion_v2_deploy.md)
中的现场值为准。第一次正式发版时把实测值写进发版记录，作为后续版本的回归基线；
之后的版本 p99 比基线劣化超过 20%，或出现新的超时、掉帧，按 P1 处理。

### 7. 发版节奏与近期计划

- 节奏：按里程碑发版，不按日历。**每次现场采集或演示前必须发一版**，现场只用 tag 版本。
  开发期建议最长两周发一个 MINOR，避免 delta 太大导致 L3/L4 覆盖不过来。
- 热修复：现场发现 P0 → 在 `main` 修复 → `vX.Y.(Z+1)-rc.1` → 受影响门禁 → 发版。

| 版本 | 内容 | 门禁 |
| --- | --- | --- |
| `v0.1.0`（基线） | 标在 `90bdd4c`：Orin JP5 合入及 2026-10-15 现场验证文档之后，replay/brain 改动之前。只追认已有证据，不重新测试 | 无；发版记录链接 仿真记录 |
| `v0.2.0` | 第一个走完整流程的版本：`holodeploy replay`、brain/controller 组合与 deployment contracts、task-aware brain chunks；同时完成发版工具（任务 0002） | L0–L4（改了合同和控制组合） |
| `v0.3.x` 起 | 按里程碑；有 git remote 后由 CI 自动跑 L0 和部分 L1 | 按上表 |
| `v1.0.0` | 满足上文的 1.0 条件 | L0–L4，两条策略、两个平台 |

## 讨论结论

2026-10-16 Release owner 确认：

- 采用方案 C（整仓 SemVer tag）、L0–L4 门禁分级和 P0/P1/P2 定义。
- 基线 `v0.1.0` 打在 `90bdd4c`（已打 annotated tag，发版记录见
  claw/records/validation/releases/v0.1.0.md）。
- git remote 与 CI 延后处理；在此之前 tag 只存在于开发机仓库。

`v0.2.0` 已按本 RFC 完整发布（发版记录）。复盘：
L0 门禁发现测试套件被 exec 静默截断、过期测试与启动期断线检测竞态；L2 发现 Thor vendor 升级步骤缺失；
L3/L4 在 Orin JP5 上完成，时序基线已记录。开发机上非 VR 采集 e2e 不稳定，暂以 VR e2e + L4 真机采集覆盖。

## 验证与落地条件

- 静态：`make release-check`（任务 [0002](../tasks/done/0002-release-tooling.md)）检查版本一致、
  合同表与代码一致、notes 为空、工作区干净；Thor `make status`、JP5 `make jp5-status` 与 episode
  provenance 显示 `git describe` 版本。
- 流程：`v0.2.0` 按[发版 SOP](../sop/05-release.md)完整走一遍，产出发版记录和 QA 报告；
  之后回看本 RFC，修正不合适的门禁或阈值。

## 开放问题与后续

- git remote（已确认延后）：确定权威仓库（GitHub、GitLab 或内网）和备份方式后，push 已有 tag 并加 CI。
- 目标机 image（`make image-thor/orin MODE=release`）是否也按版本打 tag；
  建议 image tag = 产品版本 + image 构建序号。
- HoloMotion、HoloRetarget 等外部依赖的版本锁定（目前靠 lock 文件和 sha256）
  是否在 CHANGELOG 中单列一栏。
