# Release SOP

English | [简体中文](05-release.md)

See [RFC 0003](../rfc/0003-versioning-and-release.md) for versions, gates and release criteria;
see [04 Release QA](04-qa.en.md) for QA. Tags, push and hardware steps require explicit release-owner authorization.

## Daily development (each PR)

- Add an entry under `## [Unreleased]` in `CHANGELOG.md` for user-visible behavior changes;
  record contract versions, model sha256, safety changes and upgrade instructions in the appropriate
  sections. Pure documentation or test changes may omit an entry.
- Record pre-release risks requiring handling/confirmation (migration, compatibility, on-site
  considerations) in `claw/notes-before-release/{topic}-{YYYYMMDD}.md`.
- Contract changes also update contract versions and codecs/tests under AGENTS.md.

## Release process

1. **Freeze scope:** the release owner selects the `main` commit and version (RFC 0003 section 1).
2. **Handle notes:** resolve every file in `claw/notes-before-release/`, have the release owner
   accept it with reasons, or migrate it to task/lesson/RFC, then delete it. Continue only when
   the README remains alone. Treat notes added during QA identically and create a new rc afterward
   (notes-only changes require only L0 rerun).
3. **Release commit** on `main`:
   - Set `python/pyproject.toml` `version` and `rust/Cargo.toml` `workspace.package.version`
     to `X.Y.Z`; update `rust/Cargo.lock` with `cargo update -w`.
   - Change CHANGELOG `[Unreleased]` to `[X.Y.Z] - YYYY-MM-DD`, complete fixed sections and
     create an empty `[Unreleased]`.
   - Commit message: `release: vX.Y.Z`.
4. **L0:** on the release commit, run:
   ```bash
   git diff --check HEAD~1
   make release-check   # 无未提交的已跟踪改动、版本/Cargo.lock/tag/CHANGELOG 一致、notes 已清空、合同表不落后；重建 release 二进制与 Python 扩展后跑 lint、test、rust-test
   ```
   The release check requires clean tracked files, consistent version/lock/tag/CHANGELOG,
   cleared notes and current contract table, then rebuilds binaries/extension and runs checks.
5. **Create rc:** `git tag -a vX.Y.Z-rc.1 -m "vX.Y.Z-rc.1"`.
6. **QA:** execute required gates on the rc under [04 Release QA](04-qa.en.md). On failure,
   fix `main`, update the release commit if needed, create `rc.N+1` and rerun.
7. **Release record:** write simulation records (template below),
   consistent with QA conclusions. Commit this after tagging so the tag SHA remains unchanged.
8. **Final tag:** on the rc's same commit, run `git tag -a vX.Y.Z -m "vX.Y.Z"`.
   With a remote, run `git push origin main vX.Y.Z-rc.N vX.Y.Z`.
9. **On-site deployment:** build the Orin JP5 payload from the tag (`make orin-jp5-cross`),
   sync with `ORIN_HOST=<host> make orin-sync`; target `make status` must show clean `vX.Y.Z`.

## Release record template (simulation records)

```markdown
# vX.Y.Z

- Conclusion: pass (P0 0 / P1 0 / P2 n)
- Commit: <sha> (rc: vX.Y.Z-rc.N); previous: vA.B.C
- Release owner / QA / on-site safety operator:
- Gates: L0 ✓ L1 ✓ L2 ✓ L3 ✓ L4 ✓ (give reasons for unexecuted gates)
- Platform and robot: Orin JP5 <host>, G1 <ID>, image <tag>
- Binary sha256: excerpt from deploy-manifest.json
- Model sha256:
- Timing baseline: control-period p50/p99/max, reference-frame age p99, ...
- Known P2 issues:
- Evidence location (host/path of uncommitted raw data):
```

## Hotfix

On-site P0 → fix `main` (if unreleasable changes already exist, branch `release/vX.Y`
from the tag and merge the fix back to `main`) → `vX.Y.(Z+1)-rc.1` → L0, affected
gates and main-path smoke → release.

## Rollback

```bash
git checkout vA.B.C
make orin-jp5-cross
ORIN_HOST=<host> make orin-sync
```

If contracts/data layouts changed between versions, read CHANGELOG upgrade steps
before rollback and verify whether the older version can read newer recordings.

## Prohibited

- No tags on dirty worktrees or feature branches; do not move tags to different commits or delete published tags.
- Do not loosen guard, watchdog, `safety.py`, `--confirm-real` or sha256 checks to pass gates.
- Do not use untagged versions for formal state recording.
