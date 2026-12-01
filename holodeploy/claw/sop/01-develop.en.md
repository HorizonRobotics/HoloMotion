# Development and documentation SOP

English | [简体中文](01-develop.md)

## Start

1. Read [AGENTS.md](../../AGENTS.md) and the [architecture entry](../architecture/README.en.md).
2. Inspect `git status --short`, the current branch and diff; preserve existing changes.
3. Use `rg` to locate related configuration, interfaces, source and tests; read directly relevant RFCs and lessons first.
4. Establish the goal, acceptance criteria and scope; record an RFC before cross-module or protocol design.

## Implement and validate

- Put new deployment capabilities in Rust; preserve the controller, HAL and runtime responsibility boundaries.
- Update versions, codecs, callers and necessary regression tests when contracts or configuration layouts change.
- Select checks appropriate to the change; first inspect whether tests access hardware. Common static/unit entrypoints:

```bash
git diff --check
.venv/bin/ruff check python
.venv/bin/python -m pytest -q python/tests
# 在 rust/ 下选择受影响 crate；例：
cargo test -p hd-core
```

- Use the [Rust build guide](../../docs/rust.md) and Makefile checks as needed;
  do not build the full deployment environment for documentation-only changes.
  Record skipped checks and reasons when dependencies, models or devices are unavailable.
- Commands that actuate hardware require explicit confirmation immediately before execution;
  confirmation covers only the approved scope. Do not loosen safety limits or disable checks to pass validation.

## Deliver

Update related architecture/RFC/SOP/lesson documents and task status without copying
existing design text. Report changes, checks actually run, results and validation limits.
AGENTS.md requires explicit authorization for commit, push and tags; existing user
authorization remains valid within its scope.
