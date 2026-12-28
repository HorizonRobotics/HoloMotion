#!/usr/bin/env python3
"""Release preconditions; `make release-check` then runs lint/tests.

Checks: no uncommitted tracked changes; pyproject / Cargo workspace / Cargo.lock versions agree; a v* tag on HEAD
matches that version; CHANGELOG has the version section; claw/notes-before-release holds only
README.md; contracts/README.md lists the newest `holodeploy.<name>/<n>` version found in code.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = re.compile(r"holodeploy\.([a-z_.]+)/(\d+)")


def toml_version(path: Path, table: str) -> str:
    """`version = "..."` of a TOML table; avoids a tomli dependency on Python 3.10."""
    body = re.search(rf"^\[{re.escape(table)}\]\n(.*?)(?=^\[|\Z)", path.read_text(), re.M | re.S)
    found = body and re.search(r'^version\s*=\s*"([^"]+)"', body.group(1), re.M)
    if not found:
        raise SystemExit(f"release-check: no [{table}] version in {path.relative_to(ROOT)}")
    return found.group(1)


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def check() -> list[str]:
    errors = []
    if git("status", "--porcelain", "--untracked-files=no"):  # tags carry tracked content only
        errors.append("tracked files have uncommitted changes (git status --porcelain)")

    version = toml_version(ROOT / "python/pyproject.toml", "project")
    cargo = toml_version(ROOT / "rust/Cargo.toml", "workspace.package")
    if cargo != version:
        errors.append(f"rust/Cargo.toml workspace version {cargo} != python/pyproject.toml {version}")
    members = {p.parent.name for p in (ROOT / "rust/crates").glob("*/Cargo.toml")}
    lock = re.findall(r'^name = "([^"]+)"\nversion = "([^"]+)"', (ROOT / "rust/Cargo.lock").read_text(), re.M)
    stale = sorted(name for name, v in lock if name in members and v != cargo)
    if stale:
        errors.append(f"rust/Cargo.lock not updated for {cargo} (cargo update -w): {', '.join(stale)}")

    for tag in git("tag", "--points-at", "HEAD", "--list", "v[0-9]*").split():
        if re.sub(r"-rc\.\d+$", "", tag) != f"v{version}":
            errors.append(f"tag {tag} on HEAD does not match version {version}")
    if not re.search(rf"^## \[{re.escape(version)}\]", (ROOT / "CHANGELOG.md").read_text(), re.M):
        errors.append(f"CHANGELOG.md has no '## [{version}]' section")

    notes_dir = ROOT / "claw/notes-before-release"
    if notes_dir.is_dir():
        notes = sorted(p.name for p in notes_dir.iterdir() if p.name != "README.md")
        if notes:
            errors.append(f"claw/notes-before-release not cleared: {', '.join(notes)}")

    listed: dict[str, int] = {}
    for name, n in CONTRACT.findall((ROOT / "contracts/README.md").read_text()):
        listed[name] = max(listed.get(name, 0), int(n))
    for path in [*(ROOT / "python/holodeploy").rglob("*.py"), *(ROOT / "rust/crates").rglob("*.rs")]:
        for name, n in re.findall(r'"holodeploy\.([a-z_.]+)/(\d+)"', path.read_text(errors="ignore")):
            if name in listed and int(n) > listed[name]:
                errors.append(f"contracts/README.md lists holodeploy.{name}/{listed[name]}, "
                              f"code has /{n} ({path.relative_to(ROOT)})")
                listed[name] = int(n)  # report each contract once
    return errors


def main() -> int:
    errors = check()
    for e in errors:
        print(f"release-check: {e}", file=sys.stderr)
    if not errors:
        print("release-check: preconditions ok")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
