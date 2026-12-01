"""scripts/release_check.py on a minimal temporary repository."""
from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/release_check.py"
spec = importlib.util.spec_from_file_location("release_check", SCRIPT)
release_check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release_check)

FILES = {
    "python/pyproject.toml": '[project]\nname = "x"\nversion = "0.2.0"\n',
    "rust/Cargo.toml": '[workspace]\nmembers = []\n\n[workspace.package]\nversion = "0.2.0"\n',
    "rust/Cargo.lock": 'version = 3\n\n[[package]]\nname = "hd-core"\nversion = "0.2.0"\n\n'
                       '[[package]]\nname = "serde"\nversion = "1.0.0"\n',
    "rust/crates/hd-core/Cargo.toml": '[package]\nname = "hd-core"\n',
    "rust/crates/hd-core/src/lib.rs": 'const V: &str = "holodeploy.frame/4";\n',
    "python/holodeploy/core.py": 'SCHEMA = "holodeploy.frame/5"\n',
    "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n## [0.2.0] - 2026-10-20\n",
    "claw/notes-before-release/README.md": "notes\n",
    "contracts/README.md": "| frame | `holodeploy.frame/5` |\n",
}


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root, check=True,
                   capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for name, text in FILES.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "init")
    monkeypatch.setattr(release_check, "ROOT", tmp_path)
    return tmp_path


def commit(root: Path, name: str, text: str) -> None:
    (root / name).write_text(text)
    git(root, "commit", "-qam", name)


def test_clean_release_passes(repo):
    git(repo, "tag", "-a", "v0.2.0-rc.1", "-m", "rc")
    assert release_check.check() == []


def test_dirty_tree_fails(repo):
    (repo / "untracked.log").write_text("x\n")
    assert release_check.check() == []
    (repo / "CHANGELOG.md").write_text("changed\n")
    assert any("uncommitted changes" in e for e in release_check.check())


@pytest.mark.parametrize(("name", "text", "expected"), [
    ("rust/Cargo.toml", '[workspace.package]\nversion = "0.3.0"\n', "!= python/pyproject.toml 0.2.0"),
    ("rust/Cargo.lock", '[[package]]\nname = "hd-core"\nversion = "0.1.0"\n', "Cargo.lock not updated"),
    ("CHANGELOG.md", "## [Unreleased]\n", "no '## [0.2.0]' section"),
    ("python/holodeploy/core.py", 'SCHEMA = "holodeploy.frame/6"\n', "lists holodeploy.frame/5, code has /6"),
])
def test_inconsistency_is_reported(repo, name, text, expected):
    commit(repo, name, text)
    assert any(expected in e for e in release_check.check())


def test_pending_note_and_wrong_tag_fail(repo):
    (repo / "claw/notes-before-release/risk-20261020.md").write_text("x\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "note")
    git(repo, "tag", "-a", "v0.3.0", "-m", "wrong")
    errors = release_check.check()
    assert any("not cleared: risk-20261020.md" in e for e in errors)
    assert any("tag v0.3.0 on HEAD does not match version 0.2.0" in e for e in errors)
