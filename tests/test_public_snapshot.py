from __future__ import annotations
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools/check_public_snapshot.py"


def test_worktree_and_index_are_checked_independently(tmp_path):
    def git(*args):
        return (
            subprocess.check_output(["git", *args], cwd=tmp_path)
            .decode()
            .strip()
        )

    def scan(*args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )

    git("init")
    file = tmp_path / "job.yaml"
    fake_private_path = "/" + "home/sample/dataset"
    file.write_text(f"data: {fake_private_path}\n")
    git("add", "job.yaml")
    tree = git("write-tree")
    file.write_text("data: ${USER_DATASET}\n")
    assert scan().returncode == 0
    staged = scan("--staged")
    assert staged.returncode == 1
    assert "job.yaml:1: host-specific path" in staged.stderr
    assert fake_private_path not in staged.stderr
    assert scan("--ref", tree).stderr == staged.stderr


def test_outside_symlink_is_flagged_without_reading_target(tmp_path):
    subprocess.run(
        ["git", "init"], cwd=tmp_path, check=True, capture_output=True
    )
    (tmp_path / "foreign").symlink_to("../external")
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "foreign:1: symlink points outside the repository" in result.stderr


def test_hydra_data_config_groups_allowed_host_paths_fail(tmp_path):
    subprocess.run(
        ["git", "init"], cwd=tmp_path, check=True, capture_output=True
    )
    cfg = tmp_path / "holomotion/config/training/sample.yaml"
    cfg.parent.mkdir(parents=True)
    group = "/" + "data/"
    cfg.write_text(
        "defaults:\n"
        f"- {group}sampling/motion_tracking: isaaclab\n"
        f"- {group}augmentation: sagittal_mirror\n"
    )
    ok = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert ok.returncode == 0, ok.stderr

    bad = tmp_path / "holomotion/config/training/bad.yaml"
    bad.write_text("dataset_root: /" + "data/private_dataset\n")
    fail = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert fail.returncode == 1
    assert "bad.yaml:1: host-specific path" in fail.stderr


def test_public_archive_excludes_maintainer_tests(tmp_path):
    import tarfile

    attrs = SCRIPT.parents[1] / ".gitattributes"
    (tmp_path / ".gitattributes").write_bytes(attrs.read_bytes())
    for suite in ("tests", "internal_tests"):
        directory = tmp_path / "holomotion" / suite
        directory.mkdir(parents=True)
        (directory / "example.py").touch()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path)

    git("init", "-q")
    git("add", ".")
    tree = git("write-tree").decode().strip()
    git("archive", "-o", "snapshot.tar", tree)
    with tarfile.open(tmp_path / "snapshot.tar") as archive:
        assert "holomotion/tests/example.py" in archive.getnames()
        assert "holomotion/internal_tests/example.py" not in archive.getnames()


def test_deployment_controller_uses_public_model_names():
    controllers = (
        SCRIPT.parents[1] / "holodeploy/rust/crates/hd-controllers/src"
    )
    for path in controllers.rglob("*.rs"):
        assert "b5" + "-4" not in path.read_text().lower(), path


def _labels(name, text):
    from tools.check_public_snapshot import violations

    return {kind for _, kind in violations(name, "100644", text.encode())}


def test_container_exceptions_do_not_hide_other_values():
    docker = "holodeploy/images/Dockerfile"
    session = "holodeploy/ops/runtime/orin_jp5_session.sh"
    for file, line in (
        (docker, "WORKDIR /" + "workspace"),
        (docker, "COPY lock /" + "tmp/requirements.txt"),
        (session, "exec /" + "workspace/bin/holodeploy-guard"),
        (session, "PY=${PY:-/" + "opt/venv/bin/python}"),
    ):
        assert not _labels(file, line)
        assert _labels("other.sh", line)
        assert _labels(file, line + " /" + "home/example/run")
        assert _labels(file, line + " /" + "tmp/shared")
        assert _labels(file, line + " /" + "opt/unapproved")
        assert _labels(file, line + " 10." + "2.3.4")
        assert _labels(file, line + " https://" + "name:pass@example.org")
    assert _labels(session, "ROOT=${ROOT:-/" + "data/local}")
    assert _labels(session, "ROOT=$HOME/" + "Desktop/model_123.onnx")


def test_dependency_versions_do_not_exempt_hosts():
    lock = "benchmarks/motionchallenge/uv.lock"
    conda = (
        "holomotion/scripts/evaluation/motionchallenge_fast/native-conda.lock"
    )
    version = "10." + "4.0.35"
    wheel = (
        '{ url = "https://files.pythonhosted.org/packages/nvidia_curand-'
        + version
        + '-py3-none-linux.whl" }'
    )
    package = (
        "https://prefix.dev/conda-forge/linux-64/libcurand-"
        + version
        + "-abc_1.conda#abc"
    )
    for file, line in (
        (lock, wheel),
        (conda, package),
        (lock, f'version = "{version}"'),
    ):
        assert not _labels(file, line)
        assert _labels(file, line + " 10." + "4.1.2")
        assert _labels("unrelated.txt", line)
    assert _labels(lock, 'url = "https://' + version + '/package"')
    assert _labels("requirements.txt", "pkg==1.0 # mirror 10." + "4.1.2")


def test_scoped_paths_and_contest_link():
    from tools.check_public_snapshot import COMPETITION_LINK

    assert not _labels("README.zh-CN.md", COMPETITION_LINK)
    assert _labels("README.zh-CN.md", "https://other.horizon" + ".auto/")
    assert _labels("config.yaml", COMPETITION_LINK)
    guard = "holodeploy/rust/crates/hd-guard/src/ipc.rs"
    assert not _labels(guard, "/" + "tmp/holodeploy-guard-{user}.sock")
    assert _labels(guard, "/" + "tmp/holodeploy-guard.sock")
    sync = "holodeploy/ops/runtime/sync_payload.sh"
    assert not _labels(
        sync, "$(mktemp -d /" + "tmp/holodeploy-payload.XXXXXX)"
    )
    assert _labels(sync, "/" + "tmp/holodeploy-payload.XXXXXX")
