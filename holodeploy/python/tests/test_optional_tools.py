"""Public entry points must fail before attempting any hardware or file IO."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("tool", "args", "hint"),
    [
        ("scripts/reference_alignment_report.py", ["sample.mcap"], "MCAP alignment"),
        ("scripts/retarget_ab.py", ["replay", "--mcap", "sample.mcap"], "--npz"),
        ("rust/crates/hd-io/tests/py/episode_check.py", ["episodes", "out"], "holodeploy.dagger.dataset"),
        ("rust/crates/hd-controllers/tests/golden/export_tracker_golden.py", [], None),
    ],
)
def test_optional_tools(tmp_path, tool, args, hint):
    # Simulate a public checkout even with optional editable packages installed.
    bootstrap = (
        "import runpy, sys; "
        "sys.modules['holodeploy.dagger.dataset'] = None; "
        "sys.modules['holodeploy.collection.mcap_episode'] = None; "
        "sys.argv.pop(0); runpy.run_path(sys.argv[0], run_name='__main__')"
    )

    def run(*argv):
        return subprocess.run(
            [sys.executable, "-c", bootstrap, str(ROOT / tool), *argv],
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(ROOT / "python")},
            capture_output=True,
            text=True,
            timeout=30,
        )

    help_result = run("--help")
    assert help_result.returncode == 0, help_result.stderr
    assert "usage:" in help_result.stdout
    if hint:
        result = run(*args)
        assert result.returncode == 2
        assert hint in result.stderr
        assert "Traceback" not in result.stderr
        assert not list(tmp_path.iterdir())


def test_replay_missing_reader(monkeypatch):
    from holodeploy import replay

    monkeypatch.setitem(sys.modules, "holodeploy.collection.mcap_io", None)
    with pytest.raises(RuntimeError, match="MCAP replay requires"):
        replay.load("sample.mcap")
