import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def have(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except ImportError:
        return False


@pytest.fixture(autouse=True)
def _no_process_replacement(monkeypatch):
    """An unpatched exec would replace pytest itself and end the run early with exit 0."""
    def refuse(*args, **kwargs):
        pytest.fail(f"test tried to exec a process: {args[:2]}")
    for name in ("execv", "execve", "execvp", "execvpe"):
        monkeypatch.setattr(os, name, refuse)


needs_mujoco = pytest.mark.skipif(not have("mujoco"), reason="mujoco not installed")
needs_zmq = pytest.mark.skipif(not have("zmq") or not have("msgpack"), reason="pyzmq/msgpack missing")


@pytest.fixture
def g1():
    from holodeploy.robots.spec import load_robot

    return load_robot("robots/unitree_g1_backpack.yaml")
