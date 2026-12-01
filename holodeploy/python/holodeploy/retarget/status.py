"""Sidecar status file (readiness / health), written atomically (tmp + rename).

Default path: ``$XDG_RUNTIME_DIR/holodeploy/retarget.status.json``, else
``/tmp/holodeploy-<uid>/retarget.status.json``; ``--status-file`` overrides
(ops/runtime/holodeploy_runtime.sh passes ``<state dir>/retarget.status.json``).

States: ``warming`` (loading HoloRetarget / compiling + warming the Warp kernels),
``ready`` (warm, sockets bound, no usable skeleton yet), ``streaming`` (publishing
reference_qpos), ``stale`` (skeleton stale / tracking lost / coordinate space refused:
not publishing; ``detail`` says which), ``error`` (fatal init error, the process exits
with code 3), ``stopped`` (clean exit). Written on every state change and once a second.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

STATES = ("warming", "ready", "streaming", "stale", "error", "stopped")


def default_status_path() -> Path:
    run = os.environ.get("XDG_RUNTIME_DIR")
    if run and os.path.isdir(run):
        return Path(run) / "holodeploy" / "retarget.status.json"
    return Path(f"/tmp/holodeploy-{os.getuid()}") / "retarget.status.json"


class StatusFile:
    def __init__(self, path: str | os.PathLike | None) -> None:
        self.path = Path(path) if path else None
        self.started = time.time()
        self.state = ""
        self.errors = 0
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, state: str, **fields) -> None:
        assert state in STATES, state
        self.state = state
        if self.path is None:
            return
        doc = {"pid": os.getpid(), "state": state, "updated_realtime": time.time(),
               "updated_monotonic": time.monotonic(), "started_realtime": self.started, **fields}
        tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        try:
            with open(tmp, "w") as f:
                json.dump(doc, f, default=float)
            os.replace(tmp, self.path)
        except OSError:
            self.errors += 1   # a full /tmp must not stop the sidecar


def read_status(path: str | os.PathLike) -> dict | None:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None
