"""Episode recorder.

Layout (see ``contracts/episode_schema.md``)::

    <root>/<episode_id>/
        meta.json                 robot / controller / model hashes / task / outcome
        ticks_000000.npz ...      control-rate chunks, dense arrays keyed "group/field"
        events.jsonl              FSM transitions, operator events, faults
        cameras/<name>/000000.jpg + cameras/<name>/stamps.npy

Recording never blocks the control thread: ``record()`` appends to an in-memory
chunk, full chunks are written by a writer thread.
"""

from __future__ import annotations

import json
import os
import queue
import socket
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "holodeploy.episode/2"


@dataclass
class EpisodeMeta:
    episode_id: str
    task: str = ""
    instruction: str = ""
    operator: str = ""
    mode: str = "teleop"
    robot: str = ""
    controller: dict[str, Any] = field(default_factory=dict)
    profile: str = ""
    control_hz: float = 50.0
    start_time_unix: float = 0.0
    end_time_unix: float | None = None
    outcome: str | None = None  # success | failure | discarded | None(pending)
    num_ticks: int = 0
    num_interventions: int = 0
    host: str = field(default_factory=socket.gethostname)
    git_commit: str = ""
    schema: str = SCHEMA_VERSION
    notes: dict[str, Any] = field(default_factory=dict)


def _git_commit() -> str:
    if os.environ.get("HD_GIT_REV"):
        return os.environ["HD_GIT_REV"]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL, timeout=2,
        ).decode().strip()  # fmt: skip
    except Exception:  # noqa: BLE001
        return ""


def _flatten(prefix: str, d: dict[str, Any], out: dict[str, np.ndarray]) -> None:
    for k, v in d.items():
        key = f"{prefix}/{k}" if prefix else k
        if isinstance(v, dict):
            _flatten(key, v, out)
        elif v is None:
            continue
        else:
            out[key] = np.asarray(v)


class Episode:
    def __init__(self, root: Path, meta: EpisodeMeta, chunk_ticks: int) -> None:
        self.dir = root / meta.episode_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.meta = meta
        self.chunk_ticks = chunk_ticks
        self.buf: dict[str, list[np.ndarray]] = {}
        self.buf_n = 0
        self.chunk_i = 0
        self.events = open(self.dir / "events.jsonl", "a", encoding="utf-8")
        self.prev_intervention = False
        self.write_meta()

    def write_meta(self) -> None:
        tmp = self.dir / "meta.json.tmp"
        tmp.write_text(json.dumps(asdict(self.meta), indent=2, default=str))
        os.replace(tmp, self.dir / "meta.json")

    def add(self, flat: dict[str, np.ndarray]) -> dict[str, np.ndarray] | None:
        n = self.buf_n
        for k, v in flat.items():
            lst = self.buf.get(k)
            if lst is None:
                if n > 0:  # key appeared mid-chunk: backfill with NaN/zero
                    fill = np.zeros_like(v) if v.dtype.kind in "biu" else np.full_like(
                        v, np.nan, dtype=np.float32 if v.dtype.kind == "f" else v.dtype)
                    lst = [fill] * n
                else:
                    lst = []
                self.buf[k] = lst
            lst.append(v)
        for lst in self.buf.values():
            if len(lst) < n + 1:  # key missing this tick
                last = lst[-1] if lst else None
                if last is not None:
                    lst.append(np.zeros_like(last) if last.dtype.kind in "biu"
                               else np.full_like(last, np.nan))
        self.buf_n += 1
        self.meta.num_ticks += 1
        if self.buf_n >= self.chunk_ticks:
            return self.take_chunk()
        return None

    def take_chunk(self) -> dict[str, np.ndarray] | None:
        if self.buf_n == 0:
            return None
        chunk = {}
        for k, lst in self.buf.items():
            action = k.rsplit("/", 1)[-1].startswith("action_")
            if k.rsplit("/", 1)[-1] in ("action_payload", "action_velocities", "action_root"):
                chunk[k + "_length"] = np.asarray([[a.size] for a in lst], np.int64)
            try:
                if action and k.rsplit("/", 1)[-1] in ("action_spec", "action_context", "action_payload", "action_velocities", "action_root"):
                    raise ValueError("flatten typed action")
                chunk[k] = np.stack(lst)
            except ValueError:  # variable shape: store ragged as object-free padded array
                m = max(a.size for a in lst)
                if action:
                    if any(a.dtype != lst[0].dtype for a in lst):
                        raise ValueError("typed action dtype changed") from None
                    pad = np.zeros((len(lst), m), lst[0].dtype)
                else:
                    pad = np.full((len(lst), m), np.nan, np.float32)
                for i, a in enumerate(lst):
                    pad[i, : a.size] = a.reshape(-1)
                chunk[k] = pad
        self.buf = {}
        self.buf_n = 0
        return chunk

    def log_event(self, kind: str, **data: Any) -> None:
        rec = {"t_unix": time.time(), "kind": kind, **data}
        self.events.write(json.dumps(rec, default=str) + "\n")
        self.events.flush()


class EpisodeRecorder:
    def __init__(self, root: str | os.PathLike[str], *, control_hz: float = 50.0,
                 chunk_s: float = 10.0, base_meta: dict[str, Any] | None = None) -> None:
        self.root = Path(os.path.expanduser(str(root)))
        self.root.mkdir(parents=True, exist_ok=True)
        self.control_hz = control_hz
        self.chunk_ticks = max(1, int(chunk_s * control_hz))
        self.base_meta = dict(base_meta or {})
        self.episode: Episode | None = None
        self.last_finished: EpisodeMeta | None = None
        self._q: queue.Queue = queue.Queue()
        self._writer = threading.Thread(target=self._write_loop, name="recorder", daemon=True)
        self._writer.start()
        self._git = _git_commit()
        self._lock = threading.Lock()
        self.cameras: list[Any] = []

    # ------------------------------------------------------------------ control
    @property
    def recording(self) -> bool:
        return self.episode is not None

    def start(self, **meta: Any) -> str:
        with self._lock:
            if self.episode is not None:
                return self.episode.meta.episode_id
            stamp = time.strftime("%Y%m%d_%H%M%S")
            task = (meta.get("task") or self.base_meta.get("task") or "episode").replace(" ", "_")
            eid = f"{stamp}_{task}_{int(time.time() * 1000) % 1000:03d}"
            fields = {**self.base_meta, **meta}
            m = EpisodeMeta(
                episode_id=eid,
                start_time_unix=time.time(),
                git_commit=self._git,
                control_hz=self.control_hz,
                **{k: v for k, v in fields.items() if k in EpisodeMeta.__dataclass_fields__
                   and k not in ("episode_id", "start_time_unix")},
            )  # fmt: skip
            self.episode = Episode(self.root, m, self.chunk_ticks)
            self.episode.log_event("episode_start")
            for cam in self.cameras:
                cam.begin(self.episode.dir / "cameras")
            return eid

    def stop(self, outcome: str | None = None) -> EpisodeMeta | None:
        with self._lock:
            ep = self.episode
            if ep is None:
                return None
            self.episode = None
            for cam in self.cameras:
                cam.end()
            ep.meta.end_time_unix = time.time()
            ep.meta.outcome = outcome
            ep.log_event("episode_stop", outcome=outcome)
            chunk = ep.take_chunk()
            self._q.put(("chunk", ep, chunk, True))
            self.last_finished = ep.meta
            return ep.meta

    def label_last(self, outcome: str) -> None:
        """Set the outcome of the last finished episode (stop -> label later)."""
        meta = self.last_finished
        if meta is None:
            return
        meta.outcome = outcome
        self._q.put(("meta", self.root / meta.episode_id, meta))

    def record(self, tick: dict[str, Any]) -> None:
        ep = self.episode
        if ep is None:
            return
        flat: dict[str, np.ndarray] = {}
        _flatten("", tick, flat)
        inter = bool(np.asarray(flat.get("arbiter/intervention", False)).reshape(-1)[0])
        if inter and not ep.prev_intervention:
            ep.meta.num_interventions += 1
            ep.log_event("intervention_start", tick=ep.meta.num_ticks)
        elif ep.prev_intervention and not inter:
            ep.log_event("intervention_end", tick=ep.meta.num_ticks)
        ep.prev_intervention = inter
        chunk = ep.add(flat)
        if chunk is not None:
            self._q.put(("chunk", ep, chunk, False))

    def log_event(self, kind: str, **data: Any) -> None:
        if self.episode is not None:
            self.episode.log_event(kind, **data)

    def close(self) -> None:
        if self.episode is not None:
            self.stop(outcome=None)
        self._q.put(None)
        self._writer.join(timeout=10)

    def flush(self, timeout: float = 10.0) -> None:
        done = threading.Event()
        self._q.put(("barrier", done))
        done.wait(timeout)

    # ------------------------------------------------------------------ writer
    def _write_loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            try:
                if item[0] == "chunk":
                    _, ep, chunk, final = item
                    if chunk is not None:
                        path = ep.dir / f"ticks_{ep.chunk_i:06d}.npz"
                        ep.chunk_i += 1
                        np.savez(path, **chunk)
                    if final:
                        ep.write_meta()
                        ep.events.close()
                elif item[0] == "meta":
                    _, d, meta = item
                    tmp = d / "meta.json.tmp"
                    tmp.write_text(json.dumps(asdict(meta), indent=2, default=str))
                    os.replace(tmp, d / "meta.json")
                elif item[0] == "barrier":
                    item[1].set()
            except Exception as exc:  # noqa: BLE001
                print(f"[recorder] write failed: {exc}")


def load_episode(path: str | os.PathLike[str]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load meta + concatenated tick arrays of one episode directory."""
    d = Path(path)
    meta = json.loads((d / "meta.json").read_text())
    loaded = []
    for c in sorted(d.glob("ticks_*.npz")):
        with np.load(c) as z:
            loaded.append({k: z[k] for k in z.files})
    keys = sorted({k for ch in loaded for k in ch})
    out = {}
    for k in keys:
        ref = next(ch[k] for ch in loaded if k in ch)
        parts = []
        for ch in loaded:
            if k in ch:
                parts.append(ch[k])
            else:  # key absent in this chunk (channel appeared later): pad
                n = len(next(iter(ch.values())))
                fill = 0 if ref.dtype.kind in "biu" else np.nan
                parts.append(np.full((n,) + ref.shape[1:], fill, dtype=ref.dtype))
        try:
            out[k] = np.concatenate(parts)
        except ValueError:
            if not k.rsplit("/", 1)[-1].startswith("action_"):
                continue
            if any(a.dtype != ref.dtype for a in parts):
                raise ValueError("typed action dtype changes across chunks") from None
            width = max(int(np.prod(a.shape[1:])) for a in parts)
            padded = []
            for a in parts:
                flat = a.reshape(len(a), -1)
                pad = np.zeros((len(a), width), ref.dtype)
                pad[:, :flat.shape[1]] = flat
                padded.append(pad)
            out[k] = np.concatenate(padded)
    return meta, out
