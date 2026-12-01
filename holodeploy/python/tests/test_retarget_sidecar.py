"""HoloRetarget sidecar (python/holodeploy/retarget): wire format, tick/state logic, e2e over ZMQ.

GPU tests (real HoloRetarget) run only where `holoretarget` + Warp CUDA import, e.g.
    HOLORETARGET_ROOT=../robot-locomanip/third_party/HoloMotion .venv-retarget/bin/python -m pytest python/tests/test_retarget_sidecar.py
and skip in the repo .venv.
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from holodeploy.retarget import synth
from holodeploy.retarget.config import SidecarConfig, config_from_dict, load_config
from holodeploy.retarget.sidecar import FakeRetargeter, RetargetCore
from holodeploy.retarget.wire import (
    HEADER_SIZE,
    PacketError,
    SkeletonFrame,
    decode_skeleton,
    encode_reference,
    encode_skeleton,
    pack_message,
    unpack_message,
)

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "python/tests/fixtures/retarget"
GOLDEN = FIX / "reference_qpos_golden.bin"
CFG = ROOT / "configs/retarget/holoretarget.yaml"


@pytest.fixture(scope="module", autouse=True)
def synthetic_motion(tmp_path_factory):
    """Generate the synthetic motion outside the repository."""
    global REPLAY_FIXTURE
    REPLAY_FIXTURE = tmp_path_factory.mktemp("holodeploy_motion") / "skeleton.npz"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/make_skeleton_fixture.py"), str(REPLAY_FIXTURE)],
        check=True, capture_output=True, text=True,
    )
    return REPLAY_FIXTURE


def _have(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except Exception:  # noqa: BLE001
        return False


def _have_gpu_holoretarget() -> bool:
    root = os.environ.get("HOLORETARGET_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    if not (_have("warp") and _have("newton") and _have("holoretarget")):
        return False
    import warp as wp

    wp.config.quiet = True
    try:
        return wp.get_cuda_device_count() > 0
    except Exception:  # noqa: BLE001
        return False


needs_zmq = pytest.mark.skipif(not _have("zmq"), reason="pyzmq missing")
needs_gpu = pytest.mark.skipif(not _have_gpu_holoretarget(),
                               reason="holoretarget + Warp CUDA not available (see docs/teleop/holoretarget_sidecar.md)")


def golden_packet() -> bytes:
    q = np.linspace(-1.0, 1.0, 36).astype(np.float32)
    q[:3] = [0.1, -0.2, 0.79]
    q[3:7] = [0.7071068, 0.0, 0.0, 0.7071068]
    return encode_reference(q, 1234, timestamp_realtime=1.7e9 + 0.25, timestamp_monotonic=4321.5,
                            retarget_ms=0.625, source_frame_seq=987, source_age_ms=12.5)


def _indep_unpack(packet: bytes, topic: bytes) -> dict:
    """Independent decoder (HoloMotion reference_transport / hd-app zmq_reference rules)."""
    assert packet.startswith(topic)
    body = packet[len(topic):]
    header = json.loads(body[:HEADER_SIZE].rstrip(b"\x00"))
    assert header == {**header, "v": 1, "endian": "le", "count": 1}
    dt = {"f32": "<f4", "f64": "<f8", "i32": "<i4", "i64": "<i8", "u8": "u1", "bool": "?"}
    out, off = {}, HEADER_SIZE
    for f in header["fields"]:
        d = np.dtype(dt[f["dtype"]])
        n = int(np.prod(f["shape"])) if f["shape"] else 1
        out[f["name"]] = (f["dtype"], f["shape"], np.frombuffer(body[off:off + n * d.itemsize], d))
        off += n * d.itemsize
    assert off == len(body)
    return out


# ---------------------------------------------------------------- wire format
def test_reference_packet_golden_bytes():
    pkt = golden_packet()
    assert pkt == GOLDEN.read_bytes(), "reference_qpos wire format changed (regenerate only on purpose)"
    d = _indep_unpack(pkt, b"reference_qpos")
    assert list(d) == ["reference_qpos", "frame_index", "timestamp_realtime", "timestamp_monotonic",
                       "retarget_ms", "source_frame_seq", "source_age_ms"]
    assert d["reference_qpos"][:2] == ("f32", [36])
    assert d["frame_index"][:2] == ("i64", [1]) and int(d["frame_index"][2][0]) == 1234
    assert d["timestamp_realtime"][:2] == ("f64", [1])
    assert d["source_frame_seq"][:2] == ("i64", [1]) and int(d["source_frame_seq"][2][0]) == 987
    q = d["reference_qpos"][2]
    assert abs(np.linalg.norm(q[3:7]) - 1) < 1e-6 and np.isfinite(q).all()
    assert len(pkt) == len(b"reference_qpos") + HEADER_SIZE + 36 * 4 + 8 * 6


def test_reference_packet_matches_holomotion_publisher():
    spec = importlib.util.spec_from_file_location("hzp", ROOT / "scripts/holomotion_zmq_publish.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    payload = unpack_message(golden_packet(), b"reference_qpos")
    assert m.pack_numpy_message(payload, topic=b"reference_qpos") == golden_packet()


def test_skeleton_round_trip_and_validation():
    body = synth.standing_pose()
    pkt = encode_skeleton(body, 77, sample_t_ns=5, mono_ns=6, coordinate_space=2, grips=(0.5, 1.0))
    f = decode_skeleton(pkt)
    np.testing.assert_array_equal(f.body_poses, body)
    assert (f.frame_seq, f.sample_t_ns, f.mono_ns, f.coordinate_space, f.tracking_valid) == (77, 5, 6, 2, True)
    # scalar (shape []) fields and bool tracking_valid are accepted too
    f2 = decode_skeleton(pack_message({"body_poses": body, "frame_seq": np.int64(3),
                                       "tracking_valid": np.bool_(True)}, b"body_poses"))
    assert f2.frame_seq == 3 and f2.mono_ns == 0 and f2.coordinate_space == 0
    bad = body.copy()
    bad[3, 1] = np.nan
    for p in (encode_skeleton(bad, 1),                                   # NaN
              encode_skeleton(body, 1, topic=b"other"),                  # topic
              encode_skeleton(body, 1)[:-3],                             # truncated
              encode_skeleton(body, 1) + b"\x00",                        # trailing
              encode_skeleton(body, 1, coordinate_space=9),              # unknown space
              pack_message({"body_poses": body[:23], "frame_seq": np.int64(1)}, b"body_poses"),
              pack_message({"body_poses": body}, b"body_poses"),         # no frame_seq
              b"body_poses" + b"{nope".ljust(HEADER_SIZE, b"\x00")):
        with pytest.raises(PacketError):
            decode_skeleton(p)
    lost = decode_skeleton(encode_skeleton(bad, 2, tracking_valid=False))
    assert not lost.tracking_valid


def test_config_file_and_validation():
    cfg = load_config(CFG)
    assert cfg.rate_hz == 50 and cfg.stale_timeout_s == 0.2
    assert cfg.skeleton.endpoint == "tcp://127.0.0.1:6003" and cfg.skeleton.topic == "body_poses"
    assert cfg.reference.endpoint == "tcp://127.0.0.1:6002" and cfg.reference.mode == "bind"
    assert cfg.holoretarget["use_cuda_graph"] is True
    with pytest.raises(ValueError):
        config_from_dict({"nope": 1})
    with pytest.raises(ValueError):
        config_from_dict({"skeleton": {"mode": "listen"}})


def test_synthetic_fixture_is_current():
    a = np.load(REPLAY_FIXTURE)
    seq = a["body_poses"]
    assert seq.shape == (540, 24, 7) and float(a["rate_hz"]) == 72.0
    np.testing.assert_allclose(seq[::50], synth.sequence(7.5, 72.0)[::50], atol=1e-6)
    assert np.isfinite(seq).all()
    np.testing.assert_allclose(np.linalg.norm(seq[..., 3:], axis=-1), 1.0, atol=1e-5)


# ---------------------------------------------------------------- tick / state logic
MS = 1_000_000


def _frame(seq: int, mono_ns: int = 0, valid: bool = True, space: int = 1, t: float = 0.0) -> SkeletonFrame:
    return SkeletonFrame(synth.pose_at(t), seq, 0, mono_ns, space, valid)


def _core(**kw) -> tuple[RetargetCore, FakeRetargeter]:
    fake = FakeRetargeter(nan_on=kw.pop("nan_on", ()))
    cfg = SidecarConfig()
    for k, v in kw.items():
        setattr(cfg, k, v)
    return RetargetCore(cfg, fake, log=lambda m: None), fake


def test_idle_activate_rerun_and_repeat():
    core, fake = _core()
    assert core.tick(0) is None and core.c.idle_ticks == 1
    core.on_frame(_frame(1), 0)
    r = core.tick(10 * MS)
    assert r is not None and r.source_frame_seq == 1 and core.active
    assert fake.resets == 1 and core.c.activations == 1            # reset before the first solve
    r2 = core.tick(30 * MS)                                        # no new skeleton: re-run
    assert r2 is not None and fake.calls == 2 and core.c.repeats == 1 and r2.rerun
    core2, fake2 = _core(rerun_on_repeat=False)
    core2.on_frame(_frame(1), 0)
    a = core2.tick(0)
    b = core2.tick(20 * MS)
    assert fake2.calls == 1 and not b.rerun
    np.testing.assert_array_equal(a.qpos, b.qpos)


def test_stale_stops_and_recovery_resets():
    core, fake = _core()
    core.on_frame(_frame(1), 0)
    assert core.tick(100 * MS) is not None
    assert core.tick(199 * MS) is not None
    assert core.tick(201 * MS) is None and core.state == "stale" and not core.active
    assert core.tick(400 * MS) is None and core.c.stale_ticks == 2
    resets = fake.resets
    core.on_frame(_frame(2), 500 * MS)                              # recovery
    r = core.tick(505 * MS)
    assert r is not None and fake.resets == resets + 1 and core.c.activations == 2
    assert abs(r.source_age_ms - 5.0) < 1e-6


def test_sender_monotonic_age_is_used():
    core, _ = _core()
    core.on_frame(_frame(1, mono_ns=1_000 * MS), 1_000 * MS + 50 * MS)  # 50 ms transport
    r = core.tick(1_000 * MS + 60 * MS)
    assert abs(r.source_age_ms - 60.0) < 1e-6
    core.on_frame(_frame(1, mono_ns=1_000 * MS), 1_300 * MS)        # same frame_seq re-sent
    assert core.tick(1_250 * MS) is None and core.state == "stale"   # age from mono_ns: 250 ms


def test_tracking_invalid_and_coordinate_space():
    core, fake = _core()
    core.on_frame(_frame(1), 0)
    assert core.tick(0) is not None
    core.on_frame(_frame(2, valid=False), 1 * MS)
    assert core.tick(2 * MS) is None and core.state == "tracking_invalid"
    core.on_frame(_frame(3, space=2), 3 * MS)
    assert core.tick(4 * MS) is not None and fake.resets == 2       # re-activation resets
    core.on_frame(_frame(4, space=0), 5 * MS)
    assert core.tick(6 * MS) is not None and fake.resets == 3       # space change resets
    core3, _ = _core(accept_coordinate_spaces=(1,))
    core3.on_frame(_frame(1, space=0), 0)
    assert core3.tick(0) is None and core3.state == "coordinate_space"


def test_nan_output_never_published_and_resets():
    core, fake = _core(nan_on=(2, 3))
    core.on_frame(_frame(1), 0)
    out = [core.tick(k * 20 * MS) for k in range(6)]
    assert out[0] is not None and out[1] is None and out[2] is None and out[3] is not None
    assert core.c.nonfinite == 2 and fake.resets == 3
    assert all(np.isfinite(r.qpos).all() for r in out if r is not None)


def test_retarget_exception_is_counted():
    class Boom(FakeRetargeter):
        def retarget(self, body_poses):
            raise RuntimeError("cuda went away")

    core = RetargetCore(SidecarConfig(), Boom(), log=lambda m: None)
    core.on_frame(_frame(1), 0)
    assert core.tick(0) is None and core.c.retarget_errors == 1
    core.on_packet(b"garbage", 0)
    assert core.c.bad == 1


# ---------------------------------------------------------------- over ZMQ
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _RefSub:
    """Python stand-in for hd-app zmq_reference: collects decoded reference packets."""

    def __init__(self, endpoint: str):
        import zmq

        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.SUB)
        self.sock.setsockopt(zmq.SUBSCRIBE, b"reference_qpos")
        self.sock.setsockopt(zmq.RCVTIMEO, 100)
        self.sock.connect(endpoint)
        self.rx: list[tuple[float, int, np.ndarray, dict]] = []
        self._stop = False
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        import zmq

        while not self._stop:
            try:
                pkt = self.sock.recv()
            except zmq.Again:
                continue
            d = unpack_message(pkt, b"reference_qpos")
            self.rx.append((time.monotonic(), int(d["frame_index"][0]), d["reference_qpos"], d))

    def close(self):
        self._stop = True
        self.t.join(2)
        self.sock.close(0)
        self.ctx.term()


def _replay_cmd(sk_ep: str, *extra: str) -> list[str]:
    return [sys.executable, str(ROOT / "scripts/replay_skeleton.py"), str(REPLAY_FIXTURE),
            "--endpoint", sk_ep, "--quiet", *extra]


def _check_stream(rx, *, min_rate=45.0, max_rate=55.0):
    idx = np.array([r[1] for r in rx])
    t = np.array([r[0] for r in rx])
    assert (np.diff(idx) >= 1).all(), "frame_index must strictly increase"
    assert all(np.isfinite(r[2]).all() for r in rx)
    for r in rx:
        assert abs(np.linalg.norm(r[2][3:7].astype(np.float64)) - 1) < 1e-3
    rate = (len(idx) - 1) / (t[-1] - t[0])
    assert min_rate < rate < max_rate, rate
    return idx


def _segments(idx):
    """Runs of consecutive frame indices."""
    cuts = np.flatnonzero(np.diff(idx) != 1) + 1
    return np.split(idx, cuts)


@needs_zmq
def test_e2e_replay_sidecar_fake_backend(tmp_path):
    """replay_skeleton.py (72 Hz) -> holodeploy-retarget --fake-backend -> SUB at 50 Hz, with a
    0.6 s skeleton pause: output stops (gap in frame_index), then resumes after a reset."""
    sk, ref = f"tcp://127.0.0.1:{_free_port()}", f"tcp://127.0.0.1:{_free_port()}"
    stats = tmp_path / "stats.json"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "python")}
    sub = _RefSub(ref)
    side = subprocess.Popen([sys.executable, "-m", "holodeploy.retarget", "--fake-backend",
                             "--skeleton-endpoint", sk, "--reference-endpoint", ref, "--duration", "5",
                             "--stats-json", str(stats)], env=env, cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    rep = subprocess.Popen(_replay_cmd(sk, "--loop", "--duration", "4.5", "--pause-at", "2.0",
                                       "--pause-s", "0.6"), env=env, cwd=ROOT)
    try:
        out, _ = side.communicate(timeout=30)
        rep.wait(timeout=10)
    finally:
        side.kill()
        rep.kill()
        sub.close()
    assert side.returncode == 0, out
    s = json.loads(stats.read_text())
    c = s["counters"]
    assert c["activations"] == 2 and c["stale_ticks"] >= 15 and c["nonfinite"] == 0 and c["bad"] == 0, out
    rx = sub.rx
    assert len(rx) > 150, out
    idx = _check_stream(rx)
    segs = _segments(idx)
    assert len(segs) == 2, [(g[0], g[-1]) for g in segs]
    gap = segs[1][0] - segs[0][-1]
    assert 15 <= gap <= 35, gap       # 0.6 s pause - 0.2 s stale timeout ~ 20 ticks


@needs_gpu
@needs_zmq
def test_e2e_replay_sidecar_holoretarget(tmp_path):
    """Same chain with the real GPU HoloRetarget: plausible G1 reference at 50 Hz."""
    sk, ref = f"tcp://127.0.0.1:{_free_port()}", f"tcp://127.0.0.1:{_free_port()}"
    stats = tmp_path / "stats.json"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "python")}
    sub = _RefSub(ref)
    side = subprocess.Popen([sys.executable, "-m", "holodeploy.retarget",
                             "--skeleton-endpoint", sk, "--reference-endpoint", ref, "--duration", "60",
                             "--stats-json", str(stats)], env=env, cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        # wait for the warm-up (kernel cache) before streaming
        t_end = time.monotonic() + 300
        lines = []
        while time.monotonic() < t_end:
            line = side.stdout.readline()
            lines.append(line)
            if "running at" in line or not line:
                break
        rep = subprocess.Popen(_replay_cmd(sk, "--duration", "6"), env=env, cwd=ROOT)
        rep.wait(timeout=30)
        time.sleep(0.5)
        side.terminate()
        out, _ = side.communicate(timeout=30)
    finally:
        side.kill()
        sub.close()
    out = "".join(lines) + out
    assert side.returncode == 0, out
    s = json.loads(stats.read_text())
    assert s["counters"]["nonfinite"] == 0 and s["counters"]["limit_out"] == 0, out
    rx = sub.rx
    assert len(rx) > 250, out
    idx = _check_stream(rx)
    assert len(_segments(idx)) == 1
    q = np.stack([r[2] for r in rx]).astype(np.float64)
    assert 0.6 < q[:, 2].min() and q[:, 2].max() < 0.9           # pelvis height (G1 ~0.79 standing)
    assert s["retarget_ms"]["p99"] < 10.0


# ---------------------------------------------------------------- process: status file, exit codes
def _wait_state(path: Path, states: tuple[str, ...], timeout: float = 20.0) -> dict:
    from holodeploy.retarget.status import read_status

    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        s = read_status(path)
        if s is not None and s.get("state") in states:
            return s
        time.sleep(0.05)
    raise AssertionError(f"{path}: no state in {states}: {read_status(path)}")


def _sidecar_cmd(*extra: str) -> list[str]:
    return [sys.executable, "-m", "holodeploy.retarget", *extra]


@needs_zmq
def test_status_file_warming_ready_streaming_and_sigterm(tmp_path):
    st = tmp_path / "run/retarget.status.json"
    sk, ref = f"tcp://127.0.0.1:{_free_port()}", f"tcp://127.0.0.1:{_free_port()}"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "python")}
    p = subprocess.Popen(_sidecar_cmd("--fake-backend", "--fake-warmup-s", "1.0", "--status-file", str(st),
                                      "--skeleton-endpoint", sk, "--reference-endpoint", ref),
                         env=env, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        s = _wait_state(st, ("warming",))
        assert s["pid"] == p.pid
        s = _wait_state(st, ("ready",))
        assert s["detail"] == "idle" and s["counters"]["published"] == 0
        rep = subprocess.Popen(_replay_cmd(sk, "--duration", "1.5"), env=env, cwd=ROOT)
        s = _wait_state(st, ("streaming",))
        assert s["last_retarget_ms"] is not None and s["frame_index"] >= 0
        rep.wait(timeout=10)
        s = _wait_state(st, ("stale",), timeout=5)
        assert s["detail"] == "stale"
        p.send_signal(signal.SIGTERM)
        out, _ = p.communicate(timeout=10)
    finally:
        p.kill()
    assert p.returncode == 0, out
    s = json.loads(st.read_text())
    assert s["state"] == "stopped" and s["counters"]["published"] > 0
    assert not list(st.parent.glob(".*.tmp"))  # atomic writes leave no temp files


def test_fatal_init_exits_3_with_error_status(tmp_path):
    st = tmp_path / "s.json"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "python")}
    r = subprocess.run(_sidecar_cmd("--holoretarget-root", str(tmp_path / "nope"), "--status-file", str(st)),
                       env=env, cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 3, r.stdout + r.stderr
    s = json.loads(st.read_text())
    assert s["state"] == "error" and "has no holoretarget/ package" in s["detail"]
    assert "FATAL" in r.stdout


@needs_zmq
def test_port_in_use_exits_3(tmp_path):
    import zmq

    ref = f"tcp://127.0.0.1:{_free_port()}"
    ctx = zmq.Context()
    blocker = ctx.socket(zmq.PUB)
    blocker.bind(ref)
    try:
        r = subprocess.run(_sidecar_cmd("--fake-backend", "--status-file", str(tmp_path / "s.json"),
                                        "--reference-endpoint", ref),
                           env={**os.environ, "PYTHONPATH": str(ROOT / "python")}, cwd=ROOT,
                           capture_output=True, text=True, timeout=30)
    finally:
        blocker.close(0)
        ctx.term()
    assert r.returncode == 3 and "cannot open the ZMQ sockets" in r.stdout
    assert json.loads((tmp_path / "s.json").read_text())["state"] == "error"


@needs_zmq
def test_sigterm_during_warmup_is_clean(tmp_path):
    st = tmp_path / "s.json"
    p = subprocess.Popen(_sidecar_cmd("--fake-backend", "--fake-warmup-s", "30", "--status-file", str(st),
                                      "--reference-endpoint", f"tcp://127.0.0.1:{_free_port()}"),
                         env={**os.environ, "PYTHONPATH": str(ROOT / "python")}, cwd=ROOT,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        _wait_state(st, ("warming",))
        time.sleep(0.3)
        t0 = time.monotonic()
        p.send_signal(signal.SIGTERM)
        out, _ = p.communicate(timeout=10)
    finally:
        p.kill()
    assert p.returncode == 0 and time.monotonic() - t0 < 3, out
    assert json.loads(st.read_text())["state"] == "stopped"


def test_v1_skeleton_packet_with_extra_fields_and_heartbeat():
    """holodeploy-rs (V1, feat/vr-v1 64d74f6) adds trigger_* and controller_analog; its
    10 Hz tracking-lost heartbeats repeat frame_seq with tracking_valid=0."""
    body = synth.standing_pose()
    one = lambda v, t: np.asarray([v], t)  # noqa: E731
    fields = {"body_poses": body, "frame_seq": one(41, np.int64), "sample_t_ns": one(1, np.int64),
              "mono_ns": one(2, np.int64), "coordinate_space": one(0, np.uint8),
              "tracking_valid": one(1, np.uint8), "grip_left": one(0.1, np.float32),
              "grip_right": one(0.2, np.float32), "trigger_left": one(0.3, np.float32),
              "trigger_right": one(0.4, np.float32), "controller_analog": np.zeros((2, 4), np.float32)}
    f = decode_skeleton(pack_message(fields, b"body_poses"))
    assert f.frame_seq == 41 and f.tracking_valid and f.coordinate_space == 0
    hb = decode_skeleton(pack_message({**fields, "body_poses": np.zeros((24, 7), np.float32),
                                       "tracking_valid": one(0, np.uint8)}, b"body_poses"))
    core, fake = _core()
    core.on_frame(f, 0)
    assert core.tick(1 * MS) is not None
    core.on_frame(hb, 2 * MS)                 # heartbeat: output stops at once
    assert core.tick(3 * MS) is None and core.state == "tracking_invalid" and fake.calls == 1
