"""Orin body runtime for HoloMotion's Thor orchestrator (ops/runtime/holodeploy_runtime.sh)
and the content-addressed payload sync (ops/runtime/sync_payload.sh).

No robot: the stack runs with the null HAL (python/tests/fixtures/profiles/runtime_null_process.yaml)
or a shadow unitree_hg HAL on loopback, each scenario inside a private user + pid + network
namespace (``unshare``), so other processes on this host (other holodeploy runs, DDS on ``lo``)
can neither conflict with nor be touched by the test. Skipped without the release binaries
(``cd rust && cargo build --release -p hd-app -p hd-guard``) or without unprivileged
namespaces.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
RUNTIME = REPO / "ops/runtime/holodeploy_runtime.sh"
SYNC = REPO / "ops/runtime/sync_payload.sh"
BIN = Path(os.environ.get("HOLODEPLOY_TEST_BIN_DIR", REPO / "rust/target/release"))
FIX = REPO / "python/tests/fixtures/profiles"
NULL_PROFILE = FIX / "runtime_null_process.yaml"
SHADOW_LO = FIX / "runtime_shadow_lo.yaml"
PUBLISHING_LO = FIX / "runtime_publishing_lo.yaml"
UNSHARE = ["unshare", "--user", "--map-root-user", "--pid", "--fork", "--mount-proc", "--net"]


def _have_binaries() -> bool:
    rs, guard = BIN / "holodeploy-rs", BIN / "holodeploy-guard"
    if not (rs.exists() and guard.exists()):
        return False
    r = subprocess.run([str(rs), "profile-info", str(NULL_PROFILE)], capture_output=True, text=True)
    return r.returncode == 0


def _have_namespaces() -> bool:
    if shutil.which("unshare") is None or shutil.which("ip") is None:
        return False
    r = subprocess.run([*UNSHARE, "ip", "link", "set", "lo", "up"], capture_output=True)
    return r.returncode == 0


HAVE_BIN = _have_binaries()
needs_bin = pytest.mark.skipif(not HAVE_BIN, reason="release holodeploy-rs/holodeploy-guard (with profile-info) not built")
needs_ns = pytest.mark.skipif(not (HAVE_BIN and _have_namespaces()), reason="binaries or unprivileged namespaces missing")


def base_env(tmp: Path, **extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HOLODEPLOY_", "UNITREE_"))}
    env.update(
        HOME=str(tmp),
        HOLODEPLOY_ENV_FILE="/dev/null",
        HOLODEPLOY_BIN_DIR=str(BIN),
        HOLODEPLOY_GUARD_SOCKET=str(tmp / "guard.sock"),
        HOLODEPLOY_DOCKER=str(tmp / "no-docker"),  # absent: no container check
        HOLODEPLOY_BODY_PROFILE=str(NULL_PROFILE),
        HOLODEPLOY_DRYRUN_PROFILE=str(SHADOW_LO),
        HOLODEPLOY_HEARTBEAT_S="1",
    )
    env.update(extra)
    return env


def run_runtime(tmp: Path, target: str, **extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(RUNTIME), target], env=base_env(tmp, **extra),
                          capture_output=True, text=True, timeout=60)


PRELUDE = r"""
set -u
ip link set lo up
RT="bash {runtime}"
wait_for() {{  # wait_for <file> <regex> <timeout_s>
  local i
  for ((i = 0; i < $3 * 10; i++)); do grep -qE "$2" "$1" 2>/dev/null && return 0; sleep 0.1; done
  echo "TIMEOUT waiting for /$2/ in $1"; cat "$1"; return 1
}}
alive() {{ kill -0 "$1" 2>/dev/null && [[ "$(awk '{{print $3}}' /proc/$1/stat)" != Z ]]; }}
hd_procs() {{ for d in /proc/[0-9]*; do tr '\0' ' ' <$d/cmdline 2>/dev/null; echo; done | grep -E '^\S*holodeploy-(rs|guard) run' || true; }}
"""


def run_ns(tmp: Path, script: str, timeout: float = 60, **extra: str) -> subprocess.CompletedProcess:
    drv = tmp / "driver.sh"
    drv.write_text(PRELUDE.format(runtime=RUNTIME) + textwrap.dedent(script))
    r = subprocess.run([*UNSHARE, "bash", str(drv)], env=base_env(tmp, **extra), capture_output=True,
                       text=True, timeout=timeout, cwd=str(tmp))
    print(r.stdout)
    print(r.stderr)
    return r


# ------------------------------------------------------------------ gates (no processes)
@pytest.mark.parametrize(
    "target,env,msg",
    [
        ("body", {}, "UNITREE_V14_ALLOW_START=true"),
        ("body", {"UNITREE_V14_ALLOW_START": "false", "UNITREE_V14_DRY_RUN": "false"}, "ALLOW_START"),
        ("body", {"UNITREE_V14_ALLOW_START": "true"}, "use body-dry-run"),  # DRY_RUN unset = true
        ("body", {"UNITREE_V14_ALLOW_START": "true", "UNITREE_V14_DRY_RUN": "true"}, "use body-dry-run"),
        ("body-dry-run", {"UNITREE_V14_DRY_RUN": "true"}, "ALLOW_START"),
    ],
)
def test_gates_refuse_without_env(tmp_path, target, env, msg):
    r = run_runtime(tmp_path, target, **env)
    assert r.returncode == 4, r.stdout + r.stderr
    assert msg in r.stderr
    # refused before anything: no lock, no logs, no pidfiles
    assert not (tmp_path / ".local/state/holodeploy").exists()
    assert not (tmp_path / "holodeploy_data").exists()


@needs_bin
@pytest.mark.parametrize(
    "profile",
    [PUBLISHING_LO, REPO / "configs/profiles/real_g1_backpack_holomotion_clip.yaml"],
)
def test_dry_run_refuses_profiles_with_a_lowcmd_writer(tmp_path, profile):
    r = run_runtime(tmp_path, "body-dry-run", UNITREE_V14_ALLOW_START="true",
                    HOLODEPLOY_DRYRUN_PROFILE=str(profile))
    assert r.returncode == 4, r.stdout + r.stderr
    assert "would create a lowcmd writer" in r.stderr


@needs_bin
def test_preflight_args_refused_for_actuating_profiles(tmp_path):
    r = run_runtime(tmp_path, "body", UNITREE_V14_ALLOW_START="true", UNITREE_V14_DRY_RUN="false",
                    HOLODEPLOY_BODY_PROFILE=str(REPO / "configs/profiles/real_g1_backpack_holomotion_clip.yaml"),
                    HOLODEPLOY_PREFLIGHT_ARGS="--skip-dds")
    assert r.returncode == 4
    assert "only allowed for non-actuating profiles" in r.stderr


@needs_bin
def test_body_refuses_embedded_guard_profile(tmp_path):
    r = run_runtime(tmp_path, "body", UNITREE_V14_ALLOW_START="true", UNITREE_V14_DRY_RUN="false",
                    HOLODEPLOY_BODY_PROFILE=str(REPO / "configs/profiles/sim_holomotion_v141.yaml"))
    assert r.returncode == 4
    assert "guard.mode: process" in r.stderr


def test_status_and_stop_owned_when_nothing_runs(tmp_path):
    r = run_runtime(tmp_path, "status")
    assert r.returncode == 0
    line = r.stdout.splitlines()[0]
    assert line.startswith("holodeploy-runtime state=stopped mode=none ")
    assert "guard_pid=none policy_pid=none http=" in line
    for _ in range(2):  # idempotent
        r = run_runtime(tmp_path, "stop-owned")
        assert r.returncode == 0
        assert "absent" in r.stdout


def test_conflict_patterns_mirror_rust_proc_scan():
    rust = (REPO / "rust/crates/hd-guard/src/proc_scan.rs").read_text()
    block = rust.split("CONFLICTING_PROCESSES")[1].split("];")[0]
    rust_pats = re.findall(r'\(\s*"([^"]+)"\s*,', block)
    sh = RUNTIME.read_text()
    sh_pats = re.findall(r'^  "([^"]+)"$', sh.split("CONFLICT_PATTERNS=(")[1].split(")")[0], re.M)
    assert rust_pats and set(rust_pats) <= set(sh_pats), (rust_pats, sh_pats)
    assert "holodeploy-rs run" in sh_pats


# ------------------------------------------------------------------ full runs (namespaces)
REAL_GATES = {"UNITREE_V14_ALLOW_START": "true", "UNITREE_V14_DRY_RUN": "false"}


@needs_ns
def test_body_runs_and_sighup_stops_policy_then_guard(tmp_path):
    """HOLODEPLOY_DISCONNECT_ACTION=stop: a hang-up stops the policy, then the guard (damps)."""
    r = run_ns(tmp_path, """
        $RT body > out.log 2>&1 &
        R=$!
        wait_for out.log 'running: guard pid' 20 || exit 1
        wait_for out.log 'connected to guard' 10 || exit 1
        echo "STATUS: $($RT status | head -1)"
        ls .local/state/holodeploy/runtime/
        echo "PROCS: $(hd_procs | wc -l)"
        sleep 1.5
        kill -HUP $R
        wait $R; echo "RC=$?"
        echo "AFTER: $($RT status | head -1)"
        echo "LEFT: $(hd_procs | wc -l)"
        ls .local/state/holodeploy/runtime/
        cat out.log
    """, HOLODEPLOY_DISCONNECT_ACTION="stop", **REAL_GATES)
    out = r.stdout
    assert "RC=0" in out
    assert re.search(r"STATUS: holodeploy-runtime state=running mode=body runtime_pid=\d+ guard_pid=\d+ "
                     r"policy_pid=\d+ http=up fsm=PASSIVE guard_mode=process latch=none", out), out
    assert "PROCS: 2" in out and "LEFT: 0" in out
    assert "AFTER: holodeploy-runtime state=stopped" in out
    assert "stop requested: SIGHUP" in out
    # policy first, then the guard (which damps on its interrupt)
    i_pol, i_grd = out.index("stopping policy"), out.index("stopping guard")
    assert i_pol < i_grd
    assert out.index("[guard] interrupt: damping") > i_grd
    assert "guard exit status 0" in out
    assert "PREFLIGHT OK" in out
    assert "alive: guard" in out  # heartbeat (HOLODEPLOY_HEARTBEAT_S=1)


@needs_ns
def test_disconnect_holds_and_leaves_the_guard_running(tmp_path):
    """Default (hold): a hang-up asks the policy for `hold`, stops it, and leaves the
    guard running latched; stop-owned stops the guard afterwards; a new body refuses
    while that guard runs."""
    r = run_ns(tmp_path, """
        $RT body > out.log 2>&1 &
        R=$!
        wait_for out.log 'running: guard pid' 20 || exit 1
        wait_for out.log 'connected to guard' 10 || exit 1
        sleep 1
        kill -HUP $R
        wait $R; echo "RC=$?"
        echo "LEFT: $(hd_procs | wc -l)"
        ls .local/state/holodeploy/runtime/
        $RT body > again.log 2>&1; echo "AGAIN_RC=$?"
        cat again.log
        $RT stop-owned > stop.log 2>&1; echo "STOP_RC=$?"
        echo "AFTER_STOP: $(hd_procs | wc -l)"
        cat out.log stop.log
    """, **REAL_GATES)
    out = r.stdout
    assert "RC=0" in out
    assert "ssh disconnect (SIGHUP): robot to HOLD" in out
    assert "stopping policy" in out and "stopping guard" not in out.split("STOP_RC")[0]
    assert "LEFT: 1" in out, out  # the guard
    assert "left running (holds latched)" in out
    assert "AGAIN_RC=7" in out and "body lock" in out and "stop-owned" in out
    assert "STOP_RC=0" in out and "AFTER_STOP: 0" in out


@needs_ns
def test_body_stops_when_its_parent_dies(tmp_path):
    """ssh without a tty sends no SIGHUP: sshd just goes away and we are re-parented
    (HOLODEPLOY_DISCONNECT_ACTION=stop: full stop)."""
    r = run_ns(tmp_path, """
        bash -c "$RT body > out.log 2>&1 & echo \\$! > rt.pid; wait" &
        P=$!
        wait_for out.log 'running: guard pid' 20 || exit 1
        kill -9 $P
        for i in $(seq 100); do alive $(cat rt.pid) || break; sleep 0.2; done
        echo "RT_ALIVE: $(alive $(cat rt.pid) && echo yes || echo no)"
        echo "LEFT: $(hd_procs | wc -l)"
        cat out.log
    """, HOLODEPLOY_DISCONNECT_ACTION="stop", **REAL_GATES)
    assert "RT_ALIVE: no" in r.stdout and "LEFT: 0" in r.stdout
    assert "parent exited (ssh disconnect)" in r.stdout
    assert r.stdout.index("stopping policy") < r.stdout.index("stopping guard")


@needs_ns
def test_body_detects_parent_death_during_startup(tmp_path):
    """The parent dies before the stack is up: still detected once the loop starts."""
    r = run_ns(tmp_path, """
        bash -c "$RT body > out.log 2>&1 & echo \\$! > rt.pid; wait" &
        P=$!
        wait_for out.log 'mode=body' 20 || exit 1
        kill -9 $P
        for i in $(seq 150); do alive $(cat rt.pid) || break; sleep 0.2; done
        echo "RT_ALIVE: $(alive $(cat rt.pid) && echo yes || echo no)"
        echo "LEFT: $(hd_procs | wc -l)"
        cat out.log
    """, HOLODEPLOY_DISCONNECT_ACTION="stop", **REAL_GATES)
    assert "RT_ALIVE: no" in r.stdout and "LEFT: 0" in r.stdout, r.stdout
    assert "parent exited (ssh disconnect)" in r.stdout


@needs_ns
def test_parent_death_holds_by_default(tmp_path):
    r = run_ns(tmp_path, """
        bash -c "$RT body > out.log 2>&1 & echo \\$! > rt.pid; wait" &
        P=$!
        wait_for out.log 'running: guard pid' 20 || exit 1
        wait_for out.log 'connected to guard' 10 || exit 1
        kill -9 $P
        for i in $(seq 100); do alive $(cat rt.pid) || break; sleep 0.2; done
        echo "RT_ALIVE: $(alive $(cat rt.pid) && echo yes || echo no)"
        echo "LEFT: $(hd_procs | wc -l)"
        $RT stop-owned > /dev/null 2>&1; echo "AFTER_STOP: $(hd_procs | wc -l)"
        cat out.log
    """, **REAL_GATES)
    assert "RT_ALIVE: no" in r.stdout and "LEFT: 1" in r.stdout, r.stdout
    assert "parent exited (ssh disconnect)): robot to HOLD" in r.stdout
    assert "AFTER_STOP: 0" in r.stdout


@needs_ns
def test_body_dry_run_never_publishes_lowcmd(tmp_path):
    docker = tmp_path / "docker"
    # HoloMotion camera containers run beside us and are not conflicts
    docker.write_text("#!/bin/sh\necho holomotion-collect-unitree-v14-example-camera-head\n")
    docker.chmod(0o755)
    r = run_ns(tmp_path, f"""
        $RT body-dry-run > out.log 2>&1 &
        R=$!
        wait_for out.log 'running: guard pid' 20 || exit 1
        sleep 1
        {BIN}/holodeploy-rs watch-lowcmd {SHADOW_LO} --seconds 3 > watch.log 2>&1; echo "WATCH_RC=$?"
        cat watch.log
        echo "STATUS: $($RT status | head -1)"
        kill -TERM $R
        wait $R; echo "RC=$?"
        cat out.log
    """, HOLODEPLOY_DOCKER=str(docker), UNITREE_V14_ALLOW_START="true",
        HOLODEPLOY_PREFLIGHT_ARGS="--skip-dds")  # no lowstate on loopback
    out = r.stdout
    assert "WATCH_RC=0" in out, out  # 0 = no LowCmd_ sample from anyone
    assert "STATUS: holodeploy-runtime state=running mode=body-dry-run" in out
    assert "SHADOW MODE" in out
    assert "--confirm-real" not in out
    assert "RC=0" in out


@needs_ns
def test_body_refuses_conflicts(tmp_path):
    docker = tmp_path / "docker"
    docker.write_text("#!/bin/sh\necho holomotion-collect-unitree-v14-example\n")
    docker.chmod(0o755)
    broken = tmp_path / "docker-broken"
    broken.write_text("#!/bin/sh\necho 'permission denied' >&2\nexit 1\n")
    broken.chmod(0o755)
    r = run_ns(tmp_path, f"""
        (exec -a "policy_node_29dof --ros-args" sleep 30) &
        F=$!
        sleep 0.3
        $RT body > a.log 2>&1; echo "RC_PROC=$?"; cat a.log
        kill -9 $F; wait $F 2>/dev/null
        HOLODEPLOY_DOCKER={docker} $RT body > b.log 2>&1; echo "RC_CONT=$?"; cat b.log
        HOLODEPLOY_DOCKER={broken} $RT body > c.log 2>&1; echo "RC_DOCKER=$?"; cat c.log
        echo "LEFT: $(hd_procs | wc -l)"
    """, **REAL_GATES)
    out = r.stdout
    assert "RC_PROC=3" in out and "policy_node_29dof" in out
    assert "RC_CONT=3" in out and "container holomotion-collect-unitree-v14-example" in out
    assert "RC_DOCKER=5" in out
    assert "LEFT: 0" in out


@needs_ns
def test_stop_owned_is_idempotent_and_spares_foreign_processes(tmp_path):
    r = run_ns(tmp_path, """
        S=.local/state/holodeploy/runtime
        # same name as our guard, not ours (no "run": not a conflict either)
        (exec -a holodeploy-guard sleep 120) &
        F=$!
        $RT body > out.log 2>&1 &
        R=$!
        wait_for out.log 'connected to guard' 20 || exit 1
        # 1) runtime alive: stop-owned asks it to do the ordered stop
        $RT stop-owned > s1.log 2>&1; echo "S1=$?"; cat s1.log
        wait $R; echo "RC=$?"
        echo "FOREIGN1: $(alive $F && echo alive || echo dead)"
        $RT stop-owned > s2.log 2>&1; echo "S2=$?"; cat s2.log
        # 2) runtime SIGKILLed: its children are orphans; stop-owned stops them in order
        $RT body > out2.log 2>&1 &
        R=$!
        wait_for out2.log 'connected to guard' 20 || exit 1
        kill -9 $R; wait $R 2>/dev/null
        echo "ORPHANS: $(hd_procs | wc -l)"
        $RT status | head -1
        $RT stop-owned > s3.log 2>&1; echo "S3=$?"; cat s3.log
        echo "LEFT: $(hd_procs | wc -l)"
        # 3) stale pidfile pointing at the foreign process (pid reuse): not touched
        echo "$F 1 $(readlink -f /proc/$F/exe)" > $S/guard.pid
        $RT stop-owned > s4.log 2>&1; echo "S4=$?"; cat s4.log
        echo "FOREIGN2: $(alive $F && echo alive || echo dead)"
        kill -9 $F
    """, timeout=90, **REAL_GATES)
    out = r.stdout
    assert "S1=0" in out and "RC=0" in out and "S2=0" in out and "S3=0" in out and "S4=0" in out
    assert "stopping owned runtime" in out
    assert "FOREIGN1: alive" in out and "FOREIGN2: alive" in out
    assert "ORPHANS: 2" in out and "LEFT: 0" in out
    assert "state=degraded" in out  # runtime gone, children left
    s3 = out.split("S3=", 1)[1].split("LEFT:", 1)[0]
    assert s3.index("stopping policy") < s3.index("stopping guard")
    assert out.count("owned holodeploy runtime is absent") >= 2  # S2, S4


@needs_bin
def test_ensure(tmp_path):
    r = run_runtime(tmp_path, "ensure", HOLODEPLOY_BODY_PROFILE=str(NULL_PROFILE))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ensure: OK" in r.stdout
    r = run_runtime(tmp_path, "ensure", HOLODEPLOY_BIN_DIR=str(tmp_path / "nobin"))
    assert r.returncode == 1
    assert "FAIL missing binary" in r.stderr


# ------------------------------------------------------------------ payload sync
@needs_bin
def test_payload_sync_skips_same_sha_and_switches_atomically(tmp_path):
    # tiny stand-ins for the binaries (only the ELF header is read: arch check)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    for b in ("holodeploy-rs", "holodeploy-guard"):
        (fake_bin / b).write_bytes((BIN / b).read_bytes()[:4096])
        (fake_bin / b).chmod(0o755)
    models = tmp_path / "m/models/hm"
    models.mkdir(parents=True)
    (models / "a.onnx").write_bytes(os.urandom(50_000))
    remote_home = tmp_path / "remote"
    env = {k: v for k, v in os.environ.items() if not k.startswith("HOLODEPLOY_")}
    env.update(HOME=str(remote_home), XDG_CACHE_HOME=str(tmp_path / "cache"), HOLODEPLOY_SSH="bash -c",
               HOLODEPLOY_BIN_DIR=str(fake_bin), HOLODEPLOY_LIB_DIR=str(tmp_path / "nolib"),
               HOLODEPLOY_MODELS_ROOT=str(tmp_path / "m"), HOLODEPLOY_MODELS="models/hm/a.onnx")

    def sync():
        r = subprocess.run(["bash", str(SYNC)], env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        return r

    base = remote_home / ".cache/holodeploy"
    r1 = sync()
    assert r1.stdout.strip() == str(base / "current")
    sha1 = re.search(r"payload sha256 ([0-9a-f]{64})", r1.stderr).group(1)
    assert "uploading payload" in r1.stderr and "uploading model" in r1.stderr
    cur = base / "current"
    assert cur.is_symlink() and os.readlink(cur) == f"payloads/{sha1}"
    assert (cur / ".payload-sha256").read_text().strip() == sha1
    assert (cur / "assets/gaits/holomotion_stand_walk.yaml").is_file()  # controller stand_walk
    assert (cur / "ops/runtime/holodeploy_runtime.sh").exists() and (cur / "bin/holodeploy-guard").exists()
    # models resolve through the shared store and match the manifest
    chk = subprocess.run(["sha256sum", "-c", "models.sha256"], cwd=cur, capture_output=True, text=True)
    assert chk.returncode == 0, chk.stdout + chk.stderr

    r2 = sync()  # same content: same sha, nothing uploaded
    assert f"payload sha256 {sha1}" in r2.stderr
    assert "skipping upload" in r2.stderr and "up to date" in r2.stderr
    assert "uploading" not in r2.stderr

    (models / "a.onnx").write_bytes(os.urandom(50_000))  # new model -> new manifest -> new sha
    r3 = sync()
    sha3 = re.search(r"payload sha256 ([0-9a-f]{64})", r3.stderr).group(1)
    assert sha3 != sha1 and "uploading model" in r3.stderr
    assert os.readlink(cur) == f"payloads/{sha3}"
    assert (base / "payloads" / sha1 / ".payload-sha256").exists()  # old payload kept (running processes)
    assert not list(base.glob(".current.tmp.*")) and not list((base / "incoming").iterdir())

    env["HOLODEPLOY_BIN_DIR"] = str(fake_bin)
    other = tmp_path / "armbin"
    other.mkdir()
    for b in ("holodeploy-rs", "holodeploy-guard"):  # patch e_machine to aarch64 (183)
        data = bytearray((fake_bin / b).read_bytes())
        data[18:20] = (183).to_bytes(2, "little")
        (other / b).write_bytes(bytes(data))
        (other / b).chmod(0o755)
    if os.uname().machine != "aarch64":
        env["HOLODEPLOY_BIN_DIR"] = str(other)
        r = subprocess.run(["bash", str(SYNC)], env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode == 3 and "refusing: binaries are aarch64" in r.stderr
        assert os.readlink(cur) == f"payloads/{sha3}"


# ------------------------------------------------------------------ retarget sidecar
RETARGET_PROFILE = FIX / "runtime_null_retarget.yaml"
VENV_PY = REPO / ".venv/bin/python"
RT_PROCS = r"""
rt_procs() { for d in /proc/[0-9]*; do tr '\0' ' ' <$d/cmdline 2>/dev/null; echo; done | grep -E 'holodeploy.retarget|holodeploy-retarget-rs' | grep -v grep || true; }
rt_pid() { sed -n 's/.*"pid": *\([0-9]*\).*/\1/p' .local/state/holodeploy/runtime/retarget.status.json 2>/dev/null; }
"""
FAKE_SIDECAR = r"""#!/usr/bin/env bash
# fake `python -m holodeploy.retarget`: FAKE_RT_MODE = never_ready | fatal | crash_after_ready
status=""
while [[ $# -gt 0 ]]; do [[ "$1" == --status-file ]] && status="$2"; shift; done
w() { printf '{"pid": %s, "state": "%s", "detail": "%s"}\n' "$$" "$1" "$2" > "$status.tmp" && mv -f "$status.tmp" "$status"; }
trap 'w stopped sigterm; exit 0' TERM
echo "fake sidecar pid $$ mode $FAKE_RT_MODE"
case "$FAKE_RT_MODE" in
  never_ready) w warming "compiling forever"; while :; do sleep 0.1; done ;;
  fatal) w error "no CUDA device visible to Warp"; exit 3 ;;
  crash_after_ready) w ready idle; sleep "${FAKE_RT_LIFE_S:-1}"; echo "fake crash"; exit 7 ;;
esac
"""


def _fake_sidecar(tmp: Path) -> str:
    f = tmp / "fake_sidecar.sh"
    f.write_text(FAKE_SIDECAR)
    f.chmod(0o755)
    return str(f)


needs_venv = pytest.mark.skipif(not VENV_PY.exists(), reason="repo .venv missing")


@needs_ns
@needs_venv
def test_retarget_sidecar_starts_first_is_supervised_and_stops_last(tmp_path):
    """Real sidecar (--fake-backend): ready before the guard starts, streaming with a
    skeleton replay, restarted after SIGKILL, in `status`, stopped after policy + guard."""
    r = run_ns(tmp_path, f"""
        {RT_PROCS}
        $RT body > out.log 2>&1 &
        R=$!
        wait_for out.log 'running: guard pid' 30 || exit 1
        wait_for out.log 'connected to guard' 10 || exit 1
        echo "STATUS1: $($RT status | head -1)"
        # Observe streaming while replay is still publishing; after it finishes the
        # sidecar correctly becomes stale, so two sequential status calls race it.
        {VENV_PY} {REPO}/scripts/replay_skeleton.py --synthetic --duration 10 --quiet &
        XR_REPLAY=$!
        for i in $(seq 50); do
            $RT status > xr_status.log
            if grep -q '  retarget: streaming .* detail "active"' xr_status.log; then break; fi
            sleep 0.05
        done
        echo "STATUS2: $(head -1 xr_status.log)"
        grep '  retarget:' xr_status.log
        kill -TERM $XR_REPLAY
        wait $XR_REPLAY || true
        P1=$(rt_pid); kill -9 $P1
        wait_for out.log 'retarget sidecar restarted' 10 || exit 1
        for i in $(seq 50); do [[ "$(rt_pid)" != "$P1" ]] && $RT status | head -1 | grep -q 'retarget=ready' && break; sleep 0.2; done
        echo "STATUS3: $($RT status | head -1)"
        kill -TERM $R
        wait $R; echo "RC=$?"
        echo "AFTER: $($RT status | head -1)"
        echo "LEFT: $(hd_procs | wc -l) $(rt_procs | wc -l)"
        cat out.log
    """, timeout=120, HOLODEPLOY_BODY_PROFILE=str(RETARGET_PROFILE), HOLODEPLOY_RETARGET_PY=str(VENV_PY),
        HOLODEPLOY_RETARGET_ARGS="--fake-backend --fake-warmup-s 1", **REAL_GATES)
    out = r.stdout
    assert "RC=0" in out, out
    assert "retarget sidecar: on (deployment plan)" in out
    # sidecar ready before the guard is started; stop order policy, guard, retarget
    assert out.index("retarget sidecar ready after") < out.index("+ holodeploy-guard run")
    assert "retarget: warming (fake backend)" in out
    assert re.search(r"STATUS1: holodeploy-runtime state=running .* retarget=ready retarget_pid=\d+", out), out
    assert re.search(r"STATUS2: .* retarget=streaming retarget_pid=\d+", out), out
    assert re.search(r"  retarget: streaming pid \d+ detail \"active\" frame_index \d+ published [1-9]", out), out
    assert "retarget sidecar exited (exit 137" in out and "restart 1/5 in 1s" in out
    assert re.search(r"STATUS3: .* retarget=ready retarget_pid=\d+", out), out
    tail = out.split("stop requested: SIGTERM", 1)[1]
    assert tail.index("stopping policy") < tail.index("stopping guard") < tail.index("stopping retarget")
    assert "retarget exit status 0" in tail
    assert "AFTER: holodeploy-runtime state=stopped mode=none" in out and "retarget=off retarget_pid=none" in out
    assert "LEFT: 0 0" in out


@needs_ns
def test_retarget_ready_timeout_and_fatal_init_start_nothing(tmp_path):
    fake = _fake_sidecar(tmp_path)
    r = run_ns(tmp_path, """
        $RT body > a.log 2>&1; echo "RC_TIMEOUT=$?"; cat a.log
        FAKE_RT_MODE=fatal $RT body > b.log 2>&1; echo "RC_FATAL=$?"; cat b.log
        echo "LEFT: $(hd_procs | wc -l) $(pgrep -fc fake_sidecar)"
        echo "STATUS: $($RT status | head -1)"
    """, timeout=60, HOLODEPLOY_BODY_PROFILE=str(RETARGET_PROFILE), HOLODEPLOY_RETARGET_PY=fake,
        HOLODEPLOY_RETARGET_READY_TIMEOUT_S="2", FAKE_RT_MODE="never_ready", **REAL_GATES)
    out = r.stdout
    a, b = out.split("RC_TIMEOUT=")[1].split("RC_FATAL=")
    assert a.startswith("1") and "not ready within 2s (state warming: compiling forever)" in a
    assert "retarget: warming (compiling forever)" in a and "stopping retarget" in a
    assert "+ holodeploy-guard run" not in a and "nothing else started" in a
    assert b.startswith("1") and "exited during startup (exit 3: no CUDA device visible to Warp)" in b
    assert "+ holodeploy-guard run" not in b
    assert "LEFT: 0 0" in out
    assert "STATUS: holodeploy-runtime state=stopped" in out


@needs_ns
def test_retarget_crash_restarts_with_backoff_then_gives_up_body_keeps_running(tmp_path):
    fake = _fake_sidecar(tmp_path)
    r = run_ns(tmp_path, """
        $RT body > out.log 2>&1 &
        R=$!
        wait_for out.log 'running: guard pid' 20 || exit 1
        wait_for out.log 'GIVING UP' 30 || exit 1
        sleep 0.5
        echo "STATUS: $($RT status | head -2 | tr '\\n' ' ')"
        $RT status | grep 'RETARGET FAILED'
        echo "BODY: $(hd_procs | wc -l)"
        kill -TERM $R
        wait $R; echo "RC=$?"
        echo "AFTER: $($RT status | head -1)"
        cat out.log
    """, timeout=90, HOLODEPLOY_BODY_PROFILE=str(RETARGET_PROFILE), HOLODEPLOY_RETARGET_PY=fake,
        HOLODEPLOY_RETARGET_MAX_RESTARTS="2", FAKE_RT_MODE="crash_after_ready", FAKE_RT_LIFE_S="1",
        **REAL_GATES)
    out = r.stdout
    assert "restart 1/2 in 1s" in out and "restart 2/2 in 2s" in out, out
    assert out.count("retarget sidecar restarted (pid") == 2
    assert "after 2 restarts within 60s: GIVING UP" in out
    assert "The body keeps running" in out
    assert re.search(r"STATUS: holodeploy-runtime state=running .* retarget=failed retarget_pid=none", out), out
    assert "RETARGET FAILED: gave up after 2 restarts in 60s (last exit 7)" in out
    assert "BODY: 2" in out
    assert "RC=1" in out  # the runtime reports the failed sidecar on exit
    assert "retarget=off" in out.split("AFTER:")[1].splitlines()[0]


@needs_ns
@needs_venv
def test_retarget_stop_owned_after_sigkill_and_disconnect_hold(tmp_path):
    """Supervisor SIGKILLed: guard, policy and sidecar are orphans; stop-owned stops all
    three (policy, guard, sidecar). ssh disconnect (hold): the sidecar stops with the
    policy, the guard stays."""
    r = run_ns(tmp_path, f"""
        {RT_PROCS}
        $RT body > out.log 2>&1 &
        R=$!
        wait_for out.log 'connected to guard' 30 || exit 1
        kill -9 $R; wait $R 2>/dev/null
        echo "ORPHANS: $(hd_procs | wc -l) $(rt_procs | wc -l)"
        echo "DEGRADED: $($RT status | head -1)"
        $RT stop-owned > s.log 2>&1; echo "S=$?"; cat s.log
        echo "LEFT: $(hd_procs | wc -l) $(rt_procs | wc -l)"
        $RT body > out2.log 2>&1 &
        R=$!
        wait_for out2.log 'connected to guard' 30 || exit 1
        kill -HUP $R
        wait $R; echo "RC_HUP=$?"
        echo "HOLD_LEFT: $(hd_procs | wc -l) $(rt_procs | wc -l)"
        $RT stop-owned > /dev/null 2>&1
        echo "END: $(hd_procs | wc -l) $(rt_procs | wc -l)"
        cat out2.log
    """, timeout=120, HOLODEPLOY_BODY_PROFILE=str(RETARGET_PROFILE), HOLODEPLOY_RETARGET_PY=str(VENV_PY),
        HOLODEPLOY_RETARGET_ARGS="--fake-backend", **REAL_GATES)
    out = r.stdout
    assert "ORPHANS: 2 1" in out, out
    assert re.search(r"DEGRADED: holodeploy-runtime state=degraded .* retarget=ready retarget_pid=\d+", out), out
    s = out.split("S=", 1)[1].split("LEFT:", 1)[0]
    assert out.split("S=", 1)[1].startswith("0")
    assert s.index("stopping policy") < s.index("stopping guard") < s.index("stopping retarget")
    assert "LEFT: 0 0" in out
    assert "RC_HUP=0" in out and "HOLD_LEFT: 1 0" in out and "END: 0 0" in out
    assert "robot to HOLD" in out and "stopping retarget" in out.split("robot to HOLD", 1)[1]


@needs_bin
def test_retarget_detection_operator_holomotion_and_off(tmp_path):
    prof = str(FIX / "runtime_operator_holomotion.yaml")
    r = run_runtime(tmp_path, "ensure", HOLODEPLOY_BODY_PROFILE=prof,
                    HOLODEPLOY_RETARGET_PY=str(tmp_path / "no-python"))
    assert r.returncode == 1
    assert "FAIL retarget sidecar (deployment plan)" in r.stderr
    r = run_runtime(tmp_path, "ensure", HOLODEPLOY_BODY_PROFILE=prof, HOLODEPLOY_RETARGET="off")
    assert "retarget" not in r.stdout + r.stderr
    r = run_runtime(tmp_path, "body", HOLODEPLOY_BODY_PROFILE=str(RETARGET_PROFILE),
                    HOLODEPLOY_RETARGET_PY=str(tmp_path / "no-python"), **REAL_GATES)
    assert r.returncode == 2 and "missing retarget python" in r.stderr
    assert not (tmp_path / "holodeploy_data").exists()  # refused before logs / lock


RT_BIN = BIN / "holodeploy-retarget-rs"
needs_rt_bin = pytest.mark.skipif(not RT_BIN.exists(), reason="release holodeploy-retarget-rs not built")


@needs_bin
def test_retarget_rust_impl_selection(tmp_path):
    prof = str(FIX / "runtime_operator_holomotion.yaml")
    missing = str(tmp_path / "no-bin")
    r = run_runtime(tmp_path, "ensure", HOLODEPLOY_BODY_PROFILE=prof, HOLODEPLOY_RETARGET_IMPL="rust",
                    HOLODEPLOY_RETARGET_BIN=missing)
    assert r.returncode == 1
    assert f"FAIL retarget sidecar (deployment plan): {missing}" in r.stderr
    r = run_runtime(tmp_path, "body", HOLODEPLOY_BODY_PROFILE=str(RETARGET_PROFILE), HOLODEPLOY_RETARGET_IMPL="rust",
                    HOLODEPLOY_RETARGET_BIN=missing, **REAL_GATES)
    assert r.returncode == 2 and "missing retarget binary" in r.stderr
    r = run_runtime(tmp_path, "body", HOLODEPLOY_BODY_PROFILE=str(RETARGET_PROFILE), HOLODEPLOY_RETARGET_IMPL="cpp",
                    **REAL_GATES)
    assert r.returncode == 2 and "HOLODEPLOY_RETARGET_IMPL must be python|rust" in r.stderr
    assert not (tmp_path / "holodeploy_data").exists()  # refused before logs / lock
    if RT_BIN.exists():
        r = run_runtime(tmp_path, "ensure", HOLODEPLOY_BODY_PROFILE=prof, HOLODEPLOY_RETARGET_IMPL="rust")
        assert "ok   retarget sidecar (deployment plan): rust" in r.stdout, r.stdout


@needs_ns
@needs_venv
@needs_rt_bin
def test_retarget_rust_sidecar_starts_first_streams_and_stops_last(tmp_path):
    """HOLODEPLOY_RETARGET_IMPL=rust: holodeploy-retarget-rs (real IK) is ready before the guard,
    streams with a skeleton replay, shows in `status`, stops after policy + guard."""
    r = run_ns(tmp_path, f"""
        {RT_PROCS}
        $RT body > out.log 2>&1 &
        R=$!
        wait_for out.log 'running: guard pid' 30 || exit 1
        wait_for out.log 'connected to guard' 10 || exit 1
        echo "STATUS1: $($RT status | head -1)"
        {VENV_PY} {REPO}/scripts/replay_skeleton.py --synthetic --duration 10 --quiet &
        XR_REPLAY=$!
        for i in $(seq 50); do
            $RT status > xr_status.log
            if grep -q '  retarget: streaming .* detail "active"' xr_status.log; then break; fi
            sleep 0.05
        done
        echo "STATUS2: $(head -1 xr_status.log)"
        grep '  retarget:' xr_status.log
        kill -TERM $XR_REPLAY
        wait $XR_REPLAY || true
        kill -TERM $R
        wait $R; echo "RC=$?"
        echo "AFTER: $($RT status | head -1)"
        echo "LEFT: $(hd_procs | wc -l) $(rt_procs | wc -l)"
        cat out.log
    """, timeout=120, HOLODEPLOY_BODY_PROFILE=str(RETARGET_PROFILE), HOLODEPLOY_RETARGET_IMPL="rust", **REAL_GATES)
    out = r.stdout
    assert "RC=0" in out, out
    assert f"config {REPO}/configs/retarget/holoretarget.yaml, rust {RT_BIN}" in out, out
    assert out.index("retarget sidecar ready after") < out.index("+ holodeploy-guard run")
    assert "[retarget] running at 50 Hz (rust)" in out
    assert re.search(r"STATUS1: holodeploy-runtime state=running .* retarget=ready retarget_pid=\d+", out), out
    assert re.search(r"STATUS2: .* retarget=streaming retarget_pid=\d+", out), out
    assert re.search(r"  retarget: streaming pid \d+ detail \"active\" frame_index \d+ published [1-9]", out), out
    tail = out.split("stop requested: SIGTERM", 1)[1]
    assert tail.index("stopping policy") < tail.index("stopping guard") < tail.index("stopping retarget")
    assert "retarget exit status 0" in tail
    assert "AFTER: holodeploy-runtime state=stopped mode=none" in out and "retarget=off retarget_pid=none" in out
    assert "LEFT: 0 0" in out


# ------------------------------------------------------------------ collection stack
COLLECT_PROFILE = FIX / "runtime_null_collect.yaml"
FAKE_COLLECT = r'''#!/usr/bin/env python3
"""fake holodeploy-collect: `check-config` (Debug-like dump from env) and `run` (HTTP health /
status/summary / stop_with_outcome). FAKE_COLLECT_MODE = ok | never_ready | fatal | crash_after_ready;
FAKE_COLLECT_RECORD=1: an episode is recording."""
import json, os, signal, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port = int(os.environ.get("HD_COLLECT_PORT", "18080"))
root = os.environ.get("HD_COLLECT_ROOT") or os.path.expanduser("~/holodeploy_data/collect")
if sys.argv[1] == "check-config":
    # `check-config <cfg> [--set ..] --json` (holodeploy.collect.config/1 subset the runtime reads)
    assert "--json" in sys.argv and os.path.isfile(sys.argv[2]), sys.argv
    print(f"FAKE_COLLECT_CHECK_CONFIG {sys.argv[2:]}", file=sys.stderr)
    if os.environ.get("FAKE_COLLECT_BADCONFIG"):
        print("error: invalid config", file=sys.stderr)
        sys.exit(2)
    devs = [d for d in os.environ.get("FAKE_COLLECT_DEVICES", "").split(",") if d]
    print(json.dumps({"format": "holodeploy.collect.config/1", "root_dir": root, "root_path": root,
                      "http": {"host": "0.0.0.0", "port": port}, "devices": devs,
                      "video": {"enabled": True, "source": "pipeline", "capture": "v4l2",
                                "encoder": {"backend": os.environ.get("FAKE_COLLECT_BACKEND", "auto")}},
                      "readiness": {"min_free_gb": float(os.environ.get("FAKE_MIN_FREE_GB", "0.0"))}}, indent=1))
    sys.exit(0)
mode = os.environ.get("FAKE_COLLECT_MODE", "ok")
state = {"state": "RECORDING" if os.environ.get("FAKE_COLLECT_RECORD") else "READY"}
print(f"fake collect pid {os.getpid()} mode {mode} port {port}", flush=True)
if mode == "fatal":
    print("error: camera head: open failed", flush=True)
    sys.exit(3)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def reply(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        if self.path == "/health":
            self.reply({"ok": True})
        else:
            self.reply({"ok": True, "data": {"collector": {"state": state["state"], "readiness": {"reasons": []}},
                                              "episodes": {"episode_count": 1, "current_episode": "ep1"}}})
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
        print(f"FAKE_COLLECT {self.path} {body}", flush=True)
        state["state"] = "READY"
        self.reply({"ok": True, "data": {}})

def term(*_):
    print(f"fake collect: SIGTERM, shutdown in state {state['state']}", flush=True)
    os._exit(0)
signal.signal(signal.SIGTERM, term)
if mode == "never_ready":
    while True:
        time.sleep(0.1)
srv = ThreadingHTTPServer(("127.0.0.1", port), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
if mode == "crash_after_ready":
    time.sleep(float(os.environ.get("FAKE_COLLECT_LIFE_S", "1")))
    print("fake collect crash", flush=True)
    os._exit(7)
while True:
    time.sleep(0.1)
'''
FAKE_HAND = r'''#!/usr/bin/env bash
# fake `holodeploy-hand run <cfg> --status-file <f> [--arm]`: FAKE_HAND_MODE = ok | never_ready |
# crash_after_ready. `check-config` is the real binary (resolves the test's hand.yaml).
if [[ "$1" == check-config ]]; then exec "$REAL_HOLODEPLOY_HAND" "$@"; fi
armed=false status=""
prev=""
for a in "$@"; do
  [[ "$a" == --arm ]] && armed=true
  [[ "$prev" == --status-file ]] && status="$a"
  prev="$a"
done
log() { echo "[$(date +%s.%N) INFO holodeploy-hand] $*"; }
st() {  # st <state> <connected> [error]
  [[ -n "$status" ]] || return
  printf '{"format":"holodeploy.hand.status/1","pid":%s,"state":"%s","ready":%s,"armed":%s,"last_error":"","sides":{"left":{"port":"/dev/fake-l","connected":%s,"armed":%s,"faults":[],"last_error":"%s"},"right":{"port":"/dev/fake-r","connected":%s,"armed":%s,"faults":[],"last_error":""}}}\n' \
    $$ "$1" "$2" "$armed" "$2" "$armed" "${3:-}" "$2" "$armed" >"$status.tmp" && mv "$status.tmp" "$status"
}
trap 'log "left: opened on shutdown (armed=$armed)"; log "left: stopped"; st stopped false; exit 0' TERM INT
log "fake hand pid $$ armed=$armed status=$status"
st starting false
log "publishing HDHS v1 hand state on tcp://*:6013"
[[ "${FAKE_HAND_MODE:-ok}" == never_ready ]] && st starting false "open /dev/fake-l: No such device" && while :; do sleep 0.1; done
log "left: connected /dev/fake-l slave=0x7e serial=FAKE-L firmware=1 sku=2 armed=$armed"
log "right: connected /dev/fake-r slave=0x7f serial=FAKE-R firmware=1 sku=1 armed=$armed"
st ready true
log "READY: all enabled hands connected (left, right)"
if [[ "${FAKE_HAND_MODE:-ok}" == crash_after_ready ]]; then sleep "${FAKE_HAND_LIFE_S:-1}"; exit 9; fi
while :; do sleep 0.1; done
'''
FAKE_TIMEDATECTL = "#!/bin/sh\necho no\n"
FAKE_CAM_FAIL = "#!/bin/sh\necho '[ERROR] hevc_nvenc: OpenEncodeSessionEx failed: no encode device' >&2\nexit 1\n"
CO_PROCS = r"""
co_procs() { for d in /proc/[0-9]*; do tr '\0' ' ' <$d/cmdline 2>/dev/null; echo; done | grep -E 'fake_(collect|hand)' | grep -v grep || true; }
"""


def _collect_env(tmp: Path, **extra: str) -> dict[str, str]:
    """Fakes for holodeploy-collect / holodeploy-hand, devices = symlinks to /dev/null (char, rw)."""
    if not (BIN / "holodeploy-hand").exists():
        pytest.skip("release holodeploy-hand not built (its check-config resolves the hand config)")
    for name, body in (("fake_collect", FAKE_COLLECT), ("fake_hand", FAKE_HAND),
                       ("fake_timedatectl", FAKE_TIMEDATECTL), ("fake_cam_fail", FAKE_CAM_FAIL)):
        f = tmp / name
        f.write_text(body)
        f.chmod(0o755)
    devs = []
    for n in ("cam_head", "cam_lw", "hand_l", "hand_r"):
        link = tmp / "dev" / n
        link.parent.mkdir(exist_ok=True)
        if not link.exists():
            link.symlink_to("/dev/null")
        devs.append(str(link))
    hand_cfg = tmp / "hand.yaml"
    hand_cfg.write_text(textwrap.dedent(f"""\
        hand:
          enable_commands: true          # test only
          left:
            port: {devs[2]}
            slave_id: 0x7e
            expected_serial: FAKE-L
          right: {{port: {devs[3]}, slave_id: 0x7f, expected_serial: FAKE-R}}
        """))
    env = dict(
        HOLODEPLOY_BODY_PROFILE=str(COLLECT_PROFILE),
        HOLODEPLOY_COLLECT_BIN=str(tmp / "fake_collect"),
        HOLODEPLOY_HAND_BIN=str(tmp / "fake_hand"),
        HOLODEPLOY_HAND_CONFIG=str(hand_cfg),
        HOLODEPLOY_COLLECT_PORT="18090",
        HOLODEPLOY_COLLECT_ROOT=str(tmp / "collect_root"),
        HOLODEPLOY_CLOCK_OVERRIDE="1",
        HOLODEPLOY_TIMEDATECTL=str(tmp / "fake_timedatectl"),
        FAKE_COLLECT_DEVICES=f"{devs[0]},{devs[1]}",
        REAL_HOLODEPLOY_HAND=str(BIN / "holodeploy-hand"),
    )
    env.update(REAL_GATES)
    env.update(extra)
    return env


@needs_ns
def test_collection_starts_after_policy_is_ready_checked_and_stops_first(tmp_path):
    """Order: guard, policy, robot FSM known, hand (ready = both sides connected),
    collect (ready = /health); status shows them; stop: the recording episode is ended as
    failure through HTTP, then collect, hand, policy, guard."""
    r = run_ns(tmp_path, f"""
        {CO_PROCS}
        $RT body > out.log 2>&1 &
        R=$!
        wait_for out.log 'running: guard pid' 30 || exit 1
        echo "STATUS: $($RT status | head -1)"
        $RT status | grep -E '  (collect|hand):'
        echo "PROCS: $(hd_procs | wc -l) $(co_procs | wc -l)"
        kill -TERM $R
        wait $R; echo "RC=$?"
        echo "AFTER: $($RT status | head -1)"
        echo "LEFT: $(hd_procs | wc -l) $(co_procs | wc -l)"
        ls .local/state/holodeploy/runtime/
        cat out.log
        echo ===COLLECTLOG; cat holodeploy_data/runtime_logs/latest/collect.log
        echo ===HANDLOG; cat holodeploy_data/runtime_logs/latest/hand.log
    """, timeout=90, **_collect_env(tmp_path, HOLODEPLOY_HAND_ARM="true", FAKE_COLLECT_RECORD="1"))
    out = r.stdout
    assert "RC=0" in out, out
    assert "collection: on (deployment plan: optional)" in out
    assert "collect check: ok   camera device" in out and "collect check: ok   hand device" in out
    assert "collect check: ok   disk:" in out and "clock: check overridden" in out
    # start order: guard ready -> policy -> FSM known -> hand ready -> collect ready
    seq = ["+ holodeploy-guard run", "+ holodeploy-rs run", "robot fsm PASSIVE", "+ holodeploy-hand run",
           "hand ready after", "+ holodeploy-collect run", "collect ready after", "running: guard pid"]
    idx = [out.index(s) for s in seq]
    assert idx == sorted(idx), list(zip(seq, idx))
    assert "--arm (ARMED" in out and "armed=true" in out and "status=" in out
    assert re.search(r"  hand: ready \(left connected armed; right connected armed\) \S+hand.status.json", out), out
    assert re.search(r"STATUS: holodeploy-runtime state=running .* collect=recording collect_pid=\d+ hand=armed hand_pid=\d+", out), out
    assert re.search(r"  collect: recording pid \d+ http :18090 \(RECORDING episodes 1 current ep1\)", out), out
    assert "PROCS: 2 2" in out
    tail = out.split("stop requested: SIGTERM", 1)[1]
    order = ["collect: episode RECORDING; SIGTERM ends it as outcome aborted (runtime stop: SIGTERM)", "stopping collect", "stopping hand",
             "stopping policy", "stopping guard"]
    idx = [tail.index(s) for s in order]
    assert idx == sorted(idx), list(zip(order, idx))
    # no HTTP finalize: holodeploy-collect labels the open episode `aborted` itself on SIGTERM
    assert "FAKE_COLLECT /episodes" not in out
    assert "shutdown in state RECORDING" in out
    assert "left: opened on shutdown (armed=true)" in out
    assert "collect exit status 0" in tail and "hand exit status 0" in tail
    assert re.search(r"AFTER: holodeploy-runtime state=stopped .* collect=off collect_pid=none hand=off hand_pid=none", out)
    assert "LEFT: 0 0" in out
    assert "collection.info" not in out.split("LEFT:")[1].split("[holodeploy-runtime]")[0]


@needs_ns
def test_collection_crash_restarts_then_gives_up_body_keeps_running(tmp_path):
    r = run_ns(tmp_path, f"""
        {CO_PROCS}
        $RT body > out.log 2>&1 &
        R=$!
        wait_for out.log 'running: guard pid' 30 || exit 1
        wait_for out.log 'collect crashed .*GIVING UP' 40 || exit 1
        sleep 0.5
        echo "STATUS: $($RT status | head -1)"
        $RT status | grep 'COLLECT FAILED'
        echo "BODY: $(hd_procs | wc -l) $(co_procs | wc -l)"
        kill -TERM $R
        wait $R; echo "RC=$?"
        echo "LEFT: $(hd_procs | wc -l) $(co_procs | wc -l)"
        cat out.log
    """, timeout=120, **_collect_env(tmp_path, FAKE_COLLECT_MODE="crash_after_ready", FAKE_COLLECT_LIFE_S="1",
                                     HOLODEPLOY_COLLECT_MAX_RESTARTS="2"))
    out = r.stdout
    assert "restart 1/2 in 1s" in out and "restart 2/2 in 2s" in out, out
    assert out.count("collect restarted (pid") == 2
    assert "Guard and policy are not affected" in out
    assert re.search(r"STATUS: holodeploy-runtime state=running .* collect=failed collect_pid=none hand=running hand_pid=\d+", out), out
    assert "COLLECT FAILED: gave up after 2 restarts in 60s (last exit 7)" in out
    assert "BODY: 2 1" in out  # guard + policy, hand
    assert "RC=1" in out and "LEFT: 0 0" in out
    assert "hand exit status 0" in out


@needs_ns
def test_collection_ready_timeout_optional_vs_required(tmp_path):
    """Optional (profile): hand never ready -> collection stopped, body keeps running.
    HOLODEPLOY_COLLECT=on: collect fatal at start -> everything stops in order, exit 1."""
    r = run_ns(tmp_path, f"""
        {CO_PROCS}
        $RT body > a.log 2>&1 &
        R=$!
        wait_for a.log 'running: guard pid' 40 || exit 1
        echo "A_STATUS: $($RT status | head -1)"
        echo "A_PROCS: $(hd_procs | wc -l) $(co_procs | wc -l)"
        kill -TERM $R; wait $R; echo "A_RC=$?"
        FAKE_HAND_MODE=ok FAKE_COLLECT_MODE=fatal HOLODEPLOY_COLLECT=on $RT body > b.log 2>&1; echo "B_RC=$?"
        echo "B_LEFT: $(hd_procs | wc -l) $(co_procs | wc -l)"
        cat a.log; echo ===B; cat b.log
    """, timeout=120, **_collect_env(tmp_path, FAKE_HAND_MODE="never_ready", HOLODEPLOY_HAND_READY_TIMEOUT_S="2"))
    out = r.stdout
    a, b = out.split("===B", 1)
    assert ("hand not ready within 2s (sides left right must be connected; status: starting "
            in a and "left NOT connected (open /dev/fake-l: No such device); right NOT connected" in a), a
    assert "collection failed to start; the body keeps running without it" in a
    assert "+ holodeploy-collect run" not in a.split("A_RC=")[1]
    assert re.search(r"A_STATUS: holodeploy-runtime state=running .* collect=failed collect_pid=none hand=off", out), out
    assert "A_PROCS: 2 0" in out and "A_RC=0" in out
    assert "collect exited during startup (exit 3)" in b and "camera head: open failed" in b
    assert "collection is required (deployment plan: required) and failed to start: stopping" in b
    tail = b.split("stop requested: collection failed to start", 1)[1]
    assert tail.index("stopping policy") < tail.index("stopping guard")
    assert "B_RC=1" in out and "B_LEFT: 0 0" in out


@needs_ns
def test_collection_prestart_checks(tmp_path):
    """Missing / placeholder devices, clock, disk, NVENC: optional -> body starts without
    collection (status refused); HOLODEPLOY_COLLECT=on -> nothing starts (exit 6)."""
    env = _collect_env(tmp_path)
    devs = env["FAKE_COLLECT_DEVICES"].split(",")
    env["FAKE_COLLECT_DEVICES"] = f"{devs[0]},{tmp_path}/dev/missing_cam,/dev/v4l/by-id/FILL_ME_head-video-index0"
    r = run_ns(tmp_path, f"""
        {CO_PROCS}
        $RT body > a.log 2>&1 &
        R=$!
        wait_for a.log 'running: guard pid' 30 || exit 1
        echo "A_STATUS: $($RT status | head -1)"
        $RT status | grep 'COLLECT REFUSED'
        echo "A_PROCS: $(hd_procs | wc -l) $(co_procs | wc -l)"
        kill -TERM $R; wait $R; echo "A_RC=$?"
        HOLODEPLOY_COLLECT=on HOLODEPLOY_CLOCK_OVERRIDE= HOLODEPLOY_REF_TIME=$(( $(date +%s) - 7200 )) FAKE_MIN_FREE_GB=1e9 \
          HOLODEPLOY_NVENC_CHECK=on HOLODEPLOY_CAM_BIN={tmp_path}/fake_cam_fail $RT body > b.log 2>&1; echo "B_RC=$?"
        HOLODEPLOY_COLLECT=on HOLODEPLOY_CLOCK_OVERRIDE= FAKE_COLLECT_DEVICES= $RT body > c.log 2>&1; echo "C_RC=$?"
        echo "LEFT: $(hd_procs | wc -l) $(co_procs | wc -l)"
        cat a.log; echo ===B; cat b.log; echo ===C; cat c.log
    """, timeout=120, **env)
    out = r.stdout
    a, rest = out.split("===B", 1)
    b, c = rest.split("===C", 1)
    assert "collect check: FAIL camera device" in a and "missing_cam missing (unplugged?" in a
    assert "FILL_ME_head-video-index0 is a placeholder (fill it in on the robot: holodeploy-cam list" in a
    assert "!!! collection NOT started: 2 pre-start check(s) failed" in a
    assert "the body starts without collection" in a and "+ holodeploy-hand run" not in a
    assert re.search(r"A_STATUS: holodeploy-runtime state=running .* collect=refused collect_pid=none hand=off", out), out
    assert "COLLECT REFUSED: 2 pre-start check(s) failed" in out
    assert "A_PROCS: 2 0" in out and "A_RC=0" in out
    assert "B_RC=6" in out and "+ holodeploy-guard run" not in b
    assert re.search(r"clock: this host is \+7\d\d\d\.\d+ s off the caller's reference time", b), b
    assert "sudo date -s @$(date +%s.%N) && sudo hwclock -w" in b
    assert re.search(r"or on this host, now: sudo date -s @\d+\.\d+ && sudo hwclock -w", b)
    assert "disk: " in b and "< readiness.min_free_gb 1000000000" in b
    assert "nvenc: hevc_nvenc test failed: [ERROR] hevc_nvenc: OpenEncodeSessionEx failed" in b
    assert "collection is required (deployment plan: required) and" in b and "nothing started" in b
    # no NTP (fake timedatectl says no) and no reference time
    assert "C_RC=6" in out and "clock: not NTP-synchronized (no) and no reference time" in c
    assert "LEFT: 0 0" in out


@needs_ns
def test_collection_disconnect_hold_and_stop_owned_orphans(tmp_path):
    """ssh disconnect (hold): episode finalized, collection stopped, then the policy; the
    guard stays. Supervisor SIGKILLed: stop-owned stops collect (finalize), hand, policy, guard."""
    r = run_ns(tmp_path, f"""
        {CO_PROCS}
        $RT body > a.log 2>&1 &
        R=$!
        wait_for a.log 'running: guard pid' 30 || exit 1
        kill -HUP $R; wait $R; echo "HUP_RC=$?"
        echo "HOLD_LEFT: $(hd_procs | wc -l) $(co_procs | wc -l)"
        $RT stop-owned > /dev/null 2>&1
        $RT body > b.log 2>&1 &
        R=$!
        wait_for b.log 'running: guard pid' 30 || exit 1
        kill -9 $R; wait $R 2>/dev/null
        echo "ORPHANS: $(hd_procs | wc -l) $(co_procs | wc -l)"
        $RT status | head -1
        $RT stop-owned > s.log 2>&1; echo "S_RC=$?"
        echo "END: $(hd_procs | wc -l) $(co_procs | wc -l)"
        cat a.log; echo ===S; cat s.log; echo ===COLLECTLOG; cat holodeploy_data/runtime_logs/latest/collect.log
    """, timeout=120, **_collect_env(tmp_path, FAKE_COLLECT_RECORD="1"))
    out = r.stdout
    assert "HUP_RC=0" in out and "HOLD_LEFT: 1 0" in out, out
    hup = out.split("ssh disconnect (SIGHUP): robot to HOLD", 1)[1]
    assert hup.index("fsm after hold") < hup.index("stopping collect") < hup.index("stopping hand") < hup.index("stopping policy")
    assert "SIGTERM ends it as outcome aborted (runtime stop: SIGHUP)" in out
    assert "ORPHANS: 2 2" in out and "S_RC=0" in out and "END: 0 0" in out
    s = out.split("===S", 1)[1].split("===COLLECTLOG")[0]
    assert s.index("stopping collect") < s.index("stopping hand") < s.index("stopping policy") < s.index("stopping guard")
    assert "SIGTERM ends it as outcome aborted (runtime stop: stop-owned)" in out


@needs_ns
def test_collect_target_standalone_and_collect_stop(tmp_path):
    """Body without collection; `collect` adds the stack (refuses without a body);
    `collect-stop` stops it and the body keeps running. Body-managed collection:
    collect-stop asks the supervisor (no restart afterwards)."""
    r = run_ns(tmp_path, f"""
        {CO_PROCS}
        $RT collect > n.log 2>&1; echo "NOBODY_RC=$?"
        HOLODEPLOY_COLLECT=off $RT body > a.log 2>&1 &
        R=$!
        wait_for a.log 'running: guard pid' 30 || exit 1
        $RT collect > c.log 2>&1 &
        C=$!
        wait_for c.log 'collection running' 30 || exit 1
        echo "C_STATUS: $($RT status | head -1)"
        $RT collect > c2.log 2>&1; echo "SECOND_RC=$?"
        $RT collect-stop > cs.log 2>&1; echo "CS_RC=$?"
        wait $C; echo "C_RC=$?"
        echo "AFTER_CS: $(hd_procs | wc -l) $(co_procs | wc -l) $($RT status | head -1)"
        kill -TERM $R; wait $R
        $RT body > b.log 2>&1 &
        R=$!
        wait_for b.log 'running: guard pid' 30 || exit 1
        $RT collect-stop > bs.log 2>&1; echo "BS_RC=$?"
        sleep 2.5
        echo "B_AFTER: $(hd_procs | wc -l) $(co_procs | wc -l) $($RT status | head -1)"
        kill -TERM $R; wait $R; echo "B_RC=$?"
        cat n.log; echo ===C; cat c.log; echo ===C2; cat c2.log; echo ===CS; cat cs.log; echo ===B; cat b.log; echo ===BS; cat bs.log
    """, timeout=150, **_collect_env(tmp_path))
    out = r.stdout
    assert "NOBODY_RC=6" in out and "no running body: the policy does not answer" in out, out
    assert re.search(r"C_STATUS: holodeploy-runtime state=running .* collect=ready collect_pid=\d+ hand=running hand_pid=\d+", out), out
    assert "SECOND_RC=7" in out
    assert "CS_RC=0" in out and "C_RC=0" in out
    c = out.split("===C\n", 1)[1].split("===C2")[0]
    assert c.index("stopping collect") < c.index("stopping hand")
    assert re.search(r"AFTER_CS: 2 0 holodeploy-runtime state=running .* collect=off collect_pid=none hand=off", out), out
    assert "asking the body runtime" in out
    assert "collection stopped on request; guard and policy keep running" in out
    assert re.search(r"B_AFTER: 2 0 holodeploy-runtime state=running .* collect=off", out), out
    assert "B_RC=0" in out


@needs_bin
def test_collection_decision_and_ensure(tmp_path):
    env = _collect_env(tmp_path)
    r = subprocess.run(["bash", str(RUNTIME), "ensure"], env=base_env(tmp_path, **env), capture_output=True, text=True, timeout=60)
    assert "ok   collection (deployment plan: optional)" in r.stdout, r.stdout + r.stderr
    assert "hands left right" in r.stdout
    r = subprocess.run(["bash", str(RUNTIME), "ensure"], env=base_env(tmp_path, **{**env, "HOLODEPLOY_COLLECT": "off"}),
                       capture_output=True, text=True, timeout=60)
    assert "collection" not in r.stdout + r.stderr
    # plain profile: auto = off; missing binary with HOLODEPLOY_COLLECT=on: exit 2 before the lock
    r = run_runtime(tmp_path, "body", **{**env, "HOLODEPLOY_BODY_PROFILE": str(NULL_PROFILE), "HOLODEPLOY_COLLECT": "on",
                                         "HOLODEPLOY_COLLECT_BIN": str(tmp_path / "nope")})
    assert r.returncode == 2 and "collection: missing binary" in r.stderr and "nothing started" in r.stderr
    assert not (tmp_path / "holodeploy_data").exists()
    # arming needs hand.enable_commands
    (tmp_path / "hand2.yaml").write_text("hand:\n  left: {port: /dev/null, slave_id: 0x7e, expected_serial: X}\n")
    r = run_runtime(tmp_path, "body", **{**env, "HOLODEPLOY_COLLECT": "on", "HOLODEPLOY_HAND_ARM": "true",
                                         "HOLODEPLOY_HAND_CONFIG": str(tmp_path / "hand2.yaml")})
    assert r.returncode == 2 and "hand.enable_commands is not true" in r.stderr
    r = run_runtime(tmp_path, "body", **{**env, "HOLODEPLOY_COLLECT": "maybe"})
    assert r.returncode == 2 and "HOLODEPLOY_COLLECT must be auto|on|off" in r.stderr


@needs_bin
def test_collection_binaries_check_config_json(tmp_path):
    """The supervisor's inputs: `holodeploy-collect check-config <cfg> --json` and
    `holodeploy-hand check-config <cfg> --json` (real binaries)."""
    import json

    for b in ("holodeploy-collect", "holodeploy-hand"):
        if not (BIN / b).exists():
            pytest.skip(f"release {b} not built")
    env = {**os.environ, "HD_COLLECT_PORT": "18123", "HD_COLLECT_ROOT": str(tmp_path / "root"),
           "HD_CAM_HEAD": "/dev/v4l/by-id/cam-head"}
    r = subprocess.run([str(BIN / "holodeploy-collect"), "check-config", "configs/collect/thor_collect.yaml", "--set",
                        "readiness.min_free_gb=7", "--json"], cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    c = json.loads(r.stdout)
    assert c["format"] == "holodeploy.collect.config/1" and c["http"]["port"] == 18123
    assert c["root_path"] == str(tmp_path / "root") and c["readiness"]["min_free_gb"] == 7
    assert c["devices"][0] == "/dev/v4l/by-id/cam-head" and len(c["devices"]) == 3
    assert c["video"]["encoder"]["backend"] == "auto" and c["video"]["capture"] == "v4l2"
    names = [stream["name"] for stream in c["streams"]]
    assert names[:2] == ["robot", "teleop/skeleton"]
    assert "teleop/reference" not in names
    # A reference publisher is an explicit optional input for HoloMotion.
    ref_env = {**env, "HD_TELEOP_REFERENCE_STREAM": "tcp://127.0.0.1:6002"}
    ref = subprocess.run([str(BIN / "holodeploy-collect"), "check-config", "configs/collect/thor_collect.yaml", "--json"],
                         cwd=REPO, env=ref_env, capture_output=True, text=True)
    assert ref.returncode == 0, ref.stderr
    assert "teleop/reference" in [stream["name"] for stream in json.loads(ref.stdout)["streams"]]
    assert c["hands"]["endpoint"] == "tcp://127.0.0.1:6013"
    r = subprocess.run([str(BIN / "holodeploy-collect"), "check-config", "configs/collect/thor_collect.yaml", "--set",
                        "video.capture=synthetic", "--json"], cwd=REPO, env=env, capture_output=True, text=True)
    assert json.loads(r.stdout)["devices"] == []
    r = subprocess.run([str(BIN / "holodeploy-collect"), "check-config", "configs/collect/thor_collect.yaml", "--set",
                        "bogus=1", "--json"], cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "bogus" in r.stderr

    cfg = tmp_path / "hand.yaml"
    cfg.write_text("hand:\n  enable_commands: true\n  left: {port: /dev/null, slave_id: 0x7e, expected_serial: L1}\n"
                   "  right: {port: /dev/zero, slave_id: 0x7f, expected_serial: R1, enabled: false}\n")
    r = subprocess.run([str(BIN / "holodeploy-hand"), "check-config", str(cfg), "--set", "hand.left.port=/dev/full", "--json"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    h = json.loads(r.stdout)
    assert h["format"] == "holodeploy.hand.config/1" and h["enabled_sides"] == ["left"]
    assert h["sides"][0]["port"] == "/dev/full" and h["sides"][0]["port_resolved"] == "/dev/full"
    assert h["enable_commands"] is True and h["command_source"] == "grip_shm"  # code default; revo2.yaml: skeleton_stream
    r = subprocess.run([str(BIN / "holodeploy-hand"), "check-config", "configs/hand/revo2.yaml", "--json"], cwd=REPO,
                       capture_output=True, text=True)
    assert r.returncode != 0 and "expected_serial is not set" in r.stderr


@needs_bin
def test_ensure_reads_the_real_collect_check_config(tmp_path):
    if not (BIN / "holodeploy-collect").exists():
        pytest.skip("release holodeploy-collect not built")
    env = _collect_env(tmp_path, HOLODEPLOY_COLLECT_BIN=str(BIN / "holodeploy-collect"),
                       HOLODEPLOY_COLLECT_ARGS="--set video.capture=synthetic")
    r = subprocess.run(["bash", str(RUNTIME), "ensure"], env=base_env(tmp_path, **env), capture_output=True, text=True,
                       timeout=60)
    assert f"(http :18090, root {tmp_path}/collect_root), hands left right" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("reference_mode,endpoint", [
    ("connect", "tcp://127.0.0.1:6002"), ("connect", "tcp://localhost:7772"), ("bind", "tcp://*:7772"),
])
@pytest.mark.parametrize("kind,mode,override,expected", [
    ("operator_xr", "holomotion", None, "<profile>"),
    ("operator_xr", "sonic", None, "<unset>"),
    ("operator_xr", "holomotion", "tcp://custom:6102", "tcp://custom:6102"),
    ("operator_xr", "holomotion", "", ""),
    ("operator_xr", "sonic", "tcp://custom:6102", "tcp://custom:6102"),
    ("other", "holomotion", None, "<unset>"),
])
def test_collect_reference_default_from_plan_without_starting_processes(
        tmp_path, kind, mode, override, expected, reference_mode, endpoint):
    # Exercise the actual consumer with the native planner's shell contract.
    # Source dependency inference itself is covered by hd-app deployment tests.
    script = RUNTIME.read_text()
    decision = script[script.index("collect_decide() {"):].split("\n}", 1)[0] + "\n}\n"
    planner = script[script.index("deployment_plan_info() {"):].split("\n}", 1)[0] + "\n}\n"
    reference = endpoint if kind == "operator_xr" and mode == "holomotion" and reference_mode == "connect" else ""
    fields = dict(DP_COLLECT_ENABLED="false", DP_COLLECT_REQUIRED="false",
                  DP_COLLECT_CONFIG="/collect.yaml", DP_COLLECT_HAND="",
                  DP_HAND_ENABLED="false", DP_ROBOT_STREAM="false",
                  DP_TELEOP_REQUIRED="false", DP_LABEL_MODE="executed_actions",
                  DP_REQUIRE_SONIC_TOKEN="false", DP_REQUIRE_BATCH_MANIFEST="false",
                  DP_HAND_COMMAND_SOURCE="", DP_HAND_COMMAND_ENDPOINT="", DP_HAND_COMMAND_BIND="false",
                  DP_REFERENCE_ENDPOINT=reference, DP_REFERENCE_COUNT="1" if reference else "0")
    stub = tmp_path / "plan-reader"
    stub.write_text('#!/bin/bash\n[[ "$1" == plan ]] || exit 91\nprintf "%s\\n" "$TEST_PLAN_ASSIGNMENTS"\n')
    stub.chmod(0o755)
    env = os.environ.copy()
    env.pop("HD_TELEOP_REFERENCE_STREAM", None)
    if override is not None:
        env["HD_TELEOP_REFERENCE_STREAM"] = override
    env.update(HDRS=str(stub), COLLECT_MODE="auto", HAND_MODE="off", HAND_ARM="false",
               RETARGET_MODE="off", HOLODEPLOY_RETARGET="off",
               TEST_PLAN_ASSIGNMENTS="\n".join(k+"="+shlex.quote(v) for k,v in fields.items()))
    helpers = 'is_true() { [[ "$1" == true ]]; }; abs_profile() { echo "$1"; }; err() { echo "$*" >&2; }\n'
    result = subprocess.run(["bash", "-c", helpers + planner + decision +
                             'collect_decide ignored || exit; printf "%s" "${HD_TELEOP_REFERENCE_STREAM-<unset>}"'],
                            env=env, text=True, capture_output=True, check=True)
    if expected == "<profile>":
        expected = endpoint if reference_mode == "connect" else "<unset>"
    assert result.stdout == expected


@needs_ns
def test_unified_run_keeps_vr_hands_without_cameras_or_recorder(tmp_path):
    env = _collect_env(tmp_path, HOLODEPLOY_UNIFIED_MODE='run',
                       HOLODEPLOY_COLLECT_CONFIG=str(tmp_path / 'no-camera-config.yaml'),
                       HOLODEPLOY_COLLECT_BIN=str(tmp_path / 'no-recorder'),
                       HOLODEPLOY_HAND_ARM='true')
    result = run_ns(tmp_path, r'''
        $RT body > out.log 2>&1 & R=$!
        wait_for out.log 'VR hands ready' 30 || { kill -TERM $R; exit 1; }
        sleep 0.5
        $RT status | head -1
        kill -TERM $R; wait $R; echo "RC=$?"
        cat out.log
    ''', **env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'RC=0' in result.stdout
    assert '+ holodeploy-hand run' in result.stdout
    assert '+ holodeploy-collect run' not in result.stdout
    assert 'NVENC' not in result.stdout
    assert 'collect check:' not in result.stdout
    assert 'collection is required' not in result.stdout
    assert 'starting the collection stack' not in result.stdout
    assert 'hand check: ok' in result.stdout
    assert 'teleoperation hands: on' in result.stdout
    assert 'opened on shutdown (armed=true)' in result.stdout


@needs_ns
def test_unified_record_enables_collector_even_if_site_default_is_off(tmp_path):
    env = _collect_env(tmp_path, HOLODEPLOY_UNIFIED_MODE='record', HOLODEPLOY_COLLECT='off')
    result = run_ns(tmp_path, r'''
        $RT body > out.log 2>&1 & R=$!
        wait_for out.log 'collect ready after' 30 || { kill -TERM $R; exit 1; }
        kill -TERM $R; wait $R; echo "RC=$?"
        cat out.log
    ''', **env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'RC=0' in result.stdout
    assert '+ holodeploy-hand run' in result.stdout
    assert '+ holodeploy-collect run' in result.stdout


@needs_ns
def test_unified_run_reports_missing_hands_without_collection_requirements(tmp_path):
    env = _collect_env(tmp_path, HOLODEPLOY_UNIFIED_MODE='run',
                       HOLODEPLOY_COLLECT_CONFIG=str(tmp_path / 'no-camera-config.yaml'),
                       HOLODEPLOY_COLLECT_BIN=str(tmp_path / 'no-recorder'))
    Path(env['HOLODEPLOY_HAND_CONFIG']).write_text("""hand:
  left: {port: /dev/missing_left, slave_id: 126, expected_serial: FAKE-L}
  right: {port: /dev/missing_right, slave_id: 127, expected_serial: FAKE-R}
""")
    result = run_ns(tmp_path, '$RT body > out.log 2>&1; echo "RC=$?"; cat out.log', **env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'RC=6' in result.stdout
    assert 'hand check: FAIL hand device /dev/missing_left missing' in result.stdout
    assert 'teleoperation hand control is required' in result.stdout
    assert 'HOLODEPLOY_HAND=off' in result.stdout
    assert 'collection is required' not in result.stdout
    assert 'collect check:' not in result.stdout
    assert '+ holodeploy-guard run' not in result.stdout
    assert '+ holodeploy-rs run' not in result.stdout


@needs_ns
def test_unified_run_can_explicitly_disable_hands_and_recorder(tmp_path):
    env = _collect_env(tmp_path, HOLODEPLOY_UNIFIED_MODE='run', HOLODEPLOY_HAND='off',
                       HOLODEPLOY_COLLECT_BIN=str(tmp_path / 'no-recorder'),
                       HOLODEPLOY_HAND_BIN=str(tmp_path / 'no-hands'))
    result = run_ns(tmp_path, r'''
        $RT body > out.log 2>&1 & R=$!
        wait_for out.log 'running: guard pid' 30 || { kill -TERM $R; exit 1; }
        kill -TERM $R; wait $R; echo "RC=$?"
        cat out.log
    ''', **env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'RC=0' in result.stdout
    assert 'teleoperation hands: off' in result.stdout
    assert 'camera capture and episode collector are off' in result.stdout
    assert '+ holodeploy-hand run' not in result.stdout
    assert '+ holodeploy-collect run' not in result.stdout
    assert 'collect check:' not in result.stdout





# ------------------------------------------------------------------ voice (holodeploy-voice)
VOICE_PROFILE = FIX / "runtime_null_voice.yaml"
VOICE_LO = "--set hal.kind=unitree_hg --set hal.network_interface=lo"
needs_voice = pytest.mark.skipif(not (BIN / "holodeploy-voice").exists(), reason="release holodeploy-voice not built")
VOICE_PROCS = r"""
pid_of() { cut -d' ' -f1 .local/state/holodeploy/runtime/$1.pid 2>/dev/null; }
threads() { cat /proc/$1/task/*/comm 2>/dev/null | tr '\n' ' '; }
"""


@needs_ns
@needs_voice
def test_voice_starts_before_the_guard_is_supervised_stops_last_and_is_the_only_dds_policy_peer(tmp_path):
    """Null HAL body + holodeploy-voice on loopback DDS (private netns, no voice service): holodeploy-rs sends
    STANDUP / HOLD over UDP, holodeploy-voice (on DDS) receives them; holodeploy-rs itself never joins DDS; a
    killed voice is restarted while the body keeps running; stop order policy, guard, voice."""
    r = run_ns(tmp_path, f"""
        {VOICE_PROCS}
        $RT body > out.log 2>&1 &
        R=$!
        wait_for out.log 'running: guard pid' 20 || exit 1
        wait_for out.log "'站立保持': TtsMaker failed" 15 || exit 1
        echo "STATUS1: $($RT status | head -1)"
        echo "POLICY_THREADS: $(threads $(pid_of policy))"
        echo "VOICE_THREADS: $(threads $(pid_of voice))"
        V1=$(pid_of voice); kill -9 $V1
        wait_for out.log 'voice restarted' 10 || exit 1
        echo "STATUS2: $($RT status | head -1)"
        kill -TERM $R
        wait $R; echo "RC=$?"
        echo "AFTER: $($RT status | head -1)"
        echo "LEFT: $(hd_procs | wc -l) $(pgrep -xc holodeploy-voic)"
        cat out.log
    """, timeout=90, HOLODEPLOY_BODY_PROFILE=str(VOICE_PROFILE), HOLODEPLOY_VOICE="on", HOLODEPLOY_VOICE_ARGS=VOICE_LO,
        **REAL_GATES)
    out = r.stdout
    assert "RC=0" in out, out
    assert "voice: on (HOLODEPLOY_VOICE=on)" in out
    assert out.index("+ holodeploy-voice run") < out.index("+ holodeploy-guard run")
    assert "[voice] udp 127.0.0.1:18090 -> G1 voice service on lo" in out
    assert "[voice] '准备就绪': TtsMaker failed" in out, "holodeploy-rs `ready` (first robot state) reached the voice process"
    assert "[voice] '开始起立': TtsMaker failed" in out, "holodeploy-rs STANDUP reached the voice process"
    assert re.search(r"STATUS1: holodeploy-runtime state=running .* voice=running voice_pid=\d+", out), out
    dds = ("dq.builtins", "tev", "recvUC")
    voice_threads = out.split("VOICE_THREADS:", 1)[1].splitlines()[0].split()
    policy_threads = out.split("POLICY_THREADS:", 1)[1].splitlines()[0].split()
    assert all(t in voice_threads for t in dds), voice_threads  # detector: the voice process is on DDS
    assert policy_threads and not any(t in policy_threads for t in dds), policy_threads
    assert "voice (holodeploy-voice) exited (exit 137); restart 1/5 in 1s (display only)" in out
    assert re.search(r"STATUS2: holodeploy-runtime state=running .* voice=running voice_pid=\d+", out), out
    tail = out.split("stop requested: SIGTERM", 1)[1]
    assert tail.index("stopping policy") < tail.index("stopping guard") < tail.index("stopping voice")
    assert "voice exit status 0" in tail
    assert "voice=off voice_pid=none" in out.split("AFTER:")[1].splitlines()[0]
    assert "LEFT: 0 0" in out


@needs_bin
def test_voice_decision_in_ensure(tmp_path):
    real = str(REPO / "configs/profiles/real_g1_backpack_holomotion_clip.yaml")  # announce on, unitree_hg
    have = (BIN / "holodeploy-voice").exists()
    r = run_runtime(tmp_path, "ensure", HOLODEPLOY_BODY_PROFILE=real)
    assert ("ok   voice (profile announce.enabled)" in r.stdout) == have, r.stdout
    r = run_runtime(tmp_path, "ensure", HOLODEPLOY_BODY_PROFILE=real, HOLODEPLOY_VOICE_BIN=str(tmp_path / "missing"))
    assert "note voice off (missing binary" in r.stdout, r.stdout
    r = run_runtime(tmp_path, "ensure", HOLODEPLOY_BODY_PROFILE=str(VOICE_PROFILE))  # null HAL: no voice service
    assert "note voice off (hal null has no G1 voice service)" in r.stdout, r.stdout
    r = run_runtime(tmp_path, "ensure", HOLODEPLOY_BODY_PROFILE=real, HOLODEPLOY_VOICE="off")
    assert "note voice off (HOLODEPLOY_VOICE=off)" in r.stdout and "ensure: OK" in r.stdout


@needs_ns
@needs_voice
def test_voice_on_for_a_profile_without_voice_exits_once_and_is_not_restarted(tmp_path):
    """HOLODEPLOY_VOICE=on without the loopback override: the null HAL has no voice service ->
    holodeploy-voice says so and exits 0, the supervisor does not restart it, the body keeps running."""
    r = run_ns(tmp_path, """
        $RT body > out.log 2>&1 &
        R=$!
        wait_for out.log 'running: guard pid' 20 || exit 1
        wait_for out.log 'not needed for this profile' 10 || exit 1
        sleep 3
        echo "STATUS: $($RT status | head -1)"
        kill -TERM $R
        wait $R; echo "RC=$?"
        cat out.log
    """, timeout=60, HOLODEPLOY_BODY_PROFILE=str(VOICE_PROFILE), HOLODEPLOY_VOICE="on", **REAL_GATES)
    out = r.stdout
    assert "RC=0" in out, out
    assert "[voice] hal.kind=null: no G1 voice service (needs unitree_hg): nothing to do" in out
    assert out.count("voice (holodeploy-voice) exited 0: not needed for this profile") == 1
    assert "restart 1/" not in out and "voice restarted" not in out
    assert re.search(r"STATUS: holodeploy-runtime state=running .* voice=off voice_pid=none", out), out
