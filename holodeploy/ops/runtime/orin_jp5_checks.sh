#!/usr/bin/env bash
set -euo pipefail
umask 0002
ACTION="${1:?validation command}"
if [[ "$ACTION" == compare ]]; then
    echo 'v2 TensorRT golden comparison is not implemented; refusing the legacy v1.4.1 checker' >&2
    exit 2
fi
cd "${HOLODEPLOY_ROOT:-/workspace}"
PROFILE="${HOLODEPLOY_SHADOW_PROFILE:-configs/profiles/real_g1_holomotion_v2_shadow.yaml}"
RS="$PWD/bin/holodeploy-rs"
GUARD="$PWD/bin/holodeploy-guard"
PY="${HOLODEPLOY_JP5_PYTHON:-/opt/venv/bin/python}"
case "$ACTION" in
self-check)
    "$PY" -I - <<'PY'
import ctypes, sys, platform
from importlib.metadata import version
assert sys.version_info[:2] == (3, 10), sys.version
import numpy, yaml, zmq, msgpack, holodeploy
assert platform.machine() == "aarch64", platform.machine()
assert holodeploy.__file__.startswith("/opt/venv/"), holodeploy.__file__
print("Python:", sys.version, "executable:", sys.executable)
print("platform:", platform.machine(), "glibc:", platform.libc_ver())
print("installed package:", version("holodeploy"))
print("numpy:", numpy.__version__, "package:", holodeploy.__file__)
trt=ctypes.CDLL("libnvinfer.so.8")
trt.getInferLibVersion.restype=ctypes.c_int
assert trt.getInferLibVersion()==8502
print("TensorRT:",trt.getInferLibVersion())
for name in ("libnvonnxparser.so.8", "libnvinfer_plugin.so.8"):
    ctypes.CDLL(name)
cuda=ctypes.CDLL("libcudart.so.11.0")
count=ctypes.c_int()
rc=cuda.cudaGetDeviceCount(ctypes.byref(count))
assert rc==0 and count.value>0, (rc, count.value)
print("CUDA devices:",count.value)
print("dependencies:", {name:version(name) for name in ("numpy","PyYAML","pyzmq","msgpack")})
PY
    for b in "$RS" "$GUARD"; do
        deps="$(ldd "$b")"; echo "$deps"
        ! grep -q 'not found' <<<"$deps"
    done
    "$RS" --version
    "$GUARD" --version
    ;;
model-check) exec "$RS" model-check "${HOLODEPLOY_CONTROLLER_CONFIG:-configs/controllers/holomotion_v2.yaml}" --robot robots/unitree_g1.yaml --print-sha ;;
profile-info) exec "$RS" profile-info "$PROFILE" ;;
preflight) exec "$RS" preflight "$PROFILE" ;;
shadow)
    info="$("$RS" profile-info "$PROFILE")"; echo "$info"
    for term in hal=unitree_hg shadow=true actuating=false guard_mode=process; do
        [[ " $info " == *" $term "* ]] || { echo "unsafe shadow classification" >&2; exit 4; }
    done
    # Do not start shadow if another controller is sending LowCmd or preflight fails.
    "$RS" preflight "$PROFILE"
    [[ "${HOLODEPLOY_SHADOW_SECONDS:-60}" =~ ^[0-9]+$ ]] || exit 2
    mkdir -p /holodeploy/logs/shadow
    guard_pid=""; policy_pid=""; monitor_pid=""
    cleanup() {
        for child in "$policy_pid" "$monitor_pid"; do
            if [[ -n "$child" ]] && kill -0 "$child" 2>/dev/null; then
                kill -TERM "$child"; wait "$child" || true
            fi
        done
        if [[ -n "$guard_pid" ]] && kill -0 "$guard_pid" 2>/dev/null; then
            kill -TERM "$guard_pid"; wait "$guard_pid" || true
        fi
    }
    trap cleanup EXIT
    "$GUARD" run "$PROFILE" > /holodeploy/logs/shadow/guard.log 2>&1 &
    guard_pid=$!
    for _ in {1..100}; do
        kill -0 "$guard_pid"
        grep -q 'waiting for the policy' /holodeploy/logs/shadow/guard.log && break
        sleep 0.1
    done
    grep -q 'waiting for the policy' /holodeploy/logs/shadow/guard.log
    "$RS" run "$PROFILE" --duration "$HOLODEPLOY_SHADOW_SECONDS" > /holodeploy/logs/shadow/policy.log 2>&1 &
    policy_pid=$!
    for _ in {1..600}; do
        kill -0 "$policy_pid" || { wait "$policy_pid"; exit 1; }
        curl -fsS http://127.0.0.1:18081/status 2>/dev/null > /holodeploy/logs/shadow/status-start.json && break
        sleep 0.2
    done
    # Model hashing/loading can take tens of seconds. Start the timed monitor at
    # policy readiness so it covers the whole activation window, and stop the
    # duration-free guard explicitly after policy+monitor finish.
    "$RS" watch-lowcmd "$PROFILE" --seconds "$HOLODEPLOY_SHADOW_SECONDS" > /holodeploy/logs/shadow/lowcmd.log 2>&1 &
    monitor_pid=$!
    # Activation events here affect only a verified shadow profile (no DDS writer exists).
    curl -fsS -XPOST http://127.0.0.1:18081/events -H 'Content-Type: application/json' -d '{"event":"standup"}'
    sleep 4
    curl -fsS -XPOST http://127.0.0.1:18081/events -H 'Content-Type: application/json' -d '{"event":"activate"}'
    while kill -0 "$policy_pid" 2>/dev/null; do
        curl -fsS http://127.0.0.1:18081/status 2>/dev/null >> /holodeploy/logs/shadow/status.jsonl || true
        printf '\n' >> /holodeploy/logs/shadow/status.jsonl
        sleep 1
    done
    wait "$policy_pid"; policy_pid=""
    wait "$monitor_pid"; monitor_pid=""
    cleanup; guard_pid=""
    cat /holodeploy/logs/shadow/guard.log
    cat /holodeploy/logs/shadow/lowcmd.log
    cat /holodeploy/logs/shadow/policy.log
    ;;
*) echo "unsupported validation command" >&2; exit 2 ;;
esac
