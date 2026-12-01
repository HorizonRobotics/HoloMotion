#!/usr/bin/env bash
# Live A/B of the retarget sidecars under the real runtime on a workstation, isolated in
# user + pid + net namespaces (null HAL test profile: nothing is actuated, ports do not
# collide with a running system). claw/architecture/hd_retarget.md "A/B experiment", stage E0.
#
#   scripts/retarget_ab_ns.sh <primary rust|python> <shadow rust|python> <out dir> [retarget_ab.py live args]
#
# PRIMARY is what the runtime starts (HOLODEPLOY_RETARGET_IMPL), SHADOW is started by
# scripts/retarget_ab.py live on 6102. The skeleton is the fixture clip replayed at 72 Hz
# (looped, 3 % drops, a 0.5 s pause at 30 s and 0.5 s tracking loss at 50 s).
# Needs: release holodeploy-rs / holodeploy-guard / holodeploy-retarget-rs, the repo .venv,
# HOLODEPLOY_RETARGET_PY (python with warp + newton + CUDA) and HOLORETARGET_ROOT.
set -u
if [[ "${_RETARGET_AB_NS:-}" != 1 ]]; then
  [[ $# -ge 3 ]] || { sed -n '2,13p' "$0"; exit 2; }
  export _RETARGET_AB_NS=1
  # keep the host's Warp kernel cache (HOME changes inside)
  export WARP_CACHE_PATH="${WARP_CACHE_PATH:-$HOME/.cache/warp}"
  exec unshare --user --map-root-user --pid --fork --mount-proc --net bash "$0" "$@"
fi
PRIMARY="$1" SHADOW="$2" OUT="$(realpath -m "$3")"
shift 3
REPO="$(cd "$(dirname "$0")/.." && pwd)"
VPY="${HOLODEPLOY_RETARGET_PY:-$REPO/.venv-retarget/bin/python}"
: "${HOLORETARGET_ROOT:?set HOLORETARGET_ROOT (dir containing holoretarget/)}"
BIN="${HOLODEPLOY_BIN_DIR:-$REPO/rust/target/release}"
SDK_LIB="${UNITREE_SDK2_ROOT:-$REPO/rust/third_party/unitree_sdk2}/thirdparty/lib/$(uname -m)"
mkdir -p "$OUT"
cd "$OUT" || exit 2
ip link set lo up
export LD_LIBRARY_PATH="$SDK_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HOME="$OUT" HOLODEPLOY_ENV_FILE=/dev/null HOLODEPLOY_BIN_DIR="$BIN" \
  HOLODEPLOY_GUARD_SOCKET="$OUT/guard.sock" HOLODEPLOY_DOCKER="$OUT/no-docker" HOLODEPLOY_HEARTBEAT_S=5 \
  HOLODEPLOY_BODY_PROFILE="$REPO/tests/fixtures/profiles/runtime_null_retarget.yaml" \
  UNITREE_V14_ALLOW_START=true UNITREE_V14_DRY_RUN=false \
  HOLODEPLOY_RETARGET_IMPL="$PRIMARY" HOLODEPLOY_RETARGET_PY="$VPY" HOLORETARGET_ROOT
wait_for() {
  local i
  for ((i = 0; i < $3 * 10; i++)); do grep -qE "$2" "$1" 2>/dev/null && return 0; sleep 0.1; done
  echo "TIMEOUT /$2/ in $1"; tail -20 "$1"; return 1
}

bash "$REPO/ops/runtime/holodeploy_runtime.sh" body > runtime.log 2>&1 &
R=$!
if ! wait_for runtime.log 'connected to guard' 180; then
  kill -TERM $R; wait $R; exit 1
fi
grep -E "retarget sidecar: on|retarget sidecar ready" runtime.log
"$REPO/.venv/bin/python" "$REPO/scripts/replay_skeleton.py" "$REPO/tests/fixtures/retarget/stand_wave_squat_72hz.npz" \
  --endpoint tcp://127.0.0.1:6003 --mode bind --rate 72 --loop --lead-in 0.5 --duration 600 \
  --drop-rate 0.03 --pause-at 30 --pause-s 0.5 --invalid-at 50 --invalid-s 0.5 --seed 7 --quiet &
XR=$!
"$VPY" "$REPO/scripts/retarget_ab.py" live --shadow-impl "$SHADOW" --primary-impl "$PRIMARY" --duration 60 \
  --out "$OUT/ab" --retarget-py "$VPY" --holoretarget-root "$HOLORETARGET_ROOT" "$@" 2>&1 | grep -v -i warn
rc=${PIPESTATUS[0]}
# SIGKILL: as children of the namespace's init the replay inherits an ignored SIGTERM
kill -KILL $XR 2>/dev/null
wait $XR 2>/dev/null
kill -TERM $R
wait $R
echo "retarget_ab rc=$rc runtime rc=$? (report: $OUT/ab/report.json, runtime log: $OUT/runtime.log)"
exit "$rc"
