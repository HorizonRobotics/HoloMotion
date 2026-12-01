#!/usr/bin/env bash
# Policy readiness against the live state with a verified no-writer shadow HAL.
# No MotionSwitcher, motion events, hand driver or collector is started.
set -euo pipefail
export HOLODEPLOY_ENV_PRELOADED=true
export HOLODEPLOY_ROOT="${HOLODEPLOY_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
export HOLODEPLOY_STATE_DIR="${HOLODEPLOY_STATE_DIR:?}/policy-probe-$$"
export HOLODEPLOY_GUARD_SOCKET="$HOLODEPLOY_STATE_DIR/guard.sock"
source "$HOLODEPLOY_ROOT/ops/runtime/holodeploy_runtime.sh"
mkdir -p "$STATE_DIR" "$LOG_ROOT"
LOG_DIR="$LOG_ROOT/policy-probe-$$"
mkdir -p "$LOG_DIR"
profile="$LOG_DIR/shadow.json"
"$RETARGET_PY" - "$profile" "$HOLODEPLOY_ROOT" "$HOLODEPLOY_GUARD_SOCKET" "${MODE:-record}" <<'PYPROFILE'
import json, os, sys
from pathlib import Path
root = Path(sys.argv[2])
sys.path[:0] = [str(root), str(root / "python")]
from ops.orin_jp5_session import operator_source_overrides
mode = sys.argv[4]
assert mode in ("run", "record"), mode
profile = root / os.environ.get(
    "HOLODEPLOY_OPERATOR_SHADOW_PROFILE",
    os.environ.get("HOLODEPLOY_OPERATOR_PROFILE", "configs/profiles/orin_jp5_holomotion_v2_operator.yaml"),
)
Path(sys.argv[1]).write_text(json.dumps({
    "defaults": [str(profile)],
    "hal": {"shadow": True, "release_motion_mode": False},
    "guard": {"socket": sys.argv[3], "event_log": str(Path(sys.argv[1]).parent / "guard-events.jsonl")},
    "recording": {"enabled": False},
    "runtime": {"auto_record_on_activate": False},
    "sources": operator_source_overrides(profile),
    "episode_server": {"allow_motion_events": False},
}))
PYPROFILE
info="$("$HDRS" profile-info "$profile")"
echo "$info"
for term in hal=unitree_hg shadow=true actuating=false guard_mode=process; do
  [[ " $info " == *" $term "* ]] || { echo "unsafe shadow classification" >&2; exit 4; }
done
# The normal read-only DDS and foreign-controller checks must pass.
"$HDRS" preflight "$profile" 2>&1 | tee "$LOG_DIR/preflight.log"
cleanup() {
  local code=$?
  trap - EXIT
  if [[ -n "$POLICY_PID" ]]; then
    stop_child policy "$POLICY_PID" "$POLICY_STOP_TIMEOUT_S"
    reap "$POLICY_PID"
    [[ "$REAP_STATUS" == 0 || "$REAP_STATUS" == 143 ]] || code=1
  fi
  if [[ -n "$GUARD_PID" ]]; then
    stop_child guard "$GUARD_PID" "$GUARD_STOP_TIMEOUT_S"
    reap "$GUARD_PID"
    [[ "$REAP_STATUS" == 0 ]] || code=1
  fi
  tail -n 30 "$LOG_DIR/policy.log" "$LOG_DIR/guard.log" 2>/dev/null || true
  exit "$code"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
start_child guard "$HDGUARD" run "$profile"
GUARD_PID="$STARTED_PID"
t0=$SECONDS
while ! grep -q "waiting for the policy" "$LOG_DIR/guard.log" 2>/dev/null; do
  owned_alive guard >/dev/null
  ((SECONDS - t0 < GUARD_READY_TIMEOUT_S)) || exit 1
  sleep 0.1
done
started="$(date +%s%N)"
start_child policy "$HDRS" run "$profile" --duration 5
POLICY_PID="$STARTED_PID"
# Same unchanged 20-second readiness gate used before hand/collection startup.
if wait_policy_fsm; then :; else exit 1; fi
elapsed_ns=$(($(date +%s%N) - started))
curl -fsS -m 1 "http://127.0.0.1:$HTTP_PORT/status" >"$LOG_DIR/status.json"
"$RETARGET_PY" - "$LOG_DIR/status.json" "$elapsed_ns" <<'PYSTATUS'
import json, sys
s = json.load(open(sys.argv[1]))
assert s["fsm"] == "PASSIVE", s["fsm"]
print(f'POLICY SHADOW CHECK: FSM={s["fsm"]}, ready={int(sys.argv[2])/1e9:.3f}s')
PYSTATUS
# Prove a guard IPC session runs, while the policy remains PASSIVE.
sleep 1
owned_alive policy >/dev/null
