#!/usr/bin/env bash
# Actual supervisor + selected retarget backend, isolated IPC endpoints, no robot services.
set -euo pipefail
export HOLODEPLOY_ROOT="${HOLODEPLOY_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
export HOLODEPLOY_STATE_DIR="${HOLODEPLOY_STATE_DIR:?}/retarget-probe-$$"
source "$HOLODEPLOY_ROOT/ops/runtime/holodeploy_runtime.sh"
mkdir -p "$STATE_DIR" "$LOG_ROOT"
LOG_DIR="$LOG_ROOT/retarget-probe-$$"
mkdir -p "$LOG_DIR"
retarget_impl_ok
probe_profile="${HOLODEPLOY_BODY_PROFILE:-${HOLODEPLOY_OPERATOR_PROFILE:-configs/profiles/orin_jp5_holomotion_v2_operator.yaml}}"
retarget_decide "$probe_profile"
# Separate input/output from all production ports and other probes.
RETARGET_ARGS="${RETARGET_ARGS:+$RETARGET_ARGS }--skeleton-endpoint ipc://$STATE_DIR/in --reference-endpoint ipc://$STATE_DIR/out --stats-json $LOG_DIR/stats.json"
cleanup() {
  local code=$?
  trap - EXIT
  stop_retarget
  if [[ "$code" == 0 && "$REAP_STATUS" != 0 ]]; then code=1; fi
  tail -n 30 "$LOG_DIR/retarget.log" 2>/dev/null || true
  exit "$code"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
start_retarget
# On failure keep RETARGET_PID so EXIT can stop the child even if identity failed.
probe_pid="$RETARGET_PID"
if wait_retarget_ready; then
  sleep 0.5
  owned_alive retarget >/dev/null
  echo "RETARGET SUPERVISOR CHECK: ready impl=$RETARGET_IMPL pid=$RETARGET_PID cmdline=$(proc_cmdline "$RETARGET_PID")"
  echo "Parent LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"
else
  RETARGET_PID="$probe_pid"
  exit 1
fi

if [[ -n "${HOLODEPLOY_RETARGET_PROBE_REPLAY:-}" ]]; then
  # Only the probe's private IPC input gets synthetic frames; no production sockets.
  "$RETARGET_PY" "$HOLODEPLOY_ROOT/scripts/replay_skeleton.py" "$HOLODEPLOY_RETARGET_PROBE_REPLAY" \
    --endpoint "ipc://$STATE_DIR/in" --loop --duration 30 --quiet
  owned_alive retarget >/dev/null
fi
