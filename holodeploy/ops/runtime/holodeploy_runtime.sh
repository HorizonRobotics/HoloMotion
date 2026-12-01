#!/usr/bin/env bash
# Orin body runtime for HoloMotion's Thor collection orchestrator, holodeploy
# backend: two HOST processes (holodeploy-guard owns lowcmd, holodeploy-rs runs the policy).
# Same targets and gates as HoloMotion's deployment/runtimes/unitree_v14/runtime.sh;
# called over non-interactive SSH:
#
#   ssh <orin> env UNITREE_V14_ALLOW_START=.. UNITREE_V14_DRY_RUN=.. [HOLODEPLOY_*=..] \
#       bash ~/.cache/holodeploy/current/ops/runtime/holodeploy_runtime.sh <target>
#
# Targets
#   body          REAL: authorized SDK mode release, read-only preflight, [HoloRetarget sidecar, wait ready], guard (--confirm-real),
#                 policy (--confirm-real); runs in the foreground until SIGINT/SIGTERM/SIGHUP,
#                 SSH disconnect or guard exit, then stops the policy first, the guard
#                 second (the guard damps), the sidecar last. The sidecar
#                 (`python -m holodeploy.retarget`) runs when the profile asks for it
#                 (`retarget: {enabled: true}` or an operator_xr source in `mode: holomotion`)
#                 and is supervised (restart with backoff, give up after N per minute).
#                 Optional voice (`holodeploy-voice`, profile `announce: {enabled: true}`, HOLODEPLOY_VOICE=auto|on|off):
#                 started before the guard, supervised like the sidecar, stopped last; display only.
#                 Optional collection stack after the policy (HOLODEPLOY_COLLECT=auto|on|off;
#                 auto = profile `collection: {enabled: true}`): pre-start checks (devices,
#                 disk, clock, NVENC), holodeploy-hand, then holodeploy-collect, each ready-checked
#                 and supervised; stopped first (episode finalized, hands opened if armed).
#                 Needs UNITREE_V14_ALLOW_START=true and UNITREE_V14_DRY_RUN=false.
#   body-dry-run  same with the SHADOW profile (guard has no lowcmd publisher; the
#                 profile must classify as non-actuating). Needs ALLOW_START=true.
#   stop-owned    stop only what this runtime started (pidfiles + /proc identity check);
#                 idempotent. Never matches processes by name.
#   collect       collection stack alone (foreground, supervised) against a running body
#                 (its policy HTTP must answer); same checks / order / stop as in `body`.
#   collect-stop  stop the collection stack only (episode finalized); the body keeps running.
#   status        one machine-readable line (`holodeploy-runtime state=...`) + summary.
#   ensure        environment checks (binaries, libraries, profiles, model hashes).
#   shell         login shell in HOLODEPLOY_ROOT with the runtime environment.
#
# Exit codes: 0 ok / clean stop, 1 child failure, 2 usage / missing files,
# 3 conflicting controller, 4 safety gate, 5 cannot inspect, 6 preflight failed,
# 7 already running (body lock / owned processes).
# (collect: 6 = collection checks failed or no running body.)
# Docs: docs/controller/holomotion_orchestration.md
set -uo pipefail

COMMAND="${1:-status}"
# A shell started with SIGHUP/SIGINT/SIGTERM ignored (nohup, some launchers, `unshare
# --fork`) cannot trap them: re-exec once with default dispositions so a stop request
# always reaches the ordered stop below.
if [[ ("$COMMAND" == body* || "$COMMAND" == collect) && -z "${HOLODEPLOY_SIGRESET:-}" ]] && command -v perl >/dev/null 2>&1; then
  sigign="$(awk '/^SigIgn:/ {print $2}' /proc/$$/status 2>/dev/null)"
  if [[ -n "$sigign" ]] && (((16#$sigign) & ((1 << 0) | (1 << 1) | (1 << 12) | (1 << 14)))); then
    export HOLODEPLOY_SIGRESET=1
    exec perl -e '$SIG{$_} = "DEFAULT" for qw(HUP INT PIPE TERM); exec @ARGV or die "exec: $!"' \
      bash "${BASH_SOURCE[0]}" "$@"
  fi
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOLODEPLOY_ROOT="${HOLODEPLOY_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
# Host environment: the robot's Thor backpack (NIC enP2p1s0, RT priorities) or the Orin
# (NIC eth0, RT priorities 0 until W1); chosen by the device-tree model unless given.
START_UPTIME="$(awk '{print $1}' /proc/uptime 2>/dev/null || echo 0)"  # HOLODEPLOY_REF_TIME was taken ~now
HOST_MODEL="$({ tr -d '\0' <"${HOLODEPLOY_DEVICE_MODEL_FILE:-/proc/device-tree/model}"; } 2>/dev/null || true)"
if [[ -z "${HOLODEPLOY_ENV_FILE:-}" ]]; then
  case "$HOST_MODEL" in
    *Thor*)
      if [[ "$COMMAND" == body* || "$COMMAND" == collect ]]; then
        echo 'Thor deployment was removed; use the Orin v2 entrypoint' >&2; exit 2
      fi
      HOLODEPLOY_ENV_FILE="$HOLODEPLOY_ROOT/ops/env/defaults/orin.env" ;;
    *) HOLODEPLOY_ENV_FILE="$HOLODEPLOY_ROOT/ops/env/defaults/orin.env" ;;
  esac
fi
# The unified launcher already loaded these files before resolving policy/data paths.
# Legacy/direct runtime calls retain the original environment loading behavior.
if [[ "${HOLODEPLOY_ENV_PRELOADED:-false}" != true ]]; then
  # shellcheck disable=SC1090
  [[ -f "$HOLODEPLOY_ENV_FILE" ]] && source "$HOLODEPLOY_ENV_FILE"
  robot_env="$HOLODEPLOY_ROOT/ops/env/robot.env"
  [[ -f "$robot_env" ]] || robot_env="$HOLODEPLOY_ROOT/ops/env/site.env"  # old name
  [[ -f "$robot_env" ]] && source "$robot_env"
fi

# HoloMotion passes UNITREE_NETWORK_INTERFACE (eth0 on the Orin); our profiles read UNITREE_NIC.
# Normally set by the env file above (Thor enP2p1s0, Orin eth0).
export UNITREE_NIC="${UNITREE_NIC:-${UNITREE_NETWORK_INTERFACE:-eth0}}"
BIN_DIR="${HOLODEPLOY_BIN_DIR:-$HOLODEPLOY_ROOT/bin}"
HDRS="${HOLODEPLOY_RS:-$BIN_DIR/holodeploy-rs}"
HDGUARD="${HOLODEPLOY_GUARD:-$BIN_DIR/holodeploy-guard}"
LIB_DIR="${HOLODEPLOY_LIB_DIR:-$HOLODEPLOY_ROOT/lib/$(uname -m)}"
[[ -d "$LIB_DIR" ]] && export LD_LIBRARY_PATH="$LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
BODY_PROFILE="${HOLODEPLOY_BODY_PROFILE:-configs/profiles/real_g1_holomotion_v2_clip.yaml}"
DRYRUN_PROFILE="${HOLODEPLOY_DRYRUN_PROFILE:-configs/profiles/real_g1_holomotion_v2_shadow.yaml}"
export HOLODEPLOY_DATA="${HOLODEPLOY_DATA:-$HOME/holodeploy_data}"
STATE_DIR="${HOLODEPLOY_STATE_DIR:-$HOME/.local/state/holodeploy/runtime}"
LOG_ROOT="${HOLODEPLOY_LOG_DIR:-$HOLODEPLOY_DATA/runtime_logs}"
DOCKER="${HOLODEPLOY_DOCKER:-docker}"
CONFLICT_CONTAINERS="${UNITREE_V14_CONFLICT_CONTAINERS:-holomotion_orin_deploy,holomotion-collect-unitree,holomotion_g1}"
GUARD_READY_TIMEOUT_S="${HOLODEPLOY_GUARD_READY_TIMEOUT_S:-20}"
POLICY_STOP_TIMEOUT_S="${HOLODEPLOY_POLICY_STOP_TIMEOUT_S:-10}"
GUARD_STOP_TIMEOUT_S="${HOLODEPLOY_GUARD_STOP_TIMEOUT_S:-10}"
HEARTBEAT_S="${HOLODEPLOY_HEARTBEAT_S:-30}"
# The policy exits on its own while the guard runs: `hold` keeps the guard (it holds the
# stand pose latched, or has already damped; deployment_g1_backpack.md 9.2), `stop`
# stops the guard too.
POLICY_EXIT_ACTION="${HOLODEPLOY_POLICY_EXIT_ACTION:-hold}"
# ssh disconnect (Thor pane closed, Thor rebooted, link down): `hold` = robot back to
# HOLD (keeps standing), policy stops, the guard keeps running latched (activation
# blocked) until stop-owned / remote L1; `stop` = full stop (the guard damps).
DISCONNECT_ACTION="${HOLODEPLOY_DISCONNECT_ACTION:-hold}"
HTTP_PORT="${HOLODEPLOY_HTTP_PORT:-18081}"
# HoloRetarget sidecar (docs/teleop/holoretarget_sidecar.md "Process management"): auto = when the
# profile has `retarget.enabled: true` or an operator_xr source with `mode: holomotion`
RETARGET_MODE="${HOLODEPLOY_RETARGET:-auto}"   # auto | on | off
RETARGET_IMPL="${HOLODEPLOY_RETARGET_IMPL:-python}"  # python (GPU sidecar, .venv-retarget) | rust (holodeploy-retarget-rs, CPU; claw/architecture/hd_retarget.md)
RETARGET_PY="${HOLODEPLOY_RETARGET_PY:-$HOLODEPLOY_ROOT/.venv-retarget/bin/python}"
RETARGET_BIN="${HOLODEPLOY_RETARGET_BIN:-$BIN_DIR/holodeploy-retarget-rs}"
RETARGET_ENV_FILE="${HOLODEPLOY_RETARGET_ENV_FILE:-}"  # sourced only inside the sidecar child
RETARGET_ARGS="${HOLODEPLOY_RETARGET_ARGS:-}"  # extra sidecar args (tests: --fake-backend)
RETARGET_READY_TIMEOUT_S="${HOLODEPLOY_RETARGET_READY_TIMEOUT_S:-150}"  # cold Warp cache ~75 s on Thor
RETARGET_STOP_TIMEOUT_S="${HOLODEPLOY_RETARGET_STOP_TIMEOUT_S:-5}"
RETARGET_MAX_RESTARTS="${HOLODEPLOY_RETARGET_MAX_RESTARTS:-5}"   # per HOLODEPLOY_RETARGET_RESTART_WINDOW_S
RETARGET_RESTART_WINDOW_S="${HOLODEPLOY_RETARGET_RESTART_WINDOW_S:-60}"
RETARGET_BACKOFF_MAX_S="${HOLODEPLOY_RETARGET_BACKOFF_MAX_S:-30}"  # 1, 2, 4, ... s between restarts
# Collection stack (docs/controller/holomotion_orchestration.md §1.2): auto = profile
# `collection: {enabled: true[, required, config, hand]}`; on = required (start fails without it)
# The unified entry selects services after machine-local env files were read.
# Teleoperation retains the same hand driver without requiring cameras or a recorder.
HANDS_ONLY=0
case "${HOLODEPLOY_UNIFIED_MODE:-}" in
  run|record) export HOLODEPLOY_COLLECT=off HOLODEPLOY_HAND=off ;;
  "") ;;
  *) echo "invalid HOLODEPLOY_UNIFIED_MODE (run|record)" >&2; exit 2 ;;
esac
COLLECT_MODE="${HOLODEPLOY_COLLECT:-off}"
HAND_MODE="${HOLODEPLOY_HAND:-off}"
if [[ "$COMMAND" == body* || "$COMMAND" == collect ]]; then
  if [[ "$COMMAND" == collect || "$COLLECT_MODE" != off || "$HAND_MODE" != off || -n "${HOLODEPLOY_BRAIN:-}" ]]; then
    echo 'Brain, hands and camera/MCAP collection were removed from the v2 body deployment' >&2; exit 2
  fi
fi
HAND_ARM="${HOLODEPLOY_HAND_ARM:-false}"       # pass --arm (needs hand.enable_commands: true too); never in body-dry-run
HDCOLLECT="${HOLODEPLOY_COLLECT_BIN:-$BIN_DIR/holodeploy-collect}"
HDHAND="${HOLODEPLOY_HAND_BIN:-$BIN_DIR/holodeploy-hand}"
HDCAM="${HOLODEPLOY_CAM_BIN:-$BIN_DIR/holodeploy-cam}"
COLLECT_ARGS="${HOLODEPLOY_COLLECT_ARGS:-}"    # extra `holodeploy-collect run` args (--set a.b=v)
HAND_PLAN_ARGS=() COLLECT_PLAN_ARGS=()
HAND_ARGS="${HOLODEPLOY_HAND_ARGS:-}"          # extra `holodeploy-hand run` args
[[ -n "${HOLODEPLOY_COLLECT_PORT:-}" ]] && export HD_COLLECT_PORT="$HOLODEPLOY_COLLECT_PORT"  # thor_collect.yaml http.port
[[ -n "${HOLODEPLOY_COLLECT_ROOT:-}" ]] && export HD_COLLECT_ROOT="$HOLODEPLOY_COLLECT_ROOT"  # thor_collect.yaml root_dir
FSM_READY_TIMEOUT_S="${HOLODEPLOY_FSM_READY_TIMEOUT_S:-20}"
HAND_READY_TIMEOUT_S="${HOLODEPLOY_HAND_READY_TIMEOUT_S:-20}"
COLLECT_READY_TIMEOUT_S="${HOLODEPLOY_COLLECT_READY_TIMEOUT_S:-30}"
COLLECT_STOP_TIMEOUT_S="${HOLODEPLOY_COLLECT_STOP_TIMEOUT_S:-15}"   # stop + fsync of the open episode
HAND_STOP_TIMEOUT_S="${HOLODEPLOY_HAND_STOP_TIMEOUT_S:-5}"
CO_MAX_RESTARTS="${HOLODEPLOY_COLLECT_MAX_RESTARTS:-5}"             # per window, hand and collect each
CO_RESTART_WINDOW_S="${HOLODEPLOY_COLLECT_RESTART_WINDOW_S:-60}"
CO_BACKOFF_MAX_S="${HOLODEPLOY_COLLECT_BACKOFF_MAX_S:-30}"
CLOCK_MAX_S="${HOLODEPLOY_CLOCK_MAX_S:-2}"     # |host - HOLODEPLOY_REF_TIME| limit
NVENC_CHECK="${HOLODEPLOY_NVENC_CHECK:-auto}"  # auto (encoder nvenc, or auto on a Thor) | on | off
TIMEDATECTL="${HOLODEPLOY_TIMEDATECTL:-timedatectl}"
if [[ -z "${HOLORETARGET_ROOT:-}" && -f "$HOME/hd_deps/holoretarget/holoretarget/__init__.py" ]]; then
  export HOLORETARGET_ROOT="$HOME/hd_deps/holoretarget"  # ops/scripts/robot_install.sh retarget
fi

# Mirrors hd-guard proc_scan::CONFLICTING_PROCESSES (python/tests/test_runtime_orchestration.py
# keeps them in sync) plus another policy process. Matched as substrings of
# /proc/<pid>/cmdline; command lines containing "preflight" are ignored like in Rust.
# Processes inside containers are visible in the host's /proc and are caught too.
CONFLICT_PATTERNS=(
  "g1_deploy_onnx_ref"
  "main_node"
  "policy_node_29dof"
  "holomotion_29dof_launch"
  "launch_holomotion_29dof_docker"
  "holomotion-v141-teleop"
  "holodeploy-guard run"
  "holodeploy run"
  "holodeploy-rs run"
)

log() { printf '[holodeploy-runtime] %s\n' "$*"; }
err() { printf '[holodeploy-runtime] %s\n' "$*" >&2; }

is_true() {
  local v="${1:-}"
  v="${v//[[:space:]]/}"
  case "${v,,}" in 1 | true | yes | on) return 0 ;; *) return 1 ;; esac
}

abs_profile() {
  if [[ "$1" == /* ]]; then printf '%s\n' "$1"; else printf '%s\n' "$HOLODEPLOY_ROOT/$1"; fi
}

# ------------------------------------------------------------------ /proc helpers
proc_field() {  # proc_field <pid> <n>: field n (>= 3) of /proc/<pid>/stat
  local stat f
  stat="$(cat "/proc/$1/stat" 2>/dev/null)" || return 1
  [[ -n "$stat" ]] || return 1
  read -r -a f <<<"${stat##*) }"  # fields after the parenthesised comm start at 3
  printf '%s\n' "${f[$2 - 3]}"
}
proc_starttime() { proc_field "$1" 22; }
proc_ppid() { proc_field "$1" 4; }
proc_state() { proc_field "$1" 3; }
proc_cmdline() { tr '\0' ' ' <"/proc/$1/cmdline" 2>/dev/null; }

self_and_ancestors() {
  local pid="$BASHPID"
  printf '%s\n' "$$"
  while [[ -n "$pid" && "$pid" -gt 1 ]]; do
    printf '%s\n' "$pid"
    pid="$(proc_ppid "$pid")" || break
  done
}

# pidfile: "<pid> <starttime> <exe>". owned_alive <name> prints the pid while the
# recorded process is still the one we started (pid-reuse safe: start time + exe).
pidfile() { printf '%s/%s.pid\n' "$STATE_DIR" "$1"; }

write_pidfile() {  # write_pidfile <name> <pid> <exe>
  local st f
  f="$(pidfile "$1")"
  st="$(proc_starttime "$2")" || st=0
  printf '%s %s %s\n' "$2" "$st" "$3" >"$f.tmp" && mv -f "$f.tmp" "$f"
}

owned_alive() {
  local f pid st exe
  f="$(pidfile "$1")"
  [[ -f "$f" ]] || return 1
  read -r pid st exe <"$f" || return 1
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  [[ "$(proc_starttime "$pid")" == "$st" ]] || return 1
  [[ "$(proc_state "$pid")" != Z ]] || return 1  # exited, not reaped yet
  if [[ -n "$exe" ]]; then
    [[ "$(proc_cmdline "$pid")" == *"$exe"* ]] || return 1
  fi
  printf '%s\n' "$pid"
}

wait_gone() {  # wait_gone <pid> <starttime> <timeout_s>
  local pid="$1" st="$2" deadline=$((SECONDS + $3))
  while [[ "$(proc_starttime "$pid")" == "$st" ]]; do
    [[ "$(proc_state "$pid")" == Z ]] && return 0
    ((SECONDS >= deadline)) && return 1
    sleep 0.1
  done
  return 0
}

# ------------------------------------------------------------------ conflicts
conflicting_processes() {
  local skip d pid cmd pat
  skip=" $(self_and_ancestors | tr '\n' ' ') "
  for d in /proc/[0-9]*; do
    pid="${d#/proc/}"
    [[ "$skip" == *" $pid "* ]] && continue
    cmd="$(proc_cmdline "$pid")" || continue
    [[ -n "$cmd" && "$cmd" != *preflight* ]] || continue
    for pat in "${CONFLICT_PATTERNS[@]}"; do
      if [[ "$cmd" == *"$pat"* ]]; then
        printf 'pid %s (%s): %.100s\n' "$pid" "$pat" "$cmd"
        break
      fi
    done
  done
}

conflicting_containers() {  # prints conflicts; returns 5 when docker exists but can't be read
  command -v "$DOCKER" >/dev/null 2>&1 || return 0
  local names name pat exact
  if ! names="$("$DOCKER" ps --format '{{.Names}}' 2>&1)"; then
    err "cannot list docker containers: $names"
    return 5
  fi
  IFS=',' read -r -a exact <<<"$CONFLICT_CONTAINERS"
  while IFS= read -r name; do
    [[ -n "$name" ]] || continue
    for pat in "${exact[@]}"; do
      pat="${pat//[[:space:]]/}"
      if [[ -n "$pat" && "$name" == "$pat" ]]; then
        printf 'container %s (UNITREE_V14_CONFLICT_CONTAINERS)\n' "$name"
        continue 2
      fi
    done
    # HoloMotion body containers (holomotion-collect-unitree-v14-<user>); their camera
    # containers (<name>-camera-*) run beside us and are not controllers.
    if [[ "$name" == holomotion-collect-unitree* && "$name" != *-camera-* ]]; then
      printf 'container %s (HoloMotion body container)\n' "$name"
    fi
  done <<<"$names"
}

check_conflicts() {
  local procs containers code=0
  procs="$(conflicting_processes)"
  containers="$(conflicting_containers)" || code=$?
  if [[ "$code" -ne 0 ]]; then
    err "refusing to start: unable to inspect docker containers"
    return 5
  fi
  if [[ -n "$procs$containers" ]]; then
    err "refusing to start: another controller is running (this script never stops what it does not own):"
    [[ -n "$procs" ]] && printf '  %s\n' "$procs" >&2
    [[ -n "$containers" ]] && printf '  %s\n' "$containers" >&2
    return 3
  fi
  return 0
}

# ------------------------------------------------------------------ profile
PI_LINE="" PI_HAL="" PI_SHADOW="" PI_GUARD_MODE="" PI_ACTUATING="" PI_HTTP_PORT=""
profile_info() {  # profile_info <abs profile> -> PI_* vars
  local line kv
  PI_ANNOUNCE=false
  line="$("$HDRS" profile-info "$1" 2>&1)" || { err "profile-info failed: $line"; return 2; }
  PI_LINE="$line"
  for kv in $line; do
    case "$kv" in
      hal=*) PI_HAL="${kv#*=}" ;;
      shadow=*) PI_SHADOW="${kv#*=}" ;;
      actuating=*) PI_ACTUATING="${kv#*=}" ;;
      guard_mode=*) PI_GUARD_MODE="${kv#*=}" ;;
      http_port=*) PI_HTTP_PORT="${kv#*=}" ;;
      announce=*) PI_ANNOUNCE="${kv#*=}" ;;
    esac
  done
}

# The runtime and platform launchers share the same semantic composition.
# Values are emitted by our binary using fixed keys and shell-safe quoting.
deployment_plan_info() {
  local assignments
  assignments="$(HOLODEPLOY_RETARGET="$RETARGET_MODE" HOLODEPLOY_COLLECT="$COLLECT_MODE" HOLODEPLOY_HAND="$HAND_MODE" \
    "$HDRS" plan "$1" --format shell 2>&1)" || {
    err "deployment plan failed: $assignments"; return 2;
  }
  eval "$assignments"
}

require_binaries() {
  local b
  for b in "$HDRS" "$HDGUARD"; do
    [[ -x "$b" ]] || { err "missing binary: $b (sync the payload: ops/runtime/sync_payload.sh)"; return 2; }
  done
}

# ------------------------------------------------------------------ retarget sidecar
RT_ENABLED=0
RT_CONFIG=""
RT_WHY=""
RETARGET_PID=""
RT_GAVE_UP=0
RT_NEXT_START=0
RT_RESTARTS=()   # SECONDS of the restarts inside the window
RS_PID="" RS_STATE="" RS_DETAIL=""
rt_status_file() { printf '%s/retarget.status.json\n' "$STATE_DIR"; }

retarget_decide() {  # profile -> RT_ENABLED RT_CONFIG RT_WHY
  deployment_plan_info "$1" || return $?
  RT_ENABLED=0 RT_CONFIG="" RT_WHY="deployment plan: disabled"
  if is_true "$DP_RETARGET_ENABLED"; then
    RT_ENABLED=1 RT_WHY="deployment plan"
  fi
  RT_CONFIG="$(abs_profile "$DP_RETARGET_CONFIG")"
  return 0
}


read_retarget_status() {  # -> RS_PID RS_STATE RS_DETAIL (empty when absent)
  local f j
  RS_PID="" RS_STATE="" RS_DETAIL=""
  f="$(rt_status_file)"
  [[ -f "$f" ]] || return 1
  j="$(cat "$f" 2>/dev/null)" || return 1
  RS_PID="$(sed -n 's/.*"pid": *\([0-9]*\).*/\1/p' <<<"$j")"
  RS_STATE="$(sed -n 's/.*"state": *"\([a-z]*\)".*/\1/p' <<<"$j")"
  RS_DETAIL="$(sed -n 's/.*"detail": *"\([^"]*\)".*/\1/p' <<<"$j")"
}

retarget_cmd() {  # -> RT_CMD: the sidecar executable (+ module) for HOLODEPLOY_RETARGET_IMPL
  if [[ "${RETARGET_IMPL,,}" == rust ]]; then
    RT_CMD=("$RETARGET_BIN")
  else
    RT_CMD=("$RETARGET_PY" -m holodeploy.retarget)
  fi
}

retarget_impl_ok() {  # validate HOLODEPLOY_RETARGET_IMPL
  case "${RETARGET_IMPL,,}" in
    python | rust) return 0 ;;
    *) err "HOLODEPLOY_RETARGET_IMPL must be python|rust, got '$RETARGET_IMPL'"; return 2 ;;
  esac
}

start_retarget() {  # -> RETARGET_PID
  local args=()
  [[ -n "$RETARGET_ARGS" ]] && read -r -a args <<<"$RETARGET_ARGS"
  rm -f "$(rt_status_file)"
  retarget_cmd
  start_child retarget "${RT_CMD[@]}" --config "$RT_CONFIG" \
    --status-file "$(rt_status_file)" "${args[@]}"
  RETARGET_PID="$STARTED_PID"
}

stop_retarget() {
  [[ -n "$RETARGET_PID" ]] || return 0
  local code
  stop_child retarget "$RETARGET_PID" "$RETARGET_STOP_TIMEOUT_S"
  reap "$RETARGET_PID"
  code="$REAP_STATUS"
  log "retarget exit status $code" 2>/dev/null
  RETARGET_PID=""
  rm -f "$(pidfile retarget)"
}

wait_retarget_ready() {  # 0 ready, 1 failed / timed out (logged), 2 stop requested
  local t0=$SECONDS seen="" code
  log "waiting for the retarget sidecar (impl $RETARGET_IMPL, pid $RETARGET_PID) to be ready: timeout ${RETARGET_READY_TIMEOUT_S}s"
  if [[ "${RETARGET_IMPL,,}" == python ]]; then
    log "Python warm start ~6 s; cold Warp kernel cache compiles ~75 s once (holodeploy-retarget --warmup-only)"
  fi
  while :; do
    read_retarget_status
    if [[ "$RS_PID" == "$RETARGET_PID" ]]; then
      case "$RS_STATE" in
        ready | streaming | stale) log "retarget sidecar ready after $((SECONDS - t0))s (state $RS_STATE)"; return 0 ;;
      esac
      if [[ "$RS_STATE:$RS_DETAIL" != "$seen" ]]; then
        seen="$RS_STATE:$RS_DETAIL"
        log "retarget: $RS_STATE${RS_DETAIL:+ ($RS_DETAIL)}"
      fi
    fi
    if ! owned_alive retarget >/dev/null; then
      reap "$RETARGET_PID"
      code="$REAP_STATUS"
      read_retarget_status  # it may have written its error state just before exiting
      [[ "$RS_PID" == "$RETARGET_PID" ]] || RS_DETAIL=""
      err "retarget sidecar exited during startup (exit $code${RS_DETAIL:+: $RS_DETAIL}); see $LOG_DIR/retarget.log"
      tail -n 5 "$LOG_DIR/retarget.log" >&2 2>/dev/null
      RETARGET_PID=""
      rm -f "$(pidfile retarget)"
      return 1
    fi
    [[ -n "$STOP_REASON" ]] && return 2
    if ((SECONDS - t0 >= RETARGET_READY_TIMEOUT_S)); then
      err "retarget sidecar not ready within ${RETARGET_READY_TIMEOUT_S}s (state ${RS_STATE:-none}${RS_DETAIL:+: $RS_DETAIL}); see $LOG_DIR/retarget.log (HOLODEPLOY_RETARGET_READY_TIMEOUT_S)"
      return 1
    fi
    sleep 0.2
  done
}

supervise_retarget() {  # main loop: restart a crashed sidecar with backoff, give up after N/window
  ((RT_ENABLED)) && ((!RT_GAVE_UP)) || return 0
  local code n=0 t kept=() backoff
  if [[ -n "$RETARGET_PID" ]] && ! owned_alive retarget >/dev/null; then
    reap "$RETARGET_PID"
    code="$REAP_STATUS"
    read_retarget_status
    RETARGET_PID=""
    rm -f "$(pidfile retarget)"
    for t in "${RT_RESTARTS[@]}"; do ((SECONDS - t < RETARGET_RESTART_WINDOW_S)) && kept+=("$t"); done
    RT_RESTARTS=("${kept[@]}")
    n=${#RT_RESTARTS[@]}
    if ((n >= RETARGET_MAX_RESTARTS)); then
      RT_GAVE_UP=1
      printf 'gave up after %s restarts in %ss (last exit %s)\n' "$n" "$RETARGET_RESTART_WINDOW_S" "$code" >"$STATE_DIR/retarget.failed"
      err "!!! retarget sidecar crashed (exit $code) after $n restarts within ${RETARGET_RESTART_WINDOW_S}s: GIVING UP, not restarting."
      err "!!! The body keeps running: no reference -> the controller freezes -> HOLD. Logs: $LOG_DIR/retarget.log"
      return 0
    fi
    backoff=$((1 << n))
    ((backoff > RETARGET_BACKOFF_MAX_S)) && backoff=$RETARGET_BACKOFF_MAX_S
    RT_NEXT_START=$((SECONDS + backoff))
    err "retarget sidecar exited (exit $code${RS_DETAIL:+, last state $RS_STATE: $RS_DETAIL}); restart $((n + 1))/$RETARGET_MAX_RESTARTS in ${backoff}s (body keeps running; reference frozen meanwhile)"
  fi
  if [[ -z "$RETARGET_PID" ]] && ((SECONDS >= RT_NEXT_START)); then
    RT_RESTARTS+=("$SECONDS")
    start_retarget
    log "retarget sidecar restarted (pid $RETARGET_PID)"
  fi
}

# ------------------------------------------------------------------ brain gateway
# HOLODEPLOY_BRAIN=<name> (brain mode, configs/brains/deploy/orin_jp5.yaml): `holodeploy brain $HOLODEPLOY_BRAIN_CONFIG` (that
# entry's gateway, set by ops/orin_jp5_session.py; e.g. HoloBrain: head camera + robot / hand streams -> Thor
# brain-serve -> 50 Hz reference stream :6005) as a supervised child, started after the policy (it reads the robot
# stream) and stopped before it. It never commands the robot itself: the controller follows its output only while
# ACTIVE, and the gateway plays the model only while the robot is ACTIVE (engage: on_active).
BRAIN_MODE="${HOLODEPLOY_BRAIN:-}"
BRAIN_CONFIG="${HOLODEPLOY_BRAIN_CONFIG:-}"
# the child: `holodeploy brain <gateway config>`, `holodeploy replay <episode MCAP> <HOLODEPLOY_BRAIN_ARGS>` or
# `holodeploy calib run --config <calibration config> <HOLODEPLOY_BRAIN_ARGS>`
# (entry `command`; ops/orin_jp5_session.py checks the replay arguments)
BRAIN_COMMAND="${HOLODEPLOY_BRAIN_COMMAND:-brain}"
BRAIN_ARGS=()
read -r -a BRAIN_ARGS <<<"${HOLODEPLOY_BRAIN_ARGS:-}"
BRAIN_PY="${HOLODEPLOY_BRAIN_PY:-/opt/venv/bin/python}"
BRAIN_STOP_TIMEOUT_S="${HOLODEPLOY_BRAIN_STOP_TIMEOUT_S:-5}"
BRAIN_PID="" BRAIN_GAVE_UP=0 BRAIN_NEXT_START=0
BRAIN_RESTARTS=()
brain_enabled() { [[ -n "$BRAIN_MODE" ]]; }

start_brain() {  # -> BRAIN_PID
  log "brain $BRAIN_COMMAND: $BRAIN_CONFIG ${BRAIN_ARGS[*]}"
  if [[ "$BRAIN_COMMAND" == calib ]]; then  # holodeploy calib run --config <calibration config> <args>
    start_child brain "$BRAIN_PY" -u -m holodeploy.cli calib run --config "$BRAIN_CONFIG" "${BRAIN_ARGS[@]}"
  else
    start_child brain "$BRAIN_PY" -u -m holodeploy.cli "$BRAIN_COMMAND" "$BRAIN_CONFIG" "${BRAIN_ARGS[@]}"
  fi
  BRAIN_PID="$STARTED_PID"
}

stop_brain() {
  [[ -n "$BRAIN_PID" ]] || return 0
  stop_child brain "$BRAIN_PID" "$BRAIN_STOP_TIMEOUT_S"
  reap "$BRAIN_PID"
  log "brain gateway exit status $REAP_STATUS" 2>/dev/null
  BRAIN_PID=""
  rm -f "$(pidfile brain)"
}

supervise_brain() {  # main loop: restart a crashed gateway with backoff (the retarget limits)
  brain_enabled && ((!BRAIN_GAVE_UP)) || return 0
  local code n t kept=() backoff
  if [[ -n "$BRAIN_PID" ]] && ! owned_alive brain >/dev/null; then
    reap "$BRAIN_PID"
    code="$REAP_STATUS"
    BRAIN_PID=""
    rm -f "$(pidfile brain)"
    for t in "${BRAIN_RESTARTS[@]}"; do ((SECONDS - t < RETARGET_RESTART_WINDOW_S)) && kept+=("$t"); done
    BRAIN_RESTARTS=("${kept[@]}")
    n=${#BRAIN_RESTARTS[@]}
    if ((n >= RETARGET_MAX_RESTARTS)); then
      BRAIN_GAVE_UP=1
      err "!!! brain gateway crashed (exit $code) after $n restarts within ${RETARGET_RESTART_WINDOW_S}s: GIVING UP."
      err "!!! No reference -> HoloMotion freezes; press B (hold). Logs: $LOG_DIR/brain.log"
      return 0
    fi
    backoff=$((1 << n))
    ((backoff > RETARGET_BACKOFF_MAX_S)) && backoff=$RETARGET_BACKOFF_MAX_S
    BRAIN_NEXT_START=$((SECONDS + backoff))
    err "brain gateway exited (exit $code); restart $((n + 1))/$RETARGET_MAX_RESTARTS in ${backoff}s (no reference meanwhile: HoloMotion freezes)"
  fi
  if [[ -z "$BRAIN_PID" ]] && ((SECONDS >= BRAIN_NEXT_START)); then
    BRAIN_RESTARTS+=("$SECONDS")
    start_brain
    log "brain gateway restarted (pid $BRAIN_PID)"
  fi
}

# ------------------------------------------------------------------ voice (holodeploy-voice)
# Spoken status on the G1 loudspeaker (docs/rust.md "Voice announcements"): with the guard the only
# process on the robot DDS; holodeploy-rs / the brain gateway send it keys over local UDP. Display only:
# started before the guard, stopped after it, restarted with backoff, never stops the body.
# auto = profile announce.enabled on a unitree_hg HAL; on = start it anyway (tests / debugging: point it at a NIC
# with HOLODEPLOY_VOICE_ARGS="--set hal.network_interface=..").
VOICE_MODE="${HOLODEPLOY_VOICE:-auto}"   # auto | on | off
HDVOICE="${HOLODEPLOY_VOICE_BIN:-$BIN_DIR/holodeploy-voice}"
VOICE_ARGS="${HOLODEPLOY_VOICE_ARGS:-}"  # extra `holodeploy-voice run` args (--set a.b=v)
VOICE_STOP_TIMEOUT_S="${HOLODEPLOY_VOICE_STOP_TIMEOUT_S:-5}"
VOICE_ENABLED=0 VOICE_WHY="" VOICE_PID="" VOICE_PROFILE="" VOICE_GAVE_UP=0 VOICE_NEXT_START=0
VOICE_RESTARTS=()

voice_decide() {  # after profile_info -> VOICE_ENABLED VOICE_WHY
  VOICE_ENABLED=0
  case "$VOICE_MODE" in
    off) VOICE_WHY="HOLODEPLOY_VOICE=off" ;;
    on)
      if [[ -x "$HDVOICE" ]]; then VOICE_ENABLED=1; VOICE_WHY="HOLODEPLOY_VOICE=on"; else VOICE_WHY="missing binary $HDVOICE"; fi ;;
    auto)
      if [[ "${PI_ANNOUNCE:-false}" != true ]]; then
        VOICE_WHY="profile announce.enabled=${PI_ANNOUNCE:-false}"
      elif [[ "$PI_HAL" != unitree_hg ]]; then
        VOICE_WHY="hal $PI_HAL has no G1 voice service"
      elif [[ ! -x "$HDVOICE" ]]; then
        VOICE_WHY="missing binary $HDVOICE"
      else
        VOICE_ENABLED=1
        VOICE_WHY="profile announce.enabled"
      fi ;;
    *) err "HOLODEPLOY_VOICE=$VOICE_MODE: auto | on | off"; return 2 ;;
  esac
}

start_voice() {  # -> VOICE_PID
  local args=()
  read -ra args <<<"$VOICE_ARGS"
  start_child voice "$HDVOICE" run "$VOICE_PROFILE" "${args[@]}"
  VOICE_PID="$STARTED_PID"
}

stop_voice() {
  [[ -n "$VOICE_PID" ]] || return 0
  stop_child voice "$VOICE_PID" "$VOICE_STOP_TIMEOUT_S"
  reap "$VOICE_PID"
  log "voice exit status $REAP_STATUS" 2>/dev/null
  VOICE_PID=""
  rm -f "$(pidfile voice)"
}

supervise_voice() {  # main loop: restart a crashed holodeploy-voice with backoff (the retarget limits)
  ((VOICE_ENABLED && !VOICE_GAVE_UP)) || return 0
  local code n t kept=() backoff
  if [[ -n "$VOICE_PID" ]] && ! owned_alive voice >/dev/null; then
    reap "$VOICE_PID"
    code="$REAP_STATUS"
    VOICE_PID=""
    rm -f "$(pidfile voice)"
    if ((code == 0)); then  # holodeploy-voice: nothing to do for this profile (announce off / no unitree_hg)
      VOICE_GAVE_UP=1
      log "voice (holodeploy-voice) exited 0: not needed for this profile (see $LOG_DIR/voice.log); not restarted"
      return 0
    fi
    for t in "${VOICE_RESTARTS[@]}"; do ((SECONDS - t < RETARGET_RESTART_WINDOW_S)) && kept+=("$t"); done
    VOICE_RESTARTS=("${kept[@]}")
    n=${#VOICE_RESTARTS[@]}
    if ((n >= RETARGET_MAX_RESTARTS)); then
      VOICE_GAVE_UP=1
      printf 'gave up after %s restarts in %ss (last exit %s)\n' "$n" "$RETARGET_RESTART_WINDOW_S" "$code" >"$STATE_DIR/voice.failed"
      err "voice (holodeploy-voice) exited (exit $code) after $n restarts within ${RETARGET_RESTART_WINDOW_S}s: giving up; no voice, control unaffected. Logs: $LOG_DIR/voice.log"
      return 0
    fi
    backoff=$((1 << n))
    ((backoff > RETARGET_BACKOFF_MAX_S)) && backoff=$RETARGET_BACKOFF_MAX_S
    VOICE_NEXT_START=$((SECONDS + backoff))
    err "voice (holodeploy-voice) exited (exit $code); restart $((n + 1))/$RETARGET_MAX_RESTARTS in ${backoff}s (display only)"
  fi
  if [[ -z "$VOICE_PID" ]] && ((SECONDS >= VOICE_NEXT_START)); then
    VOICE_RESTARTS+=("$SECONDS")
    start_voice
    log "voice restarted (pid $VOICE_PID)"
  fi
}

# ------------------------------------------------------------------ body
LOG_DIR=""
GUARD_PID=""
POLICY_PID=""
TAIL_PID=""
STOP_REASON=""
STARTED_PID=""

# ------------------------------------------------------------------ collection stack
# holodeploy-hand (REVO2) + holodeploy-collect (MCAP episodes, cameras), docs/controller/holomotion_orchestration.md
# §1.2. Started after the policy (robot FSM known), stopped before it; supervised like the
# sidecar; a crash never touches guard / policy (own sessions, own pidfiles).
CO_ENABLED=0 CO_REQUIRED=0 CO_WHY="" CO_CONFIG="" CO_HAND_CONFIG="" CO_HAND=0 CO_ARM=0
CO_PORT="" CO_ROOT="" CO_MINFREE="" CO_BACKEND="" CO_CAPTURE="" CO_VIDEO="" PROFILE_ROBOT_STREAM=""
CO_DEVICES=() HAND_PORTS=() HAND_SIDES=() HAND_ENABLE_COMMANDS="" CO_PROBLEMS=()
CO_RUNNING=0
HAND_PID="" COLLECT_PID=""
declare -A SUP_GAVE_UP=([hand]=0 [collect]=0) SUP_NEXT=([hand]=0 [collect]=0) SUP_RESTARTS=([hand]="" [collect]="")

co_name() { ((HANDS_ONLY)) && printf '%s' 'teleoperation hand control' || printf '%s' 'collection'; }
co_check_name() { ((HANDS_ONLY)) && printf '%s' 'hand' || printf '%s' 'collect'; }
co_ok() { log "$(co_check_name) check: ok   $*"; }
co_fail() {
  CO_PROBLEMS+=("$*")
  err "$(co_check_name) check: FAIL $*"
}

collect_decide() {  # profile -> CO_ENABLED CO_REQUIRED CO_WHY CO_CONFIG CO_HAND*
  local hand
  CO_ENABLED=0 CO_REQUIRED=0 CO_WHY="deployment plan: collection disabled" CO_HAND=0 CO_ARM=0
  deployment_plan_info "$1" || return $?
  # Preserve explicit overrides, including an explicitly empty endpoint.
  if [[ ! ${HD_TELEOP_REFERENCE_STREAM+x} ]]; then
    if ((DP_REFERENCE_COUNT > 1)); then
      err "multiple HoloMotion reference endpoints; set HD_TELEOP_REFERENCE_STREAM explicitly"; return 2
    fi
    [[ -z "$DP_REFERENCE_ENDPOINT" ]] || export HD_TELEOP_REFERENCE_STREAM="$DP_REFERENCE_ENDPOINT"
  fi
  PROFILE_ROBOT_STREAM="$DP_ROBOT_STREAM"
  COLLECT_PLAN_ARGS=(--set "teleop_stream.required=$DP_TELEOP_REQUIRED"
    --set "episode.require_sonic_token=$DP_REQUIRE_SONIC_TOKEN"
    --set "provenance.require_batch_manifest=$DP_REQUIRE_BATCH_MANIFEST"
    --set "provenance.extra.label_mode=$DP_LABEL_MODE")
  HAND_PLAN_ARGS=()
  if [[ "$DP_HAND_COMMAND_SOURCE" == zmq ]]; then
    HAND_PLAN_ARGS=(--set hand.command_source=zmq
      --set "hand.zmq_command.endpoint=$DP_HAND_COMMAND_ENDPOINT"
      --set "hand.zmq_command.bind=$DP_HAND_COMMAND_BIND"
      --set hand.zmq_command.require_deadline=true)
  fi
  if is_true "$DP_COLLECT_ENABLED"; then
    CO_ENABLED=1 CO_WHY="deployment plan"
    if is_true "$DP_COLLECT_REQUIRED"; then CO_REQUIRED=1 CO_WHY+=": required"; else CO_WHY+=": optional"; fi
  fi
  CO_CONFIG="$(abs_profile "$DP_COLLECT_CONFIG")"
  is_true "$DP_HAND_ENABLED" && CO_HAND=1
  hand="$DP_COLLECT_HAND"
  [[ -n "$hand" ]] || hand="configs/hand/revo2.yaml"
  CO_HAND_CONFIG="$(abs_profile "$hand")"
  is_true "$HAND_ARM" && ((CO_HAND)) && CO_ARM=1
  if ((HANDS_ONLY)); then
    CO_ENABLED=$CO_HAND CO_REQUIRED=$CO_HAND CO_WHY="VR hand control"
  fi
  return 0
}


run_json() {  # run_json <cmd...>: stdout only (JSON); on failure stdout + stderr, exit status kept
  local errf rc
  errf="$(mktemp)"
  "$@" 2>"$errf"
  rc=$?
  ((rc)) && cat "$errf"
  rm -f "$errf"
  return "$rc"
}

co_json() {  # co_json <collect|hand>: `check-config --json` on stdin -> KEY=VALUE lines
  python3 -c '
import json, sys
kind = sys.argv[1]
try:
    d = json.loads(sys.stdin.read())
except ValueError as e:
    print("parse_error=%s" % e)
    sys.exit()
if kind == "collect":
    v = d.get("video") or {}
    print("port=%s" % (d.get("http") or {}).get("port", ""))
    print("root_dir=%s" % (d.get("root_path") or d.get("root_dir") or ""))
    print("video=%s" % str(bool(v.get("enabled"))).lower())
    print("capture=%s" % v.get("capture", ""))
    print("backend=%s" % ((v.get("encoder") or {}).get("backend") or "auto"))
    print("min_free_gb=%s" % (d.get("readiness") or {}).get("min_free_gb", 0))
    for x in d.get("devices") or []:
        print("device=%s" % x)
    if v.get("pipeline_error") and v.get("source") == "pipeline" and v.get("enabled"):
        print("pipeline_error=%s" % v["pipeline_error"].replace("\n", " "))
else:
    print("enable_commands=%s" % str(bool(d.get("enable_commands"))).lower())
    print("command_source=%s" % d.get("command_source", ""))
    for s in d.get("sides") or []:
        if s.get("enabled"):
            print("side=%s %s" % (s["side"], s["port"]))
' "$1"
}

hand_status() {  # one line from the holodeploy-hand status file: "<state> <pid> <per-side detail>"
  [[ -f "$STATE_DIR/hand.status.json" ]] || return 1
  python3 -c '
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    sys.exit(1)
sides = []
for n, s in sorted((d.get("sides") or {}).items()):
    t = "%s %s%s" % (n, "connected" if s.get("connected") else "NOT connected", " armed" if s.get("armed") else "")
    if s.get("faults"):
        t += " faults=" + ",".join(s["faults"])
    if s.get("last_error"):
        t += " (" + s["last_error"][:120] + ")"
    sides.append(t)
detail = "; ".join(sides) + ("; error: " + d["last_error"][:200] if d.get("last_error") else "")
print(d.get("state", "?"), d.get("pid", "?"), detail)
' "$STATE_DIR/hand.status.json" 2>/dev/null
}

collect_load() {  # binaries, configs, resolved configs (check-config --json), hand ports -> 0 / 2 (message printed)
  local b out kv k v
  for b in $( ((!HANDS_ONLY)) && printf '%s\n' "$HDCOLLECT") $( ((CO_HAND)) && printf '%s\n' "$HDHAND"); do
    [[ -x "$b" ]] || { err "$(co_name): missing binary $b (ops/scripts/robot_install.sh files)"; return 2; }
  done
  command -v curl >/dev/null 2>&1 || { err "$(co_name): curl is needed for the readiness checks"; return 2; }
  if ((!HANDS_ONLY)) && [[ ! -f "$CO_CONFIG" ]]; then err "$(co_name): missing config $CO_CONFIG"; return 2; fi
  if ((CO_HAND)) && [[ ! -f "$CO_HAND_CONFIG" ]]; then
    err "$(co_name): missing hand config $CO_HAND_CONFIG"
    return 2
  fi
  command -v python3 >/dev/null 2>&1 || { err "$(co_name): python3 is needed to read 'check-config --json'"; return 2; }
  local args=() hargs=() i
  [[ -n "$COLLECT_ARGS" ]] && read -r -a args <<<"$COLLECT_ARGS"
  args+=("${COLLECT_PLAN_ARGS[@]}")
  if ((!HANDS_ONLY)); then
  # resolved config (`holodeploy-collect check-config --json`, all --set / ${VAR} applied)
  out="$(run_json "$HDCOLLECT" check-config "$CO_CONFIG" "${args[@]}" --json)" ||
    { err "$(co_name): holodeploy-collect check-config failed: $(tail -n 3 <<<"$out" | tr '\n' ' ')"; return 2; }
  CO_DEVICES=() CO_PORT="" CO_ROOT="" CO_MINFREE=0 CO_BACKEND=auto CO_CAPTURE=v4l2 CO_VIDEO=false
  while IFS='=' read -r k v; do
    case "$k" in
      root_dir) CO_ROOT="$v" ;;
      port) CO_PORT="$v" ;;
      video) CO_VIDEO="$v" ;;
      capture) CO_CAPTURE="$v" ;;
      backend) CO_BACKEND="$v" ;;
      min_free_gb) CO_MINFREE="$v" ;;
      device) CO_DEVICES+=("$v") ;;
      pipeline_error) err "$(co_name): holodeploy-collect video.pipeline: $v"; return 2 ;;
    esac
  done < <(co_json collect <<<"$out")
  [[ "$CO_PORT" =~ ^[0-9]+$ && -n "$CO_ROOT" ]] ||
    { err "$(co_name): cannot read http.port / root from holodeploy-collect check-config --json: $(head -c 300 <<<"$out")"; return 2; }
  fi
  HAND_PORTS=() HAND_SIDES=() HAND_ENABLE_COMMANDS=false
  if ((CO_HAND)); then
    # resolved hand config (`holodeploy-hand check-config --json`); only the --set pairs of HOLODEPLOY_HAND_ARGS apply
    [[ -n "$HAND_ARGS" ]] && read -r -a i <<<"$HAND_ARGS" && for ((k = 0; k < ${#i[@]}; k++)); do
      case "${i[k]}" in
        --set) hargs+=(--set "${i[k + 1]:-}"); k=$((k + 1)) ;;
        --set=*) hargs+=("${i[k]}") ;;
      esac
    done
    hargs+=("${HAND_PLAN_ARGS[@]}")
    out="$(run_json "$HDHAND" check-config "$CO_HAND_CONFIG" "${hargs[@]}" --json)" ||
      { err "$(co_name): holodeploy-hand check-config failed: $(tail -n 3 <<<"$out" | tr '\n' ' ')"; return 2; }
    while IFS='=' read -r k v; do
      case "$k" in
        enable_commands) HAND_ENABLE_COMMANDS="$v" ;;
        side) HAND_SIDES+=("${v%% *}") HAND_PORTS+=("${v#* }") ;;
      esac
    done < <(co_json hand <<<"$out")
    ((${#HAND_SIDES[@]})) || { err "$(co_name): no enabled hand in $CO_HAND_CONFIG"; return 2; }
    if ((CO_ARM)) && ! is_true "$HAND_ENABLE_COMMANDS"; then
      err "$(co_name): HOLODEPLOY_HAND_ARM=true but hand.enable_commands is not true in $CO_HAND_CONFIG (both gates are needed)"
      return 2
    fi
  fi
  return 0
}

check_dev() {  # check_dev <what> <path> <group>
  local what="$1" d="$2" grp="$3" r
  if [[ "$d" == *FILL_ME* || "$d" == *REPLACE* ]]; then
    co_fail "$what device $d is a placeholder (fill it in on the robot: holodeploy-cam list / holodeploy-hand probe)"
    return
  fi
  [[ -e "$d" ]] || { co_fail "$what device $d missing (unplugged? ls -l $(dirname "$d"))"; return; }
  r="$(readlink -f "$d")"
  [[ -c "$r" ]] || { co_fail "$what device $d -> $r is not a character device"; return; }
  [[ -r "$r" && -w "$r" ]] || { co_fail "$what device $d -> $r: no read/write permission (add $(id -un) to group $grp, log in again)"; return; }
  co_ok "$what device $d -> $r"
}

uptime_s() { awk '{print $1}' /proc/uptime; }

clock_hint() {  # clock_hint [<reference now, epoch s>]
  err "  fix (needs sudo on this host; from the synced workstation):"
  err "    ssh -t $(id -un)@<this host> \"sudo date -s @\$(date +%s.%N) && sudo hwclock -w\""
  [[ -n "${1:-}" ]] && err "  or on this host, now: sudo date -s @$1 && sudo hwclock -w"
}

clock_check() {
  local synced ref_now now off
  if is_true "${HOLODEPLOY_CLOCK_OVERRIDE:-false}"; then
    co_ok "clock: check overridden (HOLODEPLOY_CLOCK_OVERRIDE); now $(date -u '+%F %T UTC')"
    return
  fi
  synced="$("$TIMEDATECTL" show -p NTPSynchronized --value 2>/dev/null || true)"
  if [[ -n "${HOLODEPLOY_REF_TIME:-}" ]]; then
    if ! [[ "$HOLODEPLOY_REF_TIME" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
      co_fail "clock: HOLODEPLOY_REF_TIME=$HOLODEPLOY_REF_TIME is not epoch seconds (\$(date +%s.%N))"
      return
    fi
    # the reference was taken by the caller when it started us
    ref_now="$(awk -v r="$HOLODEPLOY_REF_TIME" -v u0="$START_UPTIME" -v u="$(uptime_s)" 'BEGIN { printf "%.3f", r + (u - u0) }')"
    now="${EPOCHREALTIME:-$(date +%s.%N)}"
    off="$(awk -v a="$now" -v b="$ref_now" 'BEGIN { printf "%+.3f", a - b }')"
    if awk -v o="$off" -v m="$CLOCK_MAX_S" 'BEGIN { exit !(o > m || -o > m) }'; then
      co_fail "clock: this host is ${off} s off the caller's reference time (HOLODEPLOY_REF_TIME; limit ${CLOCK_MAX_S} s): episode timestamps would be wrong"
      clock_hint "$ref_now"
    else
      co_ok "clock: ${off} s from the caller's reference time (limit ${CLOCK_MAX_S} s)${synced:+; NTP synchronized: $synced}"
    fi
  elif [[ "$synced" == yes ]]; then
    co_ok "clock: NTP synchronized"
  else
    co_fail "clock: not NTP-synchronized (${synced:-timedatectl unavailable}) and no reference time; the Thor RTC is often hours off. Call with HOLODEPLOY_REF_TIME=\$(date +%s.%N) from a synced machine, or HOLODEPLOY_CLOCK_OVERRIDE=1"
    clock_hint
  fi
}

nvenc_check() {
  local want=0 out
  is_true "$CO_VIDEO" || return 0
  case "${NVENC_CHECK,,}" in
    off | false | 0) return 0 ;;
    on | true | 1) want=1 ;;
    *) [[ "$CO_BACKEND" == nvenc || ("$CO_BACKEND" == auto && "$HOST_MODEL" == *Thor*) ]] && want=1 ;;
  esac
  if ((!want)); then
    co_ok "nvenc: not required (encoder ${CO_BACKEND} on ${HOST_MODEL:-this host})"
    return 0
  fi
  [[ -x "$HDCAM" ]] || { co_fail "nvenc: cannot test the encoder, $HDCAM missing"; return 0; }
  if out="$(timeout 30 "$HDCAM" record --camera nvenc_check:640x480=synthetic --seconds 1 --encoder nvenc 2>&1)"; then
    co_ok "nvenc: hevc_nvenc encodes (holodeploy-cam record, 1 s synthetic)"
  else
    co_fail "nvenc: hevc_nvenc test failed: $(grep -iE 'error|fail' <<<"$out" | tail -n 2 | tr '\n' ' ')"
  fi
}

foreign_collect_procs() {  # collection processes this runtime does not own (port / serial conflicts)
  local d pid cmd mine
  mine=" $(owned_alive collect) $(owned_alive hand) "
  for d in /proc/[0-9]*; do
    pid="${d#/proc/}"
    [[ "$mine" == *" $pid "* ]] && continue
    cmd="$(proc_cmdline "$pid")" || continue
    case "$cmd" in
      *"holodeploy-collect run"* | *"holodeploy-hand run"*) printf 'pid %s: %.80s; ' "$pid" "$cmd" ;;
    esac
  done
}

collect_checks() {  # pre-start checks -> CO_PROBLEMS (empty = pass)
  local d anc kb gb procs
  CO_PROBLEMS=()
  if ((HANDS_ONLY)); then
    procs="$(foreign_collect_procs)"
    [[ -n "$procs" ]] && co_fail "unowned hand/collection process: $procs"
    for d in "${HAND_PORTS[@]}"; do check_dev hand "$d" dialout; done
    ((${#CO_PROBLEMS[@]} == 0))
    return $?
  fi
  if is_true "$PROFILE_ROBOT_STREAM"; then
    co_ok "profile publishes robot_stream (holodeploy-collect subscribes tcp 6012)"
  else
    co_fail "profile robot_stream.enabled=${PROFILE_ROBOT_STREAM}: holodeploy-collect needs the robot stream"
  fi
  if [[ "$CO_PORT" == "$HTTP_PORT" ]]; then
    co_fail "holodeploy-collect http.port $CO_PORT is the policy's HTTP port (episode_server.port; real profiles use 18081)"
  fi
  procs="$(foreign_collect_procs)"
  [[ -n "$procs" ]] && co_fail "collection processes not started by this runtime are running: $procs"
  if is_true "$CO_VIDEO" && [[ "$CO_CAPTURE" == v4l2 ]]; then
    ((${#CO_DEVICES[@]})) || co_fail "video: no camera devices in $CO_CONFIG"
    for d in "${CO_DEVICES[@]}"; do check_dev camera "$d" video; done
  fi
  if ((CO_HAND)); then
    for d in "${HAND_PORTS[@]}"; do check_dev hand "$d" dialout; done
  fi
  anc="$CO_ROOT"
  while [[ ! -e "$anc" && "$anc" != / && "$anc" != . ]]; do anc="$(dirname "$anc")"; done
  if [[ ! -d "$anc" || ! -w "$anc" ]]; then
    co_fail "disk: cannot create $CO_ROOT ($anc not writable); set HD_COLLECT_ROOT=<dir> or: sudo mkdir -p $CO_ROOT && sudo chown $(id -un) $CO_ROOT"
  else
    kb="$(df -Pk "$anc" 2>/dev/null | awk 'NR == 2 { print $4 }')"
    gb="$(awk -v k="${kb:-0}" 'BEGIN { printf "%.1f", k / 1048576 }')"
    if awk -v a="$gb" -v m="$CO_MINFREE" 'BEGIN { exit !(a < m) }'; then
      co_fail "disk: ${gb} GB free under $anc < readiness.min_free_gb ${CO_MINFREE}"
    else
      co_ok "disk: ${gb} GB free under $anc (min ${CO_MINFREE} GB; root $CO_ROOT)"
    fi
  fi
  clock_check
  nvenc_check
  ((${#CO_PROBLEMS[@]} == 0))
}

collect_refuse() {  # collect_refuse <reason>: optional collection is skipped for this run
  CO_ENABLED=0
  mkdir -p "$STATE_DIR" && printf '%s\n' "$*" >"$STATE_DIR/collect.refused"
  err "!!! collection NOT started: $*"
}

policy_fsm() {
  curl -s -m 1 "http://127.0.0.1:$HTTP_PORT/status" 2>/dev/null | sed -n 's/.*"fsm":"\([A-Z_]*\)".*/\1/p'
}

wait_policy_fsm() {  # 0 FSM known, 1 timeout / body gone, 2 stop requested
  local t0=$SECONDS fsm
  while :; do
    fsm="$(policy_fsm)"
    if [[ -n "$fsm" ]]; then
      log "robot fsm $fsm (policy http :$HTTP_PORT): starting $(co_name)"
      return 0
    fi
    [[ -n "$STOP_REASON" ]] && return 2
    if [[ -n "$POLICY_PID" ]] && ! owned_alive policy >/dev/null; then
      err "$(co_name): the policy exited before its status was known"
      return 1
    fi
    if ((SECONDS - t0 >= FSM_READY_TIMEOUT_S)); then
      err "$(co_name): no robot FSM from the policy (http://127.0.0.1:$HTTP_PORT/status) within ${FSM_READY_TIMEOUT_S}s"
      return 1
    fi
    sleep 0.2
  done
}

start_hand() {
  local args=() extra=()
  [[ -n "$HAND_ARGS" ]] && read -r -a extra <<<"$HAND_ARGS"
  ((CO_ARM)) && args+=(--arm)
  touch "$LOG_DIR/hand.log"
  rm -f "$STATE_DIR/hand.status.json"
  start_child hand "$HDHAND" run "$CO_HAND_CONFIG" --status-file "$STATE_DIR/hand.status.json" "${args[@]}" "${extra[@]}" "${HAND_PLAN_ARGS[@]}"
  HAND_PID="$STARTED_PID"
}

start_collect() {
  local args=()
  [[ -n "$COLLECT_ARGS" ]] && read -r -a args <<<"$COLLECT_ARGS"
  args+=("${COLLECT_PLAN_ARGS[@]}")
  start_child collect "$HDCOLLECT" run --config "$CO_CONFIG" "${args[@]}"
  COLLECT_PID="$STARTED_PID"
}

hand_ready() {  # status file (holodeploy.hand.status/1, removed before each start): every enabled side connected
  local st
  st="$(hand_status)" || return 1
  [[ "${st%% *}" == ready ]]
}

collect_ready() {
  curl -s -m 1 "http://127.0.0.1:$CO_PORT/health" 2>/dev/null | grep -q '"ok": *true'
}

wait_co_ready() {  # wait_co_ready <hand|collect>: 0 ready, 1 failed / timeout, 2 stop requested
  local name="$1" var timeout t0=$SECONDS code
  var="${name^^}_PID"
  timeout=$([[ "$name" == hand ]] && echo "$HAND_READY_TIMEOUT_S" || echo "$COLLECT_READY_TIMEOUT_S")
  while :; do
    if "${name}_ready"; then
      log "$name ready after $((SECONDS - t0))s (pid ${!var})"
      return 0
    fi
    if ! owned_alive "$name" >/dev/null; then
      reap "${!var}"
      code="$REAP_STATUS"
      err "$name exited during startup (exit $code); see $LOG_DIR/$name.log"
      tail -n 5 "$LOG_DIR/$name.log" >&2 2>/dev/null
      printf -v "$var" '%s' ""
      rm -f "$(pidfile "$name")"
      return 1
    fi
    [[ -n "$STOP_REASON" ]] && return 2
    if ((SECONDS - t0 >= timeout)); then
      if [[ "$name" == hand ]]; then
        err "hand not ready within ${timeout}s (sides ${HAND_SIDES[*]} must be connected; status: $(hand_status || echo 'no status file')); see $LOG_DIR/hand.log"
      else
        err "holodeploy-collect not ready within ${timeout}s (http://127.0.0.1:$CO_PORT/health); see $LOG_DIR/collect.log"
      fi
      return 1
    fi
    sleep 0.2
  done
}

collect_summary() {  # one line from /status/summary: state + failing readiness checks
  local body
  body="$(curl -s -m 2 "http://127.0.0.1:${1:-$CO_PORT}/status/summary" 2>/dev/null)" || return 1
  [[ -n "$body" ]] || return 1
  if command -v python3 >/dev/null 2>&1; then
    python3 -c '
import json, sys
try:
    d = json.loads(sys.stdin.read()).get("data") or {}
except Exception:
    print("? unparsable"); sys.exit()
c = d.get("collector") or {}
r = c.get("readiness") or {}
bad = [str(x) for x in (r.get("reasons") or [])]
e = d.get("episodes") or {}
line = "%s episodes %s current %s" % (c.get("state", "?"), e.get("episode_count", "?"), e.get("current_episode") or "-")
print(line + ("; not ready: " + "; ".join(bad)[:300] if bad else ""))
' <<<"$body"
  else
    sed -n 's/.*"state": *"\([A-Z]*\)".*/\1/p' <<<"$body" | head -1
  fi
}

finalize_collect() {  # finalize_collect <port> <reason>: log what SIGTERM will do to the open episode
  # holodeploy-collect itself labels an episode that is recording or awaiting its label
  # `aborted` on SIGTERM (metadata outcome + failure_reason; never exported)
  local port="$1" reason="$2" st
  st="$(curl -s -m 2 "http://127.0.0.1:$port/status/summary" 2>/dev/null)"
  if grep -qE '"state": *"(RECORDING|STOPPED)"' <<<"$st"; then
    log "collect: episode $(grep -oE '"state": *"(RECORDING|STOPPED)"' <<<"$st" | head -1 | grep -oE '[A-Z]+'); SIGTERM ends it as outcome aborted (runtime stop: $reason)" 2>/dev/null
  fi
}

stop_co() {  # stop_co <hand|collect> [reason]
  local name="$1" var code
  var="${name^^}_PID"
  [[ -n "${!var}" ]] || return 0
  if [[ "$name" == collect ]]; then
    finalize_collect "$CO_PORT" "${2:-stop}"
    stop_child collect "$COLLECT_PID" "$COLLECT_STOP_TIMEOUT_S"
  else
    stop_child hand "$HAND_PID" "$HAND_STOP_TIMEOUT_S"
  fi
  reap "${!var}"
  code="$REAP_STATUS"
  log "$name exit status $code" 2>/dev/null
  printf -v "$var" '%s' ""
  rm -f "$(pidfile "$name")"
}

stop_collection() {  # stop_collection <reason>: collect (finalize), then hands (open if armed)
  ((CO_RUNNING)) || [[ -n "$COLLECT_PID$HAND_PID" ]] || return 0
  if ((HANDS_ONLY)); then
    log "stopping teleoperation hands ($1)" 2>/dev/null
  else
    log "stopping the collection stack ($1): collect first, then hands" 2>/dev/null
  fi
  stop_co collect "$1"
  stop_co hand
  CO_RUNNING=0
  rm -f "$STATE_DIR/collection.info"
}

collection_info() {  # collection_info <key>: value from $STATE_DIR/collection.info
  local kv
  for kv in $(cat "$STATE_DIR/collection.info" 2>/dev/null); do
    [[ "${kv%%=*}" == "$1" ]] && { printf '%s\n' "${kv#*=}"; return 0; }
  done
  return 1
}

stop_owned_collection() {  # orphaned collect / hand (no supervisor): finalize, collect, hand
  local cpid hpid any=1
  if cpid="$(owned_alive collect)"; then
    finalize_collect "$(collection_info port || echo 18080)" "${1:-stop-owned}"
    stop_child collect "$cpid" "$COLLECT_STOP_TIMEOUT_S"
    any=0
  fi
  if hpid="$(owned_alive hand)"; then
    stop_child hand "$hpid" "$HAND_STOP_TIMEOUT_S"
    any=0
  fi
  return "$any"  # 0 = something was stopped
}

start_collection() {  # after the policy: 0 running, 1 failed (stack stopped), 2 stop requested
  local code
  rm -f "$STATE_DIR/hand.failed" "$STATE_DIR/collect.failed" "$STATE_DIR/collect.refused"
  wait_policy_fsm
  code=$?
  ((code == 0)) || return "$code"
  CO_RUNNING=1
  # for status / stop-owned / collect-stop: port, hands on, armed
  printf 'port=%s hand=%s armed=%s config=%s\n' "$CO_PORT" "$CO_HAND" "$CO_ARM" "$CO_CONFIG" >"$STATE_DIR/collection.info"
  if ((CO_HAND)); then
    log "+ holodeploy-hand run $CO_HAND_CONFIG$( ((CO_ARM)) && echo ' --arm (ARMED: hands follow the PICO grip)') $HAND_ARGS"
    start_hand
    wait_co_ready hand
    code=$?
    if ((code != 0)); then
      stop_collection "hand start failed"
      return "$code"
    fi
  fi
  if ((HANDS_ONLY)); then
    log "VR hands ready; camera capture and episode collector are off"
    return 0
  fi
  log "+ holodeploy-collect run --config $CO_CONFIG $COLLECT_ARGS"
  start_collect
  wait_co_ready collect
  code=$?
  if ((code != 0)); then
    stop_collection "collect start failed"
    return "$code"
  fi
  log "collection: $(collect_summary || echo 'status unavailable') (http :$CO_PORT)"
  return 0
}

supervise_co() {  # supervise_co <hand|collect>: restart with backoff, give up after N per window
  local name="$1" var code n t kept=() backoff
  ((CO_RUNNING)) || return 0
  [[ "$name" == collect ]] && ((HANDS_ONLY)) && return 0
  [[ "$name" == hand ]] && ((!CO_HAND)) && return 0
  ((SUP_GAVE_UP[$name])) && return 0
  var="${name^^}_PID"
  if [[ -n "${!var}" ]] && ! owned_alive "$name" >/dev/null; then
    reap "${!var}"
    code="$REAP_STATUS"
    printf -v "$var" '%s' ""
    rm -f "$(pidfile "$name")"
    for t in ${SUP_RESTARTS[$name]}; do ((SECONDS - t < CO_RESTART_WINDOW_S)) && kept+=("$t"); done
    SUP_RESTARTS[$name]="${kept[*]}"
    n=${#kept[@]}
    if ((n >= CO_MAX_RESTARTS)); then
      SUP_GAVE_UP[$name]=1
      printf 'gave up after %s restarts in %ss (last exit %s)\n' "$n" "$CO_RESTART_WINDOW_S" "$code" >"$STATE_DIR/$name.failed"
      err "!!! $name crashed (exit $code) after $n restarts within ${CO_RESTART_WINDOW_S}s: GIVING UP, not restarting."
      err "!!! Guard and policy are not affected; no new episodes without it. Logs: $LOG_DIR/$name.log"
      return 0
    fi
    backoff=$((1 << n))
    ((backoff > CO_BACKOFF_MAX_S)) && backoff=$CO_BACKOFF_MAX_S
    SUP_NEXT[$name]=$((SECONDS + backoff))
    err "$name exited (exit $code); restart $((n + 1))/$CO_MAX_RESTARTS in ${backoff}s (guard / policy unaffected)"
  fi
  if [[ -z "${!var}" ]] && ((SECONDS >= SUP_NEXT[$name])); then
    SUP_RESTARTS[$name]+=" $SECONDS"
    "start_$name"
    log "$name restarted (pid ${!var})"
  fi
}

collect_gave_up() { ((SUP_GAVE_UP[hand] || SUP_GAVE_UP[collect])); }


on_signal() { [[ -n "$STOP_REASON" ]] || STOP_REASON="$1"; }

stop_child() {  # stop_child <name> <pid> <timeout_s>: SIGTERM; then 2 more (3rd = immediate exit); then KILL
  local name="$1" pid="$2" timeout="$3" st
  [[ -n "$pid" ]] || return 0
  st="$(proc_starttime "$pid")" || return 0
  log "stopping $name (pid $pid)" 2>/dev/null
  kill -TERM "$pid" 2>/dev/null || return 0
  if ! wait_gone "$pid" "$st" "$timeout"; then
    err "$name did not stop within ${timeout}s; sending two more SIGTERM (immediate exit)" 2>/dev/null
    kill -TERM "$pid" 2>/dev/null
    sleep 0.2
    kill -TERM "$pid" 2>/dev/null
    if ! wait_gone "$pid" "$st" 3; then
      err "$name still running; SIGKILL" 2>/dev/null
      kill -KILL "$pid" 2>/dev/null
      wait_gone "$pid" "$st" 3
    fi
  fi
}

REAP_STATUS=0
reap() {  # reap <pid>: set REAP_STATUS in the PARENT shell (never use $(reap ...))
  # A command-substitution subshell cannot wait for our child; JP5 Bash reports -1.
  REAP_STATUS=0
  wait "$1" 2>/dev/null || REAP_STATUS=$?
  return 0
}

start_child() {  # start_child <name> <exe> <args...> -> STARTED_PID
  # own session: no SIGINT/SIGHUP from a terminal reaches it; we stop it in order
  local name="$1" exe="$2"
  shift 2
  if [[ "$name" == retarget && "${RETARGET_IMPL,,}" == python && -n "$RETARGET_ENV_FILE" ]]; then
    # Keep the tracked executable in cmdline after exec; no wrapper path is lost.
    # The environment belongs to the child, never to guard/policy or this shell.
    (
      set -e
      source "$RETARGET_ENV_FILE"
      exec setsid "$exe" "$@"
    ) </dev/null >>"$LOG_DIR/$name.log" 2>&1 &
  else
    setsid "$exe" "$@" </dev/null >>"$LOG_DIR/$name.log" 2>&1 &
  fi
  STARTED_PID=$!
  write_pidfile "$name" "$STARTED_PID" "$exe"
}

cleanup_body() {
  rm -f "$(pidfile policy)" "$(pidfile guard)" "$(pidfile runtime)" "$(pidfile retarget)" "$(pidfile brain)" "$(pidfile voice)" "$STATE_DIR/mode" "$STATE_DIR/retarget.failed" \
    "$(pidfile hand)" "$(pidfile collect)" "$STATE_DIR/collection.info" "$STATE_DIR/collect.stop-requested" \
    "$STATE_DIR/hand.failed" "$STATE_DIR/collect.failed" "$STATE_DIR/collect.refused"
  if [[ -n "$TAIL_PID" ]]; then
    sleep 0.3
    kill -KILL "$TAIL_PID" 2>/dev/null  # tail may ignore SIGTERM (inherited)
    wait "$TAIL_PID" 2>/dev/null
  fi
}

run_body() {  # run_body <body|body-dry-run> <profile>
  local mode="$1" profile code=0 confirm=() t0 gcode pcode exit_code=0 p pre_args=()
  profile="$(abs_profile "$2")"
  if ! is_true "${UNITREE_V14_ALLOW_START:-false}"; then
    err "start is locked; set UNITREE_V14_ALLOW_START=true explicitly."
    return 4
  fi
  if [[ "$mode" == body ]] && is_true "${UNITREE_V14_DRY_RUN:-true}"; then
    err "refusing controller start while UNITREE_V14_DRY_RUN=${UNITREE_V14_DRY_RUN:-true} (unset = true); use body-dry-run."
    return 4
  fi
  require_binaries || return $?
  [[ -f "$profile" ]] || { err "missing profile: $profile"; return 2; }
  profile_info "$profile" || return $?
  log "mode=$mode profile=$profile ($PI_LINE) UNITREE_NIC=$UNITREE_NIC"
  if brain_enabled && [[ "$BRAIN_COMMAND" != brain && "$BRAIN_COMMAND" != replay && "$BRAIN_COMMAND" != calib ]]; then
    err "brain mode ($BRAIN_MODE): HOLODEPLOY_BRAIN_COMMAND '$BRAIN_COMMAND' is not brain, replay or calib"
    return 2
  fi
  if brain_enabled && [[ ! -f "$BRAIN_CONFIG" ]]; then  # before any child starts: no half-configured brain mode
    err "brain mode ($BRAIN_MODE): HOLODEPLOY_BRAIN_CONFIG '${BRAIN_CONFIG}' is not a file (configs/brains/deploy/orin_jp5.yaml)"
    return 2
  fi
  retarget_decide "$profile" || return $?
  if ((RT_ENABLED)); then
    retarget_impl_ok || return $?
    if [[ "${RETARGET_IMPL,,}" == rust ]]; then
      log "retarget sidecar: on ($RT_WHY), config $RT_CONFIG, rust $RETARGET_BIN"
      [[ -x "$RETARGET_BIN" ]] || { err "missing retarget binary: $RETARGET_BIN (cargo build --release -p hd-retarget-sidecar; ops/scripts/robot_install.sh; or HOLODEPLOY_RETARGET_BIN)"; return 2; }
    else
      log "retarget sidecar: on ($RT_WHY), config $RT_CONFIG, python $RETARGET_PY${HOLORETARGET_ROOT:+, HOLORETARGET_ROOT=$HOLORETARGET_ROOT}"
      [[ -x "$RETARGET_PY" ]] || { err "missing retarget python: $RETARGET_PY (ops/scripts/robot_install.sh ... retarget; or HOLODEPLOY_RETARGET_PY)"; return 2; }
    fi
    [[ -f "$RT_CONFIG" ]] || { err "missing retarget config: $RT_CONFIG"; return 2; }
    export PYTHONPATH="$HOLODEPLOY_ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
  else
    log "retarget sidecar: off ($RT_WHY)"
  fi
  voice_decide || return $?
  VOICE_PROFILE="$profile"
  log "voice: $( ((VOICE_ENABLED)) && echo on || echo off) ($VOICE_WHY)"
  [[ "$PI_HTTP_PORT" =~ ^[0-9]+$ ]] && HTTP_PORT="$PI_HTTP_PORT"
  collect_decide "$profile" || return $?
  if ((CO_ENABLED)); then
    if [[ "$mode" == body-dry-run ]] && ((CO_ARM)); then
      log "$(co_name): hands are never armed in body-dry-run (HOLODEPLOY_HAND_ARM ignored)"
      CO_ARM=0
    fi
    if ((HANDS_ONLY)); then
      log "teleoperation hands: on, config $CO_HAND_CONFIG, armed=$CO_ARM; camera capture and episode collector are off"
    else
      log "collection: on ($CO_WHY), config $CO_CONFIG, hands $( ((CO_HAND)) && echo "$CO_HAND_CONFIG$( ((CO_ARM)) && echo ' ARMED' || echo ' state-only')" || echo off)"
    fi
    if ! collect_load; then
      ((CO_REQUIRED)) && { err "$(co_name) is required ($CO_WHY): nothing started"; return 2; }
      CO_ENABLED=0
      CO_REFUSED="collection config / binaries unusable (see above)"
    fi
  else
    if ((HANDS_ONLY)); then
      log "teleoperation hands: off (HOLODEPLOY_HAND=$HAND_MODE); camera capture and episode collector are off"
    else
      log "collection: off ($CO_WHY)"
    fi
  fi
  if [[ "$PI_GUARD_MODE" != process ]]; then
    err "refusing: guard.mode=$PI_GUARD_MODE in $profile; the runtime needs guard.mode: process"
    return 4
  fi
  if [[ "$mode" == body-dry-run ]]; then
    # no lowcmd writer at all: a unitree_hg HAL must be in shadow mode (a non-shadow
    # HAL on `lo` is "not real" but still creates a writer)
    if [[ "$PI_ACTUATING" != false || ("$PI_HAL" == unitree_hg && "$PI_SHADOW" != true) ]]; then
      err "refusing body-dry-run: $profile would create a lowcmd writer (hal=$PI_HAL shadow=$PI_SHADOW actuating=$PI_ACTUATING); use a shadow profile"
      return 4
    fi
  elif [[ "$PI_ACTUATING" == true ]]; then
    confirm=(--confirm-real)
  else
    log "note: $profile does not actuate a real robot (actuating=$PI_ACTUATING)"
  fi
  if [[ -n "${HOLODEPLOY_PREFLIGHT_ARGS:-}" ]]; then
    # e.g. --skip-dds for loopback tests; never for a profile that actuates a robot
    if [[ "$PI_ACTUATING" != false ]]; then
      err "refusing: HOLODEPLOY_PREFLIGHT_ARGS is only allowed for non-actuating profiles"
      return 4
    fi
    read -r -a pre_args <<<"$HOLODEPLOY_PREFLIGHT_ARGS"
  fi

  mkdir -p "$STATE_DIR" || return 2
  exec 9>"$STATE_DIR/body.lock"
  if ! flock -n 9; then
    err "refusing to start a second body: body lock $STATE_DIR/body.lock is held (a guard left running after an ssh disconnect keeps it: check status, then stop-owned)"
    return 7
  fi
  for p in runtime policy guard retarget collect-runtime collect hand; do
    if owned_alive "$p" >/dev/null; then
      err "refusing: owned $p (pid $(owned_alive "$p")) is still running; run stop-owned first"
      return 7
    fi
  done
  check_conflicts || return $?
  rm -f "$STATE_DIR/collect.refused" "$STATE_DIR/hand.failed" "$STATE_DIR/collect.failed" "$STATE_DIR/collect.stop-requested"
  [[ -n "${CO_REFUSED:-}" ]] && collect_refuse "$CO_REFUSED"

  LOG_DIR="$LOG_ROOT/$(date -u +%Y%m%dT%H%M%SZ)-$mode-$$"
  mkdir -p "$LOG_DIR" || return 2
  ln -sfn "$LOG_DIR" "$LOG_ROOT/latest"
  log "logs: $LOG_DIR"

  if [[ "$PI_HAL" == unitree_hg && "$PI_SHADOW" != true ]]; then
    log "+ holodeploy-rs preflight $profile --skip-dds (before control preparation)"
    "$HDRS" preflight "$profile" --skip-dds 2>&1 | tee "$LOG_DIR/static-preflight.log"
    code=${PIPESTATUS[0]}
    if [[ "$code" -ne 0 ]]; then
      err "static preflight failed (exit $code); factory controller left unchanged; nothing started"
      return 6
    fi
    log "+ holodeploy-guard prepare-control $profile ${confirm[*]}"
    "$HDGUARD" prepare-control "$profile" "${confirm[@]}" 2>&1 | tee "$LOG_DIR/prepare-control.log"
    code=${PIPESTATUS[0]}
    if [[ "$code" -ne 0 ]]; then
      err "control preparation failed (exit $code); no body, hand or collection services started"
      return 6
    fi
  fi

  log "+ holodeploy-rs preflight $profile ${pre_args[*]}"
  "$HDRS" preflight "$profile" "${pre_args[@]}" 2>&1 | tee "$LOG_DIR/preflight.log"
  code=${PIPESTATUS[0]}
  if [[ "$code" -ne 0 ]]; then
    err "preflight failed (exit $code); nothing started"
    return 6
  fi
  if ((CO_ENABLED)); then
    if ((HANDS_ONLY)); then
      log "teleoperation hand device checks:"
    else
      log "collection pre-start checks (devices, disk, clock, NVENC):"
    fi
    collect_checks
    if ((${#CO_PROBLEMS[@]})); then
      local checks_name=collect
      ((HANDS_ONLY)) && checks_name=hand
      printf '%s\n' "${CO_PROBLEMS[@]}" >"$LOG_DIR/${checks_name}_checks.failed"
      if ((HANDS_ONLY)); then
        err "check hand ports / USB connections; for body-only teleoperation, set HOLODEPLOY_HAND=off explicitly"
      fi
      if ((CO_REQUIRED)); then
        err "$(co_name) is required ($CO_WHY) and ${#CO_PROBLEMS[@]} check(s) failed: nothing started"
        return 6
      fi
      collect_refuse "${#CO_PROBLEMS[@]} pre-start check(s) failed: $(printf '%s; ' "${CO_PROBLEMS[@]}")"
      err "!!! the body starts without collection (optional: $CO_WHY)"
    fi
  fi

  trap 'on_signal SIGINT' INT
  trap 'on_signal SIGTERM' TERM
  trap 'on_signal SIGHUP' HUP
  trap 'on_signal SIGPIPE' PIPE
  write_pidfile runtime "$$" ""
  printf '%s %s\n' "$mode" "$profile" >"$STATE_DIR/mode"
  : >"$LOG_DIR/guard.log"
  : >"$LOG_DIR/policy.log"
  local logs=("$LOG_DIR/guard.log" "$LOG_DIR/policy.log")
  rm -f "$STATE_DIR/retarget.failed" "$STATE_DIR/voice.failed"
  if ((RT_ENABLED)); then
    : >"$LOG_DIR/retarget.log"
    logs+=("$LOG_DIR/retarget.log")
  fi
  if ((VOICE_ENABLED)); then
    : >"$LOG_DIR/voice.log"
    logs+=("$LOG_DIR/voice.log")
  fi
  if brain_enabled; then
    : >"$LOG_DIR/brain.log"
    logs+=("$LOG_DIR/brain.log")
  fi
  if ((CO_ENABLED)); then
    if ((!HANDS_ONLY)); then
      : >"$LOG_DIR/collect.log"
      logs+=("$LOG_DIR/collect.log")
    fi
    if ((CO_HAND)); then
      : >"$LOG_DIR/hand.log"
      logs+=("$LOG_DIR/hand.log")
    fi
  fi
  # the pane shows all logs; tail exits with us
  tail -n +1 -F --pid=$$ "${logs[@]}" 2>/dev/null &
  TAIL_PID=$!

  if ((RT_ENABLED)); then
    # before the body: the policy needs a live reference to activate
    retarget_cmd
    log "+ retarget sidecar: ${RT_CMD[*]} --config $RT_CONFIG ${RETARGET_ARGS}"
    start_retarget
    wait_retarget_ready
    code=$?
    if [[ "$code" -ne 0 ]]; then
      [[ "$code" -eq 2 ]] && err "$STOP_REASON during the retarget start; stopping"
      stop_retarget
      cleanup_body
      [[ "$code" -eq 2 ]] && return 0
      err "retarget sidecar failed to start; nothing else started"
      return 1
    fi
  fi

  if ((VOICE_ENABLED)); then
    # before the guard: the policy speaks from its first transition on (display only, not waited for)
    log "+ holodeploy-voice run $profile $VOICE_ARGS"
    start_voice
  fi
  log "+ holodeploy-guard run $profile ${confirm[*]}"
  start_child guard "$HDGUARD" run "$profile" "${confirm[@]}"
  GUARD_PID="$STARTED_PID"
  t0=$SECONDS
  while ! grep -q "waiting for the policy" "$LOG_DIR/guard.log" 2>/dev/null; do
    if ! owned_alive guard >/dev/null; then
      reap "$GUARD_PID"
      gcode="$REAP_STATUS"
      err "guard exited during startup (exit $gcode); see $LOG_DIR/guard.log"
      GUARD_PID=""
      stop_retarget
      stop_voice
      cleanup_body
      return 1
    fi
    if [[ -n "$STOP_REASON" ]] || ((SECONDS - t0 > GUARD_READY_TIMEOUT_S)); then
      err "${STOP_REASON:-guard not ready within ${GUARD_READY_TIMEOUT_S}s}; stopping"
      stop_child guard "$GUARD_PID" "$GUARD_STOP_TIMEOUT_S"
      reap "$GUARD_PID" >/dev/null
      stop_retarget
      stop_voice
      cleanup_body
      [[ -n "$STOP_REASON" ]] && return 0
      return 1
    fi
    sleep 0.1
  done
  log "+ holodeploy-rs run $profile ${confirm[*]}"
  start_child policy "$HDRS" run "$profile" "${confirm[@]}"
  POLICY_PID="$STARTED_PID"
  if brain_enabled; then
    log "+ brain ($BRAIN_MODE): $BRAIN_PY -m holodeploy.cli $BRAIN_COMMAND $BRAIN_CONFIG ${BRAIN_ARGS[*]}"
    start_brain
  fi
  if ((CO_ENABLED)); then
    # hands / collection only once guard + policy run and the robot FSM is known
    start_collection
    code=$?
    if ((code == 1)); then
      local failed_name=collect
      ((HANDS_ONLY)) && failed_name=hand
      printf '%s failed to start (see the runtime log)\n' "$(co_name)" >"$STATE_DIR/$failed_name.failed"
      if ((CO_REQUIRED)); then
        err "$(co_name) is required ($CO_WHY) and failed to start: stopping"
        STOP_REASON="$(co_name) failed to start"
        exit_code=1
      else
        err "!!! collection failed to start; the body keeps running without it (optional: $CO_WHY)"
      fi
    fi
  fi
  log "running: guard pid $GUARD_PID, policy pid $POLICY_PID${RETARGET_PID:+, retarget pid $RETARGET_PID}${VOICE_PID:+, voice pid $VOICE_PID}${HAND_PID:+, hand pid $HAND_PID}${COLLECT_PID:+, collect pid $COLLECT_PID} (stop: Ctrl-C / SIGTERM / SIGHUP / ssh disconnect / stop-owned)"

  local orig_ppid last_beat=$SECONDS rtb
  orig_ppid=$PPID  # parent at shell start: a disconnect during startup must not be missed
  while [[ -z "$STOP_REASON" ]]; do
    sleep 0.2 &
    wait $! 2>/dev/null
    [[ -n "$STOP_REASON" ]] && break
    # ssh without a tty sends no SIGHUP: sshd exits and we are re-parented
    if [[ "$(proc_ppid $$)" != "$orig_ppid" ]]; then
      STOP_REASON="parent exited (ssh disconnect)"
      break
    fi
    if ! owned_alive guard >/dev/null; then
      reap "$GUARD_PID"
      gcode="$REAP_STATUS"
      err "guard exited on its own (exit $gcode); stopping the policy"
      GUARD_PID=""
      exit_code=1
      STOP_REASON="guard exited"
      break
    fi
    if [[ -n "$POLICY_PID" ]] && ! owned_alive policy >/dev/null; then
      reap "$POLICY_PID"
      pcode="$REAP_STATUS"
      POLICY_PID=""
      rm -f "$(pidfile policy)"
      err "policy exited on its own (exit $pcode); the guard keeps running (holds latched, or has damped)"
      [[ "$pcode" -ne 0 ]] && exit_code=1
      # no robot stream / no teleop without the policy: collection stops (episode finalized)
      stop_collection "policy exited"
      if [[ "$POLICY_EXIT_ACTION" == stop ]]; then
        STOP_REASON="policy exited"
        break
      fi
      err "stop this runtime (Ctrl-C / stop-owned) to stop the guard"
    fi
    supervise_retarget
    ((RT_GAVE_UP)) && exit_code=1
    supervise_brain
    supervise_voice
    if ((CO_RUNNING)); then
      if [[ -f "$STATE_DIR/collect.stop-requested" ]]; then
        rm -f "$STATE_DIR/collect.stop-requested"
        stop_collection "collect-stop"
        log "collection stopped on request; guard and policy keep running"
      else
        supervise_co hand
        supervise_co collect
        collect_gave_up && exit_code=1
      fi
    fi
    if ((HEARTBEAT_S > 0 && SECONDS - last_beat >= HEARTBEAT_S)); then
      last_beat=$SECONDS
      # a write to a closed ssh channel fails (SIGPIPE is trapped)
      rtb=""
      ((RT_ENABLED)) && rtb=" retarget ${RETARGET_PID:-down}"
      brain_enabled && rtb+=" brain ${BRAIN_PID:-down}"
      ((VOICE_ENABLED)) && rtb+=" voice ${VOICE_PID:-down}"
      ((CO_ENABLED)) && rtb+=" hand ${HAND_PID:-down} collect ${COLLECT_PID:-down}"
      if ! log "alive: guard ${GUARD_PID:-none} policy ${POLICY_PID:-none}$rtb" 2>/dev/null; then
        STOP_REASON="stdout closed (ssh disconnect)"
        break
      fi
    fi
  done
  trap '' INT TERM HUP  # one stop sequence; repeated Ctrl-C must not escalate
  local disconnect=0
  case "$STOP_REASON" in *"ssh disconnect"* | SIGHUP | SIGPIPE) disconnect=1 ;; esac
  if ((disconnect)) && [[ "$DISCONNECT_ACTION" == hold && -n "$GUARD_PID" ]]; then
    disconnect_hold
    return "$exit_code"
  fi
  if ((HANDS_ONLY)); then
    log "stop requested: $STOP_REASON; hands first, then policy, then guard" 2>/dev/null
  else
    log "stop requested: $STOP_REASON; collection first, then policy, then guard" 2>/dev/null
  fi
  stop_collection "$STOP_REASON"
  stop_brain  # the reference source first: HoloMotion freezes, the policy then stops
  if [[ -n "$POLICY_PID" ]]; then
    stop_child policy "$POLICY_PID" "$POLICY_STOP_TIMEOUT_S"
    reap "$POLICY_PID"
    pcode="$REAP_STATUS"
    log "policy exit status $pcode" 2>/dev/null
  fi
  if [[ -n "$GUARD_PID" ]]; then
    stop_child guard "$GUARD_PID" "$GUARD_STOP_TIMEOUT_S"
    reap "$GUARD_PID"
    gcode="$REAP_STATUS"
    log "guard exit status $gcode" 2>/dev/null
    # SIGTERM -> the guard damps and exits 0; anything else is a failure
    [[ "$gcode" -ne 0 ]] && exit_code=1
  fi
  stop_retarget
  stop_voice  # last: it may still say the guard / mode changes of the stop
  log "stopped (exit $exit_code; logs: $LOG_DIR)" 2>/dev/null
  cleanup_body
  return "$exit_code"
}

# ssh disconnect with DISCONNECT_ACTION=hold: ACTIVE -> HOLD through the policy's
# event API, then stop the policy; the guard (own session) keeps holding the stand pose
# latched ("keep standing, activation blocked") and stays owned for stop-owned.
disconnect_hold() {
  local fsm="" t0
  log "ssh disconnect ($STOP_REASON): robot to HOLD, policy stops, guard keeps running" 2>/dev/null
  if [[ -n "$POLICY_PID" ]] && command -v curl >/dev/null 2>&1; then
    curl -s -m 1 -X POST "http://127.0.0.1:$HTTP_PORT/events" -d '{"event":"hold"}' >/dev/null 2>&1 || true
    t0=$SECONDS
    while ((SECONDS - t0 < 5)); do
      fsm="$(curl -s -m 1 "http://127.0.0.1:$HTTP_PORT/status" 2>/dev/null |
        sed -n 's/.*"fsm":"\([A-Z]*\)".*/\1/p')"
      [[ "$fsm" != ACTIVE && "$fsm" != STANDUP ]] && break
      sleep 0.1
    done
    log "fsm after hold: ${fsm:-unknown}" 2>/dev/null
  fi
  # collection: the open episode ends as failure, hands open (armed) / stop publishing
  stop_collection "$STOP_REASON"
  stop_brain  # the reference source first: HoloMotion freezes, the policy then stops
  if [[ -n "$POLICY_PID" ]]; then
    stop_child policy "$POLICY_PID" "$POLICY_STOP_TIMEOUT_S"
    reap "$POLICY_PID"
    pcode="$REAP_STATUS"
    log "policy exit status $pcode" 2>/dev/null
  fi
  # the sidecar only feeds the policy: it stops with it (the guard alone holds the robot); so does the voice
  stop_retarget
  stop_voice
  rm -f "$(pidfile policy)" "$(pidfile runtime)" "$(pidfile hand)" "$(pidfile collect)" "$STATE_DIR/collection.info"
  printf '%s\n' "guard-only (ssh disconnect)" >"$STATE_DIR/mode"
  log "guard pid $GUARD_PID left running (holds latched); stop it: holodeploy_runtime.sh stop-owned (damps) or remote L1" 2>/dev/null
  if [[ -n "$TAIL_PID" ]]; then
    sleep 0.3
    kill -KILL "$TAIL_PID" 2>/dev/null
    wait "$TAIL_PID" 2>/dev/null
  fi
}

# ------------------------------------------------------------------ stop-owned
stop_owned() {
  local rpid="" gpid ppid tpid any=0 st fail=0 n
  mkdir -p "$STATE_DIR"
  if rpid="$(owned_alive collect-runtime)"; then
    any=1
    log "stopping owned collection runtime (pid $rpid)"
    st="$(proc_starttime "$rpid")"
    kill -TERM "$rpid" 2>/dev/null
    wait_gone "$rpid" "$st" $((COLLECT_STOP_TIMEOUT_S + HAND_STOP_TIMEOUT_S + 10)) ||
      err "collection runtime pid $rpid did not exit; stopping its children directly"
  fi
  if rpid="$(owned_alive runtime)"; then
    any=1
    # the foreground runtime performs the ordered stop itself (policy, then guard)
    log "stopping owned runtime (pid $rpid)"
    st="$(proc_starttime "$rpid")"
    kill -TERM "$rpid" 2>/dev/null
    wait_gone "$rpid" "$st" $((POLICY_STOP_TIMEOUT_S + GUARD_STOP_TIMEOUT_S + 10)) ||
      err "runtime pid $rpid did not exit; stopping its children directly"
  fi
  # leftovers (runtime killed with SIGKILL, or stuck): collection, policy, guard, sidecar
  stop_owned_collection stop-owned && any=1
  if ppid="$(owned_alive policy)"; then any=1; stop_child policy "$ppid" "$POLICY_STOP_TIMEOUT_S"; fi
  if gpid="$(owned_alive guard)"; then any=1; stop_child guard "$gpid" "$GUARD_STOP_TIMEOUT_S"; fi
  if tpid="$(owned_alive brain)"; then any=1; stop_child brain "$tpid" "$BRAIN_STOP_TIMEOUT_S"; fi
  if tpid="$(owned_alive retarget)"; then any=1; stop_child retarget "$tpid" "$RETARGET_STOP_TIMEOUT_S"; fi
  if tpid="$(owned_alive voice)"; then any=1; stop_child voice "$tpid" "$VOICE_STOP_TIMEOUT_S"; fi
  for n in collect hand collect-runtime policy guard retarget brain voice runtime; do
    if owned_alive "$n" >/dev/null; then
      err "owned $n still running"
      fail=1
    else
      rm -f "$(pidfile "$n")"
    fi
  done
  [[ "$fail" -eq 0 ]] && rm -f "$STATE_DIR/mode" "$STATE_DIR/retarget.failed" "$STATE_DIR/voice.failed" "$STATE_DIR/collection.info" \
    "$STATE_DIR/collect.stop-requested" "$STATE_DIR/hand.failed" "$STATE_DIR/collect.failed" "$STATE_DIR/collect.refused"
  if [[ "$fail" -ne 0 ]]; then
    err "stop-owned FAILED: owned processes still running"
  elif [[ "$any" -eq 0 ]]; then
    log "owned holodeploy runtime is absent"
  else
    log "stopped owned holodeploy runtime"
  fi
  return "$fail"
}

# ------------------------------------------------------------------ status
status() {
  local rpid gpid ppid tpid state mode=none http=down body="" fsm="?" gmode="?" latch="?" soc="?" _rest rt=off
  rpid="$(owned_alive runtime)" || rpid=""
  gpid="$(owned_alive guard)" || gpid=""
  ppid="$(owned_alive policy)" || ppid=""
  tpid="$(owned_alive retarget)" || tpid=""
  local bpid brain=off vpid voice=off
  bpid="$(owned_alive brain)" || bpid=""
  [[ -n "$bpid" ]] && brain=running
  vpid="$(owned_alive voice)" || vpid=""
  if [[ -n "$vpid" ]]; then voice=running; elif [[ -f "$STATE_DIR/voice.failed" ]]; then voice=failed; fi
  [[ -f "$STATE_DIR/mode" ]] && read -r mode _rest <"$STATE_DIR/mode"
  # retarget: off (not started by this runtime), its status-file state while owned,
  # failed (supervisor gave up), down (enabled, not running: restarting / crashed)
  read_retarget_status
  if [[ -n "$tpid" ]]; then
    rt="${RS_STATE:-starting}"
    [[ "$RS_PID" == "$tpid" ]] || rt=starting
  elif [[ -f "$STATE_DIR/retarget.failed" ]]; then
    rt=failed
  elif [[ -n "$rpid" && -n "$RS_STATE" && "$RS_STATE" != stopped ]]; then
    rt=down
  fi
  # collection: off | starting (no HTTP yet) | idle | ready | recording | stopped (awaiting label)
  # | down (enabled, restarting) | failed (gave up / did not start) | refused (pre-start checks)
  local cpid hpid crpid co=off hand=off cport="" csum="" hs=""
  cpid="$(owned_alive collect)" || cpid=""
  hpid="$(owned_alive hand)" || hpid=""
  crpid="$(owned_alive collect-runtime)" || crpid=""
  cport="$(collection_info port)" || cport=""
  if [[ -n "$cpid" ]]; then
    co=starting
    if [[ -n "$cport" ]] && csum="$(collect_summary "$cport")" && [[ -n "$csum" ]]; then
      co="${csum%% *}"
      co="${co,,}"
    fi
  elif [[ -f "$STATE_DIR/collect.failed" ]]; then
    co=failed
  elif [[ -n "$cport" && -n "$rpid$crpid" ]]; then
    co=down
  elif [[ -f "$STATE_DIR/collect.refused" ]]; then
    co=refused
  fi
  if [[ -n "$hpid" ]]; then
    hand=running
    [[ "$(collection_info armed)" == 1 ]] && hand=armed
  elif [[ -f "$STATE_DIR/hand.failed" ]]; then
    hand=failed
  elif [[ "$(collection_info hand)" == 1 && -n "$rpid$crpid" ]]; then
    hand=down
  fi
  if [[ -n "$rpid" && -n "$gpid" && -n "$ppid" ]]; then
    state=running
  elif [[ -n "$gpid$ppid$rpid$tpid" ]]; then
    state=degraded
  else
    state=stopped
    mode=none
  fi
  # the running profile decides the policy's HTTP port (unless HOLODEPLOY_HTTP_PORT is set)
  if [[ -z "${HOLODEPLOY_HTTP_PORT:-}" && -n "${_rest:-}" && -f "${_rest%% *}" ]] && profile_info "${_rest%% *}" 2>/dev/null; then
    [[ "$PI_HTTP_PORT" =~ ^[0-9]+$ ]] && HTTP_PORT="$PI_HTTP_PORT"
  fi
  if command -v curl >/dev/null 2>&1 && body="$(curl -s -m 2 "http://127.0.0.1:$HTTP_PORT/status" 2>/dev/null)" && [[ -n "$body" ]]; then
    http=up
    if command -v python3 >/dev/null 2>&1; then
      read -r fsm gmode latch soc < <(python3 -c '
import json, sys
try:
    s = json.loads(sys.stdin.read())
except Exception:
    print("? ? ? ?")
    sys.exit()
g = s.get("guard") or {}
st = g.get("stats") or {}
soc = st.get("battery_soc")
latch = str(g.get("latch") or "none").replace(" ", "_")[:60]
fsm = (s.get("fsm") or "?") + (":stand" if s.get("stand") else "")
print(fsm, g.get("mode") or "?", latch, "?" if soc is None else "%.0f" % soc)
' <<<"$body")
    fi
  fi
  printf 'holodeploy-runtime state=%s mode=%s runtime_pid=%s guard_pid=%s policy_pid=%s http=%s fsm=%s guard_mode=%s latch=%s battery_soc=%s retarget=%s retarget_pid=%s collect=%s collect_pid=%s hand=%s hand_pid=%s brain=%s brain_pid=%s voice=%s voice_pid=%s\n' \
    "$state" "$mode" "${rpid:-none}" "${gpid:-none}" "${ppid:-none}" "$http" "$fsm" "$gmode" "$latch" "$soc" "$rt" "${tpid:-none}" \
    "$co" "${cpid:-none}" "$hand" "${hpid:-none}" "$brain" "${bpid:-none}" "$voice" "${vpid:-none}"
  echo "  root:  $HOLODEPLOY_ROOT (payload $(cat "$HOLODEPLOY_ROOT/.payload-sha256" 2>/dev/null || echo 'none: not a synced payload'))"
  echo "  state: $STATE_DIR"
  echo "  logs:  $(readlink "$LOG_ROOT/latest" 2>/dev/null || echo none)"
  if [[ "$rt" != off ]]; then
    local f j
    f="$(rt_status_file)"
    j="$(cat "$f" 2>/dev/null)"
    printf '  retarget: %s pid %s detail "%s" frame_index %s published %s last_retarget_ms %s (%s)\n' "$rt" "${tpid:-none}" "$RS_DETAIL" \
      "$(sed -n 's/.*"frame_index": *\(-\?[0-9]*\).*/\1/p' <<<"$j")" "$(sed -n 's/.*"published": *\([0-9]*\).*/\1/p' <<<"$j")" \
      "$(sed -n 's/.*"last_retarget_ms": *\([0-9.a-z]*\).*/\1/p' <<<"$j")" "$f"
    [[ "$rt" == failed ]] && echo "  RETARGET FAILED: $(cat "$STATE_DIR/retarget.failed" 2>/dev/null)"
  fi
  [[ "$voice" == failed ]] && echo "  voice failed (display only): $(cat "$STATE_DIR/voice.failed" 2>/dev/null)"
  if [[ "$co" != off || "$hand" != off ]]; then
    printf '  collect: %s pid %s http :%s%s; hand %s pid %s%s\n' "$co" "${cpid:-none}" "${cport:-?}" "${csum:+ ($csum)}" \
      "$hand" "${hpid:-none}" "${crpid:+; standalone collection runtime pid $crpid}"
    [[ -n "$hpid" ]] && hs="$(hand_status)" && echo "  hand: ${hs%% *} (${hs#* * }) $STATE_DIR/hand.status.json"
    [[ -f "$STATE_DIR/collect.refused" ]] && echo "  COLLECT REFUSED: $(cat "$STATE_DIR/collect.refused")"
    [[ -f "$STATE_DIR/collect.failed" ]] && echo "  COLLECT FAILED: $(cat "$STATE_DIR/collect.failed")"
    [[ -f "$STATE_DIR/hand.failed" ]] && echo "  HAND FAILED: $(cat "$STATE_DIR/hand.failed")"
  fi
  if [[ "$state" == degraded ]]; then
    echo "  WARNING: partial runtime (supervisor ${rpid:-down}, guard ${gpid:-down}, policy ${ppid:-down}, retarget ${tpid:-down}); stop-owned stops it"
  fi
  return 0
}

# ------------------------------------------------------------------ ensure
ensure() {
  local fail=0 b p
  for b in "$HDRS" "$HDGUARD"; do
    if [[ -x "$b" ]]; then
      log "ok   $("$b" --version 2>&1 | head -1) ($b)"
      if command -v ldd >/dev/null 2>&1 && ldd "$b" 2>/dev/null | grep -q 'not found'; then
        err "FAIL $b: missing shared libraries: $(ldd "$b" 2>/dev/null | grep 'not found' | tr -s ' \t' ' ' | tr '\n' ';')"
        fail=1
      fi
    else
      err "FAIL missing binary $b"
      fail=1
    fi
  done
  for p in "$BODY_PROFILE" "$DRYRUN_PROFILE"; do
    p="$(abs_profile "$p")"
    if [[ -f "$p" && -x "$HDRS" ]] && profile_info "$p"; then
      log "ok   profile $p ($PI_LINE)"
    else
      err "FAIL profile $p"
      fail=1
    fi
  done
  if [[ -f "$HOLODEPLOY_ROOT/models.sha256" ]]; then
    if (cd "$HOLODEPLOY_ROOT" && sha256sum --quiet -c models.sha256) >/dev/null 2>&1; then
      log "ok   model hashes ($(wc -l <"$HOLODEPLOY_ROOT/models.sha256") files in models.sha256)"
    else
      err "FAIL model hashes: $(cd "$HOLODEPLOY_ROOT" && sha256sum --quiet -c models.sha256 2>&1 | tr '\n' ';')"
      fail=1
    fi
  else
    log "note no models.sha256 in $HOLODEPLOY_ROOT (not a synced payload); preflight checks pinned hashes"
  fi
  if [[ -x "$HDRS" && -f "$(abs_profile "$BODY_PROFILE")" ]] && retarget_decide "$(abs_profile "$BODY_PROFILE")" && ((RT_ENABLED)); then
    if ! retarget_impl_ok; then
      fail=1
    elif [[ "${RETARGET_IMPL,,}" == rust ]]; then
      if [[ -x "$RETARGET_BIN" ]] && "$RETARGET_BIN" --warmup-only --status-file '' --config "$RT_CONFIG" >/dev/null 2>&1; then
        log "ok   retarget sidecar ($RT_WHY): rust $RETARGET_BIN, config $RT_CONFIG (warm-up self-check passed)"
      else
        err "FAIL retarget sidecar ($RT_WHY): $RETARGET_BIN missing or its --warmup-only self-check failed (config $RT_CONFIG)"
        fail=1
      fi
    elif [[ -x "$RETARGET_PY" ]] && (cd "$HOLODEPLOY_ROOT" && PYTHONPATH="$HOLODEPLOY_ROOT/python" "$RETARGET_PY" -c 'import holodeploy.retarget.sidecar, warp, newton, zmq, yaml') >/dev/null 2>&1; then
      log "ok   retarget sidecar ($RT_WHY): $RETARGET_PY, config $RT_CONFIG, HOLORETARGET_ROOT=${HOLORETARGET_ROOT:-installed}"
    else
      err "FAIL retarget sidecar ($RT_WHY): $RETARGET_PY cannot import the sidecar deps (ops/scripts/robot_install.sh ... retarget)"
      fail=1
    fi
  fi
  if [[ -x "$HDRS" && -f "$(abs_profile "$BODY_PROFILE")" ]] && collect_decide "$(abs_profile "$BODY_PROFILE")" && ((CO_ENABLED)); then
    profile_info "$(abs_profile "$BODY_PROFILE")" >/dev/null 2>&1 && [[ "$PI_HTTP_PORT" =~ ^[0-9]+$ ]] && HTTP_PORT="$PI_HTTP_PORT"
    if collect_load; then
      log "ok   collection ($CO_WHY): $HDCOLLECT, config $CO_CONFIG (http :$CO_PORT, root $CO_ROOT)$( ((CO_HAND)) && echo ", hands ${HAND_SIDES[*]} ($CO_HAND_CONFIG)")"
      if ! collect_checks; then
        if ((CO_REQUIRED)); then fail=1; else log "note collection is optional: the body would start without it"; fi
      fi
    else
      err "FAIL collection ($CO_WHY)"
      fail=1
    fi
  fi
  if [[ -x "$HDRS" && -f "$(abs_profile "$BODY_PROFILE")" ]] && profile_info "$(abs_profile "$BODY_PROFILE")" >/dev/null 2>&1 &&
    voice_decide 2>/dev/null; then
    if ((VOICE_ENABLED)); then
      log "ok   voice ($VOICE_WHY): $("$HDVOICE" --version 2>&1 | head -1) ($HDVOICE)"
    elif [[ "${PI_ANNOUNCE:-false}" == true ]]; then
      log "note voice off ($VOICE_WHY): no voice announcements; the body starts without them"
    fi
  fi
  local t
  for t in flock setsid tail; do
    command -v "$t" >/dev/null 2>&1 || { err "FAIL $t missing"; fail=1; }
  done
  if [[ "$fail" -eq 0 ]]; then log "ensure: OK"; else err "ensure: FAILED"; fi
  return "$fail"
}

# ------------------------------------------------------------------ collect / collect-stop
run_collect() {  # the collection stack alone, against a body that is already running
  local profile bodymode="" rest="" code exit_code=0 orig_ppid last_beat=$SECONDS logs=()
  profile="$(abs_profile "$BODY_PROFILE")"
  if [[ -f "$STATE_DIR/mode" ]]; then
    read -r bodymode rest <"$STATE_DIR/mode"
    [[ -f "${rest%% *}" ]] && profile="${rest%% *}"
  fi
  [[ -x "$HDRS" ]] || { err "missing binary: $HDRS"; return 2; }
  [[ -f "$profile" ]] || { err "missing profile: $profile"; return 2; }
  profile_info "$profile" || return $?
  [[ "$PI_HTTP_PORT" =~ ^[0-9]+$ ]] && HTTP_PORT="$PI_HTTP_PORT"
  if [[ "${COLLECT_MODE,,}" =~ ^(off|false|0)$ ]]; then
    err "HOLODEPLOY_COLLECT=$COLLECT_MODE: nothing to do"
    return 2
  fi
  COLLECT_MODE=on
  collect_decide "$profile" || return $?
  if ((CO_ARM)) && [[ "$bodymode" == body-dry-run ]]; then
    log "collection: the body runs body-dry-run; hands are not armed"
    CO_ARM=0
  fi
  log "collection runtime: profile $profile (body ${bodymode:-not owned by this runtime}, policy http :$HTTP_PORT), config $CO_CONFIG, hands $( ((CO_HAND)) && echo "$CO_HAND_CONFIG$( ((CO_ARM)) && echo ' ARMED' || echo ' state-only')" || echo off)"
  collect_load || return $?
  mkdir -p "$STATE_DIR" || return 2
  exec 8>"$STATE_DIR/collect.lock"
  flock -n 8 || { err "refusing: another collection runtime holds $STATE_DIR/collect.lock"; return 7; }
  local p
  for p in collect-runtime collect hand; do
    if owned_alive "$p" >/dev/null; then
      err "refusing: owned $p (pid $(owned_alive "$p")) is running (the body runtime's collection? collect-stop first)"
      return 7
    fi
  done
  rm -f "$STATE_DIR/collect.refused" "$STATE_DIR/hand.failed" "$STATE_DIR/collect.failed"
  LOG_DIR="$LOG_ROOT/$(date -u +%Y%m%dT%H%M%SZ)-collect-$$"
  mkdir -p "$LOG_DIR" || return 2
  ln -sfn "$LOG_DIR" "$LOG_ROOT/latest-collect"
  log "logs: $LOG_DIR"
  log "collection pre-start checks (devices, disk, clock, NVENC):"
  collect_checks
  if ((${#CO_PROBLEMS[@]})); then
    printf '%s\n' "${CO_PROBLEMS[@]}" >"$LOG_DIR/collect_checks.failed"
    err "${#CO_PROBLEMS[@]} collection check(s) failed: nothing started"
    return 6
  fi
  if [[ -z "$(policy_fsm)" ]]; then
    err "no running body: the policy does not answer on http://127.0.0.1:$HTTP_PORT/status (start the body first)"
    return 6
  fi
  trap 'on_signal SIGINT' INT
  trap 'on_signal SIGTERM' TERM
  trap 'on_signal SIGHUP' HUP
  trap 'on_signal SIGPIPE' PIPE
  write_pidfile collect-runtime "$$" ""
  : >"$LOG_DIR/collect.log"
  logs=("$LOG_DIR/collect.log")
  if ((CO_HAND)); then
    : >"$LOG_DIR/hand.log"
    logs+=("$LOG_DIR/hand.log")
  fi
  tail -n +1 -F --pid=$$ "${logs[@]}" 2>/dev/null &
  TAIL_PID=$!
  start_collection
  code=$?
  if ((code != 0)); then
    ((code == 1)) && exit_code=1
    ((code == 2)) && log "$STOP_REASON during the start"
    rm -f "$(pidfile collect-runtime)"
    [[ -n "$TAIL_PID" ]] && { sleep 0.3; kill -KILL "$TAIL_PID" 2>/dev/null; wait "$TAIL_PID" 2>/dev/null; }
    return "$exit_code"
  fi
  log "collection running: ${HAND_PID:+hand pid $HAND_PID, }collect pid $COLLECT_PID (stop: Ctrl-C / SIGTERM / collect-stop / stop-owned)"
  orig_ppid=$PPID  # parent at shell start: a disconnect during startup must not be missed
  while [[ -z "$STOP_REASON" ]]; do
    sleep 0.2 &
    wait $! 2>/dev/null
    [[ -n "$STOP_REASON" ]] && break
    if [[ "$(proc_ppid $$)" != "$orig_ppid" ]]; then
      STOP_REASON="parent exited (ssh disconnect)"
      break
    fi
    supervise_co hand
    supervise_co collect
    collect_gave_up && exit_code=1
    if ((HEARTBEAT_S > 0 && SECONDS - last_beat >= HEARTBEAT_S)); then
      last_beat=$SECONDS
      if ! log "alive: hand ${HAND_PID:-down} collect ${COLLECT_PID:-down}" 2>/dev/null; then
        STOP_REASON="stdout closed (ssh disconnect)"
        break
      fi
    fi
  done
  trap '' INT TERM HUP
  stop_collection "$STOP_REASON"
  log "collection stopped (exit $exit_code; logs: $LOG_DIR)" 2>/dev/null
  rm -f "$(pidfile collect-runtime)" "$(pidfile collect)" "$(pidfile hand)" "$STATE_DIR/collection.info"
  if [[ -n "$TAIL_PID" ]]; then
    sleep 0.3
    kill -KILL "$TAIL_PID" 2>/dev/null
    wait "$TAIL_PID" 2>/dev/null
  fi
  return "$exit_code"
}

collect_stop() {  # stop only the collection stack; the body (guard / policy) keeps running
  local rpid st any=0 t0 fail=0 n
  mkdir -p "$STATE_DIR"
  if rpid="$(owned_alive collect-runtime)"; then
    any=1
    log "stopping the collection runtime (pid $rpid)"
    st="$(proc_starttime "$rpid")"
    kill -TERM "$rpid" 2>/dev/null
    wait_gone "$rpid" "$st" $((COLLECT_STOP_TIMEOUT_S + HAND_STOP_TIMEOUT_S + 10)) ||
      err "collection runtime pid $rpid did not exit; stopping its children directly"
  elif rpid="$(owned_alive runtime)" && { owned_alive collect >/dev/null || owned_alive hand >/dev/null; }; then
    any=1
    log "asking the body runtime (pid $rpid) to stop its collection stack"
    : >"$STATE_DIR/collect.stop-requested"
    t0=$SECONDS
    while { owned_alive collect >/dev/null || owned_alive hand >/dev/null; } &&
      ((SECONDS - t0 < COLLECT_STOP_TIMEOUT_S + HAND_STOP_TIMEOUT_S + 10)); do
      sleep 0.2
    done
  fi
  stop_owned_collection collect-stop && any=1
  for n in collect hand collect-runtime; do
    if owned_alive "$n" >/dev/null; then
      err "owned $n still running"
      fail=1
    else
      rm -f "$(pidfile "$n")"
    fi
  done
  if ((fail)); then
    err "collect-stop FAILED"
  elif ((any)); then
    rm -f "$STATE_DIR/collect.stop-requested"
    owned_alive runtime >/dev/null || rm -f "$STATE_DIR/collection.info"
    log "collection stopped"
  else
    log "no owned collection stack is running"
  fi
  return "$fail"
}

# Diagnostics source the same launch/ownership/readiness functions without dispatch.
[[ "${BASH_SOURCE[0]}" == "$0" ]] || return 0

case "$COMMAND" in
  body) run_body body "$BODY_PROFILE" ;;
  body-dry-run) run_body body-dry-run "$DRYRUN_PROFILE" ;;
  stop-owned) stop_owned ;;
  collect) run_collect ;;
  collect-stop) collect_stop ;;
  status) status ;;
  ensure) ensure ;;
  shell)
    cd "$HOLODEPLOY_ROOT" || exit 2
    export PATH="$BIN_DIR:$PATH"
    exec bash -l
    ;;
  *)
    echo "Usage: $0 {body|body-dry-run|stop-owned|status|ensure|shell|collect|collect-stop}" >&2
    exit 2
    ;;
esac
