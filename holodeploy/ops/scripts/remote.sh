#!/usr/bin/env bash
# Operate the stack on the robot computer over SSH (container lifecycle).
#   remote.sh sync | ensure | start [profile] | stop | status | logs | shell | preflight [profile]
set -euo pipefail
case "${1:-}" in
  start|ensure|sync|preflight)
    echo 'Legacy Thor/SONIC remote startup was removed; use the Orin v2 payload/session entrypoints' >&2
    exit 2 ;;
esac
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
[[ -f "$ROOT/ops/env/local.env" ]] && source "$ROOT/ops/env/local.env"
: "${ROBOT_HOST:?set ROBOT_HOST in ops/env/local.env}"
NAME="${CONTAINER:-holodeploy}"
cmd="${1:-status}"; shift || true
ssh_() { ssh -t "$ROBOT_HOST" "$@"; }
case "$cmd" in
  stop)
    ssh_ "curl -s -XPOST localhost:18081/events -d '{\"event\":\"damp\"}'; sleep 2; \
      docker exec $NAME pkill -INT -f 'holodeploy run' || true" ;;
  status) ssh_ "curl -s localhost:18081/status || echo 'runtime not running'; docker ps --filter name=$NAME" ;;
  logs)   ssh_ "docker logs --tail 200 -f $NAME" ;;
  shell)  ssh_ "docker exec -it $NAME bash" ;;
  *) echo "unknown command $cmd"; exit 1 ;;
esac
