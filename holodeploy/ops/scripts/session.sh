#!/usr/bin/env bash
set -euo pipefail
PROFILE="${1:-configs/profiles/sim_holomotion_v2.yaml}"
S="${HOLODEPLOY_SESSION:-holodeploy}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
.venv/bin/python - "$PROFILE" <<'PY'
import sys
from holodeploy.core.config import expand_env, load_yaml
config = expand_env(load_yaml(sys.argv[1]))
kind = (config.get('hal') or {}).get('kind')
if kind not in ('mujoco', 'null'):
    raise SystemExit('tmux session is simulation-only; use the guarded Orin entrypoint for real robots')
PY
printf -v PROFILE_ARG '%q' "$PROFILE"
tmux has-session -t "$S" 2>/dev/null && { echo "session $S exists: tmux attach -t $S"; exit 0; }
tmux new-session -d -s "$S" -n runtime -c "$ROOT"
tmux send-keys -t "$S:runtime" ".venv/bin/holodeploy run $PROFILE_ARG" C-m
tmux new-window -t "$S" -n status -c "$ROOT"
tmux send-keys -t "$S:status" "watch -n 1 'curl -s localhost:18081/status | python3 -m json.tool'" C-m
tmux select-window -t "$S:runtime"
echo "started tmux session '$S' (tmux attach -t $S)"
