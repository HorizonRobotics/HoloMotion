#!/usr/bin/env bash
# Interactive guard before anything can actuate a real robot.
set -euo pipefail
what="${1:-actuate the robot}"
if [[ ! -t 0 ]]; then echo "authorize: needs an interactive TTY" >&2; exit 1; fi
cat <<MSG
About to: ${what}
  - robot suspended on the gantry (first run of any new model: ALWAYS)
  - safety operator holds the Unitree remote (select / L2+R2 = e-stop, L1 = damp)
  - area clear, PICO operator ready
MSG
read -r -p "Type START to continue: " ans
[[ "$ans" == "START" ]] || { echo "aborted"; exit 1; }
