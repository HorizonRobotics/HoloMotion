#!/usr/bin/env bash
# Standalone warm-up/bench entry; supervised runtime directly tracks Python instead.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/orin_jp5_retarget.env"
exec /opt/venv/bin/python "$@"
