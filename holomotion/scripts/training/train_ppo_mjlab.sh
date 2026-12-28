#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"
: "${GPUS:?Set GPUS to the allocated local GPU count; match the MJLab configuration}"
export HOLOMOTION_RUN_ID="${HOLOMOTION_RUN_ID:-mjlab-$(date -u +%Y%m%dT%H%M%S)-$$}"
exec "${PYTHON:-python}" -m torch.distributed.run --standalone   --nproc_per_node="$GPUS" --module holomotion.src.training.train_ppo_mjlab "$@"
