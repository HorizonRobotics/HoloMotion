#!/usr/bin/env bash
# Workstation-only. Read a pinned existing robot image, export the arm64 FFmpeg sysroot.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
HOST="${1:?unitree@ORIN_IP}"
SOURCE="${HOLODEPLOY_JP5_WARP_SOURCE:-sha256:f964c287efe595898444276f04c7ea2d42dc7c635e0cac8a95f1b68175d804d0}"
[[ "$SOURCE" =~ ^sha256:[0-9a-f]{64}$ ]] || { echo "expected pinned source image SHA256" >&2; exit 2; }
VENDOR="$ROOT/.tools/jp5-teleop-vendor"
mkdir -p "$VENDOR" "$ROOT/.tools/logs"
if [[ ! -f "$VENDOR/source-image.txt" ]] || [[ "$(<"$VENDOR/source-image.txt")" != "$SOURCE" ]]; then
  # Refuse stale mixed vendor trees. Operator can choose a new empty vendor directory.
  [[ ! -e "$VENDOR/root" ]] || { echo "vendor source differs; preserve it and use a clean worktree" >&2; exit 2; }
  ssh -o BatchMode=yes "$HOST" "docker image inspect $SOURCE --format '{{.Id}}'" > "$VENDOR/source-image.txt"
  ssh -o BatchMode=yes "$HOST" "docker run --rm --runtime runc --network none --read-only --cap-drop ALL --entrypoint /bin/bash $SOURCE -lc 'set -euo pipefail; cd /; tar -cf - root/miniconda3/envs/holomotion_deploy/lib/python3.10/site-packages/warp root/miniconda3/envs/holomotion_deploy/lib/python3.10/site-packages/warp_lang-1.12.0.dist-info usr/local/cuda-12.2/compat opt/holomotion/holoretarget'" | tar -xf - -C "$VENDOR"
fi
(cd "$VENDOR" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > .tools/jp5-teleop-vendor.sha256
args=()
[[ -z "${HOLODEPLOY_BUILDX_BUILDER:-}" ]] || args+=(--builder "$HOLODEPLOY_BUILDX_BUILDER")
docker buildx build "${args[@]}" --progress plain --platform linux/arm64 \
  --build-context "jp5_vendor=$VENDOR" --target orin-jp5-video-sysroot \
  --output "type=local,dest=$ROOT/.tools/jp5-video-root" -f images/Dockerfile .
