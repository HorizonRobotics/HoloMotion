#!/usr/bin/env bash
# Run ONLY the non-actuating JP5 validation commands. No body/real/confirm-real entry.
set -euo pipefail
ACTION="${1:-self-check}"
if [[ "$ACTION" == compare ]]; then
  echo 'v2 TensorRT golden comparison is not implemented; refusing the legacy v1.4.1 checker' >&2
  exit 2
fi
case "$ACTION" in self-check|model-check|profile-info|preflight|shadow) ;; *) echo "unsupported validation command: $ACTION" >&2; exit 2;; esac
BASE="$HOME/ws/holodeploy"
IMAGE="${HOLODEPLOY_JP5_IMAGE:-${HOLODEPLOY_JP5_TELEOP_IMAGE:-holodeploy:orin-jp5-teleop}}"
ROOT="$(readlink -f "$BASE/current")"
[[ "$ROOT" == "$BASE/payloads/"* && -f "$ROOT/.payload-sha256" ]] || { echo "missing content-addressed payload" >&2; exit 2; }
if [[ "$ACTION" == preflight || "$ACTION" == shadow ]]; then
  [[ ! -f "$BASE/site/robot.env" ]] || source "$BASE/site/robot.env"
  UNITREE_NIC="$(python3 "$ROOT/ops/runtime/orin_jp5_robot_nic.py")"
fi
mkdir -p "$BASE"/{data,trt,cache,home,tmp,logs,state,gpu-libs}
# Curate GPU libraries: never put the host's older libc/libstdc++ on Jammy's loader path.
shopt -s nullglob
for f in /usr/lib/aarch64-linux-gnu/lib{nvinfer,nvonnxparser,nvparsers,cudnn,cublas,cudart,curand,cusolver,cusparse,nvrtc}*.so*; do
  ln -sfn "/host_gpu/$(basename "$f")" "$BASE/gpu-libs/$(basename "$f")"
done
devices=(--device /dev/nvmap --device /dev/nvhost-ctrl)
for f in /dev/nvhost*gpu* /dev/nvidia* /dev/nvgpu/igpu0/*; do devices+=(--device "$f"); done
exec docker run --rm --name "holodeploy-jp5-$ACTION" --runtime runc \
    --network host --pid host --ipc host --read-only --cap-drop ALL \
    --user "${HOLODEPLOY_JP5_UID:-$(id -u):$(id -g)}" --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group debug | cut -d: -f3)" "${devices[@]}" \
    -v "$BASE:/holodeploy" -v "$ROOT:/workspace:ro" -v "$BASE/models:/models:ro" \
    -v "$BASE/tmp:/tmp" -v "$BASE/gpu-libs:/opt/host-gpu:ro" \
    -v /usr/lib/aarch64-linux-gnu:/host_gpu:ro \
    -v /usr/lib/aarch64-linux-gnu/tegra:/host-tegra:ro \
    -v /usr/local/cuda-11.4:/host-cuda:ro \
    -w /workspace --entrypoint /bin/bash \
    -e HOME=/holodeploy/home -e XDG_CACHE_HOME=/holodeploy/cache -e PYTHONDONTWRITEBYTECODE=1 \
    -e HOLODEPLOY_ROOT=/workspace -e HOLODEPLOY_DATA=/holodeploy/data \
    -e HOLODEPLOY_TRT_CACHE=/holodeploy/trt -e HOLODEPLOY_TRT_BACKEND=native \
    -e HOLODEPLOY_GUARD_SOCKET=/holodeploy/state/guard.sock -e UNITREE_NIC="${UNITREE_NIC:-enP2p1s0}" \
    -e HOLODEPLOY_RT_PRIORITY=0 -e HOLODEPLOY_GUARD_RT_PRIORITY=0 -e HOLODEPLOY_WRITER_RT_PRIORITY=0 \
    -e HOLOMOTION_PROVIDERS=tensorrt -e HOLOMOTION_CLIP=/holodeploy/data/holomotion_clips/stand.npz \
    -e HOLOMOTION_V2_MODEL="${HOLOMOTION_V2_MODEL:-/models/model_10500.onnx}" -e HOLOMOTION_V2_SHA256 \
    -e HOLOMOTION_V21_MODEL="${HOLOMOTION_V21_MODEL:-/models/holomotion_v21/flow5.onnx}" -e HOLOMOTION_V21_SHA256 \
    -e HOLOMOTION_V21_EXTERNAL_DATA -e HOLOMOTION_V21_EXTERNAL_DATA_SHA256 \
    -e HOLODEPLOY_SHADOW_PROFILE -e HOLODEPLOY_CONTROLLER_CONFIG \
    -e LD_LIBRARY_PATH=/workspace/lib/aarch64:/opt/host-gpu:/host-tegra:/host-cuda/lib64 \
    -e HOLODEPLOY_JP5_PYTHON="${HOLODEPLOY_JP5_PYTHON:-/opt/venv/bin/python}" \
    -e HOLODEPLOY_SHADOW_SECONDS="${HOLODEPLOY_SHADOW_SECONDS:-60}" \
    "$IMAGE" /workspace/ops/runtime/orin_jp5_checks.sh "$ACTION"
