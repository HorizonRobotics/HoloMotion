#!/usr/bin/env bash
set -euo pipefail
# Model/clip files and machine configuration stay outside the source tree.
BASE="${HOLODEPLOY_BASE:-$HOME/ws/holodeploy}"
ROOT="${HOLODEPLOY_RELEASE_ROOT:-$(readlink -f "$BASE/current")}"
MODEL_SUBDIR="${HOLODEPLOY_CLIP_MODEL_SUBDIR:-supermimic_heft}"
DATA_SUBDIR="${HOLODEPLOY_CLIP_DATA_SUBDIR:-data/clip_tests}"
HEFT_CLIP="${HOLODEPLOY_HEFT_CLIP_NAME:-clip_heft.npz}"
RAW_CLIP="${HOLODEPLOY_RAW_CLIP_NAME:-clip.npz}"
CLIP_SHA256="${SUPERMIMIC_CLIP_SHA256:-}"
MODEL="${1:?hist8|hist64|v2|v21}"; ACTION="${2:-model-check}"
case "$MODEL" in hist8|hist64|v2|v21) ;; *) exit 2;; esac
case "$ACTION" in model-check|walk-check|preflight|preflight-static|prepare-control|profile-info|config|replay|guard|run) ;; *) exit 2;; esac
PROFILE=configs/profiles/real_g1_supermimic_heft_clip.yaml
if [[ "$MODEL" == v2 ]]; then PROFILE=configs/profiles/real_g1_holomotion_v2_clip.yaml; fi
if [[ "$MODEL" == v21 ]]; then PROFILE=configs/profiles/real_g1_holomotion_v21_clip.yaml; fi
[[ -d "$ROOT/configs" && -x "$ROOT/bin/holodeploy-rs" ]] || { echo "missing deployed runtime: $ROOT" >&2; exit 2; }
IMAGE="${HOLODEPLOY_JP5_IMAGE:-holodeploy:orin-jp5-release}"
python3 "$ROOT/ops/runtime/orin_jp5_container_identity.py" --base "$BASE" --image "$IMAGE"
BINARY=holodeploy-rs
ARGS=("$ACTION" "$PROFILE")
if [[ "$ACTION" == preflight-static ]]; then ARGS=(preflight "$PROFILE" --skip-dds); fi
if [[ "$ACTION" == prepare-control ]]; then
  "$0" "$MODEL" preflight-static
  "$ROOT/ops/scripts/authorize.sh" "release built-in motion control for $MODEL; gantry support required"
  BINARY=holodeploy-guard
  ARGS=(prepare-control "$PROFILE" --confirm-real)
fi
if [[ "$ACTION" == replay ]]; then
  [[ "$MODEL" != v2 && "$MODEL" != v21 ]] || { echo 'HEFT replay supports hist8 and hist64' >&2; exit 2; }
  SHA="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_sha256"])' "$BASE/models/$MODEL_SUBDIR/$MODEL/manifest.json")"
  BINARY=heft_trt_replay
  ARGS=("/models/$MODEL_SUBDIR/$MODEL/policy.onnx" "$SHA" "/holodeploy/$DATA_SUBDIR/${MODEL}_trt_fixture.npz")
fi
if [[ "$ACTION" == guard || "$ACTION" == run ]]; then
  # Local clips, DDS state age and guard IPC share host monotonic time.
  # A UTC offset affects recording labels, not playback or writer watchdogs.
  if [[ "$ACTION" == guard ]]; then "$0" "$MODEL" preflight; fi
  "$ROOT/ops/scripts/authorize.sh" "$MODEL $ACTION on G1 with the configured offline clip"
  if [[ "$ACTION" == guard ]]; then BINARY=holodeploy-guard; fi
  ARGS=(run "$PROFILE" --confirm-real)
fi
mkdir -p "$BASE"/{data,trt,cache,home,tmp,logs,state,gpu-libs}
shopt -s nullglob
for f in /usr/lib/aarch64-linux-gnu/lib{nvinfer,nvonnxparser,nvparsers,cudnn,cublas,cudart,curand,cusolver,cusparse,nvrtc}*.so*; do ln -sfn "/host_gpu/$(basename "$f")" "$BASE/gpu-libs/$(basename "$f")"; done
devices=(--device /dev/nvmap --device /dev/nvhost-ctrl)
for f in /dev/nvhost*gpu* /dev/nvidia* /dev/nvgpu/igpu0/*; do devices+=(--device "$f"); done
if [[ "$ACTION" == model-check ]]; then ARGS=(model-check "$PROFILE" --robot robots/unitree_g1.yaml --print-sha); fi
tty_flags=(); [[ -t 0 && -t 1 ]] && tty_flags=(-it)
exec docker run --rm "${tty_flags[@]}" --name "holodeploy-clip-$MODEL-$ACTION" --runtime runc \
 --network host --ipc host --read-only --cap-drop ALL \
 --user "$(id -u):$(id -g)" --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group debug | cut -d: -f3)" "${devices[@]}" \
 -v "$BASE:/holodeploy" -v "$ROOT:/workspace:ro" -v "$BASE/models:/models:ro" \
 -v "$BASE/site/container-identity/passwd:/etc/passwd:ro" \
 -v "$BASE/site/container-identity/group:/etc/group:ro" \
 -v "$BASE/tmp:/tmp" -v "$BASE/gpu-libs:/opt/host-gpu:ro" -v /usr/lib/aarch64-linux-gnu:/host_gpu:ro \
 -v /usr/lib/aarch64-linux-gnu/tegra:/host-tegra:ro -v /usr/local/cuda-11.4:/host-cuda:ro \
 -w /workspace --entrypoint "/workspace/bin/$BINARY" \
 -e HOME=/holodeploy/home -e XDG_CACHE_HOME=/holodeploy/cache -e PYTHONDONTWRITEBYTECODE=1 \
 -e HOLODEPLOY_ROOT=/workspace -e HOLODEPLOY_DATA="/holodeploy/$DATA_SUBDIR/$MODEL" \
 -e HOLODEPLOY_TRT_CACHE=/holodeploy/trt -e HOLODEPLOY_TRT_BACKEND=native \
 -e HOLODEPLOY_GUARD_SOCKET="${HOLODEPLOY_GUARD_SOCKET:-/holodeploy/state/guard-clip.sock}" -e UNITREE_NIC="${UNITREE_NIC:-eth0}" \
 -e HOLOMOTION_PROVIDERS=tensorrt \
 -e HOLODEPLOY_JOYSTICK_MODEL=/models/supermimic_final/transformer/policy.onnx \
 -e HOLODEPLOY_JOYSTICK_MANIFEST=/models/supermimic_final/transformer/manifest.json \
 -e HOLOMOTION_CLIP="/holodeploy/$DATA_SUBDIR/$RAW_CLIP" \
 -e HOLOMOTION_V2_MODEL=/models/model_10500.onnx \
 -e HOLOMOTION_V21_MODEL="${HOLOMOTION_V21_MODEL:-/models/holomotion_v21/flow5.onnx}" \
 -e HOLOMOTION_V21_SHA256="${HOLOMOTION_V21_SHA256:-}" \
 -e HOLOMOTION_V21_EXTERNAL_DATA="${HOLOMOTION_V21_EXTERNAL_DATA:-}" \
 -e HOLOMOTION_V21_EXTERNAL_DATA_SHA256="${HOLOMOTION_V21_EXTERNAL_DATA_SHA256:-}" \
 -e HOLOMOTION_V21_COMMAND_MODE="${HOLOMOTION_V21_COMMAND_MODE:-WholeBody-14}" \
 -e SUPERMIMIC_HEFT_MODEL="/models/$MODEL_SUBDIR/$MODEL/policy.onnx" \
 -e SUPERMIMIC_HEFT_MANIFEST="/models/$MODEL_SUBDIR/$MODEL/manifest.json" \
 -e SUPERMIMIC_CLIP="/holodeploy/$DATA_SUBDIR/$HEFT_CLIP" \
 -e SUPERMIMIC_CLIP_SHA256="$CLIP_SHA256" \
 -e LD_LIBRARY_PATH=/workspace/lib/aarch64:/opt/host-gpu:/host-tegra:/host-cuda/lib64 \
 "$IMAGE" "${ARGS[@]}"
