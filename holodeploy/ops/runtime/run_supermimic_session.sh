#!/usr/bin/env bash
set -euo pipefail
usage() {
  cat <<'HELP'
独立多模型会话，不替换 run_supermimic.sh。
  ./run_supermimic_session.sh check [transformer mlp ...]  无驱动检查
  ./run_supermimic_session.sh run   [transformer mlp ...]  真机程序，需输入 START
  ./run_supermimic_session.sh menu                       另一终端选择模型
  ./run_supermimic_session.sh status                     查看模式与选择结果
默认预加载 transformer mlp；可选 dr_mlp dr_trans amp_mlp amp_trans。
默认 clip=arm_wave.npz（已验证基准）；舞蹈需单独验证后再配置。
start 起身，R1 摇杆，A 播放；正常播完自动回摇杆，松杆后才能走。
B 回 HOLD，L1 阻尼，select / L2+R2 急停。菜单退出不停止机器人。
HELP
}
ACTION="${1:-help}"
[[ $# == 0 ]] || shift
case "$ACTION" in
  help|-h|--help) usage; exit 0 ;;
  run|check|menu|status) ;;
  *) usage >&2; exit 2 ;;
esac
BASE="${HOLODEPLOY_BASE:-$HOME/ws/holodeploy}"
IMAGE="${HOLODEPLOY_JP5_IMAGE:-holodeploy:orin-jp5-release}"
ROOT="$(readlink -f "$BASE/current")"
[[ "$ROOT" == "$BASE/payloads/"* && -f "$ROOT/.payload-sha256" ]] || { echo "missing payload" >&2; exit 2; }
HELPER="$ROOT/ops/runtime/supermimic_session.py"
PROFILE=configs/profiles/real_g1_supermimic_session.yaml
[[ -f "$HELPER" && -f "$ROOT/$PROFILE" ]] || { echo "deploy the new session runtime payload first" >&2; exit 2; }
SOCKET="$BASE/state/supermimic-session.sock"
if [[ "$ACTION" == menu || "$ACTION" == status ]]; then
  [[ $# == 0 ]] || { usage >&2; exit 2; }
  exec python3 "$HELPER" "$ACTION" --socket "$SOCKET"
fi
[[ ! -f "$BASE/site/robot.env" ]] || source "$BASE/site/robot.env"
if [[ "$ACTION" == run && ! -t 0 ]]; then
  echo "run requires an interactive terminal and START authorization" >&2
  exit 2
fi
POLICIES=("$@")
[[ ${#POLICIES[@]} != 0 ]] || POLICIES=(transformer mlp)
mkdir -p "$BASE"/{data,trt,cache,home,tmp,logs,state,gpu-libs}
exec 8>"$BASE/state/supermimic-session.launch.lock"
flock -n 8 || { echo "another session/check is running" >&2; exit 2; }
ACTIVE="$(docker ps --format '{{.Names}}')"
if [[ "$ACTIVE" == *holodeploy* ]]; then
  echo "stop existing holodeploy containers safely before preloading models: $ACTIVE" >&2
  exit 2
fi
for LOCK in "$BASE/state/body.lock" "$BASE/home/ws/holodeploy/state/body.lock" "$BASE/home/.local/state/holodeploy/runtime/body.lock"; do
  if [[ -f "$LOCK" ]] && ! flock -n "$LOCK" true; then
    echo "body still running: $LOCK; stop it safely first" >&2
    exit 2
  fi
done
[[ ! -e "$SOCKET" ]] || { echo "menu socket exists: $SOCKET; verify the old session has stopped before removing it" >&2; exit 2; }
mkdir -p "$BASE/state/supermimic-session"
CATALOG="$(mktemp "$BASE/state/supermimic-session/catalog.XXXXXX.json")"
python3 "$HELPER" catalog --models "$BASE/models" --output "$CATALOG" \
  --clip "${SUPERMIMIC_SESSION_CLIP:-arm_wave.npz}" "${POLICIES[@]}"
UNITREE_NIC="$(python3 "$ROOT/ops/runtime/orin_jp5_robot_nic.py")"
echo "session=$ACTION policies=${POLICIES[*]} initial=${POLICIES[0]} nic=$UNITREE_NIC catalog=$CATALOG"
python3 "$ROOT/ops/runtime/orin_jp5_container_identity.py" --base "$BASE" --image "$IMAGE"
shopt -s nullglob
for LIB in /usr/lib/aarch64-linux-gnu/lib{nvinfer,nvonnxparser,nvparsers,cudnn,cublas,cudart,curand,cusolver,cusparse,nvrtc}*.so*; do
  ln -sfn "/host_gpu/$(basename "$LIB")" "$BASE/gpu-libs/$(basename "$LIB")"
done
DEVICES=(--device /dev/nvmap --device /dev/nvhost-ctrl)
for DEVICE in /dev/nvhost*gpu* /dev/nvidia* /dev/nvgpu/igpu0/*; do [[ ! -e "$DEVICE" ]] || DEVICES+=(--device "$DEVICE"); done
TTY=()
if [[ "$ACTION" == run ]]; then
  "$ROOT/ops/scripts/authorize.sh" "start a real SuperMimic multi-model session"
  TTY=(-it)
fi
exec docker run --rm "${TTY[@]}" --name holodeploy-sm-session --runtime runc --network host --pid host --ipc host --read-only --cap-drop ALL \
  --user "$(id -u):$(id -g)" --group-add video --group-add dialout --group-add "$(getent group debug | cut -d: -f3)" \
  "${DEVICES[@]}" \
  -v "$BASE:/holodeploy" -v "$ROOT:/workspace:ro" -v "$BASE/models:/models:ro" \
  -v "$BASE/site/container-identity/passwd:/etc/passwd:ro" -v "$BASE/site/container-identity/group:/etc/group:ro" \
  -v "$BASE/tmp:/tmp" -v "$BASE/gpu-libs:/opt/host-gpu:ro" \
  -v /usr/lib/aarch64-linux-gnu:/host_gpu:ro -v /usr/lib/aarch64-linux-gnu/tegra:/host-tegra:ro \
  -v /usr/local/cuda-11.4:/host-cuda:ro -w /workspace \
  -e HOME=/holodeploy/home -e XDG_CACHE_HOME=/holodeploy/cache -e PYTHONDONTWRITEBYTECODE=1 \
  -e HOLODEPLOY_ROOT=/workspace -e HOLODEPLOY_DATA=/holodeploy/data \
  -e HOLODEPLOY_STATE_DIR=/holodeploy/state -e HOLODEPLOY_LOG_DIR=/holodeploy/logs \
  -e HOLODEPLOY_TRT_CACHE=/holodeploy/trt -e HOLODEPLOY_TRT_BACKEND=native \
  -e HOLODEPLOY_GUARD_SOCKET=/holodeploy/state/guard.sock -e UNITREE_NIC="$UNITREE_NIC" \
  -e HOLODEPLOY_RT_PRIORITY=0 -e HOLODEPLOY_GUARD_RT_PRIORITY=0 -e HOLODEPLOY_WRITER_RT_PRIORITY=0 \
  -e HOLOMOTION_PROVIDERS=tensorrt \
  -e HOLODEPLOY_JOYSTICK_MODEL="${HOLODEPLOY_JOYSTICK_MODEL:-/models/supermimic_final/transformer/policy.onnx}" \
  -e HOLODEPLOY_JOYSTICK_MANIFEST="${HOLODEPLOY_JOYSTICK_MANIFEST:-/models/supermimic_final/transformer/manifest.json}" \
  -e HOLODEPLOY_BODY_PROFILE="$PROFILE" \
  -e SUPERMIMIC_SESSION_CATALOG="/holodeploy/state/supermimic-session/$(basename "$CATALOG")" \
  -e SUPERMIMIC_SESSION_INITIAL="${POLICIES[0]}" \
  -e SUPERMIMIC_SESSION_SOCKET=/holodeploy/state/supermimic-session.sock \
  -e LD_LIBRARY_PATH=/workspace/lib/aarch64:/opt/host-gpu:/host-tegra:/host-cuda/lib64 \
  --entrypoint /bin/bash "$IMAGE" -lc '
    set -euo pipefail
    action="$1"; shift
    if [[ "$action" == check ]]; then
      holodeploy-rs preflight "$HOLODEPLOY_BODY_PROFILE"
      for policy in "$@"; do
        export SUPERMIMIC_SESSION_INITIAL="$policy"
        holodeploy-rs model-check "$HOLODEPLOY_BODY_PROFILE"
      done
    else
      export UNITREE_V14_ALLOW_START=true UNITREE_V14_DRY_RUN=false
      exec /workspace/ops/runtime/holodeploy_runtime.sh body
    fi
  ' session "$ACTION" "${POLICIES[@]}"
