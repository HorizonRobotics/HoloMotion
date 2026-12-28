#!/usr/bin/env bash
# Orin JP5 all-local session. `run`/`record` require interactive operator authorization.
set -euo pipefail
ACTION="${1:-prepare}"
case "$ACTION" in prepare|run|record|start|status|stop|policy-check|retarget-check|retarget-bench|retarget-compare) ;; *) echo "unsupported body-only session action: $ACTION" >&2; exit 2;; esac
if [[ "$ACTION" == start ]]; then
  echo 'make start is a compatibility alias for make run'
  ACTION=run
fi
BASE="$HOME/ws/holodeploy"
ROBOT_ENV="$BASE/site/robot.env"  # this robot's config; site/session.env is its old name
if [[ ! -f "$ROBOT_ENV" && -f "$BASE/site/session.env" ]]; then
  echo "site/session.env is the old name of site/robot.env; please rename it" >&2
  ROBOT_ENV="$BASE/site/session.env"
fi
ROOT="$(readlink -f "$BASE/current")"
[[ "$ROOT" == "$BASE/payloads/"* && -f "$ROOT/.payload-sha256" ]] || { echo "missing payload" >&2; exit 2; }
session_brain() {
  local b="${HOLODEPLOY_BRAIN:-$( [[ ! -f "$ROBOT_ENV" ]] || source "$ROBOT_ENV" >/dev/null 2>&1; echo "${HOLODEPLOY_BRAIN:-}")}"
  b="${b,,}"
  [[ -z "$b" || "$b" =~ ^[a-z0-9_]+$ ]] || { echo "HOLODEPLOY_BRAIN=$b: invalid name" >&2; exit 2; }
  echo "$b"
}
BRAIN="$(session_brain)"
if [[ -n "$BRAIN" && "$ACTION" != stop && "$ACTION" != status ]]; then
  echo 'Brain/calibration/MCAP replay services were removed; use body VR or a clip profile' >&2; exit 2
fi
# Replay mode (make run EPISODE=...): the session container sees the deployment base as /holodeploy, so the
# episode must lie under it; relative paths are taken from the current directory, else from the base.
if [[ -n "${HOLODEPLOY_REPLAY_EPISODE:-}" && "$ACTION" != stop && "$ACTION" != status ]]; then
  ep="$HOLODEPLOY_REPLAY_EPISODE"
  [[ "$ep" == /* || -e "$ep" ]] || ep="$BASE/$ep"
  ep="$(realpath -e -- "$ep" 2>/dev/null)" ||
    { echo "EPISODE=$HOLODEPLOY_REPLAY_EPISODE: no such file" >&2; exit 2; }
  base_real="$(realpath -e -- "$BASE")"
  [[ -f "$ep" && "$ep" == "$base_real/"* ]] ||
    { echo "EPISODE=$HOLODEPLOY_REPLAY_EPISODE: must be a file under $BASE (data/collect/...)" >&2; exit 2; }
  export HOLODEPLOY_REPLAY_EPISODE="/holodeploy/${ep#"$base_real/"}"
fi
if [[ "$ACTION" == stop ]]; then
  # Never stop another image/container, and never use a broad process-name kill.
  rc=0
  if [[ "$(docker inspect -f '{{index .Config.Labels "holodeploy.owner"}}' holodeploy-jp5-session 2>/dev/null)" == orin-jp5 ]]; then
    docker exec holodeploy-jp5-session bash /workspace/ops/runtime/holodeploy_runtime.sh stop-owned || rc=$?
  else
    echo "no owned session"
  fi
  exit "$rc"
fi
if [[ "$ACTION" == status ]]; then
  echo "holodeploy version=$(cat "$ROOT/VERSION" 2>/dev/null || true) payload=$(cut -c1-12 "$ROOT/.payload-sha256")"
  if [[ "$(docker inspect -f '{{index .Config.Labels "holodeploy.owner"}}' holodeploy-jp5-session 2>/dev/null)" == orin-jp5 ]]; then
    exec docker exec holodeploy-jp5-session bash /workspace/ops/runtime/holodeploy_runtime.sh status
  fi
  echo "No JP5 session running. Robot configuration: $ROBOT_ENV"
  exit 0
fi
if [[ ( "$ACTION" == run || "$ACTION" == record ) && (! -t 0 || ! -t 1) ]]; then
  echo "this action requires the operator's interactive terminal; no services started" >&2; exit 4
fi
if docker inspect -f '{{.State.Running}}' holodeploy-jp5-session 2>/dev/null | grep -qx true; then
  echo "session already running; use status (site/config probes must not rewrite a live session)" >&2; exit 7
fi
mkdir -p "$BASE"/{site,data,trt,cache,home,tmp,logs,state,gpu-libs,gst-plugins}
exec 9>"$BASE/session.lock"
flock -n 9 || { echo "another session/probe owns the task lock" >&2; exit 7; }
[[ ! -f "$ROBOT_ENV" ]] || source "$ROBOT_ENV"
[[ -n "${HD_GIT_REV:-}" || ! -s "$ROOT/VERSION" ]] || export HD_GIT_REV="$(<"$ROOT/VERSION")"
if [[ "${POLICY:-holomotion}" != holomotion ]]; then
  echo 'This deployment supports only POLICY=holomotion v2' >&2; exit 2
fi
IMAGE="${HOLODEPLOY_JP5_TELEOP_IMAGE:-holodeploy:orin-jp5-teleop}"
if [[ "$ACTION" == prepare || "$ACTION" == run || "$ACTION" == record || "$ACTION" == policy-check ]]; then
  # Jetson interface enumeration may change across boots. Resolve the known PC2
  # control address, never a Wi-Fi/default-route fallback or a system setting.
  UNITREE_NIC="$(python3 "$ROOT/ops/runtime/orin_jp5_robot_nic.py")"
  echo "Orin G1 control interface: $UNITREE_NIC"
fi
# Unitree OsHelper calls getpwuid(), independently of the HOME environment.
# Task-owned overlays preserve the image accounts and support the operator UID.
python3 "$ROOT/ops/runtime/orin_jp5_container_identity.py" --base "$BASE" --image "$IMAGE"
shopt -s nullglob
for f in /usr/lib/aarch64-linux-gnu/lib{nvinfer,nvonnxparser,nvparsers,cudnn,cublas,cudart,curand,cusolver,cusparse,nvrtc}*.so*; do
  ln -sfn "/host_gpu/$(basename "$f")" "$BASE/gpu-libs/$(basename "$f")"
done
devices=(--device /dev/nvmap --device /dev/nvhost-ctrl)
for f in /dev/nvhost*gpu* /dev/nvidia* /dev/nvgpu/igpu0/*; do
  [[ ! -e "$f" ]] || devices+=(--device "$f")
done
# NVIDIA replaces the JP5 GStreamer core. Keep app/base/video/allocators and
# plugins on the SAME host 1.16 ABI; never mix Jammy 1.20 GstBase with that core.
for f in /usr/lib/aarch64-linux-gnu/libgst{app,base,video,allocators,tag}-1.0.so* /usr/lib/aarch64-linux-gnu/libEGL.so* /usr/lib/aarch64-linux-gnu/libGLdispatch.so*; do
  ln -sfn "/host_gpu/$(basename "$f")" "$BASE/gpu-libs/$(basename "$f")"
done
for f in libgstnvvideo4linux2.so libgstnvvidconv.so libgstapp.so libgstcoreelements.so; do
  ln -sfn "/host-gst/$f" "$BASE/gst-plugins/$f"
done
mounts=(-v "$BASE/site/container-identity/passwd:/etc/passwd:ro"
        -v "$BASE/site/container-identity/group:/etc/group:ro"
        -v /usr/lib/aarch64-linux-gnu/gstreamer-1.0:/host-gst:ro
        -v /usr/lib/aarch64-linux-gnu/tegra-egl:/host-egl:ro
        -v /usr/lib/aarch64-linux-gnu/tegra:/usr/lib/aarch64-linux-gnu/tegra:ro
        -v /usr/lib/aarch64-linux-gnu/libv4l/plugins/nv:/usr/lib/aarch64-linux-gnu/libv4l/plugins/nv:ro)
for d in /dev/v4l /dev/serial /run/dbus /run/systemd/system; do [[ ! -d "$d" ]] || mounts+=(-v "$d:$d:ro"); done
envs=()
while IFS= read -r k; do
  case "$k" in HD_*|HOLODEPLOY_*|HOLOMOTION_*|OPERATOR_*|SUPERMIMIC_*) envs+=(-e "$k");;
    *) ;; esac
done < <(compgen -e)
tty=(); name="holodeploy-jp5-$ACTION-$$"
if [[ "$ACTION" == run || "$ACTION" == record ]]; then tty=(-it); fi
if [[ "$ACTION" == run || "$ACTION" == record ]]; then name=holodeploy-jp5-session; fi
exec docker run --rm "${tty[@]}" --name "$name" --label holodeploy.owner=orin-jp5 \
  --runtime runc --network host --pid host --ipc host --read-only --cap-drop ALL \
  --user "$(id -u):$(id -g)" --group-add video --group-add dialout --group-add "$(getent group debug | cut -d: -f3)" \
  "${devices[@]}" "${mounts[@]}" "${envs[@]}" \
  -v "$BASE:/holodeploy" -v "$ROOT:/workspace:ro" -v "$BASE/models:/models:ro" \
  -v "$BASE/tmp:/tmp" -v "$BASE/gpu-libs:/opt/host-gpu:ro" \
  -v /usr/lib/aarch64-linux-gnu:/host_gpu:ro -v /usr/lib/aarch64-linux-gnu/tegra:/host-tegra:ro \
  -v /usr/local/cuda-11.4:/host-cuda:ro -w /workspace \
  -e HOME=/holodeploy/home -e XDG_CACHE_HOME=/holodeploy/cache -e PYTHONDONTWRITEBYTECODE=1 \
  -e __EGL_VENDOR_LIBRARY_FILENAMES=/host-egl/nvidia.json -e GST_PLUGIN_PATH=/holodeploy/gst-plugins -e GST_PLUGIN_SYSTEM_PATH= -e GST_REGISTRY_FORK=no -e GST_REGISTRY="/holodeploy/cache/gst-${ROOT##*/}.registry" \
  -e PYTHONPATH=/workspace/python:/workspace -e MODE="${MODE:-run}" -e HOLODEPLOY_ROOT=/workspace -e HOLODEPLOY_DATA=/holodeploy/data -e HOLODEPLOY_TRT_CACHE=/holodeploy/trt \
  -e HOLODEPLOY_STATE_DIR=/holodeploy/state -e HOLODEPLOY_LOG_DIR=/holodeploy/logs \
  -e HOLODEPLOY_GUARD_SOCKET=/holodeploy/state/guard.sock -e HOLODEPLOY_TRT_BACKEND=native \
  -e HOLODEPLOY_RT_PRIORITY=0 -e HOLODEPLOY_GUARD_RT_PRIORITY=0 -e HOLODEPLOY_WRITER_RT_PRIORITY=0 \
  -e HOLOMOTION_PROVIDERS=tensorrt -e UNITREE_NIC="${UNITREE_NIC:-eth0}" \
  -e HOLODEPLOY_RETARGET_IMPL="${HOLODEPLOY_RETARGET_IMPL:-rust}" \
  -e HOLODEPLOY_RETARGET_BIN=/workspace/bin/holodeploy-retarget-rs \
  -e HOLODEPLOY_RETARGET_PY=/opt/venv/bin/python \
  -e HOLODEPLOY_RETARGET_ENV_FILE=/workspace/ops/runtime/orin_jp5_retarget.env \
  -e HOLOMOTION_V2_MODEL="${HOLOMOTION_V2_MODEL:-/models/model_10500.onnx}" \
  -e HOLOMOTION_V21_MODEL="${HOLOMOTION_V21_MODEL:-/models/holomotion_v21/flow5.onnx}" \
  -e HOLODEPLOY_JOYSTICK_MODEL="${HOLODEPLOY_JOYSTICK_MODEL:-/models/supermimic_final/transformer/policy.onnx}" \
  -e HOLODEPLOY_JOYSTICK_MANIFEST="${HOLODEPLOY_JOYSTICK_MANIFEST:-/models/supermimic_final/transformer/manifest.json}" \
  -e LD_LIBRARY_PATH=/workspace/lib/aarch64:/opt/host-gpu:/host-tegra:/host-cuda/lib64:/host-egl \
  --entrypoint /opt/venv/bin/python "$IMAGE" ops/orin_jp5_session.py "$ACTION"
