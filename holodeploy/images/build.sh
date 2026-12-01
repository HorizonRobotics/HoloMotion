#!/usr/bin/env bash
# images/build.sh <thor|orin|orin-jp5|x86> [dev|release]   -- build args come from manifest.json
set -euo pipefail
T="${1:?target}"; M="${2:-dev}"
if [[ "$T" == thor ]]; then
  echo 'Thor image deployment was removed; use orin-jp5 or x86' >&2; exit 2
fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ "$T" == orin-jp5 || "$T" == orin-jp5-teleop ]]; then
  [[ "$M" == dev || "$M" == release ]] || { echo "mode must be dev|release" >&2; exit 2; }
  read -r BASE PLAT TAG STAGE < <(python3 - "$ROOT/images/manifest.json" "$M" "$T" <<'JSON'
import json,sys
t=json.load(open(sys.argv[1]))["targets"][sys.argv[3]]
print(t["base_image"],t["platform"],t["tags"][sys.argv[2]],t["docker_stage"])
JSON
)
  args=()
  [[ -z "${HOLODEPLOY_BUILDX_BUILDER:-}" ]] || args+=(--builder "$HOLODEPLOY_BUILDX_BUILDER")
  if [[ -n "${HOLODEPLOY_IMAGE_TAR:-}" ]]; then
    args+=(--output "type=docker,dest=$HOLODEPLOY_IMAGE_TAR")
  else
    args+=(--load)
  fi
  if [[ "$T" == orin-jp5-teleop ]]; then
    [[ -f "$ROOT/.tools/jp5-teleop-vendor/source-image.txt" ]] || { echo "run ops/build/orin_jp5_teleop_prepare.sh first" >&2; exit 2; }
    args+=(--build-context "jp5_vendor=$ROOT/.tools/jp5-teleop-vendor")
  fi
  exec docker buildx build "${args[@]}" --progress plain --platform "$PLAT" \
    --build-arg JP5_BASE_IMAGE="$BASE" --target "$STAGE" -f "$ROOT/images/Dockerfile" -t "$TAG" "$ROOT"
fi
read -r BASE PLAT ORT IDX TAG < <(python3 - "$ROOT/images/manifest.json" "$T" "$M" <<'PY'
import json,sys
t=json.load(open(sys.argv[1]))["targets"][sys.argv[2]]
print(t["base_image"], t["platform"], t["ort_pip"], t["extra_pip_index"] or "-", t["tags"][sys.argv[3]])
PY
)
[[ "$IDX" == "-" ]] && IDX=""
docker build -f "$ROOT/images/Dockerfile" --target "$M" --platform "$PLAT" \
  --build-arg BASE_IMAGE="$BASE" --build-arg ORT_PIP="$ORT" --build-arg EXTRA_PIP_INDEX="$IDX" \
  -t "$TAG" "$ROOT"
echo "built $TAG"
