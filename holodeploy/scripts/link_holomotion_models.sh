#!/usr/bin/env bash
# Link HoloMotion motion-tracking weights into models/ (not committed).
#   HOLOMOTION_V141_DIR               release dir containing exported/model_16200.onnx
#   HOLOMOTION_V141_BACKPACK_MODEL    backpack checkpoint model_22000.onnx (1.6 GB)
#   HOLOMOTION_V2_MODEL               v2.0 link-policy model_10500.onnx (defaults to the repo-root models/)
#   HOLOMOTION_V21_MODEL              v2.1 release exported/flow5.onnx (absolute path)
# The pinned sha256 values live in configs/controllers/holomotion_v141*.yaml /
# holomotion_v2.yaml / holomotion_v21.yaml; this script verifies them when `sha256sum` is available
# (VERIFY=0 skips, it reads ~1.6 GB per file).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REL="${HOLOMOTION_V141_DIR:-$ROOT/../models/HoloMotion_motion_tracking_model_v1.4.1}"
BP="${HOLOMOTION_V141_BACKPACK_MODEL:-$ROOT/../models/model_22000.onnx}"
SHA_OFFICIAL=2aabb53bd86b1860dd07b24d02710f4b988f9c201655becb45a2378604599ad7
SHA_BACKPACK=d79ccce759ede01f23fe49c1e7178c1e216ec754d33a9f05adadc72d86c45f9d
SHA_V2=b0681976135eed572d1d20aefc52ec65c149bdc636f2594a6436fa7136a3fc86
V2="${HOLOMOTION_V2_MODEL:-$ROOT/../models/model_10500.onnx}"
link() { # src dst sha
  local src="$1" dst="$2" sha="$3"
  if [[ ! -f "$src" ]]; then echo "skip: $src not found"; return 0; fi
  if [[ "${VERIFY:-1}" == 1 ]] && command -v sha256sum >/dev/null; then
    local got; got="$(sha256sum "$src" | cut -d' ' -f1)"
    [[ "$got" == "$sha" ]] || { echo "sha256 mismatch for $src: $got (expected $sha)"; exit 1; }
  fi
  mkdir -p "$(dirname "$dst")"
  ln -sfn "$src" "$dst"
  echo "linked $dst -> $src"
}
link "$REL/exported/model_16200.onnx" "$ROOT/models/holomotion_v141/model_16200.onnx" "$SHA_OFFICIAL"
link "$BP" "$ROOT/models/holomotion_v141_backpack/model_22000.onnx" "$SHA_BACKPACK"
link "$V2" "$ROOT/models/model_10500.onnx" "$SHA_V2"
if [[ -n "${HOLOMOTION_V21_MODEL:-}" ]]; then
  SHA_V21="${HOLOMOTION_V21_SHA256:-ada7c569abf8705d85e0fd02d550ba1ab4be36cfac7154cae5215a07739b0cc1}"
  link "$HOLOMOTION_V21_MODEL" "$ROOT/models/holomotion_v21/flow5.onnx" "$SHA_V21"
fi
