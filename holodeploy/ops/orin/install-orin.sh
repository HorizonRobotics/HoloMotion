#!/usr/bin/env bash
set -euo pipefail
[[ "$#" == 2 ]] || { echo "Usage: $0 <built source> <new deployment directory>" >&2; exit 2; }
source_dir="$(cd -- "$1" && pwd)"
base="$2"
[[ "$base" == /* ]] || { echo "Use an absolute deployment directory." >&2; exit 2; }
(cd "$source_dir" && sha256sum --quiet --check binaries.sha256)
mkdir -- "$base"
mkdir -p "$base/payload" "$base/site" "$base/models/tracker" "$base/models/joystick" "$base/home" "$base/state"
paths=(bin lib configs ops/runtime ops/scripts/authorize.sh assets/gaits payload-upstream-commit payload-holomotion-commit binaries.sha256)
tar -C "$source_dir" -cf - "${paths[@]}" | tar -xm -C "$base/payload" -f -
install -m 0755 "$source_dir/ops/orin/holodeploy-teleop" "$base/holodeploy-teleop"
install -m 0644 "$source_dir/ops/orin/operator.env.example" "$base/site/operator.env.example"
printf 'Installed under %s; configure site/operator.env and supply the model bundles.\n' "$base"
