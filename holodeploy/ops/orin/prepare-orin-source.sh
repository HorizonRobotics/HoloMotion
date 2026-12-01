#!/usr/bin/env bash
set -euo pipefail
ops="$(cd -- "$(dirname -- "$0")" && pwd)"
own="$(cd -- "$ops/../.." && pwd)"
[[ "$#" == 2 ]] || { echo "Usage: $0 <pinned upstream deployment checkout> <new source directory>" >&2; exit 2; }
upstream="$1"
dest="$2"
revision=568b48c7062ed2e9da7dd4a432497b705baacce4
git -C "$upstream" cat-file -e "$revision^{commit}"
mkdir -- "$dest"
dest="$(cd -- "$dest" && pwd)"
git -C "$upstream" archive "$revision" | tar -x -C "$dest"
paths=(
    rust/crates/hd-core/src/heft_reference.rs
    rust/crates/hd-core/tests/fixtures/heft_reference.json
    rust/crates/hd-controllers/src/joystick.rs
    rust/crates/hd-controllers/src/rope_rollover.rs
    rust/crates/hd-controllers/src/supermimic
    rust/crates/hd-app/src/supermimic_live.rs
    rust/crates/hd-app/src/supermimic_live_tests.rs
    rust/crates/hd-app/tests/fixtures/supermimic_live_reference.json
    configs/controllers/holomotion_1_5.yaml
    configs/controllers/joystick_transformer.yaml
    configs/sources/supermimic_live.yaml
    configs/sources/unitree_remote_joystick.yaml
    configs/profiles/real_g1_holomotion_1_5_operator.yaml
    configs/profiles/real_g1_holomotion_1_5_operator_shadow.yaml
)
tar -C "$own" -cf - "${paths[@]}" | tar -xm -C "$dest" -f -
cd "$dest"
git apply --check "$ops/holomotion-1.5.patch"
git apply "$ops/holomotion-1.5.patch"
python3 scripts/trim.py --drop collect,hand,sonic,py
install -m 0644 "$ops/Cargo.orin.lock" rust/Cargo.lock
install -d ops/orin
install -m 0755 "$ops/holodeploy-teleop" ops/orin/holodeploy-teleop
install -m 0644 "$ops/operator.env.example" ops/orin/operator.env.example
printf '%s\n' "$revision" >payload-upstream-commit
git -C "$own" rev-parse HEAD >payload-holomotion-commit
printf 'Prepared HoloDeploy Orin source from upstream %s in %s\n' "$revision" "$dest"
