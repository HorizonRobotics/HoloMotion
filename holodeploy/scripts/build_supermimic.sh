#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
output=${SUPERMIMIC_ARTIFACTS:-"$HOME/holodeploy_data/supermimic_hour1"}
python=${SUPERMIMIC_PYTHON:-"$root/.venv/bin/python"}
export CARGO_TARGET_DIR="$output/build-target"
export PYO3_PYTHON="$python"
unset CONDA_PREFIX CONDA_DEFAULT_ENV
cd "$root/rust"
cargo build --offline --release -p hd-app -p hd-py -j "${CARGO_BUILD_JOBS:-4}"
mkdir -p "$output/bindings"
suffix=$("$python" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
cp "$CARGO_TARGET_DIR/release/libholodeploy_rs.so" "$output/bindings/holodeploy_rs$suffix"
printf 'Bindings: %s\nNative CLI: %s\n' "$output/bindings" "$CARGO_TARGET_DIR/release/holodeploy-rs"
