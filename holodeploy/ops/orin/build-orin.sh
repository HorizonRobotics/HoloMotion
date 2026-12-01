#!/usr/bin/env bash
set -euo pipefail
[[ "$#" == 1 && "$(uname -m)" == aarch64 ]] || { echo "Usage on an arm64 JetPack build host: $0 <prepared source>" >&2; exit 2; }
cd -- "$1"
: "${UNITREE_SDK2_ROOT:?Set the official Unitree SDK2 checkout path}"
: "${HOLODEPLOY_JP5_HEADERS:?Set the TensorRT 8.5.2 headers root}"
test -s payload-upstream-commit
test -f "$UNITREE_SDK2_ROOT/include/unitree/idl/hg/AgvBmsState_.hpp"
test -s "$UNITREE_SDK2_ROOT/lib/aarch64/libunitree_sdk2.a"
# Build into this checkout's own output directory. Cargo registry caches may be shared.
export CARGO_TARGET_DIR="$PWD/.target"
features=hd-app/unitree,hd-app/xr,hd-app/holomotion,hd-infer/native-trt
jobs="${HOLODEPLOY_BUILD_JOBS:-4}"
cargo test --manifest-path rust/Cargo.toml --release --locked -j "$jobs" -p hd-app \
    --no-default-features --features "$features" --lib supermimic_live
cargo build --manifest-path rust/Cargo.toml --release --locked -j "$jobs" \
    -p hd-app -p hd-guard -p hd-retarget-sidecar --no-default-features --features "$features" --bins
cargo build --manifest-path rust/Cargo.toml --release --locked -j "$jobs" -p hd-hal-unitree --bin holodeploy-voice
cargo build --manifest-path services/robot-launcher/Cargo.toml --release --locked -j "$jobs" --bin holodeploy-launcher
install -d bin lib/aarch64
binaries=(holodeploy-rs holodeploy-guard holodeploy-retarget-rs holodeploy-voice holodeploy-launcher)
for binary in "${binaries[@]}"; do install -m0755 "$CARGO_TARGET_DIR/release/$binary" "bin/$binary"; done
cp -a "$UNITREE_SDK2_ROOT/thirdparty/lib/aarch64/." lib/aarch64/
sha256sum "${binaries[@]/#/bin/}" >binaries.sha256
sha256sum --check binaries.sha256
