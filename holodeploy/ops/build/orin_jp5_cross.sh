#!/usr/bin/env bash
# Build the retained body, guard, retarget and voice binaries on the workstation.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CROSS_ROOT="${HOLODEPLOY_CROSS_ROOT:-$ROOT/.tools/cross-root}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/.tools/target-orin-jp5}"
export HOLODEPLOY_JP5_HEADERS="${HOLODEPLOY_JP5_HEADERS:-$ROOT/.tools/jp5-headers}"
export PATH="$CROSS_ROOT/usr/bin:$PATH"
export LD_LIBRARY_PATH="$CROSS_ROOT/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export CC_aarch64_unknown_linux_gnu="$CROSS_ROOT/usr/bin/aarch64-linux-gnu-gcc-11"
export CXX_aarch64_unknown_linux_gnu="$CROSS_ROOT/usr/bin/aarch64-linux-gnu-g++-11"
export AR_aarch64_unknown_linux_gnu="$CROSS_ROOT/usr/bin/aarch64-linux-gnu-ar"
export CFLAGS_aarch64_unknown_linux_gnu="--sysroot=$CROSS_ROOT"
export CXXFLAGS_aarch64_unknown_linux_gnu="--sysroot=$CROSS_ROOT"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="$CC_aarch64_unknown_linux_gnu"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C link-arg=--sysroot=$CROSS_ROOT -C link-arg=-Wl,-rpath-link,$ROOT/rust/third_party/unitree_sdk2/thirdparty/lib/aarch64"
mode="${HOLODEPLOY_JP5_COLLECTION:-off}"
[[ "$mode" == off ]] || { echo 'camera/hand collection was removed; set HOLODEPLOY_JP5_COLLECTION=off' >&2; exit 2; }
packages=(-p hd-app -p hd-guard -p hd-retarget-sidecar -p hd-hal-unitree)
binaries=(holodeploy-rs holodeploy-guard holodeploy-retarget-rs holodeploy-voice)
cargo build --manifest-path rust/Cargo.toml --release --locked --target aarch64-unknown-linux-gnu "${packages[@]}" --bins --features hd-infer/native-trt "$@"
OUT="$CARGO_TARGET_DIR/aarch64-unknown-linux-gnu/release"
STAGE="$ROOT/.tools/orin-jp5-bin"
mkdir -p "$STAGE"
for binary in "${binaries[@]}"; do
    file "$OUT/$binary"
    install -m755 "$OUT/$binary" "$STAGE/$binary"
    "$CROSS_ROOT/usr/bin/aarch64-linux-gnu-strip" --strip-debug "$STAGE/$binary"
done
(cd "$STAGE" && for binary in "${binaries[@]}"; do sha256sum "$binary" | sed 's|  |  bin/|'; done) > "$STAGE/binaries.sha256"
printf 'binaries: %s\n' "$STAGE"
