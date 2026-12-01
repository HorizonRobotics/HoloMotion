#!/usr/bin/env bash
# Ubuntu 22.04 workstation: download/extract a cross toolchain without sudo.
# Target access is read-only (headers). No compiler is run on the Jetson.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
HOST="${1:?unitree@ORIN_IP}"
cd "$ROOT"
mkdir -p .tools/{cross-debs,cross-root,jp5-headers,logs}
packages=(
  gcc-11-aarch64-linux-gnu cpp-11-aarch64-linux-gnu g++-11-aarch64-linux-gnu
  libc6-arm64-cross libc6-dev-arm64-cross linux-libc-dev-arm64-cross
  libgcc-11-dev-arm64-cross libstdc++-11-dev-arm64-cross libgcc-s1-arm64-cross
  libstdc++6-arm64-cross libasan6-arm64-cross libatomic1-arm64-cross
  libgomp1-arm64-cross libtsan0-arm64-cross libubsan1-arm64-cross
  liblsan0-arm64-cross gcc-11-cross-base binutils-aarch64-linux-gnu
)
(
  cd .tools/cross-debs
  apt-get download "${packages[@]}"
  for p in *.deb; do dpkg-deb -x "$p" ../cross-root; done
  sha256sum *.deb > ../cross-toolchain.sha256
  for p in *.deb; do dpkg-deb -f "$p" Package Version; done > ../cross-toolchain.packages
)
ssh -o BatchMode=yes "$HOST" \
  'set -euo pipefail; cd /; tar -chf - usr/include/aarch64-linux-gnu/NvInfer*.h usr/include/aarch64-linux-gnu/NvOnnxParser.h usr/local/cuda/include' \
  | tar -xf - -C .tools/jp5-headers
# Verify the header ABI before building. CUDA/TRT binaries stay on the robot.
rg '#define NV_TENSORRT_(MAJOR|MINOR|PATCH)' .tools/jp5-headers/usr/include/aarch64-linux-gnu/NvInferVersion.h
rustup target add aarch64-unknown-linux-gnu aarch64-unknown-linux-musl
