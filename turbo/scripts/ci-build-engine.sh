#!/usr/bin/env bash
# Builds the engine with the turbo layer on (cmake configure applies it) plus every shim library, inside a toolchain image, and packs what a
# run needs (the vgpu binary, shim/, no objects) into <out>.tar.gz. Usage: scripts/ci-build-engine.sh <image> <out.tar.gz> [jobs]
# The container runs as the caller's uid so no root-owned file is left on the shared runner.
set -euo pipefail
image=${1:?image} out=${2:?out} jobs=${3:-3}
root="$(cd "$(dirname "$0")/.." && pwd)"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp/home -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e GIT_CONFIG_VALUE_0='*' \
  -v "$root:/w" -w /w "$image" bash -ec '
    mkdir -p /tmp/home
    nvcc --version | tail -2
    cmake -B build -DVGPU_LTO=OFF
    cmake --build build -j'"$jobs"' --target vgpu-enterprise
    shims=$(cmake --build build/engine-build --target help | sed -nE "s/^\.\.\. (vgpu[a-z0-9_]*)\$/\1/p" | grep -vE "_objs\$|^vgpu_cli\$|^vgpu\$" | tr "\n" " ")
    echo "shim targets: $shims"
    cmake --build build/engine-build -j'"$jobs"' --target $shims
    ls build/engine-build/shim | head -40
    tar --exclude=CMakeFiles --exclude="*.o" --exclude="*.a" --exclude=Makefile --exclude=cmake_install.cmake -C build -czf "/w/'"$out"'" engine-build
  '
rm -rf "$root/build"
ls -la "$root/$out" 2>/dev/null || ls -la "$out"
