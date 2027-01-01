#!/usr/bin/env bash
# Build the layered engine (turbo applied) on server2: -j4, nice 10, under ~/r30-amdcard.
set -euo pipefail
R=~/r30-amdcard
cd $R
[[ -f engine-src/CMakeLists.txt ]] || bash src/turbo/tools/apply.sh src/engine engine-src
cmake -S engine-src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVGPU_LTO=OFF \
  -DCMAKE_EXE_LINKER_FLAGS=-pthread -DCMAKE_SHARED_LINKER_FLAGS=-pthread -DCMAKE_MODULE_LINKER_FLAGS=-pthread > cmake.log 2>&1
nice -n 10 cmake --build build -j4 --target vgpu_cli "$@" > build.log 2>&1
echo built; ls build/vgpu build/lib* 2>/dev/null | head
