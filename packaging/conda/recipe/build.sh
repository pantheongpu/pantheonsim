#!/usr/bin/env bash
# conda-forge build of PantheonSim: the same CMake build as scripts/build.sh, packed with scripts/package-build.sh into
# $PREFIX/lib/pantheonsim (vgpu, shim/, bin/ and the libraries the shim's links lead to; the layout the Docker image has).
# The package has no files in $PREFIX/lib named like NVIDIA's libraries: they would collide with cuda-cudart and friends.
set -euxo pipefail

# The CUDA libraries are built only when the toolkit's headers are found; a build without them ("nocuda") has the driver,
# NVML and HIP libraries and no simulated CUDA runtime. CMakeLists.txt finds them through nvcc, and conda's nvcc is in
# $BUILD_PREFIX while the headers are in $PREFIX (under targets/x86_64-linux for CUDA 12, in $PREFIX itself after), so name
# the place.
if [[ "${cuda_compiler_version:-None}" != "None" ]]; then
  if [[ -f "$PREFIX/targets/x86_64-linux/include/driver_types.h" ]]; then
    export CUDA_HOME="$PREFIX/targets/x86_64-linux"
  else
    export CUDA_HOME="$PREFIX"
  fi
  test -f "$CUDA_HOME/include/driver_types.h"
fi

# No network in a conda build: cuDNN's headers (fetched from PyPI by default) are left out, and with them libcudnn.so.9.
# No test programs either: they are 670 MB and nothing here runs them.
cmake -S . -B build -G Ninja ${CMAKE_ARGS} \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DVGPU_BUILD_TESTS=OFF \
  -DVGPU_FETCH_CUDNN_HEADERS=OFF
jobs="$(ci/jobs.sh -p release 2>/dev/null || true)"
cmake --build build -j"${jobs:-${CPU_COUNT:-2}}"

dest="$PREFIX/lib/pantheonsim"
scripts/package-build.sh build "$dest"

# The build tree's RUNPATH names the directory it was built in. The libraries sit together, and $ORIGIN is that directory.
for f in "$dest"/lib*.so.*; do
  [[ -f "$f" && ! -L "$f" ]] && patchelf --set-rpath '$ORIGIN' "$f"
done

# Commands: vgpu, and the drop-ins under vgpu- names (a bare nvidia-smi would hide a real driver's in the same
# environment). vgpu finds shim/ beside its real file, which is what a link to it resolves to.
mkdir -p "$PREFIX/bin"
ln -s ../lib/pantheonsim/vgpu "$PREFIX/bin/vgpu"
for t in nvidia-smi rocm-smi amd-smi nvcc; do
  ln -s "../lib/pantheonsim/bin/$t" "$PREFIX/bin/vgpu-$t"
done
