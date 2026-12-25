#!/usr/bin/env bash
# build-cupy.sh VERSION OUT_DIR: build a CuPy wheel that runs on the simulator.
#
# CuPy links NVIDIA's CUDA runtime statically, which cannot run on a simulated
# driver (nvidia/docs/dark-api.md). This builds it from source against the shared
# runtime instead, without changing CuPy or the installed toolkit: the build is
# pointed at a view of the toolkit in which libcudart_static.a is a linker
# script naming libcudart.so.
#
# Run the result under `vgpu run --preload`: CuPy gives its modules an RPATH to
# the toolkit, which would otherwise win over the simulator's libraries. Set
# CUDA_PATH to the toolkit too: CuPy compiles kernels at run time and looks for
# the CUDA headers beside `nvcc`, which on PATH is the simulator's.
#
# The toolkit is $CUDA_PATH, or else the first nvcc on PATH that has a static
# runtime beside it (NVIDIA's packages; Ubuntu's nvidia-cuda-toolkit is laid out
# differently and is not supported). Needs python3 with pip.
set -euo pipefail

[[ $# == 2 ]] || { echo "usage: $0 CUPY_VERSION OUT_DIR" >&2; exit 2; }
version=$1
mkdir -p "$2"
out=$(cd "$2" && pwd)

toolkit=${CUDA_PATH:-}
if [[ -z "$toolkit" ]]; then
  while read -r nvcc; do
    root=$(dirname "$(dirname "$(readlink -f "$nvcc")")")
    [[ -f "$root/lib64/libcudart_static.a" ]] && { toolkit=$root; break; }
  done < <(type -ap nvcc || true)
fi
[[ -n "$toolkit" && -f "$toolkit/lib64/libcudart_static.a" ]] ||
  { echo "build-cupy: no NVIDIA CUDA toolkit found; set CUDA_PATH" >&2; exit 1; }

# The view: symlinks to everything in the toolkit except the static runtime.
view=$out/toolkit
rm -rf "$view"
mkdir -p "$view/lib64"
for entry in "$toolkit"/*; do
  [[ "${entry##*/}" == lib64 || "${entry##*/}" == lib ]] || ln -s "$entry" "$view/"
done
ln -s "$toolkit"/lib64/* "$view/lib64/"
rm "$view/lib64/libcudart_static.a"
echo 'INPUT(libcudart.so)' > "$view/lib64/libcudart_static.a"
ln -s lib64 "$view/lib"

# libcuda to link against: the toolkit's stub, or the simulator's own.
driver=$toolkit/lib64/stubs
[[ -f "$driver/libcuda.so" ]] || driver=${VGPU_SHIM_DIR:?build-cupy: no libcuda.so to link against}

# CuPy 14 goes through NVIDIA's cuda-bindings package by default, which carries
# its own static runtime. CUPY_USE_CUDA_PYTHON=0 is CuPy's (deprecated) switch
# for calling the runtime directly, as CuPy 13 does.
echo "build-cupy: CuPy $version against $toolkit"
env CUPY_USE_CUDA_PYTHON=0 CUDA_PATH="$view" NVCC="$toolkit/bin/nvcc" \
  LIBRARY_PATH="$driver${LIBRARY_PATH:+:$LIBRARY_PATH}" LDFLAGS="-L$driver ${LDFLAGS:-}" \
  CUPY_NUM_BUILD_JOBS="${CUPY_NUM_BUILD_JOBS:-$(nproc)}" \
  CUPY_NVCC_GENERATE_CODE="${CUPY_NVCC_GENERATE_CODE:-current}" \
  python3 -m pip wheel --no-binary cupy --no-deps -w "$out" "cupy==$version"

# A wheel still carrying the static runtime would fail only at its first use.
python3 - "$out" <<'PY'
import glob, subprocess, sys, tempfile, zipfile

wheel = glob.glob(sys.argv[1] + "/cupy-*.whl")[0]
with zipfile.ZipFile(wheel) as z, tempfile.TemporaryDirectory() as tmp:
    name = next(n for n in z.namelist()
                if n.startswith("cupy_backends/cuda/api/runtime.") and n.endswith(".so"))
    needed = subprocess.run(["readelf", "-d", z.extract(name, tmp)],
                            capture_output=True, text=True, check=True).stdout
if "libcudart.so" not in needed:
    sys.exit(f"build-cupy: {wheel} does not use the shared CUDA runtime")
print(f"build-cupy: {wheel}")
PY
echo "build-cupy: run it with CUDA_PATH=$toolkit under vgpu run --preload"
