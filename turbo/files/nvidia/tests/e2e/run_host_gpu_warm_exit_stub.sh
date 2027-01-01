#!/usr/bin/env bash
# The card library's warms at exit (patch 0061's lib_warm_start; the fix of round 28 part M, docs/bigcard-r28.md), tested with the stand-in driver
# (host_gpu_stub_driver.c) and a stand-in cuBLAS (host_gpu_stub_blas.c, as libcublas.so.13 and libcublasLt.so.13 in VGPU_HOST_GPU_LIBS_DIR) whose products
# take STUB_BLAS_MS and abort the process if one runs during or after the library's finalizer, as the real cuBLASLt did ("free(): invalid pointer").
# host_gpu_warm_exit.cu makes products of 24 new shapes (each one warmed on the card while the call goes the old way) and ends at once, so warms are
# still queued when the process exits. What it pins:
#   1. returning from main with warms running and queued ends with status 0, 20 times in a row, and no product starts after the finalizer;
#   2. exit() from another thread than main, while warms run, the same (5 times);
#   3. the warms ran (the stand-in library saw products), so the exit really found them;
#   4. a warm of 1.5 s in flight at exit: the process waits for it and says so (host_gpu_libs_exit), and a warm of 150 ms is waited for silently.
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/a100}"
yaml="$root/nvidia/profiles/${profile#nvidia/}.yaml"
[[ -f "$yaml" ]] || { echo "SKIP: no profile $profile"; exit 0; }
cc="$(sed -n 's/^compute_capability: "\([0-9]*\)\.\([0-9]*\)".*/\1\2/p' "$yaml" | head -1)"
mp="$(sed -n 's/^  multiprocessors: \([0-9]*\).*/\1/p' "$yaml" | head -1)"
[[ -n "$cc" && -n "$mp" ]] || { echo "FAIL: cannot read the compute capability and SM count of $yaml"; exit 1; }
shopt -s nullglob
carts=("$shim"/libcudart.so.[0-9]*)
shopt -u nullglob
(( ${#carts[@]} )) || { echo "SKIP: libvgpucudart not built"; exit 0; }
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-warm-exit.XXXXXX")"
trap 'rm -rf "$work"' EXIT
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$root/nvidia/tests/e2e/host_gpu_warm_exit.cu" -lcublas -o "$work/prog" \
  || { echo "FAIL: host_gpu_warm_exit.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -o "$work/libstubcuda.so" "$root/nvidia/tests/e2e/host_gpu_stub_driver.c" "$root/nvidia/tests/e2e/host_gpu_stub_alloc.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
mkdir -p "$work/libs"
"$cc_bin" -shared -fPIC -O1 -o "$work/libs/libcublas.so.13" "$root/nvidia/tests/e2e/host_gpu_stub_blas.c" || { echo "FAIL: the stand-in cuBLAS does not compile"; exit 1; }
cp "$work/libs/libcublas.so.13" "$work/libs/libcublasLt.so.13"
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
run() {   # <tag> <how: 0 return from main, 1 exit() from another thread>
  local tag=$1 how=$2
  : > "$work/$tag.log"; : > "$work/$tag.blas"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_BLAS_LOG="$work/$tag.blas" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=10 \
      STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 STUB_BLAS_MS="${STUB_BLAS_MS:-150}" VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_LIBS_DIR="$work/libs" \
      VGPU_HOST_GPU=turbo VGPU_HOST_GPU_KEEP=1 VGPU_HOST_GPU_GEMM=1 VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 timeout 120 "$work/prog" 24 "$how" > "$work/$tag.out" 2> "$work/$tag.err"
  local rc=$?
  [[ $rc == 0 ]] || { echo "FAIL: $tag ended with status $rc: $(grep -m2 -E 'stub cuBLAS|free\(\)|Abort' "$work/$tag.err")"; fails=1; return; }
  grep -qx 'products=25' "$work/$tag.out" || { echo "FAIL: $tag printed: $(cat "$work/$tag.out")"; fails=1; }
  ! sed -n '/^finalized$/,$p' "$work/$tag.blas" | grep -q '^product$' || { echo "FAIL: $tag: a product started after the library's finalizer"; fails=1; }
}
for i in $(seq 1 20); do run "ret$i" 0; done
for i in $(seq 1 5); do run "thr$i" 1; done
# 3. the warms ran: the stand-in library saw products, and the runtime said it warmed shapes (or had them queued at exit).
n="$(cat "$work"/ret*.blas | grep -c '^product$')"
(( n > 0 )) || { echo "FAIL: no warm reached the stand-in library: $(grep -m3 -E '^host_gpu_libs|cuBLAS' "$work/ret1.err")"; fails=1; }
grep -q '^host_gpu_libs: on=1 loaded=1 ' "$work/ret1.err" || { echo "FAIL: the stand-in libraries were not loaded: $(grep -m1 '^host_gpu_libs' "$work/ret1.err")"; fails=1; }
# 4.
STUB_BLAS_MS=1500 run slow 0
grep -q '^host_gpu_libs_exit: the process waited [0-9.]* s at exit' "$work/slow.err" || { echo "FAIL: a 1.5 s warm at exit was not reported: $(grep -m2 -E '^host_gpu_libs' "$work/slow.err")"; fails=1; }
! grep -q '^host_gpu_libs_exit' "$work/ret1.err" || { echo "FAIL: a short wait at exit was reported: $(grep -m1 '^host_gpu_libs_exit' "$work/ret1.err")"; fails=1; }
if (( fails )); then exit 1; fi
echo "PASS: 25 exits with the card library's warms running or queued ended with status 0 ($n warm products in the 20 runs from main; $(grep -m1 -o 'warm_calls=[0-9]* warmed=[0-9]*' "$work/ret1.err") in the first)"
