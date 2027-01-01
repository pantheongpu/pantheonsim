#!/usr/bin/env bash
# Round 37 part H (patch 0216, docs/libstart-r37.md): a product made while the start thread loads the card's cuBLAS (patch 0130's warms from a record) must not switch the card's library off for the
# whole process. No card: the stand-in driver and the stand-in cuBLAS of run_host_gpu_warm_exit_stub.sh, whose two files take 400 ms each to load here.
#   1. the first run has no record; it meets the shape and writes one;
#   2. the second run finds the record, so the start thread loads the library; the driver is not started ahead, so the program's calls run beside it. Afterwards calls must reach the card's library
#      (before the patch: none, each of the 400 was computed by the simulator);
#   3. a library that cannot be loaded still ends the asking: every call is right and none reaches the card.
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/a100}"
yaml="$root/nvidia/profiles/${profile#nvidia/}.yaml"
[[ -f "$yaml" ]] || { echo "SKIP: no profile $profile"; exit 0; }
cc="$(sed -n 's/^compute_capability: "\([0-9]*\)\.\([0-9]*\)".*/\1\2/p' "$yaml" | head -1)"
mp="$(sed -n 's/^  multiprocessors: \([0-9]*\).*/\1/p' "$yaml" | head -1)"
shopt -s nullglob; blas=("$shim"/libcublas.so.[0-9]*); shopt -u nullglob
(( ${#blas[@]} )) || { echo "SKIP: libvgpucublas not built"; exit 0; }
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r37-libstart.XXXXXX")"
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$e2e/host_gpu_r37_libstart.cu" -lcublas -o "$work/prog" \
  || { echo "FAIL: host_gpu_r37_libstart.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" "$e2e/host_gpu_stub_alloc.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
printf '#include <unistd.h>\n__attribute__((constructor)) static void slow(void) { usleep(400000); }\n' > "$work/slow.c"
mkdir -p "$work/libs" "$work/bad"
"$cc_bin" -shared -fPIC -O1 -o "$work/libs/libcublas.so.13" "$e2e/host_gpu_stub_blas.c" "$work/slow.c" || { echo "FAIL: the stand-in cuBLAS does not compile"; exit 1; }
cp "$work/libs/libcublas.so.13" "$work/libs/libcublasLt.so.13"
"$cc_bin" -shared -fPIC -O1 -o "$work/bad/libcublas.so.13" "$work/slow.c" && cp "$work/bad/libcublas.so.13" "$work/bad/libcublasLt.so.13"   # (no cublasCreate_v2: refused after its load)
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
fail() { echo "FAIL: $*"; fails=1; }
run() {   # <tag> <libs dir> [env...]
  local tag=$1 libs=$2
  shift 2
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_BLAS_LOG="$work/$tag.blas" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=100 STUB_CARD_OK=1 \
      STUB_KEEP_MEMORY=1 STUB_BLAS_MS=0 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_LIBS_DIR="$libs" VGPU_HOST_GPU_ROUTE_DIR="$work/route" VGPU_HOST_GPU_HISTORY="$work/hist" \
      VGPU_HOST_GPU=turbo VGPU_HOST_GPU_KEEP=1 VGPU_HOST_GPU_GEMM=1 VGPU_HOST_GPU_ROUTE=default VGPU_HOST_GPU_SAFEWARM=1 VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_PRESTART=0 "$@" \
      timeout 120 "$work/prog" 400 5 > "$work/$tag.out" 2> "$work/$tag.err" || fail "$tag: the run failed: $(tail -3 "$work/$tag.err")"
  grep -qx 'products=400' "$work/$tag.out" || fail "$tag printed: $(cat "$work/$tag.out")"
}
card() { sed -n 's/^host_gpu_libs: .* cublas=\([0-9]*\)\/.*/\1/p' "$work/$1.err" | head -1; }
line() { grep -m1 '^host_gpu_libs: ' "$work/$1.err"; }
run first "$work/libs"
(( $(card first) > 0 )) || fail "first: no product reached the stand-in library: $(line first)"
ls "$work"/route/*.warm > /dev/null 2>&1 || fail "the first run left no record of its shape: this test would test nothing"
run second "$work/libs"
grep -q '^host_gpu_safewarm: mode=hold .* read=1 ' "$work/second.err" || fail "second: the record was not read: $(grep -m1 '^host_gpu_safewarm' "$work/second.err")"
grep -q 'on the host: the driver is still starting' "$work/second.err" || fail "second: no call was made while the driver was starting: this test would test nothing"
(( $(card second) > 50 )) || fail "second: $(card second) of 400 products reached the card's library: $(line second)"
run bad "$work/bad"
[[ $(card bad) == 0 ]] || fail "bad: $(line bad)"
grep -q "the card's cuBLAS is not used" "$work/bad.err" || fail "bad: the library that cannot be used was not reported"
(( fails == 0 )) && { echo "PASS: products on the card's library: $(card first) without a record, $(card second) with the library loaded beside the program, of 400"; exit 0; }
exit 1
