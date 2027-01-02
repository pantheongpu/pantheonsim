#!/usr/bin/env bash
# Round 37 part H (patch 0216, docs/libstart-r37.md): a product made while the start thread loads the card's cuBLAS (patch 0130's warms from a record) must not switch the card's library off for the
# whole process. No card: the stand-in driver and the stand-in cuBLAS of run_host_gpu_warm_exit_stub.sh, whose two files take 400 ms each to load here.
#   1. the first run has no record; it meets the shape and writes one;
#   2. the second run finds the record, so the start thread loads the library; the driver is not started ahead, so the program's calls run beside it. Afterwards calls must reach the card's library
#      (before the patch: none, each of the 400 was computed by the simulator);
#   3. a library that cannot be loaded still ends the asking: every call is right and none reaches the card.
# Round 39 (patch 0239, docs/fixes-r39.md): no time decides the second run. Each file's load there ends when the program has made 3 more products, not after 400 ms; the program
# goes on until the stand-in library has made 60 (4,000 products at most); and the measured rule (lib_choose), which on a busy machine found the host the faster side and kept
# the products there, is given a host so slow that the card always wins: 2.5e7 multiply-adds a second, 0.084 s a product, still under the 0.1 s from which a call waits for the driver.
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
# The load of a stand-in file: 400 ms, or with STUB_LOAD_WAIT until that file (a byte a product) has grown by 3, 20 s at most; <file>.load gets its size before and after.
cat > "$work/slow.c" <<'C'
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>
static long made(const char* f) { struct stat s; return stat(f, &s) == 0 ? (long)s.st_size : 0; }
__attribute__((constructor)) static void slow(void) {
  const char* f = getenv("STUB_LOAD_WAIT");
  if (!f) { usleep(400000); return; }
  const long from = made(f);
  for (int i = 0; i < 20000 && made(f) < from + 3; ++i) usleep(1000);
  char name[4096];
  snprintf(name, sizeof name, "%s.load", f);
  FILE* o = fopen(name, "a");
  if (o) { fprintf(o, "%ld %ld\n", from, made(f)); fclose(o); }
}
C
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
      VGPU_HOST_GPU=turbo VGPU_HOST_GPU_KEEP=1 VGPU_HOST_GPU_GEMM=1 VGPU_HOST_GPU_ROUTE=default VGPU_HOST_GPU_SAFEWARM=1 VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_PRESTART=0 VGPU_HOST_GPU_LIBS_HOST_CEIL=2.5e7 "$@" \
      timeout 120 "$work/prog" 400 5 > "$work/$tag.out" 2> "$work/$tag.err" || fail "$tag: the run failed: $(tail -3 "$work/$tag.err")"
  (( $(products "$tag") >= 400 )) || fail "$tag printed: $(cat "$work/$tag.out")"
}
products() { local n; n=$(sed -n 's/^products=\([0-9]*\)$/\1/p' "$work/$1.out"); echo "${n:-0}"; }
card() { sed -n 's/^host_gpu_libs: .* cublas=\([0-9]*\)\/.*/\1/p' "$work/$1.err" | head -1; }
line() { grep -m1 '^host_gpu_libs: ' "$work/$1.err"; }
run first "$work/libs"
(( $(card first) > 0 )) || fail "first: no product reached the stand-in library: $(line first)"
ls "$work"/route/*.warm > /dev/null 2>&1 || fail "the first run left no record of its shape: this test would test nothing"
run second "$work/libs" STUB_LOAD_WAIT="$work/second.made"
grep -q '^host_gpu_safewarm: mode=hold .* read=1 ' "$work/second.err" || fail "second: the record was not read: $(grep -m1 '^host_gpu_safewarm' "$work/second.err")"
grep -q 'on the host: the driver is still starting' "$work/second.err" || fail "second: no call was made while the driver was starting: this test would test nothing"
[[ "$(awk '$2 - $1 >= 3' "$work/second.made.load" 2> /dev/null | wc -l)" == 2 ]] || fail "second: no product was made while a file of the library was loading (this test would test nothing): $(tr '\n' ';' < "$work/second.made.load")"
(( $(card second) > 50 )) || fail "second: $(card second) of $(products second) products reached the card's library: $(line second)"
run bad "$work/bad"
[[ $(card bad) == 0 ]] || fail "bad: $(line bad)"
grep -q "the card's cuBLAS is not used" "$work/bad.err" || fail "bad: the library that cannot be used was not reported"
(( fails == 0 )) && { echo "PASS: products on the card's library: $(card first) without a record, of 400, $(card second) with the library loaded beside the program, of $(products second)"; exit 0; }
exit 1
