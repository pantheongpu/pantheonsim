#!/usr/bin/env bash
# Round 37 part H (patch 0202, docs/spmv-r37.md): VGPU_HOST_GPU_LIBSTAY with no card: the stand-in driver with memory and the stand-in cuFFT of
# host_gpu_r28_libs2_stub_lib.c (out = in + 1). The program (host_gpu_r37_libstay.cu) makes 16 transforms and launches nothing.
#   1. "0" and VGPU_HOST_GPU_DEFAULTS=0 with LIBS2 set: the right result, no call settled by its operands (narrow_calls=0), none queued;
#   2. "1": the right result; the calls after the first, which turns the card-first admission on, are settled by their operands (narrow_calls=15) and queued;
#      fewer bytes read back and fewer page scans of the write watch than in 1 (not fewer waits: the cuFFT shim itself waits before every call, and
#      the stand-in library has no cuSPARSE, whose shim does not with the switch);
#   3. "1" with VGPU_HOST_GPU_SETTLE2=0, with VGPU_HOST_GPU_LIBQ=0, with VGPU_HOST_GPU_THIN=0, with VGPU_HOST_GPU_CARDMEM=1: the right result;
#   4. "1" with a plan the library refuses (STUB_LIBS2_PLAN_FAIL=1), and in exact mode: the output of the run with the mode off (the simulator's transforms);
#   5. "1" with the card-first admission on from the start (VGPU_HOST_GPU_ALL=1) and a driver that is not started ahead (VGPU_HOST_GPU_PRESTART=0): a refused first call
#      goes to the host while the driver has no functions yet (one was called, and gemm_d of docs/spmv-r37.md crashed).
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/rtx3060}"
yaml="$root/nvidia/profiles/${profile#nvidia/}.yaml"
[[ -f "$yaml" ]] || { echo "SKIP: no profile $profile"; exit 0; }
cc="$(sed -n 's/^compute_capability: "\([0-9]*\)\.\([0-9]*\)".*/\1\2/p' "$yaml" | head -1)"
mp="$(sed -n 's/^  multiprocessors: \([0-9]*\).*/\1/p' "$yaml" | head -1)"
shopt -s nullglob; ffts=("$shim"/libcufft.so.[0-9]*); shopt -u nullglob
(( ${#ffts[@]} )) || { echo "SKIP: libvgpucufft not built"; exit 0; }
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r37-libstay.XXXXXX")"
export VGPU_HOST_GPU_ROUTE_DIR=off
unset VGPU_HOST_GPU_LIBSTAY VGPU_HOST_GPU_DEFAULTS   # (the runs below set them)
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$e2e/host_gpu_r37_libstay.cu" -o "$work/prog" -L"$shim" -lcufft \
  || { echo "FAIL: host_gpu_r37_libstay.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
mkdir -p "$work/libs"
for so in libcublasLt.so.13 libcublas.so.13 libcufft.so.12; do
  "$cc_bin" -shared -fPIC -O1 -Wl,-soname,$so -o "$work/libs/$so" "$e2e/host_gpu_r28_libs2_stub_lib.c" -ldl || { echo "FAIL: the stand-in library does not compile"; exit 1; }
done
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
fail() { echo "FAIL: $*"; fails=1; }
run() {   # <tag> [env...]
  local tag=$1
  shift
  : > "$work/$tag.log"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1 \
      VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_LIBS_DIR="$work/libs" VGPU_HOST_GPU_LIBS2_DIR="$work/libs" VGPU_HOST_GPU_LIBS2=1 VGPU_HOST_GPU_LIBS2_FORCE=1 \
      VGPU_HOST_GPU_MIN_THREADS=1000000000 VGPU_HOST_GPU_MIN_WORK=1000000000000000 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_SAMPLE=0 \
      "$@" timeout 120 "$work/prog" ${ARG:-} > "$work/$tag.out" 2> "$work/$tag.err" || fail "$tag: the run failed: $(tail -3 "$work/$tag.err")"
}
right() { grep -q '^libstay right=1 parts=1 ' "$work/$1.out" || fail "$1: $(cat "$work/$1.out")"; }
line() { grep -m1 "^$2: " "$work/$1.err"; }
val() { sed -n "s/.* $2=\([0-9.]*\).*/\1/p" <<< " $1"; }
back() { sed -n 's/^host_gpu: .* went to the card, \([0-9.]*\) MiB came back.*/\1/p' "$work/$1.err" | head -1; }
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" > "$work/off.out" 2> "$work/off.err" || { echo "FAIL: the run with the mode off failed"; exit 1; }
t=(VGPU_HOST_GPU=turbo)
# 1.
run zero "${t[@]}" VGPU_HOST_GPU_LIBSTAY=0
right zero
run dflt0 "${t[@]}" VGPU_HOST_GPU_DEFAULTS=0
right dflt0
[[ $(val "$(line zero host_gpu_settle)" narrow_calls) == 0 ]] || fail "zero: a call was settled by its operands already, this test would test nothing: $(line zero host_gpu_settle)"
[[ $(val "$(line zero host_gpu_libq)" queued) == 0 ]] || fail "zero: $(line zero host_gpu_libq)"
# 2.
run on "${t[@]}" VGPU_HOST_GPU_LIBSTAY=1
right on
[[ $(val "$(line on host_gpu_settle)" narrow_calls) == 15 ]] || fail "on: 15 calls settled by their operands expected: $(line on host_gpu_settle)"
[[ $(val "$(line on host_gpu_libq)" queued_lib2) == 15 ]] || fail "on: 15 queued calls expected: $(line on host_gpu_libq)"
scans() { val "$(line $1 host_gpu_resident)" watch_scans; }
(( $(scans on) < $(scans zero) )) || fail "on: $(scans on) scans of the write watch against $(scans zero)"
awk -v a="$(back on)" -v b="$(back zero)" 'BEGIN { exit !(a != "" && b != "" && a < b) }' || fail "on: $(back on) MiB came back against $(back zero)"
# 3.
for x in VGPU_HOST_GPU_SETTLE2=0 VGPU_HOST_GPU_LIBQ=0 VGPU_HOST_GPU_THIN=0 VGPU_HOST_GPU_CARDMEM=1; do
  run with "${t[@]}" VGPU_HOST_GPU_LIBSTAY=1 $x
  right with
done
# 4.
run refused "${t[@]}" VGPU_HOST_GPU_LIBSTAY=1 STUB_LIBS2_PLAN_FAIL=1
diff -q "$work/off.out" "$work/refused.out" > /dev/null || fail "refused: $(cat "$work/refused.out") (expected: $(cat "$work/off.out"))"
run exact VGPU_HOST_GPU=exact VGPU_HOST_GPU_LIBSTAY=1
diff -q "$work/off.out" "$work/exact.out" > /dev/null || fail "exact: $(cat "$work/exact.out") (expected: $(cat "$work/off.out"))"
# 5.
ARG=first run early "${t[@]}" VGPU_HOST_GPU_LIBSTAY=1 VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_PRESTART=0
right early
(( fails == 0 )) && { echo "PASS: results of library calls stay on the stand-in card: MiB back $(back zero) -> $(back on), page scans $(scans zero) -> $(scans on)"; exit 0; }
exit 1
