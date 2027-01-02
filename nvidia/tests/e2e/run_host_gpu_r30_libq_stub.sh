#!/usr/bin/env bash
# Round 30 part F (patch 0105, docs/torchk-r30.md): a library call on the card's cuBLAS that leaves its results on the card is queued behind the launches
# (VGPU_HOST_GPU_LIBQ=1), with no card: the stand-in driver with memory (host_gpu_stub_driver.c, STUB_KEEP_MEMORY=1) whose launches succeed and compute
# nothing (STUB_CARD_OK=1), and the stand-in cuBLAS of host_gpu_r28_libs2_stub_lib.c, whose single-precision product computes with STUB_BLAS_GEMM=1.
# The program (host_gpu_r30_libq.cu) moves its operands to the card with launches of a kernel that leaves memory as it was (VGPU_HOST_GPU_ALL=1: every
# launch on the card past the wrapper's size policy, which is set as vgpu-enterprise sets it: without it the card keeps nothing), makes 4 products in a row with no wait of its own, one launch more, and reads the last product back.
#   1. the switch off (VGPU_HOST_GPU_LIBQ=0; the other 0090 defaults: LAUNCHQ, SETTLE2, TORCHK on): the 4 products run in the stand-in library
#      (host_gpu_libs cublas=4/0/0), the right result, no host_gpu_libq line;
#   1b. (round 30 fold, docs/fold-r30.md) the switch unset: on by default, as step 2 (queued=4); VGPU_HOST_GPU_DEFAULTS=0: off, no host_gpu_libq line;
#   2. VGPU_HOST_GPU_LIBQ=1: the same output, the 4 products queued (host_gpu_libq: queued=4 waited=0), and the driver waited (cuCtxSynchronize) at
#      least 4 times less than in step 1;
#   3. ... with VGPU_HOST_GPU_LIBS_VERIFY=1, with VGPU_HOST_GPU_SETTLE2=0 (no call is narrow) and with VGPU_HOST_GPU_LAUNCHQ=0: nothing queued
#      (queued=0), the right result;
#   4. ... the library writes its result and then fails on every product (STUB_BLAS_GEMM_FAIL=1): the host computes them, the right result;
#   5. exact mode with the switch set: the mode-off output;
#   6. patch 0073's calls (VGPU_HOST_GPU_LIBQ_LIB2, on with the switch): host_gpu_r28_settle.cu's two cuFFT transforms between its launches
#      (VGPU_HOST_GPU_LIBS2=1 VGPU_HOST_GPU_LIBS2_FORCE=1, the stand-in transform out = in + 1) give the same output with the switch as without, both
#      queued (queued_lib2=2); with VGPU_HOST_GPU_LIBQ_LIB2=0 none is.
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/rtx3060}"
yaml="$root/nvidia/profiles/${profile#nvidia/}.yaml"
[[ -f "$yaml" ]] || { echo "SKIP: no profile $profile"; exit 0; }
cc="$(sed -n 's/^compute_capability: "\([0-9]*\)\.\([0-9]*\)".*/\1\2/p' "$yaml" | head -1)"
mp="$(sed -n 's/^  multiprocessors: \([0-9]*\).*/\1/p' "$yaml" | head -1)"
shopt -s nullglob
carts=("$shim"/libcudart.so.[0-9]*); blases=("$shim"/libcublas.so.[0-9]*)
shopt -u nullglob
(( ${#carts[@]} && ${#blases[@]} )) || { echo "SKIP: libvgpucudart or libvgpucublas not built"; exit 0; }
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r30-libq.XXXXXX")"
export VGPU_HOST_GPU_ROUTE_DIR=off
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$e2e/host_gpu_r30_libq.cu" -o "$work/prog" -L"$shim" -lcublas \
  || { echo "FAIL: host_gpu_r30_libq.cu does not compile"; exit 1; }
shopt -s nullglob; ffts=("$shim"/libcufft.so.[0-9]*); shopt -u nullglob
if (( ${#ffts[@]} )); then
  "$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$e2e/host_gpu_r28_settle.cu" -o "$work/fftprog" -L"$shim" -lcufft \
    || { echo "FAIL: host_gpu_r28_settle.cu does not compile"; exit 1; }
fi
"$cc_bin" -shared -fPIC -O1 -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
mkdir -p "$work/libs"
for so in libcublasLt.so.13 libcublas.so.13 libcufft.so.12; do
  "$cc_bin" -shared -fPIC -O1 -Wl,-soname,$so -o "$work/libs/$so" "$e2e/host_gpu_r28_libs2_stub_lib.c" -ldl || { echo "FAIL: the stand-in library does not compile"; exit 1; }
done
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
prog="$work/prog"
run() {   # <tag> [env...]
  local tag=$1
  shift
  : > "$work/$tag.log"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1 \
      STUB_BLAS_GEMM=1 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_LIBS_DIR="$work/libs" VGPU_HOST_GPU_LIBS2_DIR="$work/libs" \
      VGPU_HOST_GPU_MIN_THREADS=1000000000 VGPU_HOST_GPU_MIN_WORK=1000000000000000 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_SAMPLE=0 \
      VGPU_HOST_GPU_LIBS_WARM=0 "$@" "$prog" > "$work/$tag.out" 2> "$work/$tag.err"
}
libq() { grep -m1 "^host_gpu_libq: on=" "$work/$1.err"; }
libs() { grep -m1 "^host_gpu_libs: on=" "$work/$1.err"; }
syncs() { grep -c '^sync on' "$work/$1.log"; }
gemms() { grep -c '^blas gemm' "$work/$1.log"; }
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" > "$work/off.out" 2> "$work/off.err" || { echo "FAIL: the run with the mode off failed"; tail -5 "$work/off.err"; exit 1; }
grep -q '^libq products_right=1 ' "$work/off.out" || { echo "FAIL: the mode-off output: $(cat "$work/off.out")"; exit 1; }
same() { diff -q "$work/$1.out" "$work/$2.out" > /dev/null || { echo "FAIL: $3: $(cat "$work/$2.out") (expected: $(cat "$work/$1.out"))"; fails=1; }; }
card=(VGPU_HOST_GPU=turbo VGPU_HOST_GPU_ALL=1)
# 1.
run before "${card[@]}" VGPU_HOST_GPU_LIBQ=0 || { echo "FAIL: the run with the switch off failed"; tail -5 "$work/before.err"; fails=1; }
same off before "the switch off"
libs before | grep -q ' cublas=4/0/0 ' || { echo "FAIL: the switch off: the products did not all reach the stand-in library, this test would test nothing: $(libs before)"; fails=1; }
(( $(gemms before) == 4 )) || { echo "FAIL: the switch off: $(gemms before) products in the stand-in library, 4 expected"; fails=1; }
! grep -q '^host_gpu_libq' "$work/before.err" || { echo "FAIL: a host_gpu_libq line with the switch off"; fails=1; }
# 1b.
run dflt "${card[@]}" || { echo "FAIL: the run with the switch unset failed"; tail -5 "$work/dflt.err"; fails=1; }
same off dflt "the switch unset (on by default)"
libq dflt | grep -q ' on=1 lib2=1 queued=4 queued_lib2=0 waited=0 ' || { echo "FAIL: the switch unset, on by default from the round 30 fold: $(libq dflt)"; fails=1; }
run dflt0 "${card[@]}" VGPU_HOST_GPU_DEFAULTS=0 || { echo "FAIL: the run with VGPU_HOST_GPU_DEFAULTS=0 failed"; tail -5 "$work/dflt0.err"; fails=1; }
same off dflt0 "VGPU_HOST_GPU_DEFAULTS=0"
! grep -q '^host_gpu_libq' "$work/dflt0.err" || { echo "FAIL: a host_gpu_libq line with VGPU_HOST_GPU_DEFAULTS=0"; fails=1; }
# 2.
run on "${card[@]}" VGPU_HOST_GPU_LIBQ=1 || { echo "FAIL: the run with VGPU_HOST_GPU_LIBQ=1 failed"; tail -5 "$work/on.err"; fails=1; }
same off on "VGPU_HOST_GPU_LIBQ=1"
libq on | grep -q ' on=1 lib2=1 queued=4 queued_lib2=0 waited=0 ' || { echo "FAIL: VGPU_HOST_GPU_LIBQ=1: $(libq on)"; fails=1; }
libs on | grep -q ' cublas=4/0/0 ' || { echo "FAIL: VGPU_HOST_GPU_LIBQ=1: $(libs on)"; fails=1; }
(( $(syncs on) + 4 <= $(syncs before) )) || { echo "FAIL: VGPU_HOST_GPU_LIBQ=1: $(syncs on) waits for the stand-in card against $(syncs before) with the switch off, 4 fewer expected"; fails=1; }
# 3.
for x in VGPU_HOST_GPU_LIBS_VERIFY=1 VGPU_HOST_GPU_SETTLE2=0 VGPU_HOST_GPU_LAUNCHQ=0; do
  run not "${card[@]}" VGPU_HOST_GPU_LIBQ=1 $x || { echo "FAIL: the run with VGPU_HOST_GPU_LIBQ=1 $x failed"; tail -5 "$work/not.err"; fails=1; }
  same off not "VGPU_HOST_GPU_LIBQ=1 $x"
  libq not | grep -q ' on=1 lib2=1 queued=0 ' || { echo "FAIL: VGPU_HOST_GPU_LIBQ=1 $x: $(libq not)"; fails=1; }
done
# 4.
run fail "${card[@]}" VGPU_HOST_GPU_LIBQ=1 STUB_BLAS_GEMM_FAIL=1 || { echo "FAIL: the run with a library that fails after writing failed"; tail -5 "$work/fail.err"; fails=1; }
same off fail "a library that fails after writing its result, VGPU_HOST_GPU_LIBQ=1"
# 5.
run exact VGPU_HOST_GPU=exact VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_LIBQ=1 || { echo "FAIL: the exact-mode run failed"; fails=1; }
same off exact "exact mode with the switch set"
# 6.
if [[ -x "$work/fftprog" ]]; then
  prog="$work/fftprog"
  fft=(VGPU_HOST_GPU=turbo VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_LIBS2=1 VGPU_HOST_GPU_LIBS2_FORCE=1)
  run fbefore "${fft[@]}" VGPU_HOST_GPU_LIBQ=0 || { echo "FAIL: the transforms with the switch off failed"; tail -5 "$work/fbefore.err"; fails=1; }
  grep -q '^settle out_plus_one=1 inplace_plus_one=1 ' "$work/fbefore.out" || { echo "FAIL: the transforms did not run in the stand-in library: $(cat "$work/fbefore.out")"; fails=1; }
  run fon "${fft[@]}" VGPU_HOST_GPU_LIBQ=1 || { echo "FAIL: the transforms with VGPU_HOST_GPU_LIBQ=1 failed"; tail -5 "$work/fon.err"; fails=1; }
  same fbefore fon "the transforms with VGPU_HOST_GPU_LIBQ=1"
  libq fon | grep -q ' on=1 lib2=1 queued=2 queued_lib2=2 ' || { echo "FAIL: the transforms with VGPU_HOST_GPU_LIBQ=1: $(libq fon)"; fails=1; }
  run foff "${fft[@]}" VGPU_HOST_GPU_LIBQ=1 VGPU_HOST_GPU_LIBQ_LIB2=0 || { echo "FAIL: the transforms with VGPU_HOST_GPU_LIBQ_LIB2=0 failed"; fails=1; }
  same fbefore foff "the transforms with VGPU_HOST_GPU_LIBQ_LIB2=0"
  libq foff | grep -q ' on=1 lib2=0 queued=0 ' || { echo "FAIL: VGPU_HOST_GPU_LIBQ_LIB2=0: $(libq foff)"; fails=1; }
else
  echo "note: libvgpucufft not built, step 6 skipped"
fi
(( fails == 0 )) && { echo "PASS: library calls queued behind the launches on the stand-in card: $(libq on | cut -d' ' -f2-); waits $(syncs before) -> $(syncs on)"; exit 0; }
exit 1
