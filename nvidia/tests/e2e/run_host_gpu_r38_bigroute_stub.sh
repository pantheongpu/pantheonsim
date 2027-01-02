#!/usr/bin/env bash
# Round 38 part A (patch 0217, docs/bigroute-r38.md): VGPU_HOST_GPU_BIGROUTE with no card: a program with 384 MiB of matrices on a stand-in card of 512 MiB (256 MiB of it are the window's
# reserve; the measured rule keeps 512 MiB more free, so step 3 has 832 MiB on a card of 1 GiB), the stand-in driver with memory that counts what is mapped and forgets what is unmapped, and a stand-in cuBLAS that computes products in it.
# Every output must be the mode-off output: a matrix given back and brought again, or changed by a kernel in between, must have its right values.
#   1. off: the card fills, later products are refused, nothing is given back;
#   2. on, every product forced to the library: none is refused, mappings are given back, no launch runs on the card once the memory does not fit, and the card never holds more than it has;
#   3. on, by the measured rule: the right values;
#   4. on, and the program frees two thirds: the rest fits again;
#   5. on, a card that holds everything: the switch does nothing;
#   6. on, in exact mode (the stand-in refuses launches: it cannot compute them): nothing reaches the card's library.
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/rtx3060}"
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
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r38-bigroute.XXXXXX")"
trap 'rm -rf "$work"' EXIT
unset VGPU_HOST_GPU_BIGROUTE VGPU_HOST_GPU_DEFAULTS VGPU_HOST_GPU_SPLIT   # (with SPLIT=1 set for all suites, patch 0218, the launches go to the stand-in card, which computes no kernel; round 39: run() sets 0247's and 0252's switches to 0 for the same reason)
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$e2e/host_gpu_r38_bigroute.cu" -L"$shim" -lcublas -o "$work/prog" \
  || { echo "FAIL: host_gpu_r38_bigroute.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_UNMAP -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
mkdir -p "$work/libs"
for so in libcublasLt.so.13 libcublas.so.13; do
  "$cc_bin" -shared -fPIC -O1 -Wl,-soname,$so -o "$work/libs/$so" "$e2e/host_gpu_r28_libs2_stub_lib.c" -ldl || { echo "FAIL: the stand-in library does not compile"; exit 1; }
done
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
fail() { echo "FAIL: $*"; fails=1; }
off() { env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" $2 > "$work/off_$1.out" 2> "$work/off_$1.err" || { echo "FAIL: the $1 run with the mode off failed"; exit 1; }; }
run() {   # <tag> <off tag> <arguments> <MiB of the card> [env...]
  local tag=$1 ref=$2 args=$3 mib=$4
  shift 4
  : > "$work/$tag.log"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1 STUB_GEMM_F32=1 \
      STUB_TOTAL_MIB=$mib VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_LIBS_DIR="$work/libs" VGPU_HOST_GPU_ROUTE_DIR=off VGPU_HOST_GPU=turbo VGPU_HOST_GPU_NOTICE=1 \
      VGPU_HOST_GPU_MIN_THREADS=1000000000 VGPU_HOST_GPU_MIN_WORK=1000000000000000 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_SAMPLE=0 VGPU_HOST_GPU_TORCHFIRST=0 \
      VGPU_HOST_GPU_ROUTE_RENT=0 VGPU_HOST_GPU_FLOORAGAIN=0 \
      "$@" timeout 300 "$work/prog" $args > "$work/$tag.out" 2> "$work/$tag.err" || fail "$tag: the run failed: $(tail -3 "$work/$tag.err")"
  diff -q "$work/off_$ref.out" "$work/$tag.out" > /dev/null || fail "$tag: not the mode-off output: $(diff "$work/off_$ref.out" "$work/$tag.out" | head -4 | tr '\n' ';')"
  ! grep -qE '^(unmap of no mapping|unmap under a launch|map over a mapping|map of a part of a handle|access of .*)$' "$work/$tag.log" || fail "$tag: $(grep -m1 -E '^(unmap of|unmap under|map over|map of|access of)' "$work/$tag.log")"
  [[ $tag == exact ]] || grep -q '^host_gpu_turbo: mode=turbo' "$work/$tag.err" || fail "$tag: turbo mode was not on, the comparison says nothing: $(head -2 "$work/$tag.err")"
  local most; most="$(sed -n 's/^most mapped \([0-9]*\) MiB$/\1/p' "$work/$tag.log" | tail -1)"
  (( ${most:-0} <= mib )) || fail "$tag: $most MiB were mapped on a card of $mib"
}
line() { grep -m1 "^$2: " "$work/$1.err"; }
val() { sed -n "s/.* $2=\([0-9.]*\).*/\1/p" <<< " $1"; }
libs() { sed -n 's/^host_gpu_libs: .* cublas=\([0-9/]*\) .*/\1/p' "$work/$1.err" | head -1; }   # card/host/refused
B=VGPU_HOST_GPU_BIGROUTE=1 F=VGPU_HOST_GPU_LIBS_FORCE=1
off all "96 3"; off part "96 3 64"; off more "208 2"
# 1.
run zero all "96 3" 512 $F VGPU_HOST_GPU_BIGROUTE=0
(( $(libs zero | cut -d/ -f3) > 0 )) || fail "zero: no product was refused, this test would test nothing: $(libs zero)"
! grep -q '^host_gpu_bigroute' "$work/zero.err" || fail "zero: the switch is off"
# 2.
run forced all "96 3" 512 $F $B
b="$(line forced host_gpu_bigroute)"
[[ "$(libs forced)" == */0/0 ]] || fail "forced: products did not reach the card's library: $(libs forced)"
(( $(val "$b" given_back) > 0 && $(val "$b" big) == 1 )) || fail "forced: $b"
[[ "$(grep -c 'does not fit the host GPU' "$work/forced.err")" == 1 ]] || fail "forced: the user is told $(grep -c 'does not fit the host GPU' "$work/forced.err") times, not once"
# 3.
run rule more "208 2" 1024 $B
[[ $(val "$(line rule host_gpu_bigroute)" big) == 1 ]] || fail "rule: $(line rule host_gpu_bigroute)"
# 4.
run fits_again part "96 3 64" 512 $F $B
b="$(line fits_again host_gpu_bigroute)"
[[ $(val "$b" entered) == 1 && $(val "$b" big) == 0 ]] || fail "fits_again: $b"
# 5.
run holds all "96 3" 4096 $F $B
b="$(line holds host_gpu_bigroute)"
[[ $(val "$b" entered) == 0 && $(val "$b" given_back) == 0 ]] || fail "holds: $b"
# 6.
run exact all "96 3" 512 $F $B VGPU_HOST_GPU=exact STUB_CARD_OK=0
[[ -z "$(libs exact)" || "$(libs exact)" == 0/* ]] || fail "exact: $(libs exact)"
! grep -q "does not fit the host GPU" "$work/exact.err" || fail "exact: the user is told of a rule that exact mode has not"
(( fails == 0 )) && { echo "PASS: a program larger than the stand-in card: $(line forced host_gpu_bigroute); by the rule: $(line rule host_gpu_bigroute)"; exit 0; }
exit 1
