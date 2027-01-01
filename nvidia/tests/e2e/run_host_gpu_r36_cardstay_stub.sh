#!/usr/bin/env bash
# Round 36 part C4 (patch 0166, docs/qwen4dec-r36.md): VGPU_HOST_GPU_CARDSTAY on the stand-in driver and the stand-in cuBLAS, with no card. The stand-in
# card keeps memory and its launches and products compute nothing (host_gpu_stub_driver.c, host_gpu_stub_blas.c), so a product the card's library took
# leaves C as it was (9), and one the host computed is 32. The program (host_gpu_r36_cardstay.cu) runs under the router's fixed card policy.
#   1. the switch "0", and VGPU_HOST_GPU_DEFAULTS=0: the mode-off output, no product in the library, no host_gpu_thin line;
#   2. gemm: the product under the minimum work goes to the card's library (one product, C stays 9) and nothing else of the output changes;
#   3. copy: the mode-off output, the 8 device copies and 8 small writes made on the card (host_gpu_thin: copies=8), and the
#      host's product written into C with them (writes=9); with VGPU_HOST_GPU_THIN=0
#      set by the user none are;
#   4. unset (a default) and 1: both; 5. exact mode with the switch: the mode-off output, nothing in the library.
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/rtx3060}"
yaml="$root/nvidia/profiles/${profile#nvidia/}.yaml"
[[ -f "$yaml" ]] || { echo "SKIP: no profile $profile"; exit 0; }
cc="$(sed -n 's/^compute_capability: "\([0-9]*\)\.\([0-9]*\)".*/\1\2/p' "$yaml" | head -1)"
mp="$(sed -n 's/^  multiprocessors: \([0-9]*\).*/\1/p' "$yaml" | head -1)"
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r36-cardstay.XXXXXX")"
export VGPU_HOST_GPU_ROUTE_DIR=off
unset VGPU_HOST_GPU_CARDSTAY VGPU_HOST_GPU_DEFAULTS   # (the runs below set them)
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$e2e/host_gpu_r36_cardstay.cu" -lcublas -o "$work/prog" \
  || { echo "FAIL: host_gpu_r36_cardstay.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
mkdir -p "$work/libs"
"$cc_bin" -shared -fPIC -O1 -o "$work/libs/libcublas.so.13" "$e2e/host_gpu_stub_blas.c" || { echo "FAIL: the stand-in cuBLAS does not compile"; exit 1; }
cp "$work/libs/libcublas.so.13" "$work/libs/libcublasLt.so.13"
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
fail() { echo "FAIL: $*"; fails=1; }
run() {   # <tag> [env...]
  local tag=$1
  shift
  : > "$work/$tag.log"; : > "$work/$tag.blas"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_BLAS_LOG="$work/$tag.blas" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=0 \
      STUB_KEEP_MEMORY=1 STUB_CARD_OK=1 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_LIBS_DIR="$work/libs" VGPU_HOST_GPU_LIBS_WARM=0 \
      VGPU_HOST_GPU_MIN_THREADS=1000000000 VGPU_HOST_GPU_MIN_WORK=1000000000000000 VGPU_HOST_GPU_KEEP=1 VGPU_HOST_GPU_GEMM=1 \
      VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_SAMPLE=0 "$@" timeout 120 "$work/prog" > "$work/$tag.out" 2> "$work/$tag.err" \
    || fail "$tag: the run failed: $(tail -3 "$work/$tag.err")"
}
same() { diff -q "$work/off.out" "$work/$1.out" > /dev/null || fail "$1: $(cat "$work/$1.out") (expected: $(cat "$work/off.out"))"; }
products() { grep -c '^product$' "$work/$1.blas"; }
thin() { grep -m1 '^host_gpu_thin:' "$work/$1.err"; }
launches() { grep -c '^launch on\|^cuLaunchKernel' "$work/$1.log"; }
card=(VGPU_HOST_GPU=turbo VGPU_HOST_GPU_ROUTE=card)
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" > "$work/off.out" 2> "$work/off.err" || { echo "FAIL: the run with the mode off failed: $(cat "$work/off.out")"; tail -5 "$work/off.err"; exit 1; }
grep -qx 'product first=32 last=32' "$work/off.out" || fail "the mode-off output: $(cat "$work/off.out")"
sed 's/^product .*/product first=9 last=9/' "$work/off.out" > "$work/taken.want"
taken() {
  diff -q "$work/taken.want" "$work/$1.out" > /dev/null || fail "$1: $(cat "$work/$1.out") (expected: $(cat "$work/taken.want"))"
  (( $(products "$1") == 1 )) || fail "$1: $(products "$1") products in the stand-in library, 1 expected"
}
# 1.
run zero "${card[@]}" VGPU_HOST_GPU_CARDSTAY=0
run dflt0 "${card[@]}" VGPU_HOST_GPU_DEFAULTS=0
# (with every default off LIBS2 and the small-product rules are off too: the runtime's own product kernel takes the product and computes nothing here, with
# this patch and before it, so the product's line is not compared)
same zero
[[ $(grep '^copy ' "$work/dflt0.out") == $(grep '^copy ' "$work/off.out") ]] || fail "dflt0: $(cat "$work/dflt0.out") (expected the copy line of: $(cat "$work/off.out"))"
for t in zero dflt0; do
  (( $(launches $t) >= 20 )) || fail "$t: $(launches $t) launches on the stand-in card, this test would test nothing"
  (( $(products $t) == 0 )) || fail "$t: $(products $t) products in the stand-in library"
  [[ -z $(thin $t) ]] || fail "$t: $(thin $t)"
done
# 2.
run gemm "${card[@]}" VGPU_HOST_GPU_CARDSTAY=gemm
taken gemm
[[ -z $(thin gemm) ]] || fail "gemm: $(thin gemm)"
# 3.
run copy "${card[@]}" VGPU_HOST_GPU_CARDSTAY=copy
same copy
thin copy | grep -q ' writes=9 .* copies=8 ' || fail "copy: 9 writes and 8 copies on the card expected: $(thin copy)"   # (the ninth: the host's product into C)
(( $(products copy) == 0 )) || fail "copy: $(products copy) products in the stand-in library"
run user "${card[@]}" VGPU_HOST_GPU_CARDSTAY=copy VGPU_HOST_GPU_THIN=0
same user
[[ -z $(thin user) ]] || fail "VGPU_HOST_GPU_THIN=0: $(thin user)"
# 4.
run unset "${card[@]}"
run all "${card[@]}" VGPU_HOST_GPU_CARDSTAY=1
for t in unset all; do
  taken $t
  thin $t | grep -q ' writes=8 .* copies=8 ' || fail "$t: $(thin $t)"
done
# 5.
run exact VGPU_HOST_GPU=exact VGPU_HOST_GPU_CARDSTAY=1
same exact
(( $(products exact) == 0 )) || fail "exact: $(products exact) products in the stand-in library"
(( fails == 0 )) && { echo "PASS: the data stays on the stand-in card: $(thin all | cut -d' ' -f2-)"; exit 0; }
exit 1
