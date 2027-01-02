#!/usr/bin/env bash
# Round 38 part Z (patch 0235, docs/firstreq-r38.md): VGPU_HOST_GPU_LTQUEUE, with no card: a cublasLtMatmul queued behind the launches without a wait before it. run_host_gpu_r30_libq_stub.sh's
# stand-ins, with a cublasLtMatmul that computes (host_gpu_r38_ltq_stub_lib.c), and its program with cuBLASLt (host_gpu_r38_ltq.cu).
#   1. the switch off: the 4 products run in the stand-in library, queued by LIBQ, each after a wait for the card;
#   2. unset (on by default): the same output, the driver waited for (cuCtxSynchronize) at least 4 times less;
#   3. the library writes its result and then fails on every product, and a run that sends no product to the card (VGPU_HOST_GPU_LIBS=0): the shim makes its wait before the host computes, the right result;
#   4. VGPU_HOST_GPU_LIBQ=0, VGPU_HOST_GPU_DEFAULTS=0 and exact mode: the right result.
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
carts=("$shim"/libcudart.so.[0-9]*); blases=("$shim"/libcublasLt.so.[0-9]*)
shopt -u nullglob
(( ${#carts[@]} && ${#blases[@]} )) || { echo "SKIP: libvgpucudart or libvgpucublasLt not built"; exit 0; }
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r38-ltq.XXXXXX")"
export VGPU_HOST_GPU_ROUTE_DIR=off
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$e2e/host_gpu_r38_ltq.cu" -o "$work/prog" -L"$shim" -lcublasLt \
  || { echo "FAIL: host_gpu_r38_ltq.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
mkdir -p "$work/libs"
for so in libcublasLt.so.13 libcublas.so.13; do
  "$cc_bin" -shared -fPIC -O1 -w -Wl,-soname,$so -o "$work/libs/$so" "$e2e/host_gpu_r38_ltq_stub_lib.c" -ldl || { echo "FAIL: the stand-in library does not compile"; exit 1; }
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
grep -q '^ltq products_right=1 ' "$work/off.out" || { echo "FAIL: the mode-off output: $(cat "$work/off.out")"; exit 1; }
same() { diff -q "$work/$1.out" "$work/$2.out" > /dev/null || { echo "FAIL: $3: $(cat "$work/$2.out") (expected: $(cat "$work/$1.out"))"; fails=1; }; }
card=(VGPU_HOST_GPU=turbo VGPU_HOST_GPU_ALL=1)
ok() { grep -q ' lt=4/0/0 ' <<< "$(libs $1)" && (( $(gemms $1) == 4 )) || { echo "FAIL: $1: the products did not all reach the stand-in library: $(gemms $1), $(libs $1)"; fails=1; }; }
# 1.
run off0 "${card[@]}" VGPU_HOST_GPU_LTQUEUE=0 || { echo "FAIL: the run with the switch off failed"; tail -5 "$work/off0.err"; fails=1; }
same off off0 "the switch off"; ok off0
# 2.
run dflt "${card[@]}" || { echo "FAIL: the run with the switch unset failed"; tail -5 "$work/dflt.err"; fails=1; }
same off dflt "the switch unset"; ok dflt
libq dflt | grep -q ' queued=4 queued_lib2=0 waited=0 ' || { echo "FAIL: the switch unset: $(libq dflt)"; fails=1; }
(( $(syncs dflt) + 4 <= $(syncs off0) )) || { echo "FAIL: $(syncs dflt) waits for the stand-in card against $(syncs off0) with the switch off, 4 fewer expected"; fails=1; }
# 3. and 4.
for x in STUB_BLAS_GEMM_FAIL=1 VGPU_HOST_GPU_LIBS=0 VGPU_HOST_GPU_LIBQ=0 VGPU_HOST_GPU_DEFAULTS=0 VGPU_HOST_GPU=exact; do
  run other "${card[@]}" "$x" || { echo "FAIL: the run with $x failed"; tail -5 "$work/other.err"; fails=1; }
  same off other "$x"
done
(( fails == 0 )) && { echo "PASS: cublasLtMatmul queued on the stand-in card: waits $(syncs off0) -> $(syncs dflt)"; exit 0; }
exit 1
