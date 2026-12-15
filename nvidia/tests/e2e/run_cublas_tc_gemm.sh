#!/usr/bin/env bash
# cuBLAS tensor-core GEMMs (FP16, BF16, TF32) on the simulator against real cards: nvidia/tests/e2e/cublas_tc_gemm.cu multiplies random
# matrices (fixed seed; a few shapes, transposes, alpha and beta, FP16/BF16 into FP16 and FP32, TF32 through the math mode) and prints a
# checksum of every result. The pinned files are what a real card printed, twice, the same both times (CUDA 13.0 toolkit, cuBLAS 13.x,
# 2026-11-23): cublas_tc_gemm.t4.txt (Tesla T4, AWS g4dn.xlarge, sm_75 build) and cublas_tc_gemm.a10g.txt (A10G, AWS g5.xlarge, sm_86
# build). A tensor core adds a chunk of products at once, so a half-precision product is not the sequential FP32 sum the host loops make
# (docs/matrix-numerics.md): the simulator's cuBLAS must print the card's bytes, not those of its own host loop.
#   * nvidia/t4 prints the T4's file: FP16 on the chunk-of-8 rule, BF16 as the ordinary FP32 kernel a Turing card runs (it has no BF16
#     tensor core), and a TF32 request answered with the plain FP32 product (it has no TF32 either).
#   * nvidia/a10g prints the A10G's file; nvidia/rtx3060 (sm_86, 28 multiprocessors, no split-K table) prints it except the "splitk" lines.
#   * with VGPU_TC_EXACT=0 (the sequential sums of the releases before the tensor-core rules) the T4 profile does NOT print the T4's
#     file: the check is made by the rule and by nothing else.
# What the files do not hold, and why, is in the header of cublas_tc_gemm.cu (products cuBLAS splits over K).
set -euo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
src="$root/nvidia/tests/e2e/cublas_tc_gemm.cu"
data="$root/nvidia/tests/data"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/vgpu_e2e_cublas_tc_gemm.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
if ! command -v nvcc >/dev/null 2>&1; then
  echo "SKIP: nvcc not found (e2e needs the CUDA toolkit to compile the app)"; exit 0
fi
shopt -s nullglob
cudart_libs=("$shim"/libcudart.so.[0-9]*)
shopt -u nullglob
if (( ${#cudart_libs[@]} == 0 )); then
  echo "SKIP: libvgpucudart not built (CUDA ABI headers absent at build time)"; exit 0
fi
if [[ ! -e "$shim/libcublas.so" && -z "$(ls "$shim"/libcublas.so.* 2>/dev/null)" ]]; then
  echo "SKIP: libvgpucublas not built"; exit 0
fi
san=$(shim_sanitizer_nvcc_flags "$shim")
nvcc -std=c++14 -cudart shared -arch=sm_75 -Wno-deprecated-gpu-targets $san "$src" -o "$tmp/t4" -lcublas \
  || { echo "FAIL: cublas_tc_gemm.cu does not build for sm_75"; exit 1; }
nvcc -std=c++14 -cudart shared -arch=sm_86 -Wno-deprecated-gpu-targets $san "$src" -o "$tmp/a10g" -lcublas \
  || { echo "FAIL: cublas_tc_gemm.cu does not build for sm_86"; exit 1; }
if ! require_shim_libs "$shim" "$tmp/t4"; then exit 0; fi
fails=0
# run <label> <binary> <profile> <pinned file> <expect: same|differ> [env...]
run() {
  local label=$1 bin=$2 gpu=$3 want=$4 expect=$5; shift 5
  env VGPU_QUIET=1 VGPU_GPU="nvidia/$gpu" LD_LIBRARY_PATH="$shim" "$@" timeout 900 "$bin" > "$tmp/out.txt" 2> "$tmp/err.txt" || true
  if [[ -n "${FILTER_SPLITK:-}" ]]; then   # a profile of another multiprocessor count has no split-K table: only the products that are not cut are compared
    grep -v '^splitk ' "$want" > "$tmp/want.txt"; grep -v '^splitk ' "$tmp/out.txt" > "$tmp/out2.txt"; want="$tmp/want.txt"; cp "$tmp/out2.txt" "$tmp/out.txt"
  fi
  if diff "$want" "$tmp/out.txt" > "$tmp/d.txt"; then got=same; else got=differ; fi
  if [[ $got == "$expect" ]]; then echo "ok   $label"; else
    echo "FAIL $label: output $got, wanted $expect, against $(basename "$want")"; head -6 "$tmp/d.txt" | cut -c1-200; head -3 "$tmp/err.txt" | cut -c1-200; fails=1
  fi
}
t4_pin="$data/cublas_tc_gemm.t4.txt"
[[ -n "${CUBLAS_TC_T4_PIN:-}" ]] && t4_pin="$CUBLAS_TC_T4_PIN"    # for the mutation check: another pin must fail
run "cuBLAS tensor-core GEMMs, t4 profile = the Tesla T4"               "$tmp/t4"   t4      "$t4_pin"                          same
run "cuBLAS tensor-core GEMMs, a10g profile = the A10G"                 "$tmp/a10g" a10g    "$data/cublas_tc_gemm.a10g.txt"    same
FILTER_SPLITK=1 run "cuBLAS tensor-core GEMMs, rtx3060 profile = the A10G on the products that are not cut (28 multiprocessors: no split-K table)" "$tmp/a10g" rtx3060 "$data/cublas_tc_gemm.a10g.txt" same
run "cuBLAS tensor-core GEMMs, t4 profile with VGPU_TC_EXACT=0 is not the T4" "$tmp/t4" t4  "$t4_pin"                          differ VGPU_TC_EXACT=0
# The RTX PRO 6000 Blackwell Server Edition (sm_120; AWS g7e.2xlarge, us-east-2, driver 620.70.06, CUDA 13.0.88 toolkit and cuBLAS, 2026-11-29, each file run twice, the
# same both times). cuBLAS runs cutlass_80_* mma.sync kernels there and the FP16 and BF16 sums are the Hopper rule's chain of chunks of 16, which the profile's model gives.
# Held: every FP16 and BF16 line except six products cuBLAS cuts over K (a table for that card does not exist yet: issue #734), and the K sweep of --sweep. TF32 is left
# out whole: the card's TF32 products are cut by cuBLAS too (nvidia/docs/cublas.md) and the profile keeps the host sum for them.
cut_cases() { grep -v -e 'tf32' -e '^splitk bf16 f32 64x64x4096 NT alpha beta 1.3 0.7:' -e '^splitk bf16 f32 64x128x2048 NT alpha beta:' \
  -e '^splitk bf16 f32 128x64x1536 TN alpha beta 1.3 0.7:' -e '^splitk f16 f16 64x128x1536 NN alpha beta:' -e '^splitk f16 f32 64x64x1536 TT alpha beta 1.3 0.7:' \
  -e '^splitk f16 f32 64x64x4096 NN:' "$1"; }
run_sm120() {   # <label> <pinned file> [program argument] [profile]
  env VGPU_QUIET=1 VGPU_GPU="nvidia/${4:-rtx-pro-6000-server}" LD_LIBRARY_PATH="$shim" timeout 900 "$tmp/a10g" ${3:-} > "$tmp/out120.txt" 2> "$tmp/err120.txt" || true
  cut_cases "$2" > "$tmp/want120.txt"; cut_cases "$tmp/out120.txt" > "$tmp/got120.txt"
  if [[ -s "$tmp/want120.txt" ]] && diff "$tmp/want120.txt" "$tmp/got120.txt" > "$tmp/d120.txt"; then echo "ok   $1 ($(wc -l < "$tmp/want120.txt") lines)"
  else echo "FAIL $1"; head -6 "$tmp/d120.txt" | cut -c1-200; head -3 "$tmp/err120.txt" | cut -c1-200; fails=1; fi
}
run_sm120 "cuBLAS FP16 and BF16 GEMMs, rtx-pro-6000-server profile = the RTX PRO 6000 Blackwell (sm_120)" "$data/cublas_tc_gemm.rtx-pro-6000-server.txt"
run_sm120 "cuBLAS FP16 and BF16 K sweep (16..1024), rtx-pro-6000-server profile = the RTX PRO 6000 Blackwell" "$data/cublas_tc_gemm.rtx-pro-6000-server.sweep.txt" --sweep
# The H100 PCIe (sm_90; Lambda gpu_1x_h100_pcie, 2026-12-04, driver 570.148.08, CUDA 13.0.88 cuBLAS through cuda-compat-13-0, each file run twice, the same both times). cuBLAS runs wgmma
# kernels there, and its FP16 and BF16 sums are the same chain of chunks of 16 as the sm_120 card's: every FP16 and BF16 line of the pinned files is held except the same six
# products cuBLAS cuts over K, TF32 is left out whole (cut by cuBLAS, host sum).
run_sm120 "cuBLAS FP16 and BF16 GEMMs, h100-pcie profile = the H100 PCIe (sm_90)" "$data/cublas_tc_gemm.h100-pcie.txt" "" h100-pcie
run_sm120 "cuBLAS FP16 and BF16 K sweep (16..1024), h100-pcie profile = the H100 PCIe" "$data/cublas_tc_gemm.h100-pcie.sweep.txt" --sweep h100-pcie
# The H100 SXM5 (sm_90; Lambda gpu_1x_h100_sxm5, 2026-12-15, driver 570.148.08, CUDA 13.0.88 cuBLAS through cuda-compat-13-0, each file run twice, the same both times). Its FP16 and BF16
# lines, the six cut products among them, and its K sweep are byte for byte the H100 PCIe's (132 multiprocessors against 114 made no difference there); its TF32 lines differ from the
# PCIe's, and stay out as there (the host sum).
run_sm120 "cuBLAS FP16 and BF16 GEMMs, h100 profile = the H100 SXM5 (sm_90)" "$data/cublas_tc_gemm.h100.txt" "" h100
run_sm120 "cuBLAS FP16 and BF16 K sweep (16..1024), h100 profile = the H100 SXM5" "$data/cublas_tc_gemm.h100.sweep.txt" --sweep h100
(( fails == 0 ))
