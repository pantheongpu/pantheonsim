#!/usr/bin/env bash
# The simulator's L4 and L40S profiles against what the two cards printed (AWS g6.xlarge and g6e.xlarge, 2026-12-15, CUDA 13.0.88 toolkit, driver 595.112.13,
# each file run twice, the same both times; nvidia/tests/data/card/sm89-{l4,l40s}/):
#   * cuBLAS tensor-core GEMMs (cublas_tc_gemm.cu built for sm_89): every line of the card's file is held (the 16 shapes of the first group, the splitk cases, the
#     TF32 cases, and the K sweep at the lengths the 5,604-product survey covers, TF32 lines included) except the three products the survey found of another structure ("odd": a tree
#     that is not slices of chains, nvidia/docs/cublas.md), which the profiles' tables do not hold and which are therefore NOT compared. The cards' cuts differ
#     from each other and from the A10G's (the splitk lines).
#   * tex.grad (texture_grad.cu built for sm_89) on both engines, SASS and PTX: the RTX 3060's hashes, which both cards printed byte for byte (#753).
# The tables themselves, product by product, are test_sm89_card_data's (no nvcc needed).
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
data="$root/nvidia/tests/data"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/vgpu_e2e_sm89_card_data.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
shopt -s nullglob
carts=("$shim"/libcudart.so.[0-9]*)
shopt -u nullglob
(( ${#carts[@]} )) || { echo "SKIP: libvgpucudart not built"; exit 0; }
if [[ ! -e "$shim/libcublas.so" && -z "$(ls "$shim"/libcublas.so.* 2>/dev/null)" ]]; then echo "SKIP: libvgpucublas not built"; exit 0; fi
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
nvcc_host_compiler_fix
read -r -a san_flags <<< "$(shim_sanitizer_nvcc_flags "$shim")"
"$nvcc_bin" -std=c++14 -cudart shared -arch=sm_89 -Wno-deprecated-gpu-targets "${san_flags[@]}" "$root/nvidia/tests/e2e/cublas_tc_gemm.cu" -o "$tmp/gemm" -lcublas \
  || { echo "FAIL: cublas_tc_gemm.cu does not build for sm_89"; exit 1; }
"$nvcc_bin" -std=c++17 -arch=sm_89 -cudart shared -Wno-deprecated-gpu-targets "${san_flags[@]}" "$root/nvidia/tests/e2e/texture_grad.cu" -o "$tmp/texgrad" \
  || { echo "FAIL: texture_grad.cu does not build for sm_89"; exit 1; }
if ! require_shim_libs "$shim" "$tmp/gemm"; then exit 0; fi
fails=0
# the products the survey found of another structure: not in the tables, so not compared
odd() { grep -v -e '^splitk bf16 f32 64x64x4096 NT alpha beta 1.3 0.7:' -e '^splitk f16 f16 64x128x1536 NN alpha beta:' "$1"; }
# the K sweep: the f16 and bf16 lines at the K the survey covers (64, 128, 256, 512, 1024 at 128x128; the other K are off its grid, and f16 128x128x1024 is "odd" on both
# cards), and EVERY TF32 line (K = 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024): the cards ran the tensor-core kernel from K = 16, the profiles name
# numerics.cublas_tf32_min_mnk = 2^18, and the slices the card cuts K into are table rows (nvidia/src/cublas_splitk_l{4,l40s}.inc; K = 64 is two slices of 32, which is why its
# sum differed from the plain chain's: tools/cublas_splitk/tf32_sweep.cu fitted every line bit for bit, nvidia/tests/data/card/sm89-l4/tf32/). Still NOT compared and
# unverified: the f16/bf16 lines off the grid, and every TF32 product of m n k in [2^18, 2^21) other than the rows of the tables (nvidia/docs/cublas.md)
ongrid() { grep -E ' 128x128x(64|128|256|512|1024) NN:|^tf32 f32 128x128x[0-9]+ NN:' "$1" | grep -v -e '^f16 f16 128x128x1024 NN:'; }
compare() {   # <label> <want file> <got file>
  if [[ -s "$2" ]] && diff "$2" "$3" > "$tmp/d.txt"; then echo "ok   $1 ($(wc -l < "$2") lines)"
  else echo "FAIL $1"; head -6 "$tmp/d.txt" | cut -c1-200; head -3 "$tmp/err.txt" | cut -c1-200; fails=1; fi
}
for card in l4 l40s; do
  pin="$data/card/sm89-$card/cublas_tc_gemm.txt" sweep="$data/card/sm89-$card/cublas_tc_gemm.sweep.txt"
  VGPU_QUIET=1 VGPU_GPU="nvidia/$card" LD_LIBRARY_PATH="$shim" timeout 900 "$tmp/gemm" > "$tmp/out.txt" 2> "$tmp/err.txt" || true
  odd "$pin" > "$tmp/want.txt"; odd "$tmp/out.txt" > "$tmp/got.txt"
  compare "cuBLAS tensor-core GEMMs, $card profile = the $card card" "$tmp/want.txt" "$tmp/got.txt"
  VGPU_QUIET=1 VGPU_GPU="nvidia/$card" LD_LIBRARY_PATH="$shim" timeout 900 "$tmp/gemm" --sweep > "$tmp/out.txt" 2> "$tmp/err.txt" || true
  ongrid "$sweep" > "$tmp/want.txt"; ongrid "$tmp/out.txt" > "$tmp/got.txt"
  compare "cuBLAS K sweep (on the survey's grid), $card profile = the $card card" "$tmp/want.txt" "$tmp/got.txt"
  for engine in 1 0; do
    VGPU_SASS=$engine VGPU_QUIET=1 VGPU_GPU="nvidia/$card" LD_LIBRARY_PATH="$shim" "$tmp/texgrad" > "$tmp/tg.log" 2>&1
    rc=$?
    if [[ $rc == 0 && "$(tail -n 1 "$tmp/tg.log")" == PASS ]]; then echo "ok   tex.grad, $card profile, $([[ $engine == 1 ]] && echo SASS || echo PTX) engine = the RTX 3060's hashes"
    else echo "FAIL tex.grad, $card profile, engine $engine"; grep -v " ok$" "$tmp/tg.log" | head -12; fails=1; fi
  done
  if cmp -s "$data/card/sm89-$card/texture_grad.print.txt" "$root/nvidia/tests/e2e/texture_grad_expected.inc"; then echo "ok   the $card card printed the RTX 3060's hashes"
  else echo "FAIL: $card's texture_grad --print differs from texture_grad_expected.inc"; fails=1; fi
done
(( fails == 0 ))
