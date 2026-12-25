#!/usr/bin/env bash
# Every mma.sync and mma.sp form an RTX 3060 (sm_86) runs -- 123 of them:
# Volta's m8n8k4, f64 in each rounding mode, s8/u8/s4/u4 with .satfinite,
# .b1 .and/.xor.popc, tf32's dropped mantissa bits, and every sparse type,
# shape and selector -- hashed and compared with the hashes the GPU gave
# (nvidia/tools/gen_mma_forms.py generates the program and records them).
set -euo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
src="$root/nvidia/tests/e2e/mma_forms.cu"
out="${TMPDIR:-/tmp}/vgpu_e2e_mma_forms_$$"
if ! command -v nvcc >/dev/null 2>&1; then
  echo "SKIP: nvcc not found (e2e needs the CUDA toolkit to compile the app)"; exit 0
fi
shopt -s nullglob
cudart_libs=("$shim"/libcudart.so.[0-9]*)
shopt -u nullglob
if (( ${#cudart_libs[@]} == 0 )); then
  echo "SKIP: libvgpucudart not built (CUDA ABI headers absent at build time)"; exit 0
fi
nvcc -std=c++17 -O1 -cudart shared -arch=compute_86 -code=compute_86 \
     -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$src" -o "$out"
if ! require_shim_libs "$shim" "$out"; then rm -f "$out"; exit 0; fi
set +e
result="$(VGPU_QUIET=1 VGPU_GPU=nvidia/a10 LD_LIBRARY_PATH="$shim" "$out")"
rc=$?
set -e
echo "$result" | tail -20
# numerics.tensor_int_sat_blocks: the int8 .satfinite form clamps once after the whole K on the three cards that measured it (an H100 SXM5, an RTX PRO 6000
# Server, a B200: card hash 78eaef8c79913f66, nvidia/tests/data/card/*/native/mma_forms*), and after every 16 products on the RTX 3060 (4168a5c5ce5afb48, the
# default). The profiles with no card keep the 3060's rule: nvidia/rtx-pro-6000 must still give the 3060 hash.
s8=s8_m16n8k32_satfinite
card=78eaef8c79913f66
for p in nvidia/h100 nvidia/rtx-pro-6000-server nvidia/b200; do
  r="$(MMA_FORMS_WANT="$s8=$card" VGPU_QUIET=1 VGPU_GPU=$p LD_LIBRARY_PATH="$shim" "$out" "$s8" 2>&1)" || { echo "FAIL $p: $s8 is not the card's $card: $r"; rc=1; }
done
for p in nvidia/rtx-pro-6000 nvidia/h100-pcie nvidia/rtx3060; do
  r="$(VGPU_QUIET=1 VGPU_GPU=$p LD_LIBRARY_PATH="$shim" "$out" "$s8" 2>&1)" || { echo "FAIL $p: $s8 changed from the RTX 3060's hash: $r"; rc=1; }
done
# and the profiles' own words: once for the two with a card, nothing for the rest
for p in h100 rtx-pro-6000-server b200; do grep -q '^  tensor_int_sat_blocks: once' "$root/nvidia/profiles/$p.yaml" || { echo "FAIL $p.yaml lacks tensor_int_sat_blocks: once"; rc=1; }; done
rm -f "$out"
[[ $rc -eq 0 ]]
