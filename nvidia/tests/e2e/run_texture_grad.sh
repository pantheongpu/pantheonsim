#!/usr/bin/env bash
# tex.grad bit for bit against an RTX 3060 (texture_grad.cu), on both engines: SASS (TXD) and PTX (VGPU_SASS=0).
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
out="${TMPDIR:-/tmp}/vgpu-texture-grad.$$"
shopt -s nullglob
carts=("$shim"/libcudart.so.[0-9]*)
shopt -u nullglob
(( ${#carts[@]} )) || { echo "SKIP: libvgpucudart not built"; exit 0; }

nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
nvcc_host_compiler_fix
trap 'rm -f "$out" "$out.log"' EXIT

read -r -a san_flags <<< "$(shim_sanitizer_nvcc_flags "$shim")"
"$nvcc_bin" -std=c++17 -arch=sm_86 -cudart shared -Wno-deprecated-gpu-targets "${san_flags[@]}" \
     "$root/nvidia/tests/e2e/texture_grad.cu" -o "$out" || { echo "FAIL: does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$out"; then exit 0; fi

log="$out.log"
for engine in 1 0; do
  echo "engine: $([[ $engine == 1 ]] && echo SASS || echo PTX)"
  VGPU_SASS=$engine VGPU_QUIET=1 VGPU_GPU=nvidia/rtx3060 LD_LIBRARY_PATH="$shim" "$out" > "$log" 2>&1
  rc=$?
  sed 's/^/    /' "$log" | tail -n 8
  [[ $rc == 0 && "$(tail -n 1 "$log")" == PASS ]] || { echo "FAIL: tex.grad"; sed 's/^/    /' "$log" | grep -v " ok$" | head -20; exit 1; }
done

# From sm_90 ptxas builds tex3DGrad as a call to a driver routine (__cuda_syscall_tex_grad_3d_v4_f32_f32) the SASS executor does not provide; such a
# module must run on its PTX, with the RTX 3060's numbers, and not on a stub that returns nothing (#753). The same program built for Hopper and
# for Blackwell (CUDA 12.8 and later) and run on those profiles must print the same hashes.
supported="$("$nvcc_bin" --list-gpu-code 2>/dev/null)"
for pair in sm_90:nvidia/h100 sm_100:nvidia/b200 sm_120:nvidia/rtx5090; do
  arch="${pair%%:*}" gpu="${pair#*:}"
  grep -qx "$arch" <<< "$supported" || { echo "SKIP $arch: this nvcc does not build it"; continue; }
  "$nvcc_bin" -std=c++17 -arch="$arch" -cudart shared -Wno-deprecated-gpu-targets "${san_flags[@]}" \
       "$root/nvidia/tests/e2e/texture_grad.cu" -o "$out" || { echo "FAIL: does not compile for $arch"; exit 1; }
  echo "$arch on $gpu"
  VGPU_QUIET=1 VGPU_GPU="$gpu" LD_LIBRARY_PATH="$shim" "$out" > "$log" 2>&1
  rc=$?
  sed 's/^/    /' "$log" | tail -n 4
  [[ $rc == 0 && "$(tail -n 1 "$log")" == PASS ]] || { echo "FAIL: tex.grad on $arch"; sed 's/^/    /' "$log" | grep -v " ok$" | head -20; exit 1; }
done

# The same hashes an RTX PRO 6000 Blackwell Server Edition printed (texture_grad --print built for sm_120 with CUDA 13.0.88, AWS g7e.2xlarge, 2026-11-29, twice, the same,
# and the card passes the program): so Blackwell's 3D tex.grad is the RTX 3060's rule (#753 for sm_120; Hopper is still unmeasured).
if cmp -s "$root/nvidia/tests/data/texture_grad.rtx-pro-6000-server.txt" "$root/nvidia/tests/e2e/texture_grad_expected.inc"; then echo "ok   the sm_120 card printed the RTX 3060's hashes"
else echo "FAIL: nvidia/tests/data/texture_grad.rtx-pro-6000-server.txt differs from texture_grad_expected.inc"; exit 1; fi
