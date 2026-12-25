#!/usr/bin/env bash
# cooperative_groups tiles of more than one warp, which keep their scratch in
# the driver's reserved shared memory (cg_multi_warp_tiles.cu; an RTX 3060
# passes it). -O3 only for now: a -G build also needs barriers inside calls.
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
out="${TMPDIR:-/tmp}/vgpu-cg-tiles.$$"
shopt -s nullglob
carts=("$shim"/libcudart.so.[0-9]*)
shopt -u nullglob
(( ${#carts[@]} )) || { echo "SKIP: libvgpucudart not built"; exit 0; }

nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
nvcc_host_compiler_fix
trap 'rm -f "$out" "$out.log" "$out.log.diff"' EXIT

read -r -a san_flags <<< "$(shim_sanitizer_nvcc_flags "$shim")"
"$nvcc_bin" -std=c++17 -arch=sm_86 -O3 -cudart shared -Wno-deprecated-gpu-targets "${san_flags[@]}" \
     "$root/nvidia/tests/e2e/cg_multi_warp_tiles.cu" -o "$out" || { echo "FAIL: does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$out"; then exit 0; fi

log="$out.log"
VGPU_QUIET=1 VGPU_GPU=nvidia/rtx3060 LD_LIBRARY_PATH="$shim" "$out" > "$log" 2>&1
rc=$?
sed 's/^/    /' "$log"
[[ $rc == 0 && "$(tail -n 1 "$log")" == PASS ]] || { echo "FAIL: multi-warp cooperative_groups tiles"; exit 1; }

# #752 on an sm_120 card. The program checks the sm_86 layout of the reserved region's registers, so on a Blackwell card it prints its mismatches; what an RTX PRO 6000
# Blackwell Server Edition printed (AWS g7e.2xlarge, us-east-2, CUDA 13.0.88, 2026-11-29, twice, the same; also for other static and dynamic sizes) is
# begin 0, end 0x160, cap 0x400, offset_0 0x40, offset_1 0x40, whatever the kernel's shared size. The SASS engine reads end and offset_1 from driver words of bank 0
# (c[0x278], c[0x27c]) and must give the card's. (The PTX engine keeps the sm_86 formula on every profile: its shared window has no reserved region first.)
supported="$("$nvcc_bin" --list-gpu-code 2>/dev/null)"
if grep -qx sm_120 <<< "$supported"; then
  "$nvcc_bin" -std=c++17 -arch=sm_120 -O3 -cudart shared -Wno-deprecated-gpu-targets "${san_flags[@]}" \
       "$root/nvidia/tests/e2e/cg_multi_warp_tiles.cu" -o "$out" || { echo "FAIL: does not compile for sm_120"; exit 1; }
  VGPU_QUIET=1 VGPU_GPU=nvidia/rtx-pro-6000-server LD_LIBRARY_PATH="$shim" "$out" > "$log" 2>&1
  if diff "$root/nvidia/tests/data/cg_multi_warp_tiles.rtx-pro-6000-server.txt" "$log" > "$log.diff"; then echo "ok   sm_120: the reserved registers are the RTX PRO 6000's"
  else echo "FAIL: sm_120 reserved shared-memory registers differ from the card's"; sed 's/^/    /' "$log.diff" | head; exit 1; fi
else
  echo "SKIP sm_120: this nvcc does not build it"
fi
