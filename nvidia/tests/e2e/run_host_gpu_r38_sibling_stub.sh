#!/usr/bin/env bash
# Round 38 part H (patch 0225, docs/pttrain-r38.md): kernels the card's image has only as a stub, on the stand-in driver, with no card. host_gpu_r38_sibling.cu is built for sm_75, sm_86
# and sm_90; every launch goes to the card that may (VGPU_HOST_GPU_ALL=1).
#   1. a simulated T4 or H100 on an sm_86 card, VGPU_HOST_GPU_SIBLING=0 or VGPU_HOST_GPU_DEFAULTS=0: no launch of such a kernel on the card, and the simulator's answer is right;
#   2. with the switch, set or by default: every launch after the driver is up goes to the card as its sibling, by that name;
#   3. a kernel with no sibling (another grid, another amount of shared memory) stays in the simulator with the switch too, and so does the simulator's answer;
#   4. the card has the simulated architecture: the program's own kernel, no sibling.
#   5. a program with code for compute_75 alone (its PTX on that card): the program's kernel is a real one there and the sibling the stub. The sibling does not go to the card, and from the
#      second launch on the program's own kernel is judged (here it stays too, for the strings of the other stub in the PTX).
#   6. a program whose two images hold one message each, equally long, of two kernels (-DEVEN): laid out alike, and still a stub, which stays in the simulator.
# nvcc 12.0 to 12.2 write the strings' addresses into the code by relocation tables linked to .nv.info, later ones into constant bank 4: every case is for both.
# (The stand-in card computes nothing: only a run with no launch on the card has the right answer.)
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
for p in t4 a10g h100; do [[ -f "$root/nvidia/profiles/$p.yaml" ]] || { echo "SKIP: no profile nvidia/$p"; exit 0; }; done
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r38-sibling.XXXXXX")"
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
asked=$(sed -nE 's/.*"fmha_cutlassF_f32_aligned_64x64_rf", ([0-9]+), [0-9]+.*/\1/p' "$root/include/vgpu/host_gpu_r38_sibling.hpp")
[[ -n $asked ]] || { echo "FAIL: the header names no shared memory for the attention kernel"; exit 1; }
"$nvcc_bin" -std=c++17 -DATTN_ASKED="$asked" -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_90,code=sm_90 -cudart shared -w --expt-relaxed-constexpr -Wno-deprecated-gpu-targets \
  $(shim_sanitizer_nvcc_flags "$shim") "$e2e/host_gpu_r38_sibling.cu" -o "$work/prog" || { echo "FAIL: host_gpu_r38_sibling.cu does not compile"; exit 1; }
"$nvcc_bin" -std=c++17 -DATTN_ASKED="$asked" -gencode arch=compute_75,code=sm_75 -gencode arch=compute_75,code=compute_75 -cudart shared -w --expt-relaxed-constexpr -Wno-deprecated-gpu-targets \
  $(shim_sanitizer_nvcc_flags "$shim") "$e2e/host_gpu_r38_sibling.cu" -o "$work/old" || { echo "FAIL: host_gpu_r38_sibling.cu does not compile for compute_75"; exit 1; }
"$nvcc_bin" -std=c++17 -DEVEN -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -cudart shared -w -Wno-deprecated-gpu-targets \
  $(shim_sanitizer_nvcc_flags "$shim") "$e2e/host_gpu_r38_sibling.cu" -o "$work/even" || { echo "FAIL: host_gpu_r38_sibling.cu does not compile with EVEN"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0; checked=0
fail() { echo "FAIL: $*"; fails=1; }
# <profile> <mode> <K=V> sim|<the kernel the card must run, a piece of its name> [the program: old, built for compute_75 alone]
one() {
  local tag="${5:-}$1.$2.${3//[^A-Za-z0-9]/_}" n; checked=$((checked + 1)); : > "$work/$tag.log"
  env VGPU_GPU="nvidia/$1" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM=86 STUB_MP=80 STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1 \
      VGPU_HOST_GPU_ROUTE_DIR=off VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_SAMPLE=0 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_LOG=1 "$3" \
      timeout 120 "$work/${5:-prog}" "$2" > "$work/$tag.out" 2> "$work/$tag.err" || { fail "$tag: the run failed: $(tail -3 "$work/$tag.err")"; return; }
  n=$(grep -c '^cuLaunchKernel' "$work/$tag.log")
  if [[ $4 == sim ]]; then
    (( n == 0 )) || fail "$tag: $n launches of a stub ran on the card"
    grep -q ' wrong=0$' "$work/$tag.out" || fail "$tag: the simulator's answer: $(cat "$work/$tag.out")"
  else
    (( n >= 3 )) || fail "$tag: $n of 4 launches on the card: $(grep -m2 'stays in the simulator' "$work/$tag.err")"
    grep -qE "^host_gpu: [^ ]*$4[^ ]*: card image .*admitted" "$work/$tag.err" || fail "$tag: the card did not run $4: $(grep -m2 'card image' "$work/$tag.err")"
  fi
}
v4=vectorized_elementwise_kernelILi4E; on=VGPU_HOST_GPU_SIBLING=1
for e in VGPU_HOST_GPU_DEFAULTS=0 VGPU_HOST_GPU_SIBLING=0; do one h100 vec8 $e sim; one t4 attn $e sim; done
one h100 vec8 $on $v4; one t4 attn $on fmha_cutlassF_f32_aligned_64x64_rf_sm80N
one h100 vec8 A=1 $v4; one t4 attn A=1 fmha_cutlassF_f32_aligned_64x64_rf_sm80N
one h100 vec8w $on sim; one t4 attnx $on sim
one a10g never $on $v4
grep -q '^host_gpu_sibling: on=1 kernels=0 ' "$work"/a10g.never.*.err || fail "a sibling was taken on a card of the simulated architecture"
for e in VGPU_HOST_GPU_DEFAULTS=0 A=1; do one t4 even $e sim even; done
one t4 attn $on sim old
grep -q '^host_gpu_sibling: on=1 kernels=1 launches=1 sent=0 unfit=1 ' "$work"/oldt4.attn.*.err || fail "old: $(grep '^host_gpu_sibling: on' "$work"/oldt4.attn.*.err)"
grep -q '^host_gpu: [^ ]*rf_sm75N[^ ]* stays in the simulator' "$work"/oldt4.attn.*.err || fail "old: the program's own kernel was not judged after its sibling"
(( fails == 0 )) || exit 1
echo "PASS: $checked runs: a kernel the card has only as a stub stays off it, and with VGPU_HOST_GPU_SIBLING its sibling runs"
