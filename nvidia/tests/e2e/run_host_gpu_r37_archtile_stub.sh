#!/usr/bin/env bash
# Round 37 part D (patch 0199, docs/torchfirst-a10g-r37.md): the simulated card and the real one have different architectures, on the stand-in driver, with no card.
# host_gpu_r37_archtile.cu is built for sm_80 and sm_86; every launch goes to the card that may (VGPU_HOST_GPU_ALL=1).
#   1. a simulated sm_86 card on an sm_80 one, and the other way round: the kernels that mean the same in both images are launched on the card, with ITS image;
#      cub's, the one with another launch bound and the one with another static shared size are not, say why, and the answer is the simulator's;
#   2. the card has the simulated architecture: every kernel is launched on the card, nothing is refused;
#   3. the same program with PTX alone in it (as Ollama's CUDA 13 library): cub's and the one with another launch bound are not launched on the card.
# (The stand-in card computes nothing: a kernel that reaches it leaves the array as it was.)
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
for p in rtx3060 a100; do [[ -f "$root/nvidia/profiles/$p.yaml" ]] || { echo "SKIP: no profile nvidia/$p"; exit 0; }; done
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r37-archtile.XXXXXX")"
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") \
  "$e2e/host_gpu_r37_archtile.cu" -o "$work/prog" || { echo "FAIL: host_gpu_r37_archtile.cu does not compile"; exit 1; }
"$nvcc_bin" -std=c++17 -gencode arch=compute_80,code=compute_80 -gencode arch=compute_86,code=compute_86 -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") \
  "$e2e/host_gpu_r37_archtile.cu" -o "$work/prog-ptx" || { echo "FAIL: host_gpu_r37_archtile.cu does not compile to PTX"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0; checked=0
fail() { echo "FAIL: $*"; fails=1; }
prog=prog image=elf
# <profile> <its arch> <the card's arch> <mode> card|sim
one() {
  local tag="$prog.$2-on-$3.$4" n; checked=$((checked + 1)); : > "$work/$tag.log"
  env VGPU_GPU="nvidia/$1" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$3" STUB_MP=28 STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1 \
      VGPU_HOST_GPU_ROUTE_DIR=off VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_SAMPLE=0 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_LOG=1 \
      timeout 120 "$work/$prog" "$4" > "$work/$tag.out" 2> "$work/$tag.err" || { fail "$tag: the run failed: $(tail -3 "$work/$tag.err")"; return; }
  n=$(grep -c '^cuLaunchKernel' "$work/$tag.log")
  grep -q "arch=$2 " "$work/$tag.out" || fail "$tag: the program was told another architecture than sm_$2: $(cat "$work/$tag.out")"
  if [[ $5 == card ]]; then
    (( n == 4 )) || fail "$tag: $n of 4 launches on the card: $(grep -m2 'stays in the simulator' "$work/$tag.err")"
    [[ $image == ptx ]] || grep -q "^image elf sm_$3\$" "$work/$tag.log" || fail "$tag: the card was not given its sm_$3 image: $(grep -m2 '^image' "$work/$tag.log")"
    ! grep -q '^host_gpu_archtile:' "$work/$tag.err" || fail "$tag: a kernel was refused: $(grep -m1 '^host_gpu_archtile:' "$work/$tag.err")"
  else
    (( n == 0 )) || fail "$tag: $n launches shaped for sm_$2 ran on the card's sm_$3 build"
    grep -q '^host_gpu_archtile: refused_kernels=1 ' "$work/$tag.err" || fail "$tag: the refusal is not in the summary"
    grep -q ' wrong=0$' "$work/$tag.out" || fail "$tag: the simulator's answer: $(cat "$work/$tag.out")"
  fi
}
for m in plain thrustarg cubinit; do one rtx3060 86 80 $m card; one a100 80 86 $m card; done
for m in cub bounds shared; do one rtx3060 86 80 $m sim; one a100 80 86 $m sim; one rtx3060 86 86 $m card; one a100 80 80 $m card; done
prog=prog-ptx image=ptx
for m in plain thrustarg cubinit; do one rtx3060 86 80 $m card; done
for m in cub bounds; do one rtx3060 86 80 $m sim; one a100 80 86 $m sim; one rtx3060 86 86 $m card; done
(( fails == 0 )) || exit 1
echo "PASS: $checked runs: kernels shaped by their architecture stay off a card of another one, the others go"
