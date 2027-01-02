#!/usr/bin/env bash
# Round 38 part Z (patch 0235, docs/firstreq-r38.md): VGPU_HOST_GPU_CARDKEEP on the stand-in driver (no card), with the PTX-only build of host_gpu_fit.cu; `tiny` launches one kernel three
# times and, with FIT_ATOM, another once.
#   1. the first run leaves the record of its two kernels; nothing is asked for ahead;
#   2. the second takes the worker's cut of the text and asks for the second kernel when the first is launched; the driver is given the same texts and launches, and the output is the same;
#   3. a run that launches one of the two: the other is compiled for nothing, the output and the exit are right;
#   4. CARDKEEP=0, CARDKEEP not set, and VGPU_HOST_GPU_DEFAULTS=0: none of it.
set -uo pipefail
unset VGPU_HOST_GPU_CARDKEEP VGPU_HOST_GPU_PARSEKEEP VGPU_HOST_GPU_DEFAULTS FIT_ATOM   # (every run names its own)
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
build="${VGPU_BUILD_DIR:-$root/build}"
shim="$build/shim"
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/rtx3060}"
yaml="$root/nvidia/profiles/${profile#nvidia/}.yaml"
[[ -f "$yaml" ]] || { echo "SKIP: no profile $profile"; exit 0; }
mp="$(sed -n 's/^  multiprocessors: \([0-9]*\).*/\1/p' "$yaml" | head -1)"
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
cc_bin="$(command -v cc || command -v gcc)"
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r38-firstreq.XXXXXX")"
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -cudart shared -w -Wno-deprecated-gpu-targets -gencode arch=compute_75,code=compute_75 "$e2e/host_gpu_fit.cu" -o "$work/prog" || { echo "FAIL: host_gpu_fit.cu does not compile as PTX for compute_75"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
fail() { echo "FAIL: $*"; fails=1; }
run() { local n=$1; shift; : > "$work/$n.log"; env VGPU_GPU="$profile" VGPU_THREADS=4 VGPU_QUIET=0 VGPU_MEMO=0 LD_LIBRARY_PATH="$shim" VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" STUB_LOG="$work/$n.log" STUB_SM=86 STUB_MP="$mp" STUB_INIT_MS=0 \
  STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 STUB_PTX_LOAD_MS=30 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_SAMPLE=0 VGPU_HOST_GPU_ROUTE=card VGPU_HOST_GPU_ROUTE_DIR="$work/route" VGPU_HOST_GPU_LOAD=1 VGPU_HOST_GPU_LOAD_WAIT=1 \
  VGPU_HOST_GPU_COLD=1 VGPU_HOST_GPU_COLD_WAIT=1 VGPU_HOST_GPU_PTX_CARD=1 VGPU_HOST_GPU_PARSEAHEAD=1 VGPU_LAZY_MODULE_BYTES=0 VGPU_HOST_GPU_PARSEKEEP=1 "$@" timeout 120 "$work/prog" tiny > "$work/$n.out" 2> "$work/$n.err" || fail "the $n run: status $?, $(tail -n 3 "$work/$n.err")"; }
line() { grep -m1 '^host_gpu_cardkeep:' "$work/$1.err"; }
texts() { sed -n 's/^ptx_entries //p' "$work/$1.log" | tr '\n' ' '; }
launches() { grep -c '^cuLaunchKernel$' "$work/$1.log"; }
# 1.
run first FIT_ATOM=1 VGPU_HOST_GPU_CARDKEEP=1
[[ -z "$(line first)" || "$(line first)" == *" asked=0 used=0" ]] || fail "a first run asked for kernels ahead: $(line first)"
[[ "$(texts first)" == "1 1 " && "$(launches first)" == 4 ]] || fail "the first run: texts $(texts first), $(launches first) launches"
# 2.
run second FIT_ATOM=1 VGPU_HOST_GPU_CARDKEEP=1
[[ "$(line second)" == "host_gpu_cardkeep: on=1 cuts=1 asked=1 used=1" ]] || fail "the second run: $(line second)"
[[ "$(texts second)" == "1 1 " && "$(launches second)" == 4 ]] || fail "the second run: texts $(texts second), $(launches second) launches"
# 3.
run one VGPU_HOST_GPU_CARDKEEP=1
[[ "$(line one)" == "host_gpu_cardkeep: on=1 cuts=1 asked=1 used=0" && "$(launches one)" == 3 ]] || fail "a run that launches one of the two kernels: $(line one), $(launches one) launches"
# 4.
run off FIT_ATOM=1 VGPU_HOST_GPU_CARDKEEP=0
run unset FIT_ATOM=1
run dflt0 FIT_ATOM=1 VGPU_HOST_GPU_DEFAULTS=0
run offone VGPU_HOST_GPU_CARDKEEP=0
for n in off unset dflt0; do
  [[ -z "$(line $n)" && "$(texts $n)" == "1 1 " && "$(launches $n)" == 4 ]] || fail "the $n run: $(line $n), texts $(texts $n), $(launches $n) launches"
done
for n in first second unset dflt0; do cmp -s "$work/off.out" "$work/$n.out" || fail "the $n run prints something else than the one without the switch"; done
cmp -s "$work/offone.out" "$work/one.out" || fail "a kernel compiled for nothing changes the output"
(( fails == 0 )) && { echo "PASS: $(line second); the same texts, launches and output without it"; exit 0; }
exit 1
