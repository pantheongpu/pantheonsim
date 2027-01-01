#!/usr/bin/env bash
# Round 37 part J (patch 0204, docs/qwen4bypass-r37.md): VGPU_HOST_GPU_LAUNCHLANE=1 on the stand-in driver (no card). What the program prints, the launches the card is given and the
# launches counted must be the same with the lane and without; with it most go by the lane; without VGPU_HOST_GPU_LAUNCHPATH or under VGPU_HOST_GPU_DEFAULTS=0 it does nothing.
# With CARD=1: on this machine's card, the memory compared with the host's own sums.
set -uo pipefail
unset VGPU_HOST_GPU_LAUNCHPATH VGPU_HOST_GPU_DRVPATH VGPU_HOST_GPU_LAUNCHLANE   # (every run names its own; one exported by the caller would switch the "old" run on)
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
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r37-lane.XXXXXX")"
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets "$e2e/host_gpu_r37_lane.cu" -o "$work/prog" || { echo "FAIL: host_gpu_r37_lane.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
card=(VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1)
[[ ${CARD:-0} == 1 ]] && card=()
fails=0
run() { local n=$1; shift; env VGPU_GPU="$profile" VGPU_THREADS=4 VGPU_QUIET=0 LD_LIBRARY_PATH="$shim" "${card[@]}" STUB_LOG="$work/$n.log" VGPU_HOST_GPU_ROUTE_DIR=off VGPU_HOST_GPU_SAMPLE=0 VGPU_HOST_GPU=turbo \
  VGPU_HOST_GPU_MIN_THREADS=1 VGPU_HOST_GPU_MIN_WORK=1 VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_PASSTHRU_N=4 "$@" "$work/prog" 200 "${CARD:-0}" > "$work/$n.out" 2> "$work/$n.err" || { echo "FAIL: the $n run failed"; tail -n 25 "$work/$n.out"; grep -v "^host_gpu" "$work/$n.err" | tail -n 5; fails=1; }; }
line() { grep -m1 '^host_gpu_launchlane:' "$work/$1.err"; }
counted() { grep -m1 -oE '[0-9]+ launches ran on the card, [0-9]+ in the simulator' "$work/$1.err"; }
given() { if [[ ${CARD:-0} == 1 ]]; then counted "$1"; else grep -c '^cuLaunchKernel' "$work/$1.log"; fi; }
run off VGPU_HOST_GPU_LAUNCHPATH=1 VGPU_HOST_GPU_LAUNCHLANE=0
run on VGPU_HOST_GPU_LAUNCHPATH=1 VGPU_HOST_GPU_LAUNCHLANE=1
run alone VGPU_HOST_GPU_LAUNCHPATH=0 VGPU_HOST_GPU_LAUNCHLANE=1
run old VGPU_HOST_GPU_DEFAULTS=0
for n in on alone old; do diff "$work/off.out" "$work/$n.out" > "$work/diff" || { echo "FAIL: the $n run prints other lines: $(cat "$work/diff")"; fails=1; }; done
[[ "$(given on)" == "$(given off)" ]] || { echo "FAIL: the card was given $(given on) launches with the lane and $(given off) without"; fails=1; }
[[ "$(counted on)" == "$(counted off)" ]] || { echo "FAIL: counted $(counted on) with the lane, $(counted off) without"; fails=1; }
sent=$(line on | sed -nE 's/.* sent=([0-9]+).*/\1/p')
(( ${sent:-0} >= 500 )) || { echo "FAIL: ${sent:-0} launches went by the lane: $(line on)"; tail -5 "$work/on.err"; fails=1; }
for n in off alone old; do [[ -z "$(line $n)" ]] || { echo "FAIL: a host_gpu_launchlane line in the $n run"; fails=1; }; done
(( fails == 0 )) && { echo "PASS: $sent by the lane of $(counted on), the same lines without: $(line on)"; exit 0; }
exit 1
