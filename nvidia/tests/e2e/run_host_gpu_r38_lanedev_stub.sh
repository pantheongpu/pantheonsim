#!/usr/bin/env bash
# Round 38 part E1 (patch 0221, docs/proofs-a10g-r38.md): VGPU_HOST_GPU_LAUNCHLANE in a program that sees two simulated devices, on two stand-in cards (host_gpu_r38_lanedev.cu). The lane's state
# belongs to one device and is guarded by that device's lock, so with two devices no launch may take it (pass-through, which it needs, is off: r28pt::passthru_wanted's one_device). The stand-in card
# computes the kernel in its own memory: what the program prints must be the simulator's with the lane off, on and by default, and each card must be given as many launches with the lane as without.
# Should pass-through ever take several devices, the count below fails: this test must then show that two devices do not share a lane.   CARD=1: this machine's card for device 0, device 1 in the simulator.
set -uo pipefail
unset VGPU_HOST_GPU_LAUNCHPATH VGPU_HOST_GPU_DRVPATH VGPU_HOST_GPU_LAUNCHLANE   # (every run names its own)
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/a100}"
yaml="$root/nvidia/profiles/${profile#nvidia/}.yaml"
[[ -f "$yaml" ]] || { echo "SKIP: no profile $profile"; exit 0; }
cc="$(sed -n 's/^compute_capability: "\([0-9]*\)\.\([0-9]*\)".*/\1\2/p' "$yaml" | head -1)"
mp="$(sed -n 's/^  multiprocessors: \([0-9]*\).*/\1/p' "$yaml" | head -1)"
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r38-lanedev.XXXXXX")"
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets "$e2e/host_gpu_r38_lanedev.cu" -o "$work/prog" || { echo "FAIL: host_gpu_r38_lanedev.cu does not compile"; exit 1; }
"$(command -v cc || command -v gcc)" -shared -fPIC -O1 -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
card=(VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" STUB_SM="$cc" STUB_MP="$mp" STUB_DEVICES=2 STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1 STUB_CARD_BUMP=1)
[[ ${CARD:-0} == 1 ]] && card=()
fails=0
run() { local n=$1; shift; : > "$work/$n.log"; env VGPU_GPU="$profile" VGPU_DEVICE_COUNT=2 VGPU_THREADS=4 VGPU_QUIET=0 VGPU_MEMO=0 LD_LIBRARY_PATH="$shim" "${card[@]}" STUB_LOG="$work/$n.log" VGPU_HOST_GPU_ROUTE_DIR=off \
  VGPU_HOST_GPU_SAMPLE=0 VGPU_HOST_GPU_MIN_THREADS=1 VGPU_HOST_GPU_MIN_WORK=1 VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_PASSTHRU_N=4 "$@" timeout -k 5 "${LIMIT:-300}" "$work/prog" 40 > "$work/$n.out" 2> "$work/$n.err" || {
    echo "FAIL: the $n run ended with $?"; tail -n 5 "$work/$n.out"; grep -v "^host_gpu" "$work/$n.err" | tail -n 5; fails=1; }
  [[ -z "${KEEP:-}" ]] || { mkdir -p "$KEEP"; cp "$work/$n".{out,err,log} "$KEEP"/; }; }
line() { grep -m1 '^host_gpu_launchlane:' "$work/$1.err"; }
sent() { line "$1" | sed -nE 's/.* sent=([0-9]+).*/\1/p'; }
given() { grep -c "^launch on $2\$" "$work/$1.log"; }
run sim VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent VGPU_HOST_GPU=0
run off VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LAUNCHPATH=1 VGPU_HOST_GPU_LAUNCHLANE=0
run on VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LAUNCHPATH=1 VGPU_HOST_GPU_LAUNCHLANE=1
run unset VGPU_HOST_GPU=turbo
for n in off on unset; do diff "$work/sim.out" "$work/$n.out" > "$work/diff" || { echo "FAIL: the $n run prints other words than the simulator: $(head -4 "$work/diff")"; fails=1; }; done
if [[ ${CARD:-0} != 1 ]]; then
  for d in 0 1; do
    (( $(given off $d) >= 2000 )) || { echo "FAIL: card $d was given $(given off $d) launches without the lane"; fails=1; }
    [[ "$(given on $d)" == "$(given off $d)" ]] || { echo "FAIL: card $d was given $(given on $d) launches with the lane and $(given off $d) without"; fails=1; }
  done
fi
for n in on unset; do [[ "$(sent $n)" == 0 ]] || { echo "FAIL: the $n run: the lane sent $(sent $n) launches of a program with two devices: $(line $n)"; fails=1; }; done
(( fails == 0 )) && { echo "PASS: two devices, the simulator's words with the lane off, on and unset; card 0 was given $(given on 0) launches, card 1 $(given on 1), none by the lane"; exit 0; }
exit 1
