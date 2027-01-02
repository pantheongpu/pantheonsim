#!/usr/bin/env bash
# Round 37 part J (patch 0204, docs/qwen4bypass-r37.md): VGPU_HOST_GPU_DRVPATH=1, a program's cuLaunchKernel by a kept launch site, on the stand-in driver (no card). The program's
# lines (its refusals among them) and the number of launches the card is given must be the same with the switch and without; with it nearly all go by a site; and without
# VGPU_HOST_GPU_LAUNCHPATH, whose card half it uses, or under VGPU_HOST_GPU_DEFAULTS=0, it does nothing.   With CARD=1: on this machine's card, results compared.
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
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r37-drvpath.XXXXXX")"
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$cc_bin" -O1 -o "$work/prog" "$e2e/host_gpu_r37_drvpath.c" "$shim/libcuda.so.1" -lpthread || { echo "FAIL: host_gpu_r37_drvpath.c does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
card=(VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1)
[[ ${CARD:-0} == 1 ]] && card=()
fails=0
run() { local n=$1; shift; env VGPU_GPU="$profile" VGPU_THREADS=4 VGPU_QUIET=0 LD_LIBRARY_PATH="$shim" "${card[@]}" STUB_LOG="$work/$n.log" VGPU_HOST_GPU_ROUTE_DIR=off VGPU_HOST_GPU_SAMPLE=0 VGPU_HOST_GPU=turbo \
  VGPU_HOST_GPU_MIN_THREADS=16384 VGPU_HOST_GPU_MIN_WORK=67108864 VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_PASSTHRU_N=4 "$@" "$work/prog" 60 "${CARD:-0}" ${OWN:-} > "$work/$n.out" 2> "$work/$n.err" || { echo "FAIL: the $n run failed"; tail -5 "$work/$n.err"; fails=1; }; }
line() { grep -m1 '^host_gpu_drvpath:' "$work/$1.err"; }
given() { if [[ ${CARD:-0} == 1 ]]; then grep -m1 -oE '[0-9]+ launches ran on the card' "$work/$1.err"; else grep -c '^cuLaunchKernel' "$work/$1.log"; fi; }
run off VGPU_HOST_GPU_LAUNCHPATH=1 VGPU_HOST_GPU_DRVPATH=0
run on VGPU_HOST_GPU_LAUNCHPATH=1 VGPU_HOST_GPU_DRVPATH=1
run alone VGPU_HOST_GPU_LAUNCHPATH=0 VGPU_HOST_GPU_DRVPATH=1
run old VGPU_HOST_GPU_DEFAULTS=0
# (round 39, patch 0246) the program's own streams, with VGPU_HOST_GPU_DRVSTREAM and without
OWN=1 run ownoff VGPU_HOST_GPU_LAUNCHPATH=1 VGPU_HOST_GPU_DRVPATH=1
OWN=1 run ownon VGPU_HOST_GPU_LAUNCHPATH=1 VGPU_HOST_GPU_DRVPATH=1 VGPU_HOST_GPU_DRVSTREAM=1
diff "$work/ownoff.out" "$work/ownon.out" > "$work/diff" || { echo "FAIL: the program's own streams print other lines: $(cat "$work/diff")"; fails=1; }
[[ "$(given ownon)" == "$(given ownoff)" ]] || { echo "FAIL: its own streams: the card was given $(given ownon) launches with the switch and $(given ownoff) without"; fails=1; }
sent_of() { line "$1" | sed -nE 's/.* sent=([0-9]+).*/\1/p'; }
(( $(sent_of ownon) >= $(sent_of ownoff) + 100 )) || { echo "FAIL: its own streams: $(sent_of ownon) launches by a site, $(sent_of ownoff) without the switch"; fails=1; }
! grep -q ', [1-9][0-9]* words wrong' "$work/ownon.out" || { echo "FAIL: wrong results: $(cat "$work/ownon.out")"; fails=1; }
for n in on alone old; do diff "$work/off.out" "$work/$n.out" > "$work/diff" || { echo "FAIL: the $n run prints other lines: $(cat "$work/diff")"; fails=1; }; done
! grep -q ', [1-9][0-9]* words wrong' "$work/on.out" || { echo "FAIL: wrong results: $(cat "$work/on.out")"; fails=1; }
[[ "$(given on)" == "$(given off)" ]] || { echo "FAIL: the card was given $(given on) launches with the switch and $(given off) without"; fails=1; }
sent=$(line on | sed -nE 's/.* sent=([0-9]+).*/\1/p')
(( ${sent:-0} >= 150 )) || { echo "FAIL: ${sent:-0} launches went by a site: $(line on)"; tail -5 "$work/on.err"; fails=1; }
for n in off alone old; do [[ -z "$(line $n)" ]] || { echo "FAIL: a host_gpu_drvpath line in the $n run"; fails=1; }; done
(( fails == 0 )) && { echo "PASS: $sent of $(given on | grep -oE '^[0-9]+') launches by a site; the same lines without: $(tr '\n' ';' < "$work/on.out")"; exit 0; }
exit 1
