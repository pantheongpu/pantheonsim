#!/usr/bin/env bash
# Round 36 part U (patch 0157, docs/qwen4-r36.md): VGPU_HOST_GPU_EVENTTIME on the stand-in driver (host_gpu_stub_driver.c), with no card. The stand-in's
# launches return at once and its cuCtxSynchronize takes 120 ms (STUB_SYNC_MS), so the "card's work" between two events takes 120 ms when, and only when,
# the second record waits for it. The program (host_gpu_r36_eventtime.cu) prints the time between the events.
#   1. the switch "0": no wait at a record, the time is the queueing time (under 60 ms), no host_gpu_eventtime line;
#   2. VGPU_HOST_GPU_EVENTTIME=1, and the switch unset (a default since the round 36 fold): the time holds the card's work (100 ms or more), for events of the runtime API and of the driver API;
#   3. ... events made with cudaEventDisableTiming: no record waits (waits=0) and the driver is waited for exactly as often as with the switch off;
#   4. ... a launch that fails on the card, found by the record's wait: the program is told (it exits 1), as by its own synchronize without the switch;
#   5. exact mode with the switch: the mode-off output, no wait counted. The output is the mode-off run's in every step but 4.
set -uo pipefail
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
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r36-eventtime.XXXXXX")"
export VGPU_HOST_GPU_ROUTE_DIR=off
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$e2e/host_gpu_r36_eventtime.cu" -o "$work/prog" -L"$shim" -lcuda \
  || { echo "FAIL: host_gpu_r36_eventtime.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
fail() { echo "FAIL: $*"; fails=1; }
run() {   # <tag> <rt|drv|notime> [env...]
  local tag=$1 how=$2
  shift 2
  : > "$work/$tag.log"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1 \
      STUB_SYNC_MS=120 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_MIN_THREADS=1000000000 VGPU_HOST_GPU_MIN_WORK=1000000000000000 \
      VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_SAMPLE=0 "$@" "$work/prog" "$how" > "$work/$tag.out" 2> "$work/$tag.err"
}
ms() { sed -n 's/^elapsed_ms \([0-9]*\)\..*/\1/p' "$work/$1.err"; }
line() { grep -m1 '^host_gpu_eventtime:' "$work/$1.err"; }
syncs() { grep -c '^sync on' "$work/$1.log"; }
launches() { grep -c '^cuLaunchKernel' "$work/$1.log"; }
same() { diff -q "$work/off-$2.out" "$work/$1.out" > /dev/null || fail "$1: $(cat "$work/$1.out") (expected: $(cat "$work/off-$2.out"))"; }
for how in rt drv notime; do
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" $how > "$work/off-$how.out" 2> "$work/off-$how.err" || { echo "FAIL: the run with the mode off ($how) failed: $(cat "$work/off-$how.out")"; tail -5 "$work/off-$how.err"; exit 1; }
done
card=(VGPU_HOST_GPU=turbo VGPU_HOST_GPU_ALL=1)
# 1, 2.
for how in rt drv; do
  for v in 0; do
    e=(VGPU_HOST_GPU_EVENTTIME=$v)
    run "$how-$v" $how "${card[@]}" "${e[@]}" || fail "$how, the switch $v: the run failed: $(tail -3 "$work/$how-$v.err")"
    same "$how-$v" $how
    (( $(launches "$how-$v") >= 4 )) || fail "$how, the switch $v: $(launches "$how-$v") launches on the stand-in card, this test would test nothing"
    m=$(ms "$how-$v"); [[ -n $m ]] && (( m < 60 )) || fail "$how, the switch $v: ${m:-no} ms between the events, under 60 expected (nothing waits at a record)"
    [[ -z $(line "$how-$v") ]] || fail "$how, the switch $v: $(line "$how-$v")"
  done
  run "$how-on" $how "${card[@]}" VGPU_HOST_GPU_EVENTTIME=1 || fail "$how, the switch on: the run failed: $(tail -3 "$work/$how-on.err")"
  same "$how-on" $how
  m=$(ms "$how-on"); [[ -n $m ]] && (( m >= 100 )) || fail "$how, the switch on: ${m:-no} ms between the events, 100 or more expected"
  line "$how-on" | grep -q ' on=1 waits=2 ' || fail "$how, the switch on: 2 records that waited expected: $(line "$how-on")"
  # The switch unset: on, as one of the defaults.
  run "$how-unset" $how "${card[@]}" || fail "$how, the switch unset: the run failed: $(tail -3 "$work/$how-unset.err")"
  same "$how-unset" $how
  m=$(ms "$how-unset"); [[ -n $m ]] && (( m >= 100 )) || fail "$how, the switch unset: ${m:-no} ms between the events, 100 or more expected (on by default)"
  line "$how-unset" | grep -q ' on=1 waits=2 ' || fail "$how, the switch unset: 2 records that waited expected: $(line "$how-unset")"
done
# 3.
run notime-0 notime "${card[@]}" VGPU_HOST_GPU_EVENTTIME=0 || fail "notime, the switch off: the run failed"
run notime-on notime "${card[@]}" VGPU_HOST_GPU_EVENTTIME=1 || fail "notime, the switch on: the run failed"
same notime-on notime
line notime-on | grep -q ' on=1 waits=0 ' || fail "events that cannot be timed: $(line notime-on)"
(( $(syncs notime-on) == $(syncs notime-0) )) || fail "events that cannot be timed: $(syncs notime-on) waits for the card with the switch, $(syncs notime-0) without"
# 4.
for v in 0 1; do
  run "bad-$v" rt "${card[@]}" VGPU_HOST_GPU_EVENTTIME=$v STUB_SYNC_FAIL=719 && fail "a kernel that failed on the card, the switch $v: the program was not told"
done
# 5.
run exact rt VGPU_HOST_GPU=exact VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_EVENTTIME=1 || fail "the exact-mode run failed"
same exact rt
(( fails == 0 )) && { echo "PASS: event times on the stand-in card: rt $(ms rt-0) -> $(ms rt-on) ms, drv $(ms drv-0) -> $(ms drv-on) ms"; exit 0; }
exit 1
