#!/usr/bin/env bash
# Round 38 part D (patch 0220, docs/ptdecode-r38.md): VGPU_HOST_GPU_READQ=1 on the stand-in driver (no card): small reads are queued behind the launches they follow.
#   1. "0", VGPU_HOST_GPU_DEFAULTS=0 and without VGPU_HOST_GPU_LAUNCHPATH: none is queued; 2. "1": most are, with fewer waits, the same output and the same launches;
#   3. a queued copy the driver refuses is made the old way; 4. a kernel that failed on the card is reported at the read, with the switch as without.
# With CARD=1: on this machine's card, the values compared with the host's own sums (steps 1 and 2).
set -uo pipefail
unset VGPU_HOST_GPU_LAUNCHPATH VGPU_HOST_GPU_LAUNCHLANE VGPU_HOST_GPU_READQ VGPU_HOST_GPU_DEFAULTS   # (every run names its own)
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
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r38-readq.XXXXXX")"
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets "$e2e/host_gpu_r38_readq.cu" -o "$work/prog" || { echo "FAIL: host_gpu_r38_readq.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
card=(VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1)
[[ ${CARD:-0} == 1 ]] && card=()
fails=0
fail() { echo "FAIL: $*"; fails=1; }
run() { local n=$1; shift; env VGPU_GPU="$profile" VGPU_THREADS=4 VGPU_QUIET=0 LD_LIBRARY_PATH="$shim" "${card[@]}" STUB_LOG="$work/$n.log" VGPU_HOST_GPU_ROUTE_DIR=off VGPU_HOST_GPU_SAMPLE=0 VGPU_HOST_GPU=turbo \
  VGPU_HOST_GPU_MIN_THREADS=1 VGPU_HOST_GPU_MIN_WORK=1 VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_PASSTHRU_N=4 "$@" timeout 120 "$work/prog" 200 "${CARD:-0}" > "$work/$n.out" 2> "$work/$n.err"; echo $? > "$work/$n.rc"; }
line() { grep -m1 '^host_gpu_readq:' "$work/$1.err"; }
val() { sed -nE "s/.* $2=([0-9]+).*/\1/p" <<< " $1"; }
counted() { grep -m1 -oE '[0-9]+ launches ran on the card, [0-9]+ in the simulator' "$work/$1.err"; }
syncs() { grep -c '^sync on' "$work/$1.log"; }
run off VGPU_HOST_GPU_READQ=0
run on VGPU_HOST_GPU_READQ=1
run old VGPU_HOST_GPU_DEFAULTS=0
run alone VGPU_HOST_GPU_READQ=1 VGPU_HOST_GPU_LAUNCHPATH=0
for n in off on old alone; do [[ $(cat "$work/$n.rc") == 0 ]] || fail "the $n run: $(cat "$work/$n.out") $(grep -v '^host_gpu' "$work/$n.err" | tail -n 3)"; diff "$work/off.out" "$work/$n.out" > /dev/null || fail "the $n run prints $(cat "$work/$n.out"), not $(cat "$work/off.out")"; done
for n in off old; do [[ -z "$(line $n)" ]] || fail "a host_gpu_readq line in the $n run"; done
q=$(val "$(line on)" queued)
(( ${q:-0} >= 100 )) || fail "${q:-0} reads were queued: $(line on)"
[[ $(val "$(line on)" refused) == 0 ]] || fail "$(line on)"
[[ $(val "$(line alone)" queued) == 0 ]] || fail "without VGPU_HOST_GPU_LAUNCHPATH: $(line alone)"
[[ "$(counted on)" == "$(counted off)" ]] || fail "counted $(counted on) with the switch, $(counted off) without"
if [[ ${CARD:-0} != 1 ]]; then
  # 2. A queued read is followed by its wait; the old order is the wait and then the copy, which the stand-in does not write down.
  (( $(grep -c '^cuMemcpyDtoHAsync' "$work/on.log") == q )) || fail "$(grep -c '^cuMemcpyDtoHAsync' "$work/on.log") queued copies in the driver's log, $q counted"
  [[ $(grep -A1 '^cuMemcpyDtoHAsync' "$work/on.log" | grep -c '^sync on') == "$q" ]] || fail "a queued copy without its wait"
  ! grep -q '^cuMemcpyDtoHAsync' "$work/off.log" || fail "a queued copy with the switch off"
  (( $(syncs on) <= $(syncs off) )) || fail "$(syncs on) waits with the switch, $(syncs off) without"
  # 3.
  run refused VGPU_HOST_GPU_READQ=1 STUB_DTOH_ASYNC_FAIL=1
  [[ $(cat "$work/refused.rc") == 0 ]] || fail "refused copies: $(cat "$work/refused.out")"
  diff "$work/off.out" "$work/refused.out" > /dev/null || fail "refused copies: $(cat "$work/refused.out")"
  (( $(val "$(line refused)" refused) >= 100 && $(val "$(line refused)" queued) == 0 )) || fail "refused copies: $(line refused)"
  # 4.
  run bad0 VGPU_HOST_GPU_READQ=0 STUB_SYNC_FAIL=700
  run bad1 VGPU_HOST_GPU_READQ=1 STUB_SYNC_FAIL=700
  [[ $(cat "$work/bad0.rc") != 0 && $(cat "$work/bad1.rc") == "$(cat "$work/bad0.rc")" ]] || fail "a failed kernel: status $(cat "$work/bad1.rc") with the switch, $(cat "$work/bad0.rc") without"
  grep -q 'failed on the card (error 700)' "$work/bad1.err" || fail "a failed kernel is not reported: $(tail -n 3 "$work/bad1.err")"
fi
(( fails == 0 )) && { echo "PASS: $(line on) of $(counted on)"; exit 0; }
exit 1
