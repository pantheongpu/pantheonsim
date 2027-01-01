#!/usr/bin/env bash
# Round 38 part B (patch 0218, docs/split-r38.md): VGPU_HOST_GPU_SPLIT on the stand-in driver, no card: a stand-in card of 600 MiB and a program with 512 MiB live, which the
# card cannot hold beside what must stay free (256 MiB). host_gpu_r38_split.cu; the output must be the simulator's in every run.
#   1. without the switch no launch reaches the card and no host memory is asked for;
#   2. with it every launch does: part of the allocation is host memory, and after VGPU_HOST_GPU_SPLIT_AFTER launches what they use is moved onto the card with its bytes,
#      the card never holding more than it has;
#   3. the same without moves; 4. with too little host memory allowed the launches stay in the simulator;
#   6. a program that outgrows the card and the host's part goes on in the simulator with what the launches before wrote, and the host memory is given back;
#   7. with the router and its record (VGPU_HOST_GPU_ROUTE_DIR) kept over eight runs, two of them before it without the switch, every launch of every run but the first (which a plan without the card may have left to the simulator already) is on the card, and the record on
#      disk is as the runs without the switch left it;
#   8. a program that fits, planned without the card, does not start the card's driver;
#   9. with the launch lane and the driver's launch path on, every launch of a program that is split still passes the split's count;
#   5. on a card with room nothing is host memory, and the mappings are those of a run without the switch.
set -uo pipefail
unset VGPU_HOST_GPU_SPLIT VGPU_HOST_GPU_SPLIT_HOST_MIB VGPU_HOST_GPU_SPLIT_CARD_MIB VGPU_HOST_GPU_SPLIT_MOVE VGPU_HOST_GPU_SPLIT_AFTER   # (set by a run of all suites with the switch on: the runs here set their own)
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/rtx3060}"
yaml="$root/nvidia/profiles/${profile#nvidia/}.yaml"
[[ -f "$yaml" ]] || { echo "SKIP: no profile $profile"; exit 0; }
cc="$(sed -n 's/^compute_capability: "\([0-9]*\)\.\([0-9]*\)".*/\1\2/p' "$yaml" | head -1)"
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r38-split.XXXXXX")"
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets "$e2e/host_gpu_r38_split.cu" -o "$work/prog" || { echo "FAIL: host_gpu_r38_split.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_UNMAP -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
fail() { echo "FAIL: $*"; fails=1; }
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" > "$work/off.out" 2> "$work/off.err" || { echo "FAIL: the run with the mode off failed"; exit 1; }
run() {   # <tag> <card MiB> [env...]
  local tag=$1 mib=$2
  shift 2
  : > "$work/$tag.log"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP=28 STUB_TOTAL_MIB="$mib" STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 STUB_CARD_BUMP=1 \
      VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU=turbo VGPU_HOST_GPU_DEFAULTS=0 VGPU_HOST_GPU_VMM=1 VGPU_HOST_GPU_UNBACK=1 VGPU_HOST_GPU_LOG=1 "$@" \
      timeout 300 "$work/prog" > "$work/$tag.out" 2> "$work/$tag.err" || fail "$tag: the run failed: $(tail -3 "$work/$tag.err")"
  cmp -s "$work/off.out" "$work/$tag.out" || fail "$tag: $(cat "$work/$tag.out"), and $(cat "$work/off.out") in the simulator"
  ! grep -qE '^(map over a mapping|unmap of no mapping|unmap under a launch|map of a part of a handle)' "$work/$tag.log" || fail "$tag: $(grep -m1 -E '^(map|unmap) ' "$work/$tag.log")"
}
launches() { grep -c '^cuLaunchKernel$' "$work/$1.log"; }
hosts() { grep -c '^mem_create in host memory$' "$work/$1.log"; }
val() { sed -n "s/^host_gpu_window_split: on=1 .*\b$2=\([0-9.]*\).*/\1/p" "$work/$1.err"; }
most() { sed -n 's/^most mapped \([0-9]*\) MiB$/\1/p' "$work/$1.log" | tail -1; }
run plain 600
(( $(launches plain) == 0 && $(hosts plain) == 0 )) || fail "step 1: $(launches plain) launches on the card, $(hosts plain) pieces of host memory without the switch"
run split 600 VGPU_HOST_GPU_SPLIT=1 VGPU_HOST_GPU_SPLIT_AFTER=80
(( $(launches split) == 96 && $(hosts split) > 0 )) || fail "step 2: $(launches split) of 96 launches on the card, $(hosts split) pieces of host memory"
[[ "$(val split to_card_mib)" == 64.0 && "$(val split broken)" == 0 ]] || fail "step 2: moved to the card: $(grep '^host_gpu_window_split: on' "$work/split.err")"
(( $(most split) <= 600 )) || fail "step 2: the card held $(most split) MiB of its 600"
if [[ -f "$root/include/vgpu/host_gpu_r38_notice.hpp" ]]; then   # (patch 0227 is there: the user is told, once, and not when quiet or when nothing is in host memory)
  told() { grep -c '^host_gpu: notice: .* in host memory' "$work/$1.err"; }
  run told 600 VGPU_HOST_GPU_SPLIT=1 VGPU_HOST_GPU_NOTICE=1
  run quiet 600 VGPU_HOST_GPU_SPLIT=1 VGPU_HOST_GPU_NOTICE=1 VGPU_QUIET=1
  run roomyt 4096 VGPU_HOST_GPU_SPLIT=1 VGPU_HOST_GPU_NOTICE=1
  [[ "$(told told) $(told quiet) $(told roomyt)" == "1 0 0" ]] || fail "step 2: told $(told told) times, $(told quiet) when quiet, $(told roomyt) when it fits"
fi
run still 600 VGPU_HOST_GPU_SPLIT=1 VGPU_HOST_GPU_SPLIT_AFTER=80 VGPU_HOST_GPU_SPLIT_MOVE=0
(( $(launches still) == 96 )) && [[ "$(val still to_card_mib)" == 0.0 ]] || fail "step 3: $(launches still) launches, $(grep '^host_gpu_window_split: on' "$work/still.err")"
run short 600 VGPU_HOST_GPU_SPLIT=1 VGPU_HOST_GPU_SPLIT_HOST_MIB=64
(( $(launches short) == 0 )) || fail "step 4: $(launches short) launches on the card, with 64 MiB of host memory allowed"
[[ "$(val short gave_up)" == 1 && "$(val split gave_up)" == 0 ]] || fail "step 4: given up or not: $(grep '^host_gpu_window_split: on' "$work/short.err")"
run grown 600 VGPU_HOST_GPU_SPLIT=1 VGPU_HOST_GPU_SPLIT_HOST_MIB=256 SPLIT_GROW=512
(( $(launches grown) == 48 && $(hosts grown) > 0 )) && [[ "$(val grown gave_up)" == 1 && "$(val grown host_mib)" == 0.0 ]] || fail "step 6: $(launches grown) launches on the card, $(grep '^host_gpu_window_split: on' "$work/grown.err")"
export VGPU_HOST_GPU_MIN_THREADS=16384 VGPU_HOST_GPU_MIN_WORK=67108864 VGPU_HOST_GPU_ROUTE3=1 VGPU_HOST_GPU_ROUTE_DIR="$work/route"
run rec0 600; run rec1 600
(( $(launches rec0) == 0 && $(launches rec1) == 0 )) && compgen -G "$work/route/*" > /dev/null || fail "step 7: no record of the runs without the switch"
echo $((600 << 20)) > "$(ls "$work"/route/*.route3 | head -1 | sed 's/3$//').card"   # (as a run with the switch on that started the driver leaves it)
before="$(cat "$work"/route/* | md5sum)"
for k in 1 2 3 4 5 6 7 8; do
  run kept$k 600 VGPU_HOST_GPU_SPLIT=1
  (( $(launches kept$k) >= 95 )) && [[ "$(val kept$k aside)" == 1 ]] || fail "step 7, run $k: $(launches kept$k) of 96 launches on the card, $(grep '^host_gpu_window_split: on' "$work/kept$k.err")"
done
[[ "$(cat "$work"/route/* | md5sum)" == "$before" ]] || fail "step 7: a split run changed the router's record"
run keptgrown 600 VGPU_HOST_GPU_SPLIT=1 VGPU_HOST_GPU_SPLIT_HOST_MIB=256 SPLIT_GROW=512
grep -q '^host_gpu_route: on=1' "$work/keptgrown.err" || fail "step 7: the router is not back after giving up"
# Step 8: a program that fits, its record kept. The run the router plans without the card (its CPU trial, the third) must not start the driver for the switch's sake: that wait counts as a
# one-time cost of the trial, which then ran to its end and won (h8192 on an A10G).
export VGPU_HOST_GPU_ROUTE_DIR="$work/fit"
cpu=0
for k in 1 2 3 4; do
  run fit$k 4096 VGPU_HOST_GPU_SPLIT=1
  grep -q '^host_gpu_route2: .* policy=cpu ' "$work/fit$k.err" || continue
  cpu=1
  ! grep -q '^cuInit$' "$work/fit$k.log" || fail "step 8, run $k: a run planned without the card started its driver"
done
[[ "$(cat "$work"/fit/*.card)" == $((4096 << 20)) ]] || fail "step 8: the card's size was not written down"
(( cpu )) || fail "step 8: no run was planned without the card: the check sees nothing"
unset VGPU_HOST_GPU_MIN_THREADS VGPU_HOST_GPU_MIN_WORK VGPU_HOST_GPU_ROUTE3 VGPU_HOST_GPU_ROUTE_DIR
# Step 9: the launch lane and the driver's launch path (patch 0204) with the switch on. Launches by the lane hold no lock, and the split counts and moves under it: while host memory is in use the
# lane stays shut and every launch passes the split's count; for a program that fits it is open as without the switch.
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets "$e2e/host_gpu_r37_lane.cu" -o "$work/laneprog" || fail "host_gpu_r37_lane.cu does not compile"
"$cc_bin" -shared -fPIC -O1 -DSTUB_UNMAP -DSTUB_CARD_ALLOC -o "$work/libstublane.so" "$e2e/host_gpu_stub_driver.c" || fail "the stand-in driver does not compile"
lane() {   # <tag> [env...]
  local tag=$1; shift
  env VGPU_GPU="$profile" VGPU_THREADS=4 VGPU_QUIET=0 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP=28 STUB_INIT_MS=0 STUB_TOTAL_MIB=4096 STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 \
      VGPU_HOST_GPU_LIBCUDA="$work/libstublane.so" VGPU_HOST_GPU=turbo VGPU_HOST_GPU_ROUTE_DIR=off VGPU_HOST_GPU_SAMPLE=0 VGPU_HOST_GPU_MIN_THREADS=1 VGPU_HOST_GPU_MIN_WORK=1 VGPU_HOST_GPU_ALL=1 \
      VGPU_HOST_GPU_PASSTHRU_N=4 VGPU_HOST_GPU_LAUNCHPATH=1 VGPU_HOST_GPU_DRVPATH=1 VGPU_HOST_GPU_LAUNCHLANE=1 VGPU_HOST_GPU_VMM=1 VGPU_HOST_GPU_UNBACK=1 "$@" timeout 300 "$work/laneprog" 200 0 \
      > "$work/$tag.out" 2> "$work/$tag.err" || fail "$tag: the run failed: $(tail -3 "$work/$tag.err")"
}
by_lane() { sed -nE 's/^host_gpu_launchlane:.* sent=([0-9]+).*/\1/p' "$work/$1.err" | head -1; }
lane lane0; lane lane1 VGPU_HOST_GPU_SPLIT=1; lane lane2 VGPU_HOST_GPU_SPLIT=1 VGPU_HOST_GPU_SPLIT_CARD_MIB=257
for k in 1 2; do cmp -s "$work/lane0.out" "$work/lane$k.out" && (( $(launches lane$k) == $(launches lane0) )) || fail "step 9: run lane$k: $(launches lane$k) launches (without the switch $(launches lane0)), or other output"; done
# The lane's count is not the same from run to run: which of the first launches finds it open depends on timing (2,415 and 2,414 of 2,995 on a busy CI runner, with
# nothing else different). A shut lane sends 0 (the next check), so a few launches either way still tells the two apart.
ld=$(( $(by_lane lane1) - $(by_lane lane0) )); (( $(by_lane lane0) >= 500 && ld >= -8 && ld <= 8 )) || fail "step 9: by the lane $(by_lane lane0) without the switch, $(by_lane lane1) with it"
s="$(by_lane lane2)"; (( ${s:-0} == 0 && $(hosts lane2) > 0 )) || fail "step 9: ${s:-0} by the lane with $(hosts lane2) pieces of host memory"
(( $(val lane2 launches) == $(launches lane2) )) || fail "step 9: the split counted $(val lane2 launches) of $(launches lane2) launches"
echo "step 9: $(launches lane0) launches; by the lane: $(by_lane lane0), $(by_lane lane1) with the switch, ${s:-0} with $(hosts lane2) pieces of host memory; counted there: $(val lane2 launches)"
run roomy 4096
run roomys 4096 VGPU_HOST_GPU_SPLIT=1
(( $(launches roomy) == 96 && $(launches roomys) == 96 && $(hosts roomys) == 0 )) || fail "step 5: $(launches roomy) and $(launches roomys) launches on a card with room, $(hosts roomys) pieces of host memory"
cmp -s <(grep -E '^(mem_create|cuMemMap|cuMemUnmap|most mapped)' "$work/roomy.log") <(grep -E '^(mem_create|cuMemMap|cuMemUnmap|most mapped)' "$work/roomys.log") || fail "step 5: the card's memory is mapped otherwise with the switch"
(( fails == 0 )) && { echo "PASS: what does not fit the card lies in host memory"; exit 0; }
exit 1
