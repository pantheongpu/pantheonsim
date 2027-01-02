#!/usr/bin/env bash
# Round 39 part b (patch 0242, docs/splitgive-r39.md): the split gives up when launches the card does not take keep moving the memory, on the stand-in driver (no card): a stand-in card of
# 600 MiB, 512 MiB live, and a program that launches a kernel kept from the card after each one of the card's (host_gpu_r39_splitgive.cu). The output must be the simulator's in every run.
#   1. with the rule off (VGPU_HOST_GPU_SPLIT_LOSS=0) every launch of the first kernel is the card's, to the end;
#   2. with it the split gives up after the 64th trip at the earliest, the host memory is given back and the rest runs in the simulator;
#   3. the run leaves a mark beside the router's record: the next run asks for no host memory at all;
#   4. a program marked "keep" goes on with the split; 5. a program whose launches are all the card's makes no trip and leaves no mark;
#   6. with lazy pulls a change of side looks only at the chunks touched since the last (VGPU_HOST_GPU_FLIPLIST=check: compared each time with a walk of all of them);
#   7. the split gives up for the share of the launches refused for good alone, whatever the trips cost;
#   8. a program with a router's record that outgrows the card leaves none: the run after giving up plans as one the router does not know, not as a trial against the record;
#   9. a program that outgrows the card after the router's first checkpoint, where the split holds: the record is what the run found (none, or an earlier run's), and the next run is no trial without the card.
set -uo pipefail
unset VGPU_HOST_GPU_SPLIT_LOSS VGPU_HOST_GPU_SPLIT_LOSS_MS VGPU_HOST_GPU_FLIPLIST VGPU_HOST_GPU_SPLIT VGPU_HOST_GPU_SPLIT_HOST_MIB VGPU_HOST_GPU_SPLIT_CARD_MIB VGPU_HOST_GPU_SPLIT_MOVE VGPU_HOST_GPU_SPLIT_AFTER   # (set by a run of all suites with the switch on: the runs here set their own)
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
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r39-splitgive.XXXXXX")"
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets "$e2e/host_gpu_r39_splitgive.cu" -o "$work/prog" || { echo "FAIL: host_gpu_r39_splitgive.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_UNMAP -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
fail() { echo "FAIL: $*"; fails=1; }
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" > "$work/off.out" 2> "$work/off.err" || { echo "FAIL: the run with the mode off failed"; exit 1; }
run() {   # <tag> <card MiB> [env...]
  local tag=$1 mib=$2 ref=off
  shift 2
  : > "$work/$tag.log"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP=28 STUB_TOTAL_MIB="$mib" STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 STUB_CARD_BUMP=1 \
      VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU=turbo VGPU_HOST_GPU_DEFAULTS=0 VGPU_HOST_GPU_VMM=1 VGPU_HOST_GPU_UNBACK=1 VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_SPLIT=1 VGPU_HOST_GPU_SPLIT_LOSS_MS=20 "$@" \
      timeout 300 "$work/prog" > "$work/$tag.out" 2> "$work/$tag.err" || fail "$tag: the run failed: $(tail -3 "$work/$tag.err")"
  [[ $tag == share ]] && { env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" GIVE_PAIRS=300 "$work/prog" > "$work/off300.out" 2> /dev/null; ref=off300; }
  cmp -s "$work/$ref.out" "$work/$tag.out" || fail "$tag: $(cat "$work/$tag.out"), and $(cat "$work/$ref.out") in the simulator"
  ! grep -qE '^(map over a mapping|unmap of no mapping|unmap under a launch|map of a part of a handle)' "$work/$tag.log" || fail "$tag: $(grep -m1 -E '^(map|unmap) ' "$work/$tag.log")"
}
launches() { grep -c '^cuLaunchKernel$' "$work/$1.log"; }
hosts() { grep -c '^mem_create in host memory$' "$work/$1.log"; }
val() { sed -n "s/^host_gpu_window_split: on=1 .*\b$2=\([0-9.]*\).*/\1/p" "$work/$1.err"; }
most() { sed -n 's/^most mapped \([0-9]*\) MiB$/\1/p' "$work/$1.log" | tail -1; }
on="VGPU_HOST_GPU_SIM_NAMES=held"
export VGPU_HOST_GPU_MIN_THREADS=16384 VGPU_HOST_GPU_MIN_WORK=67108864 VGPU_HOST_GPU_ROUTE3=1   # (the router: set aside while the split holds host memory, so that every launch is the card's)
line() { grep '^host_gpu_window_split: on' "$work/$1.err"; }
run off0 600 $on VGPU_HOST_GPU_SPLIT_LOSS=0 VGPU_HOST_GPU_ROUTE_DIR="$work/r-off0"
(( $(launches off0) >= 119 && $(hosts off0) > 0 )) && [[ "$(val off0 lost) $(val off0 gave_up)" == "0 0" ]] || fail "step 1: $(launches off0) of 120 launches on the card, $(line off0)"
export VGPU_HOST_GPU_ROUTE_DIR="$work/route"
run gave 600 $on
n=$(launches gave)
(( n >= 64 && n < 119 )) && [[ "$(val gave lost) $(val gave gave_up) $(val gave host_mib)" == "1 1 0.0" ]] || fail "step 2: $n launches on the card, $(line gave)"
grep -qE '^[0-9a-f]{16} lost$' "$work"/route/*.split || fail "step 3: no mark: $(ls "$work/route"), $(line gave)"
run next 600 $on
[[ $(hosts next) == 0 ]] && grep -q '^host_gpu_window_split: on=1 .* trips=0 .* mark=lost ' "$work/next.err" || fail "step 3: the next run: $(hosts next) pieces of host memory, $(line next)"
sed -i 's/ lost$/ keep/' "$work"/route/*.split
run keep 600 $on
[[ "$(val keep lost)" == 0 ]] && (( $(hosts keep) > 0 && $(launches keep) >= 119 )) || fail "step 4: $(launches keep) launches on the card, $(line keep)"
run clean 600 VGPU_HOST_GPU_ROUTE_DIR="$work/clean"
[[ "$(val clean trips) $(val clean lost)" == "0 0" ]] && (( $(launches clean) >= 239 )) && ! compgen -G "$work/clean/*.split" > /dev/null || fail "step 5: $(launches clean) of 240 launches on the card, $(line clean)"
# Step 6: lazy pulls, and the list of what was touched (VGPU_HOST_GPU_FLIPLIST) against a walk of all of it. Not where this machine has no lazy pulls.
lazy="$on VGPU_HOST_GPU_SPLIT_LOSS=0 VGPU_HOST_GPU_MEMTRACK=1 VGPU_HOST_GPU_MEMTRACK_USER=1"
run walk 600 $lazy VGPU_HOST_GPU_ROUTE_DIR="$work/r-walk"
flip() { sed -nE "s/^host_gpu_fliplist: .*\b$2=([0-9]+).*/\1/p" "$work/$1.err"; }
if grep -q '^host_gpu_memtrack: lazy=1 ' "$work/walk.err"; then
  run list 600 $lazy VGPU_HOST_GPU_FLIPLIST=check VGPU_HOST_GPU_ROUTE_DIR="$work/r-list"
  (( $(flip list backs) >= 100 && $(flip list outs) >= 100 && $(launches list) >= 119 )) && [[ "$(flip list wrong)" == 0 ]] || fail "step 6: $(launches list) launches on the card, $(grep '^host_gpu_fliplist' "$work/list.err")"
  (( $(flip list looked) < 20 * $(flip list backs) )) || fail "step 6: $(flip list looked) chunks looked at in $(flip list backs) changes of side of 8,192 chunks"
  [[ -z "$(flip walk outs)" ]] || fail "step 6: the list is on without its switch"
  echo "step 6: $(flip list looked) chunks looked at in $(flip list backs) changes of side"
else
  echo "step 6: skipped (no lazy pulls on this machine)"
fi
run share 600 $on VGPU_HOST_GPU_SPLIT_LOSS_MS=9000000 GIVE_PAIRS=300 VGPU_HOST_GPU_MEMTRACK=1 VGPU_HOST_GPU_MEMTRACK_USER=1 VGPU_HOST_GPU_FLIPLIST=1 VGPU_HOST_GPU_ROUTE_DIR="$work/r-share"
n7=$(launches share)
(( n7 >= 250 && n7 < 299 )) && [[ "$(val share lost)" == 1 ]] || fail "step 7: $n7 of 300 launches on the card, $(line share)"
plan() { grep '^host_gpu_route2: ' "$work/$1.err" | cut -d' ' -f2-8; }
export VGPU_HOST_GPU_ROUTE_DIR="$work/r-rec" VGPU_HOST_GPU_HISTORY="$work/h-rec"
rec() { cat "$work"/r-rec/*.route3 2>/dev/null | grep -c . || true; }
run fits 1200
r0=$(rec)
run fits2 1200
grep -q 'record=1 ' <<< "$(plan fits2)" || fail "step 8: a program that fits left no record: $(plan fits2)"
echo $((600 << 20)) > "$(ls "$work"/r-rec/*.card)"   # (the size of the card the next runs find: the driver starts for it whatever the record planned)
run outgrew 600 $on
(( $(hosts outgrew) > 0 )) || fail "step 8: the split did not start, the step sees nothing: $(plan outgrew), $(line outgrew)"
[[ "$(val outgrew lost)" == 1 ]] || fail "step 8: $(line outgrew)"
(( $(rec) < r0 )) || fail "step 8: the program that outgrew the card still has a record: $(rec) lines, $r0 before"
run after 600 $on
grep -q 'plan=cold .*record=0 ' <<< "$(plan after)" && [[ $(hosts after) == 0 ]] || fail "step 8: the run after giving up: $(plan after), $(hosts after) pieces of host memory"
export VGPU_HOST_GPU_ROUTE_DIR="$work/r-grow" VGPU_HOST_GPU_HISTORY="$work/h-grow"
grown="GIVE_GROW=256"
for k in 1 2 3; do
  run grow$k 900 $grown   # (512 MiB and the 256 kept back fit, 768 do not)
  (( $(hosts grow$k) > 0 )) && [[ "$(val grow$k aside) $(val grow$k gave_up)" == "1 0" ]] || fail "step 9, run $k: the split did not start, or did not hold: $(line grow$k)"
  [[ "$(val grow$k undone)" == 1 ]] || fail "step 9, run $k: no checkpoint was undone, the step sees nothing: $(line grow$k)"
  ! grep -q '^host_gpu: route2: the .* trial ' "$work/grow$k.err" && (( $(launches grow$k) >= 79 )) || fail "step 9, run $k: $(launches grow$k) of the 80 launches after the growth on the card, $(grep -m1 ' trial ' "$work/grow$k.err")"
  (( $(cat "$work"/r-grow/*.route3 2>/dev/null | grep -c '^R ' || true) == 0 )) || fail "step 9, run $k: a record is left"
done
run room 1200 $grown   # (the same program with room for all of it: it leaves a record, and the run that outgrows the card leaves that one alone)
was="$(grep -h '^[A-Z] ' "$work"/r-grow/*.route3)"
[[ -n "$was" ]] || fail "step 9: a program that fits left no record"
echo $((900 << 20)) > "$(ls "$work"/r-grow/*.card)"   # (as in step 8)
run grow4 900 $grown
[[ "$(val grow4 undone)" == 1 && "$(grep -h '^[A-Z] ' "$work"/r-grow/*.route3)" == "$was" ]] || fail "step 9: the run found one record and left another: $(line grow4)"
echo "step 9: $(launches grow1), $(launches grow2) and $(launches grow3) of the 80 launches after the growth on the card, no record left"
echo "given up after $n of 120 launches of the card's ($(val gave trips) trips, $(val gave lost_s) s of $(val gave trips_run_s) s)"
(( fails == 0 )) && { echo "PASS: the split gives up when refused launches keep moving the memory"; exit 0; }
exit 1
