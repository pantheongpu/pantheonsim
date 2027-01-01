#!/usr/bin/env bash
# Round 37 part I (patch 0211, docs/coldrun-r37.md): the time of a run that the engine stopped is not a price in the router's record. host_gpu_r37_stopped.cu on the
# stand-in driver, no card. Host memory runs out where it is told to: VGPU_MEMORY_RAM_MB with a spill directory that does not exist gives the error the reserve gives.
#   1. memory: the first run stops. No priced run is in the record, the default and the cpu policy are set aside, which is said, and the next run is one of the card;
#      with other limits the marks go, which is said; with no card at all the program still runs as it does without a record;
#   2. memory, caught by the program, which then runs for longer than before: a first run like any other;
#   3. a kernel's bad address: nothing is left of the run, the next one is a first run again;
#   4. memory in a run whose policy has run whole before: the record keeps its prices and sets nothing aside.
set -uo pipefail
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
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r37-stopped.XXXXXX")"
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets "$e2e/host_gpu_r37_stopped.cu" -o "$work/prog" || { echo "FAIL: host_gpu_r37_stopped.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
fail() { echo "FAIL: $*"; fails=1; }
# <record> <tag> <status expected> [env...]
run() {
  local rec=$1 tag=$2 want=$3 rc
  shift 3
  : > "$work/$tag.log"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP=28 STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1 \
      VGPU_HOST_GPU_ROUTE_DIR="$work/$rec" VGPU_HOST_GPU_HISTORY="$work/hist-$rec" VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_SAMPLE=0 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_DEFAULTS=1 \
      VGPU_HOST_GPU_LOG=1 VGPU_MEMO=0 VGPU_HOST_GPU_MIN_THREADS=16384 VGPU_HOST_GPU_MIN_WORK=67108864 "$@" timeout 120 "$work/prog" > "$work/$tag.out" 2> "$work/$tag.err"
  rc=$?
  (( rc == want )) || fail "$tag: status $rc, not $want: $(cat "$work/$tag.out") $(tail -2 "$work/$tag.err")"
}
short=(VGPU_MEMORY_RAM_MB=40 VGPU_MEMORY_DIR="$work/no-such-directory")
plan() { grep -m1 -o '^host_gpu_route2: on=3 plan=[a-z]* policy=[a-z]*' "$work/$1.err"; }
rows() { cat "$work/$1"/*.route3 2> /dev/null | awk '$1 == "P" { printf "%s:n=%s,lost=%s ", $3, $4, $10 }'; }
run r1 mem1 3 "${short[@]}"
grep -q '^stopped by cudaErrorMemoryAllocation$' "$work/mem1.out" || fail "step 1: the program was not stopped by memory: $(cat "$work/mem1.out")"
grep -q '^host_gpu_route2_stopped: by=memory' "$work/mem1.err" || fail "step 1: the run was taken for a whole one"
[[ "$(rows r1)" == "0:n=0,lost=3 2:n=0,lost=3 " ]] || fail "step 1: the record says $(rows r1)"
grep -q '^host_gpu: route: the host had no more memory' "$work/mem1.err" || fail "step 1: the mark was not said"
cp -r "$work/r1" "$work/r1b"
! grep -q '^host_gpu_history: .* after=' "$work/mem1.err" || fail "step 1: the stopped run went into the program's history: $(grep -m1 '^host_gpu_history: .* after=' "$work/mem1.err")"
run r1 mem2 0 "${short[@]}"
[[ "$(plan mem2)" == *"plan=trial policy=card" ]] || fail "step 1: the next run was $(plan mem2)"
[[ "$(rows r1)" == *"1:n=1,lost=0 "* && "$(rows r1)" == *"0:n=0,lost=3 "* ]] || fail "step 1: after the card's run the record says $(rows r1)"
run r1 mem3 0
grep -q '^host_gpu: route: an earlier run of this program ran out of host memory' "$work/mem3.err" || fail "step 1: other limits, and the mark's end was not said"
[[ "$(rows r1)" != *lost=3* ]] || fail "step 1: with other limits: $(plan mem3), $(rows r1)"
run r1b nocard 0 VGPU_HOST_GPU_LIBCUDA="$work/no-such-driver.so"
run none plain 0 VGPU_HOST_GPU=off
cmp -s "$work/nocard.out" "$work/plain.out" || fail "step 1: with no card: $(cat "$work/nocard.out"), and $(cat "$work/plain.out") in the simulator"
run r2 rec1 0 "${short[@]}" STOP_MODE=recover
grep -q '^caught cudaErrorMemoryAllocation$' "$work/rec1.out" || fail "step 2: nothing was caught"
! grep -q '^host_gpu_route2_stopped:' "$work/rec1.err" || fail "step 2: a program that went on was taken for a stopped one"
[[ "$(rows r2)" != *lost=3* ]] || fail "step 2: the record says $(rows r2)"
run r3 flt1 3 STOP_MODE=fault
grep -q '^host_gpu_route2_stopped: by=fault' "$work/flt1.err" || fail "step 3: the run was taken for a whole one"
[[ -z "$(rows r3)" ]] || fail "step 3: the record says $(rows r3)"
run r3 flt2 0
[[ "$(plan flt2)" == *plan=cold* ]] || fail "step 3: the next run was $(plan flt2)"
# (the card is made slow, 5 ms a wait: the program costs the same with every policy otherwise, about 0.09 s, a busy host decides which one the fifth run gets, and with the
# card's all of it stays on the card, where host memory does not run out. The fifth run may still start as a trial or a choice of the slow card: what counts, and is checked, is that memory stops it)
for i in 1 2 3 4; do run r4 whole$i 0 STUB_SYNC_MS=5; done
before="$(rows r4)"
pol="$(plan whole4)"; pol="${pol##*policy=}"
run r4 late 3 "${short[@]}" STUB_SYNC_MS=5
grep -q '^stopped by cudaErrorMemoryAllocation$' "$work/late.out" && grep -q '^host_gpu_route2_stopped: by=memory' "$work/late.err" || fail "step 4: memory did not stop the fifth run ($(plan late)): $(cat "$work/late.out")"
[[ "$(plan late)" == *plan=cold* ]] && fail "step 4: the fifth run was a first run"
[[ "$before" == *n=[1-9]* ]] || fail "step 4: four runs priced nothing: $before"
[[ "$(rows r4)" == "$before" ]] || fail "step 4: the record went from $before to $(rows r4) ($pol, then $(plan late))"
(( fails == 0 )) && { echo "PASS: a run the engine stopped is no price"; exit 0; }
exit 1
