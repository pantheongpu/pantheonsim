#!/usr/bin/env bash
# Round 38 part T (patch 0230, docs/routekey-r38.md): VGPU_HOST_GPU_ROUTEKEY. host_gpu_r38_routekey.cu on the stand-in driver, no card.
#   1. without the switch every seed is a first run and leaves its own record, and no families' file is written;
#   2. with it the second seed is lent the first's record and prices it; the table keeps one record;
#   3. the same command line again finds its record by itself;
#   4. another workload of the same program gives the record back, leaves it as it was, and makes its own, which the next seed of that workload is lent;
#   5. a families' file that is damaged is no file; VGPU_HOST_GPU_ROUTEKEY=0 is the switch unset.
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
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r38-routekey.XXXXXX")"
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets "$e2e/host_gpu_r38_routekey.cu" -o "$work/prog" || { echo "FAIL: host_gpu_r38_routekey.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
fail() { echo "FAIL: $*"; fails=1; }
# <record> <tag> <switch: 1, 0 or -> <seed> <n> <steps>
run() {
  local rec=$1 tag=$2 sw=() rc
  [[ $3 == - ]] || sw=(VGPU_HOST_GPU_ROUTEKEY="$3")
  : > "$work/$tag.log"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP=28 STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1 \
      VGPU_HOST_GPU_ROUTE_DIR="$work/$rec" VGPU_HOST_GPU_HISTORY="$work/hist-$rec" VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_SAMPLE=0 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_DEFAULTS=1 \
      VGPU_HOST_GPU_LOG=1 VGPU_MEMO=0 VGPU_HOST_GPU_MIN_THREADS=16384 VGPU_HOST_GPU_MIN_WORK=67108864 "${sw[@]}" timeout 120 "$work/prog" "$4" "$5" "$6" "$work/$tag.txt" > "$work/$tag.out" 2> "$work/$tag.err"
  rc=$?
  (( rc == 0 )) || fail "$tag: status $rc: $(tail -2 "$work/$tag.err")"
}
records() { cat "$work/$1"/*.route3 2> /dev/null | grep -c '^R '; }
key() { grep -m1 '^host_gpu_routekey: on=1 ' "$work/$1.err"; }
kept() { grep -h "$2" "$work/$1"/*.route3 | sort; }
for i in 1 2 3; do run off off$i - $i 64 300; done
[[ "$(records off)" == 3 ]] || fail "step 1: $(records off) records after three seeds"
[[ -z "$(ls "$work/off"/*.route3k 2> /dev/null)" && -z "$(key off3)" ]] || fail "step 1: the switch is unset and the families are kept"
for i in 1 2 3; do run on on$i 1 $i 64 300; done
[[ "$(key on1)" == *" lent=0 "* && "$(key on2)" == *" lent=1 "*" left=- "* && "$(key on3)" == *" lent=1 "*" left=- "* ]] || fail "step 2: $(key on1); $(key on2); $(key on3)"
[[ "$(records on)" == 1 ]] || fail "step 2: $(records on) records after three seeds"
grep -q '^host_gpu_route2: on=3 plan=\(trial\|choice\|steady\)' "$work/on2.err" || fail "step 2: the second seed was $(grep -m1 -o '^host_gpu_route2: on=3 plan=[a-z]*' "$work/on2.err")"
grep -q 'on3.txt\|on2.txt' "$work/on"/*.route3k && fail "step 2: arguments are in the families' file"
cp -r "$work/on" "$work/same"
mv "$work/on1.txt" "$work/first.txt"
run same on1 1 1 64 300
[[ "$(key on1)" == *" exact=1 lent=0 "* ]] || fail "step 3: $(key on1)"
first="$(sed -n 's/^R \([0-9a-f]*\) .*/\1/p' "$work/on"/*.route3)"
before="$(kept on "^[RP] $first ")"
run on big1 1 4 512 300
[[ "$(key big1)" == *" lent=0 "*" left=work "* || "$(key big1)" == *" lent=0 "*" left=memory "* ]] || fail "step 4: $(key big1)"
[[ "$(records on)" == 2 ]] || fail "step 4: $(records on) records"
[[ "$(kept on "^[RP] $first ")" == "$before" ]] || fail "step 4: the lender's record went from $before to $(kept on "^[RP] $first ")"
run on big2 1 5 512 300
[[ "$(key big2)" == *" lent=1 "*" left=- "* && "$(key big2)" != *"from=$first"* && "$(records on)" == 2 ]] || fail "step 4: the next seed: $(key big2), $(records on) records"
for f in "$work/on"/*.route3k; do head -c 200 "$f" > "$f.cut"; mv "$f.cut" "$f"; done
run on cut 1 6 64 300
[[ "$(key cut)" == *" lent=0 "* ]] || fail "step 5: $(key cut)"
run off zero 0 7 64 300
[[ -z "$(key zero)" && "$(records off)" == 4 && -z "$(ls "$work/off"/*.route3k 2> /dev/null)" ]] || fail "step 5: VGPU_HOST_GPU_ROUTEKEY=0: $(key zero), $(records off) records"
(( fails == 0 )) && { echo "PASS: a new seed is lent the program's record, another workload gives it back"; exit 0; }
exit 1
