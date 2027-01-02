#!/usr/bin/env bash
# Round 39 part G (docs/route-r39.md) on the stand-in driver (no card): a first run of long launches that the size floor keeps, with no route record.
#   1. neither switch: every launch is the simulator's, and the floor is never passed (the remembered keep);
#   2. VGPU_HOST_GPU_FLOORAGAIN=1 (patch 0252): the floor is asked again and passed once the kernel is measured, and the cost test sends the launch by that time;
#   3. VGPU_HOST_GPU_ROUTE_RENT=0.05 (patch 0247): the router opens its card window early and launches go to the card;
#   4. short launches: neither switch changes anything;
#   5. a first run that ends before the router has judged the card (its gate set to 16 launches): the next run is the default's from start to end, and with
#      VGPU_HOST_GPU_ROUTE_CARDOPEN=1 (patch 0254) the card's trial.
set -uo pipefail
unset VGPU_HOST_GPU_FLOORAGAIN VGPU_HOST_GPU_ROUTE_RENT VGPU_HOST_GPU_ROUTE_CARDOPEN VGPU_HOST_GPU_SIMFLOOR VGPU_HOST_GPU_FAST_KEEP VGPU_HOST_GPU_DEFAULTS VGPU_HOST_GPU_ALL VGPU_HOST_GPU_LOG   # (every run names its own)
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
build="${VGPU_BUILD_DIR:-$root/build}"
shim="$build/shim"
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
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r39-firstrun.XXXXXX")"
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets "$e2e/host_gpu_r39_firstrun.cu" -o "$work/prog" || { echo "FAIL: host_gpu_r39_firstrun.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
fail() { echo "FAIL: $*"; fails=1; }
run() { local n=$1 a=$2; shift 2; env VGPU_GPU="$profile" VGPU_THREADS=4 VGPU_QUIET=0 VGPU_MEMO=0 LD_LIBRARY_PATH="$shim" VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" STUB_SM="$cc" STUB_MP="$mp" \
  STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1 VGPU_HOST_GPU_ROUTE_DIR="$work/$n" VGPU_HOST_GPU_HISTORY_DIR="$work/$n" XDG_CACHE_HOME="$work/$n" VGPU_HOST_GPU_SAMPLE=0 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_MIN_THREADS=16384 VGPU_HOST_GPU_MIN_WORK=67108864 \
  "$@" timeout 300 "$work/prog" $a > "$work/$n.out" 2> "$work/$n.err" || fail "the $n run: status $?, $(cat "$work/$n.out") $(tail -n 3 "$work/$n.err")"; }
passed() { local v; v=$(sed -nE 's/^host_gpu_keepwalk: .* floor_passed=([0-9]+).*/\1/p' "$work/$1.err" | head -1); echo "${v:-none}"; }
card() { local v; v=$(sed -nE 's/^host_gpu: ([0-9]+) launches ran on the card.*/\1/p' "$work/$1.err" | tail -1); echo "${v:-none}"; }
rent() { local v; v=$(grep -m1 '^host_gpu_route_rent:' "$work/$1.err"); echo "${v:-none}"; }
run plain "20 1048576"
[[ "$(passed plain)" == 0 && "$(rent plain)" == none ]] || fail "with neither switch: floor_passed=$(passed plain), $(rent plain)"
run floor "20 1048576" VGPU_HOST_GPU_FLOORAGAIN=1
[[ "$(passed floor)" != none ]] && (( $(passed floor) > 0 )) || fail "FLOORAGAIN: floor_passed=$(passed floor)"
(( $(card floor) > 0 && $(card plain) == 0 )) || fail "launches on the card: $(card plain) without FLOORAGAIN, $(card floor) with it"
run rent "20 1048576" VGPU_HOST_GPU_ROUTE_RENT=0.05
[[ "$(rent rent)" == *" acted=1 "* ]] || fail "ROUTE_RENT: $(rent rent)"
run quick "20 32" VGPU_HOST_GPU_FLOORAGAIN=1 VGPU_HOST_GPU_ROUTE_RENT=1
[[ "$(passed quick)" == 0 && "$(rent quick)" == *" acted=0 "* ]] || fail "short launches: floor_passed=$(passed quick), $(rent quick)"
plan() { local v; v=$(grep -m1 '^host_gpu_route2:' "$work/$1.err" | grep -oE 'plan=[a-z]+ policy=[a-z]+'); echo "${v:-none}"; }
for v in 0 1; do
  for r in 1 2; do run trap$v "24 65536 60" VGPU_HOST_GPU_ROUTE_CARDOPEN=$v VGPU_HOST_GPU_ROUTE_GATE=16 VGPU_HOST_GPU_ROUTE_GATE_S=0; mv "$work/trap$v.err" "$work/trap$v.$r.err"; done
done
[[ "$(plan trap0.1)" == "plan=cold "* && "$(plan trap1.1)" == "plan=cold "* ]] || fail "the first runs are not cold: $(plan trap0.1), $(plan trap1.1)"
[[ "$(plan trap0.2)" == "plan=steady policy=default" ]] || fail "without CARDOPEN the second run is $(plan trap0.2)"
[[ "$(plan trap1.2)" == "plan=trial policy=card" ]] || fail "with CARDOPEN the second run is $(plan trap1.2)"
(( fails == 0 )) && { echo "PASS: floor passed $(passed plain) times without the switch and $(passed floor) with it; $(rent rent); a second run: $(plan trap0.2), with CARDOPEN $(plan trap1.2)"; exit 0; }
exit 1
