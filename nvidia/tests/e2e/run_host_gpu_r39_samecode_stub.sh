#!/usr/bin/env bash
# Round 39 part c (patch 0253, docs/splitbig-r39.md): VGPU_HOST_GPU_SAMECODE on the stand-in driver (no card): a program built for sm_120, a GB10 (sm_121) simulated and a stand-in card of
# sm_120. FIRSTFWD gives the simulator a cut of the module (two kernels) and the card the whole of it; one kernel has a SYNCS, which BIGCARD admits only as the simulator's own. Every launch
# on the card is also run by the simulator (VGPU_HOST_GPU_VERIFY=1: the stand-in card computes nothing), so the output must be the simulator's in every run.
#   1. the switch off: the SYNCS kernel is refused, the other one is sent;
#   2. on: the card's image is still the whole module, its section is found to be the simulator's, nothing is refused, both kernels are sent;
#   3. on, BIGCARD=0: the SYNCS kernel is refused all the same (the switch admits nothing by itself);
#   4. on, a module with an image of each card's own (sm_103 simulated, an sm_100 stand-in card): two builds, refused;
#   5. on, no FIRSTFWD: one file on both sides, sent as before without the question being asked.
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r39-samecode.XXXXXX")"
trap 'rm -rf "$work"' EXIT
unset VGPU_HOST_GPU_SAMECODE VGPU_HOST_GPU_BIGCARD VGPU_HOST_GPU_ALL VGPU_HOST_GPU_FIRSTFWD VGPU_HOST_GPU_FIRSTFWD_MERC VGPU_HOST_GPU_SPLIT   # (set by a run of all suites with a switch on)
e2e="$root/nvidia/tests/e2e"
build() { "$nvcc_bin" -std=c++17 -cudart shared -w -Wno-deprecated-gpu-targets "$e2e/host_gpu_r39_samecode.cu" -o "$work/$1" "${@:2}" || { echo "FAIL: host_gpu_r39_samecode.cu does not compile ($1)"; exit 1; }; }
build p120 -DSAMECODE_SYNCS -gencode arch=compute_120,code=sm_120
build p100 -DSAMECODE_SYNCS -gencode arch=compute_100,code=sm_100 -gencode arch=compute_103,code=sm_103
"$cc_bin" -shared -fPIC -O1 -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/p120"; then exit 0; fi
fails=0
fail() { echo "FAIL: $*"; fails=1; }
run() {   # <tag> <program> <profile> <the card's sm> [env...]
  local tag=$1 prog=$2 gpu=$3 sm=$4
  shift 4
  [[ -f "$work/$prog.ref" ]] || env VGPU_GPU="$gpu" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/$prog" > "$work/$prog.ref" 2> "$work/$prog.referr" || fail "$prog: the run with the mode off failed: $(tail -3 "$work/$prog.referr")"
  : > "$work/$tag.log"
  env VGPU_GPU="$gpu" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$sm" STUB_MP=188 STUB_INIT_MS=0 STUB_CARD_OK=1 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" \
      VGPU_HOST_GPU_ROUTE_DIR="$work/route-$tag" VGPU_HOST_GPU=turbo VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_BIGCARD=1 VGPU_HOST_GPU_VERIFY=1 VGPU_HOST_GPU_FIRSTFWD=1 VGPU_HOST_GPU_FIRSTFWD_MERC=1 \
      VGPU_HOST_GPU_MIN_THREADS=1 VGPU_HOST_GPU_MIN_WORK=0 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_SAMPLE=0 VGPU_HOST_GPU_LOG=1 VGPU_QUIET=0 \
      "$@" timeout 120 "$work/$prog" > "$work/$tag.out" 2> "$work/$tag.err" || fail "$tag: the run failed: $(tail -3 "$work/$tag.err")"
  cmp -s "$work/$prog.ref" "$work/$tag.out" || fail "$tag: $(cat "$work/$tag.out"), and $(cat "$work/$prog.ref") in the simulator"
}
launches() { grep -c '^cuLaunchKernel$' "$work/$1.log"; }
val() { sed -n "s/^host_gpu_firstfwd: .*\b$2=\([0-9]*\).*/\1/p" "$work/$1.err" | head -1; }
refused() { grep -c '^host_gpu_refused: kernel=[^ ]*mix[^ ]* class=never insn=.*SYNCS' "$work/$1.err"; }
same() { sed -n "s/^host_gpu_samecode: .*\b$2=\([0-9]*\).*/\1/p" "$work/$1.err" | head -1; }
line() { echo "$(launches "$1") launches, $(refused "$1") refusals, $(grep -hE '^host_gpu_(firstfwd|bigcard|samecode):' "$work/$1.err" | cut -c1-160 | tr '\n' ' ')"; }
S=VGPU_HOST_GPU_SAMECODE=1
run off p120 nvidia/gb10 120
(( $(launches off) == 4 && $(refused off) > 0 )) && [[ -z "$(same off asked)" && "$(val off card_fatbin)" == 2 ]] || fail "step 1: $(line off)"
run on p120 nvidia/gb10 120 $S
(( $(launches on) == 8 && $(refused on) == 0 && $(same on same) > 0 && $(same on same) == $(same on asked) )) && [[ "$(val on card_fatbin) $(val on card_cut)" == "2 0" ]] || fail "step 2: $(line on)"
run nobig p120 nvidia/gb10 120 $S VGPU_HOST_GPU_BIGCARD=0
(( $(launches nobig) == 4 && $(refused nobig) > 0 )) || fail "step 3: $(line nobig)"
run other p100 nvidia/b300 100 $S
(( $(launches other) == 4 && $(refused other) > 0 && $(same other asked) > 0 && $(same other same) == 0 )) || fail "step 4: $(line other)"
run whole p120 nvidia/gb10 120 $S VGPU_HOST_GPU_FIRSTFWD=0
(( $(launches whole) == 8 && $(refused whole) == 0 && $(same whole asked) == 0 )) || fail "step 5: $(line whole)"
(( fails == 0 )) && { echo "PASS: a kernel whose code is the simulator's is admitted from another file; $(line on)"; exit 0; }
exit 1
