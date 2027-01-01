#!/usr/bin/env bash
# Round 36 part V7 (patch 0185, docs/gcnfno-r36.md): VGPU_HOST_GPU_CARDMEM on the stand-in driver, with no card. The stand-in card keeps memory and its
# launches compute nothing; the program's (host_gpu_r36_cardmem.cu) leave memory as it was, so every run must print the mode-off output. It runs under the
# router's fixed card policy, with one kernel kept in the simulator (VGPU_HOST_GPU_SIM_NAMES) so that chunks are kept across a launch of its.
#   1. "0" and VGPU_HOST_GPU_DEFAULTS=0: no host_gpu_cardmem line, fewer than 8 copies on the card; unset: every part on (a default since round 37);
#   2. each part alone; 3. 1: the 8 copies and all 17 fills on the card, small reads answered without their chunk;
#   4. with VGPU_HOST_GPU_THIN=0 nothing is done on the card; 5. exact mode with the switch: the mode-off output;
#   6. beside lazy pulls (MEMTRACK, which the card policy brings): the part lazy; 7. the same with the simulator's launches between the steps.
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
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r36-cardmem.XXXXXX")"
export VGPU_HOST_GPU_ROUTE_DIR=off
unset VGPU_HOST_GPU_CARDMEM VGPU_HOST_GPU_DEFAULTS   # (the runs below set them)
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$e2e/host_gpu_r36_cardmem.cu" -o "$work/prog" \
  || { echo "FAIL: host_gpu_r36_cardmem.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0; ARG=
fail() { echo "FAIL: $*"; fails=1; }
run() {   # <tag> [env...]
  local tag=$1
  shift
  : > "$work/$tag.log";
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=0 \
      STUB_KEEP_MEMORY=1 STUB_CARD_OK=1 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" \
      VGPU_HOST_GPU_MIN_THREADS=1000000000 VGPU_HOST_GPU_MIN_WORK=1000000000000000 VGPU_HOST_GPU_KEEP=1 VGPU_HOST_GPU_SIM_NAMES=simtouch \
      VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_SAMPLE=0 "$@" timeout 120 "$work/prog" $ARG > "$work/$tag.out" 2> "$work/$tag.err" \
    || fail "$tag: the run failed: $(tail -3 "$work/$tag.err")"
}
same() { diff -q "$work/off.out" "$work/$1.out" > /dev/null || fail "$1: $(cat "$work/$1.out") (expected: $(cat "$work/off.out"))"; }
thin() { grep -m1 '^host_gpu_thin:' "$work/$1.err"; }
mem() { grep -m1 '^host_gpu_cardmem:' "$work/$1.err"; }
val() { sed -n "s/.* $2=\([0-9]*\).*/\1/p" <<< " $1"; }
launches() { grep -c '^launch on\|^cuLaunchKernel' "$work/$1.log"; }
card=(VGPU_HOST_GPU=turbo VGPU_HOST_GPU_ROUTE=card)
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" > "$work/off.out" 2> "$work/off.err" || { echo "FAIL: the run with the mode off failed: $(cat "$work/off.out")"; tail -5 "$work/off.err"; exit 1; }
grep -q '^reads=' "$work/off.out" || fail "the mode-off output: $(cat "$work/off.out")"
# 1.
run zero "${card[@]}" VGPU_HOST_GPU_CARDMEM=0
run unset "${card[@]}"
run dflt0 "${card[@]}" VGPU_HOST_GPU_DEFAULTS=0
same zero; same unset; same dflt0
(( $(launches zero) >= 40 )) || fail "zero: $(launches zero) launches on the stand-in card, this test would test nothing"
for t in zero dflt0; do [[ -z $(mem $t) ]] || fail "$t: $(mem $t)"; done
mem unset | grep -q ' keep=1 bar=1 fill=1 read=1 queue=1 lazy=1 ' || fail "unset: a default since round 37 (docs/cardmem-120-r37.md), but: $(mem unset)"
(( $(val "$(thin zero)" copies) < 8 )) || fail "zero: every copy was made on the card already, this test would test nothing: $(thin zero)"
# 2.
for p in keep bar fill read queue lazy; do
  run $p "${card[@]}" VGPU_HOST_GPU_CARDMEM=$p VGPU_HOST_GPU_MEMTRACK=0   # (as round 36 measured them: no lazy pulls)
  same $p
  mem $p | grep -q " $p=1 " || fail "$p: $(mem $p)"
done
grep -q '^host_gpu_memtrack: lazy=1' "$work/zero.err" && lazy=1 || { lazy=0; echo "note: no lazy pulls here (no userfaultfd): steps 6 and 7 test less"; }
(( $(val "$(mem fill)" fills) > 0 )) || fail "fill: $(mem fill)"
(( $(val "$(mem read)" exact_reads) > 0 )) || fail "read: $(mem read)"
# 3.
run all "${card[@]}" VGPU_HOST_GPU_CARDMEM=1
same all
(( $(val "$(thin all)" copies) == 8 )) || fail "all: 8 copies on the card expected: $(thin all)"
(( $(val "$(mem all)" fills) == 17 )) || fail "all: 17 fills on the card expected: $(mem all)"
(( $(val "$(mem all)" exact_reads) >= 8 )) || fail "all: 8 small reads without their chunk expected: $(mem all)"
# 4.
run user "${card[@]}" VGPU_HOST_GPU_CARDMEM=1 VGPU_HOST_GPU_THIN=0
same user
[[ -z $(thin user) ]] || fail "VGPU_HOST_GPU_THIN=0: $(thin user)"
# 5.
run exact VGPU_HOST_GPU=exact VGPU_HOST_GPU_CARDMEM=1
same exact
# 6. (round 37) Lazy pulls: the first launch of the simulator's starts them; the five parts of round 36 then make nothing on the card, lazy lets them go on.
if (( lazy )); then
  run five "${card[@]}" VGPU_HOST_GPU_CARDMEM=keep,bar,fill,read,queue
  same five
  (( $(val "$(thin five)" copies) == 0 && $(val "$(mem five)" fills) == 0 )) || fail "five: without the part lazy nothing is made on the card once a chunk was left there: $(thin five) $(mem five)"
fi
# 7. (round 37) The simulator launches between the steps and reads what a queued copy or fill wrote; without and with the lazy pulls.
ARG=sim
run sim0 "${card[@]}" VGPU_HOST_GPU_CARDMEM=0; same sim0
run simall "${card[@]}" VGPU_HOST_GPU_CARDMEM=1; same simall
run simnot "${card[@]}" VGPU_HOST_GPU_CARDMEM=1 VGPU_HOST_GPU_MEMTRACK=0; same simnot
(( $(val "$(thin simall)" copies) == 8 || ! lazy )) || fail "simall: 8 copies on the card expected: $(thin simall)"
# (without lazy pulls the simulator's launches pull the copied chunks back, and patch 0166's bar sends most of the next copies the old way: each is one or the other)
c=$(val "$(thin simnot)" copies) l=$(val "$(thin simnot)" left_pulled)
(( c > 0 && c + l == 8 )) || fail "simnot: 8 copies expected, on the card or left for a chunk pulled back: $(thin simnot)"
(( ! lazy )) || grep -q '^host_gpu_memtrack: lazy=1 .* armed_chunks=[1-9]' "$work/simall.err" || fail "simall: no chunk was left on the card, this test would test nothing"
(( fails == 0 )) && { echo "PASS: the memory stays on the stand-in card: $(mem all | cut -d' ' -f2-)"; exit 0; }
exit 1
