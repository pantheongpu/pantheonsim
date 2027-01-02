#!/usr/bin/env bash
# Round 28 part W (patch 0079, docs/settle-r28.md): what comes back to the simulator before a library call on the card (VGPU_HOST_GPU_SETTLE2=1), with
# no card: the stand-in driver with memory (host_gpu_stub_driver.c, STUB_KEEP_MEMORY=1) whose launches succeed and compute nothing (STUB_CARD_OK=1),
# and patch 0073's stand-in libraries (host_gpu_r28_libs2_stub_lib.c: the cuFFT "transform" is out = in + 1). The program (host_gpu_r28_settle.cu) runs
# a kernel that leaves memory as it was, so the launches that go to the stand-in card only change who holds the memory; between them it makes one
# transform out of place and one in place, next to 4 MiB the transforms never name.
#   1. the switch unset: the two transforms run in the stand-in library, and before each everything the card alone holds comes back (the
#      host_gpu_settle line under VGPU_HOST_GPU_SETTLE2_STAT=1: held_calls=2, settled_mib 4 or more); no host_gpu_settle line without the stat switch;
#   2. VGPU_HOST_GPU_SETTLE2=1: the same output, and nothing comes back for the calls (settled_mib=0.000): the results stay on the card
#      (stayed_mib=1.000), the in-place operand is copied aside on the card (snaps=1), and the run pulls less in all than step 1's;
#   3. ... with VGPU_HOST_GPU_SETTLE2_SNAP=0: the same output, the in-place operand is pulled instead (in_place_pulled_mib=0.500), nothing else;
#   4. ... with VGPU_HOST_GPU_LIBS2_VERIFY=1: the simulator's result is the program's (the mode-off output), 2 calls compared;
#   5. the library fails after writing its output (STUB_LIBS2_EXEC_FAIL): the host computes both transforms from the operands as they were (the
#      mode-off output; the in-place operand, which only the card held and the library overwrote, is put back: restores=1); and failing only on the
#      second, in-place transform: the first result is the library's, the second the host's;
#   6. exact mode with the switch set: the mode-off output.
set -uo pipefail
export VGPU_HOST_GPU_DEFAULTS="${VGPU_HOST_GPU_DEFAULTS:-0}"   # (round 28 fold, patch 0090: each step pins its switches against the old defaults; step 90 of run_host_gpu_stub.sh runs the new ones)
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/rtx3060}"
yaml="$root/nvidia/profiles/${profile#nvidia/}.yaml"
[[ -f "$yaml" ]] || { echo "SKIP: no profile $profile"; exit 0; }
cc="$(sed -n 's/^compute_capability: "\([0-9]*\)\.\([0-9]*\)".*/\1\2/p' "$yaml" | head -1)"
mp="$(sed -n 's/^  multiprocessors: \([0-9]*\).*/\1/p' "$yaml" | head -1)"
shopt -s nullglob
carts=("$shim"/libcudart.so.[0-9]*); ffts=("$shim"/libcufft.so.[0-9]*)
shopt -u nullglob
(( ${#carts[@]} && ${#ffts[@]} )) || { echo "SKIP: libvgpucudart or libvgpucufft not built"; exit 0; }
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r28-settle.XXXXXX")"
export VGPU_HOST_GPU_ROUTE_DIR=off
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$e2e/host_gpu_r28_settle.cu" -o "$work/prog" -L"$shim" -lcufft \
  || { echo "FAIL: host_gpu_r28_settle.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
mkdir -p "$work/libs"
for so in libcublasLt.so.13 libcublas.so.13 libcufft.so.12; do
  "$cc_bin" -shared -fPIC -O1 -Wl,-soname,$so -o "$work/libs/$so" "$e2e/host_gpu_r28_libs2_stub_lib.c" -ldl || { echo "FAIL: the stand-in library does not compile"; exit 1; }
done
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
# The size policy as `vgpu-enterprise --mode turbo` sets it (the program's launches are 131,072 and 1,048,576 threads: over it), today's default route
# for the whole run (no exploring), the rules that would keep a process's first launches in the simulator off, and no sampling: every launch of the
# program's goes to the stand-in card.
run() {   # <tag> [env...]
  local tag=$1
  shift
  : > "$work/$tag.log"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1 \
      VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_LIBS_DIR="$work/libs" VGPU_HOST_GPU_LIBS2_DIR="$work/libs" \
      VGPU_HOST_GPU_MIN_THREADS=16384 VGPU_HOST_GPU_MIN_WORK=67108864 VGPU_HOST_GPU_ROUTE=default VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 \
      VGPU_HOST_GPU_FIT=0 VGPU_HOST_GPU_SAMPLE=0 "$@" "$work/prog" > "$work/$tag.out" 2> "$work/$tag.err"
}
settle() { grep -m1 "^host_gpu_settle: on=" "$work/$1.err"; }
libs2() { grep -m1 "^host_gpu_libs2: family=fft" "$work/$1.err"; }
field() { settle "$1" | tr ' ' '\n' | sed -n "s/^$2=//p" | head -1; }   # <tag> <name>
launches() { grep -c '^launch on' "$work/$1.log"; }
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" > "$work/off.out" 2> "$work/off.err" || { echo "FAIL: the run with the mode off failed"; tail -5 "$work/off.err"; exit 1; }
grep -q '^settle out_plus_one=0 inplace_plus_one=0 in_same=1 bystander_same=1 ' "$work/off.out" || { echo "FAIL: the mode-off output: $(cat "$work/off.out")"; exit 1; }
same() { diff -q "$work/$1.out" "$work/$2.out" > /dev/null || { echo "FAIL: $3: $(cat "$work/$2.out") (expected: $(cat "$work/$1.out"))"; fails=1; }; }
lib=(VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LIBS2=1 VGPU_HOST_GPU_LIBS2_FORCE=1)
# 1.
run before "${lib[@]}" VGPU_HOST_GPU_SETTLE2_STAT=1 || { echo "FAIL: the run with the switch unset failed"; tail -5 "$work/before.err"; fails=1; }
grep -q '^settle out_plus_one=1 inplace_plus_one=1 in_same=1 bystander_same=1 ' "$work/before.out" || { echo "FAIL: the switch unset: $(cat "$work/before.out"); $(libs2 before)"; fails=1; }
(( $(launches before) >= 6 )) || { echo "FAIL: the program's launches did not reach the stand-in card ($(launches before) of 14): this test would test nothing"; fails=1; }
settle before | grep -q ' on=0 .* held_calls=2 narrow_calls=0 ' || { echo "FAIL: the switch unset: $(settle before)"; fails=1; }
awk -v v="$(field before settled_mib)" 'BEGIN { exit !(v + 0 >= 4.0) }' || { echo "FAIL: the switch unset: the bystander did not come back before the calls: $(settle before)"; fails=1; }
run quiet "${lib[@]}" || { echo "FAIL: the run without the stat switch failed"; fails=1; }
same before quiet "the stat switch changes the output"
! grep -q '^host_gpu_settle' "$work/quiet.err" || { echo "FAIL: a host_gpu_settle line with both switches unset"; fails=1; }
# 2.
run on "${lib[@]}" VGPU_HOST_GPU_SETTLE2=1 || { echo "FAIL: the run with VGPU_HOST_GPU_SETTLE2=1 failed"; tail -5 "$work/on.err"; fails=1; }
same before on "VGPU_HOST_GPU_SETTLE2=1 changes the output"
(( $(launches on) >= 6 )) || { echo "FAIL: VGPU_HOST_GPU_SETTLE2=1: the program's launches did not reach the stand-in card ($(launches on) of 14)"; fails=1; }
settle on | grep -q ' on=1 snap=1 .* held_calls=2 narrow_calls=2 .* settled_mib=0.000 .* stayed_mib=1.000 .* snaps=1 snapped_mib=0.500 restores=0 .* in_place_pulled_mib=0.000 host_pulled_mib=0.000 ' \
  || { echo "FAIL: VGPU_HOST_GPU_SETTLE2=1: $(settle on)"; fails=1; }
libs2 on | grep -q ' card=2 host_by_rule=0 refused=0 lib_refused=0 ' || { echo "FAIL: VGPU_HOST_GPU_SETTLE2=1: $(libs2 on)"; fails=1; }
awk -v a="$(field before pulled_total_mib)" -v b="$(field on pulled_total_mib)" 'BEGIN { exit !(b + 0 < a + 0) }' \
  || { echo "FAIL: VGPU_HOST_GPU_SETTLE2=1 pulled no less in all: $(field on pulled_total_mib) MiB against $(field before pulled_total_mib)"; fails=1; }
# 3.
run nosnap "${lib[@]}" VGPU_HOST_GPU_SETTLE2=1 VGPU_HOST_GPU_SETTLE2_SNAP=0 || { echo "FAIL: the run with VGPU_HOST_GPU_SETTLE2_SNAP=0 failed"; tail -5 "$work/nosnap.err"; fails=1; }
same before nosnap "VGPU_HOST_GPU_SETTLE2_SNAP=0 changes the output"
settle nosnap | grep -q ' on=1 snap=0 .* narrow_calls=2 .* settled_mib=0.000 .* snaps=0 .* in_place_pulled_mib=0.500 host_pulled_mib=0.000 ' || { echo "FAIL: VGPU_HOST_GPU_SETTLE2_SNAP=0: $(settle nosnap)"; fails=1; }
# 4.
run verify "${lib[@]}" VGPU_HOST_GPU_SETTLE2=1 VGPU_HOST_GPU_LIBS2_VERIFY=1 || { echo "FAIL: the verify run failed"; tail -5 "$work/verify.err"; fails=1; }
same off verify "verify with VGPU_HOST_GPU_SETTLE2=1 does not give the simulator's result"
libs2 verify | grep -q ' card=0 .* verified=2 ' || { echo "FAIL: verify: $(libs2 verify)"; fails=1; }
grep -Eq '^host_gpu_libs2_verify: family=fft calls=2 calls_differing=2 .* wrong=0$' "$work/verify.err" || { echo "FAIL: verify: $(grep -m1 '^host_gpu_libs2_verify: family=fft' "$work/verify.err")"; fails=1; }
settle verify | grep -q ' narrow_calls=2 .* stayed_mib=0.000 ' || { echo "FAIL: verify: $(settle verify)"; fails=1; }
# 5.
run fail "${lib[@]}" VGPU_HOST_GPU_SETTLE2=1 STUB_LIBS2_EXEC_FAIL=11 || { echo "FAIL: the run with a library that fails after writing failed"; tail -5 "$work/fail.err"; fails=1; }
same off fail "a library that fails after writing its output"
libs2 fail | grep -Eq ' card=0 .* lib_refused=2 ' || { echo "FAIL: a failing library: $(libs2 fail)"; fails=1; }
settle fail | grep -q ' snaps=1 snapped_mib=0.500 restores=1 restored_mib=0.500 ' || { echo "FAIL: a failing library: the in-place operand was not put back: $(settle fail)"; fails=1; }
run fail2 "${lib[@]}" VGPU_HOST_GPU_SETTLE2=1 STUB_LIBS2_EXEC_FAIL=11 STUB_LIBS2_EXEC_FAIL_FROM=2 || { echo "FAIL: the run with a library that fails on its second call failed"; tail -5 "$work/fail2.err"; fails=1; }
grep -q '^settle out_plus_one=1 inplace_plus_one=0 in_same=1 bystander_same=1 ' "$work/fail2.out" || { echo "FAIL: a library that fails on its second call: $(cat "$work/fail2.out")"; fails=1; }
[[ "$(sed -n 's/.* inplace_sum=//p' "$work/fail2.out")" == "$(sed -n 's/.* inplace_sum=//p' "$work/off.out")" ]] \
  || { echo "FAIL: the in-place transform the host computed after the library failed is not the simulator's: $(cat "$work/fail2.out") (mode off: $(cat "$work/off.out"))"; fails=1; }
run fail3 "${lib[@]}" VGPU_HOST_GPU_SETTLE2=1 VGPU_HOST_GPU_SETTLE2_SNAP=0 STUB_LIBS2_EXEC_FAIL=11 || { echo "FAIL: the failing library with VGPU_HOST_GPU_SETTLE2_SNAP=0 failed"; fails=1; }
same off fail3 "a library that fails after writing its output, VGPU_HOST_GPU_SETTLE2_SNAP=0"
# 6.
run exact VGPU_HOST_GPU=exact VGPU_HOST_GPU_LIBS2=1 VGPU_HOST_GPU_LIBS2_FORCE=1 VGPU_HOST_GPU_SETTLE2=1 || { echo "FAIL: the exact-mode run failed"; fails=1; }
same off exact "exact mode with the switches set"
(( fails == 0 )) && { echo "PASS: library calls settled by their operands on the stand-in card: $(settle on | cut -d' ' -f2-16)"; exit 0; }
exit 1
