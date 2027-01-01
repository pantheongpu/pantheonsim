#!/usr/bin/env bash
# Round 28 part Q (patch 0073, docs/libs2-r28.md): library calls on the card's own libraries (VGPU_HOST_GPU_LIBS2=1), with no card: the stand-in driver
# (host_gpu_stub_driver.c, with memory: STUB_KEEP_MEMORY=1) in the namespace patch 0061 gives the real one, and stand-in libraries in
# VGPU_HOST_GPU_LIBS2_DIR (host_gpu_r28_libs2_stub_lib.c) whose cuFFT "transform" is out = in + 1. The program (host_gpu_r28_libs2_fft.cu) runs one
# batched transform twice and prints a checksum and whether the output is the input plus one.
#   1. the switch unset (the default): the libraries are not touched, no host_gpu_libs2 line, the output is the mode-off output;
#   2. VGPU_HOST_GPU_LIBS2=1 VGPU_HOST_GPU_LIBS2_FORCE=1: both transforms run in the stand-in library (card=2, one plan), their input pushed to the card
#      and their output pulled back: the program prints out_is_in_plus_one=1;
#   3. ... with VGPU_HOST_GPU_LIBS2_VERIFY=1: the stand-in library runs, the simulator too, the simulator's result is kept (the mode-off output) and the
#      comparison is counted (calls=2, every one differing, none wrong);
#   4. the library refuses the plan (STUB_LIBS2_PLAN_FAIL): counted (lib_refused), the host computes, the output is the mode-off output;
#   5. the family switched off (VGPU_HOST_GPU_LIBS2_FFT=0), exact mode, and a library that lacks the entry points: nothing on the card, the mode-off
#      output;
#   6. the measured rule without FORCE: the first transform goes to the card (nothing is known of it yet), and the summary prints the family's line.
set -uo pipefail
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
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r28-libs2.XXXXXX")"
export VGPU_HOST_GPU_ROUTE_DIR=off
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$e2e/host_gpu_r28_libs2_fft.cu" -o "$work/fft" -L"$shim" -lcufft \
  || { echo "FAIL: host_gpu_r28_libs2_fft.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
mkdir -p "$work/libs" "$work/nosym"
for so in libcublasLt.so.13 libcublas.so.13 libcufft.so.12; do
  "$cc_bin" -shared -fPIC -O1 -Wl,-soname,$so -o "$work/libs/$so" "$e2e/host_gpu_r28_libs2_stub_lib.c" -ldl || { echo "FAIL: the stand-in library does not compile"; exit 1; }
done
# (a libcufft with none of the entry points, first in the search list of step 5's last run)
echo 'int host_gpu_r28_libs2_nothing;' > "$work/nothing.c"
"$cc_bin" -shared -fPIC -Wl,-soname,libcufft.so.12 -o "$work/nosym/libcufft.so.12" "$work/nothing.c" || { echo "FAIL: the empty library does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/fft"; then exit 0; fi
fails=0
# (The size policy `vgpu-enterprise --mode turbo` sets: with it the card keeps memory across the simulator's work, which a library call on the card needs.)
run() {   # <tag> [env...]
  local tag=$1
  shift
  : > "$work/$tag.log"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1 \
      VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_LIBS_DIR="$work/libs" VGPU_HOST_GPU_LIBS2_DIR="$work/libs" \
      VGPU_HOST_GPU_MIN_THREADS=16384 VGPU_HOST_GPU_MIN_WORK=67108864 "$@" "$work/fft" > "$work/$tag.out" 2> "$work/$tag.err"
}
line() { grep -m1 "^host_gpu_libs2: family=fft" "$work/$1.err"; }
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/fft" > "$work/off.out" 2> "$work/off.err" || { echo "FAIL: the run with the mode off failed"; tail -5 "$work/off.err"; exit 1; }
grep -q 'out_is_in_plus_one=0' "$work/off.out" || { echo "FAIL: the mode-off output: $(cat "$work/off.out")"; exit 1; }
same() { diff -q "$work/off.out" "$work/$1.out" > /dev/null || { echo "FAIL: $2 changes the output: $(cat "$work/$1.out")"; fails=1; }; }
# 1.
run unset VGPU_HOST_GPU=turbo || { echo "FAIL: the turbo run with the switch unset failed"; tail -5 "$work/unset.err"; fails=1; }
same unset "turbo with the switch unset"
! grep -q '^host_gpu_libs2' "$work/unset.err" || { echo "FAIL: a host_gpu_libs2 line with the switch unset"; fails=1; }
# 2.
run force VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LIBS2=1 VGPU_HOST_GPU_LIBS2_FORCE=1 || { echo "FAIL: the forced run failed"; tail -5 "$work/force.err"; fails=1; }
if ! grep -q 'out_is_in_plus_one=1' "$work/force.out"; then
  echo "FAIL: the stand-in library's result did not reach the program: $(cat "$work/force.out"); $(line force); $(grep -m2 'not used' "$work/force.err")"; fails=1
  # (why: the same run with the host-GPU log on, which prints the reason each call stays on the host)
  run forcelog VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LIBS2=1 VGPU_HOST_GPU_LIBS2_FORCE=1 VGPU_HOST_GPU_LOG=1
  grep -m6 -E 'stays on the host|no write watch|did not start|host_gpu: (dead|off|turned off)' "$work/forcelog.err" | sed 's/^/  why: /'
fi
line force | grep -q ' loaded=1 .* card=2 host_by_rule=0 refused=0 lib_refused=0 verified=0 plans=1 ' || { echo "FAIL: forced: $(line force)"; fails=1; }
grep -q '^host_gpu_libs2: on=1 verify=0 force=1 failed=0 ' "$work/force.err" || { echo "FAIL: forced: $(grep -m1 '^host_gpu_libs2: on=' "$work/force.err")"; fails=1; }
# 3.
run verify VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LIBS2=1 VGPU_HOST_GPU_LIBS2_FORCE=1 VGPU_HOST_GPU_LIBS2_VERIFY=1 || { echo "FAIL: the verify run failed"; tail -5 "$work/verify.err"; fails=1; }
same verify "VGPU_HOST_GPU_LIBS2_VERIFY=1"
line verify | grep -q ' card=0 .* verified=2 ' || { echo "FAIL: verify: $(line verify)"; fails=1; }
grep -Eq '^host_gpu_libs2_verify: family=fft calls=2 calls_differing=2 elements=262144 differing=[1-9][0-9]* .* wrong=0$' "$work/verify.err" \
  || { echo "FAIL: verify: $(grep -m1 '^host_gpu_libs2_verify: family=fft' "$work/verify.err")"; fails=1; }
# 4.
run refuse VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LIBS2=1 VGPU_HOST_GPU_LIBS2_FORCE=1 STUB_LIBS2_PLAN_FAIL=5 || { echo "FAIL: the run with a refused plan failed"; tail -5 "$work/refuse.err"; fails=1; }
same refuse "a plan the library refuses"
line refuse | grep -Eq ' card=0 .* lib_refused=[1-9]' || { echo "FAIL: refused plan: $(line refuse)"; fails=1; }
# 5.
run famoff VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LIBS2=1 VGPU_HOST_GPU_LIBS2_FORCE=1 VGPU_HOST_GPU_LIBS2_FFT=0 || { echo "FAIL: the run with the family off failed"; fails=1; }
same famoff "VGPU_HOST_GPU_LIBS2_FFT=0"
! grep -q '^host_gpu_libs2: family=fft' "$work/famoff.err" || { echo "FAIL: family off: $(line famoff)"; fails=1; }
grep -q '^host_gpu_libs2: on=1 ' "$work/famoff.err" || { echo "FAIL: family off: the summary line is missing"; fails=1; }
run exact VGPU_HOST_GPU=exact VGPU_HOST_GPU_LIBS2=1 VGPU_HOST_GPU_LIBS2_FORCE=1 || { echo "FAIL: the exact-mode run failed"; fails=1; }
same exact "exact mode with the switch set"
! grep -q '^cuMemcpyHtoD' "$work/exact.log" || { echo "FAIL: exact mode pushed memory for a library call"; fails=1; }
run nosym VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LIBS2=1 VGPU_HOST_GPU_LIBS2_FORCE=1 VGPU_HOST_GPU_LIBS2_DIR="$work/nosym" || { echo "FAIL: the run with a library that lacks the entry points failed"; fails=1; }
same nosym "a library that lacks the entry points"
line nosym | grep -q ' loaded=0 .* card=0 .*why=a cuFFT function is missing' || { echo "FAIL: a library that lacks the entry points: $(line nosym)"; fails=1; }
# 6.
run rule VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LIBS2=1 || { echo "FAIL: the run under the measured rule failed"; tail -5 "$work/rule.err"; fails=1; }
line rule | grep -Eq ' loaded=1 .* card=[12] ' || { echo "FAIL: the measured rule did not try the card first: $(line rule)"; fails=1; }
(( fails == 0 )) && { echo "PASS: library calls on the stand-in card library: $(line force | cut -d' ' -f2-10)"; exit 0; }
exit 1
