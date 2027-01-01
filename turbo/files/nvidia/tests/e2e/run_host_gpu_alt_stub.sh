#!/usr/bin/env bash
# Turbo mode with launches that alternate between the card and the simulator while much memory is live (docs/perf-design/12-host-gpu-turbo.md section 29), tested with the
# stand-in driver (host_gpu_stub_driver.c) so that it runs on every machine, card or not. The program (host_gpu_alt.cu) launches `bump` (the card can run it) and `bump2`
# (kept in the simulator with VGPU_HOST_GPU_TURBO_OFF=mufu) in turn, and the stand-in card computes `bump` for any launch it is sent, so every form prints the same lines.
# What it pins (every output equals the mode-off output):
#   1. 80 MiB live, default policy: after the first changes of side, which moved the 80 MiB each, the size rules decide and the launches of `bump` stay in the simulator
#      (at most 3 of the 12 reach the card);
#   2. the same with VGPU_HOST_GPU_ALT=0: every launch of `bump` goes to the card (12), the rule before section 29;
#   3. 1 MiB live (a change of side costs next to nothing): every launch of `bump` goes to the card, with the rule on;
#   4. exact mode and the plain simulator are not touched (their outputs are the mode-off output; nothing reaches the card in exact mode, which has no `bump2` verdict to alter);
#   5. VGPU_HOST_GPU_ALT_MIB=1,1 makes the 1 MiB program trip too (the thresholds are the rule's own, not a special case).
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/rtx3060}"
yaml="$root/nvidia/profiles/${profile#nvidia/}.yaml"
[[ -f "$yaml" ]] || { echo "SKIP: no profile $profile"; exit 0; }
cc="$(sed -n 's/^compute_capability: "\([0-9]*\)\.\([0-9]*\)".*/\1\2/p' "$yaml" | head -1)"
mp="$(sed -n 's/^  multiprocessors: \([0-9]*\).*/\1/p' "$yaml" | head -1)"
[[ -n "$cc" && -n "$mp" ]] || { echo "FAIL: cannot read the compute capability and SM count of $yaml"; exit 1; }
shopt -s nullglob
carts=("$shim"/libcudart.so.[0-9]*)
shopt -u nullglob
(( ${#carts[@]} )) || { echo "SKIP: libvgpucudart not built"; exit 0; }
[[ -e "$shim/libcuda.so.1" ]] || { echo "SKIP: libvgpucuda not built"; exit 0; }
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-alt.XXXXXX")"
trap 'rm -rf "$work"' EXIT
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$root/nvidia/tests/e2e/host_gpu_alt.cu" -L"$shim" -lcuda -o "$work/prog" || { echo "FAIL: host_gpu_alt.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -o "$work/libstubcuda.so" "$root/nvidia/tests/e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
off() { env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" $1 > "$work/off_${1// /_}.out" 2> "$work/off_${1// /_}.err" || { echo "FAIL: the $1 run with the mode off failed"; tail -5 "$work/off_${1// /_}.err"; exit 1; }; }
run() {   # <tag> "<mib> <rounds>" [env...]
  local tag=$1 arg=$2
  shift 2
  : > "$work/$tag.log"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP="$mp" \
      STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 STUB_CARD_BUMP=1 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU=turbo \
      VGPU_HOST_GPU_TURBO_OFF=mufu VGPU_HOST_GPU_LOG=1 "$@" "$work/prog" $arg > "$work/$tag.out" 2> "$work/$tag.err" || { echo "FAIL: the $tag run failed"; tail -5 "$work/$tag.err"; fails=1; }
}
same() { diff -q "$work/off_${2// /_}.out" "$work/$1.out" > /dev/null || { echo "FAIL: $1: the output is not the mode-off output:"; diff "$work/off_${2// /_}.out" "$work/$1.out" | head -6; fails=1; }; }
launches() { grep -c '^cuLaunchKernel$' "$work/$1.log"; }
want() {   # <tag> <min> <max> <why>
  local n; n="$(launches "$1")"
  (( n >= $2 && n <= $3 )) || { echo "FAIL: $1: $n launches reached the card, expected $2 to $3 ($4): $(grep -m4 'host_gpu' "$work/$1.err" | tr '\n' '|')"; fails=1; }
}
off "80 12"; off "1 12"
run big "80 12"
same big "80 12"; want big 1 3 "80 MiB moved by each change of side: the size rules decide after two"
grep -q 'host_gpu_side: .*paying=1' "$work/big.err" || { echo "FAIL: big: the summary does not say the rule tripped: $(grep host_gpu_side "$work/big.err")"; fails=1; }
run big_off "80 12" VGPU_HOST_GPU_ALT=0
same big_off "80 12"; want big_off 12 12 "VGPU_HOST_GPU_ALT=0"
run small "1 12"
same small "1 12"; want small 12 12 "1 MiB a change is not worth a policy"
grep -q 'host_gpu_side: .*paying=0' "$work/small.err" || { echo "FAIL: small: the rule tripped on 1 MiB: $(grep host_gpu_side "$work/small.err")"; fails=1; }
run small_low "1 12" VGPU_HOST_GPU_ALT_MIB=1,1
same small_low "1 12"; want small_low 1 3 "thresholds of 1 MiB"
run exact "80 12" VGPU_HOST_GPU=exact
same exact "80 12"
(( fails == 0 )) && { echo "PASS: changes of side that move much memory: $(sort "$work/big.log" | uniq -c | tr -s ' ' | tr '\n' ';')"; exit 0; }
exit 1
