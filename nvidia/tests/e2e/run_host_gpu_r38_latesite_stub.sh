#!/usr/bin/env bash
# Round 38 part D (patch 0220, docs/ptdecode-r38.md): VGPU_HOST_GPU_LATESITE on the stand-in driver (no card): launch sites in a run VGPU_HOST_GPU_TORCHFIRST put on the card. The program has
# libtorch_cuda.so mapped (an empty library of that name).
#   1. a first run, with no record: sites with the switch, none without; the CPU side's predicted price, which the next run's plan is made from, is the same;
#   2. a first run with a kernel the card refuses now and then leaves the card with the switch as without;
#   3. a program that opens its data file after its first launch, planned on the card from the record found late: sites with the switch, none without.
set -uo pipefail
unset VGPU_HOST_GPU_LAUNCHPATH VGPU_HOST_GPU_LATESITE VGPU_HOST_GPU_TORCHFIRST VGPU_HOST_GPU_DEFAULTS VGPU_HOST_GPU_ALL   # (every run names its own)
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
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r38-latesite.XXXXXX")"
data="$(mktemp "$build/r38-latesite.XXXXXX")"   # (a file under /tmp is no program's data: r27::data_file_path)
trap 'rm -rf "$work" "$data"' EXIT
truncate -s 32M "$data"
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets "$e2e/host_gpu_r38_latesite.cu" -o "$work/prog" || { echo "FAIL: host_gpu_r38_latesite.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -o "$work/libtorch_cuda.so" -x c /dev/null || { echo "FAIL: the empty library does not link"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
fail() { echo "FAIL: $*"; fails=1; }
run() { local n=$1 dir=$2 a=$3; shift 3; env VGPU_GPU="$profile" VGPU_THREADS=4 VGPU_QUIET=0 VGPU_MEMO=0 LD_LIBRARY_PATH="$shim" LD_PRELOAD="$work/libtorch_cuda.so" VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" STUB_SM="$cc" STUB_MP="$mp" \
  STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1 VGPU_HOST_GPU_ROUTE_DIR="$work/$dir" VGPU_HOST_GPU_SAMPLE=0 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_MIN_THREADS=1 VGPU_HOST_GPU_MIN_WORK=1 VGPU_HOST_GPU_PASSTHRU_N=4 \
  VGPU_HOST_GPU_TORCHFIRST=1 VGPU_HOST_GPU_LAUNCHPATH=1 "$@" timeout 300 "$work/prog" $a > "$work/$n.out" 2> "$work/$n.err" || fail "the $n run: status $?, $(cat "$work/$n.out") $(tail -n 3 "$work/$n.err")"; }
sent() { local v; v=$(sed -nE 's/^host_gpu_launchpath: .* sent=([0-9]+) .*/\1/p' "$work/$1.err" | head -1); echo "${v:-0}"; }
state() { grep -oE '^host_gpu_route2: .* record=[01]|^host_gpu_torchfirst: on=1 acted=[01] back=[01]| late_key=[01]$' "$work/$1.err" | tr '\n' ' '; }
pred() { grep -m1 '^host_gpu_route2:' "$work/$1.err" | grep -oE ' units=[0-9]+| pred_cpu_s=[0-9.]+' | tr -d '\n'; }
# 1.
for v in 1 0; do
  run first$v first$v - VGPU_HOST_GPU_LATESITE=$v
  [[ "$(state first$v)" == *"plan=first policy=card"*"record=0"*"acted=1 back=0"* ]] || fail "a first run, switch $v, is not the first-run rule's: $(state first$v)"
done
(( $(sent first1) >= 5000 )) || fail "$(sent first1) launch sites taken in a first run with the switch: $(grep -m1 '^host_gpu_launchpath' "$work/first1.err")"
(( $(sent first0) == 0 )) || fail "$(sent first0) launch sites taken in a first run without the switch"
[[ -n "$(pred first1)" && "$(pred first1)" == "$(pred first0)" ]] || fail "a first run's units and predicted price:$(pred first1) with the switch,$(pred first0) without"
# 2.
for v in 1 0; do
  run back$v back$v "- 2000 20" VGPU_HOST_GPU_LATESITE=$v VGPU_HOST_GPU_ATOMICS=0
  [[ "$(state back$v)" == *"acted=1 back=1"* ]] || fail "a first run with refused launches, switch $v, stayed on the card: $(state back$v)"
  (( v == 0 || $(sent back$v) > 0 )) || fail "no launch site was taken before the card was left"
done
# 3.
run late a "$data" VGPU_HOST_GPU_LATESITE=1
for ((i = 0; i < 6; ++i)); do   # (the runs between try the other policies)
  rm -rf "$work/b"; cp -r "$work/a" "$work/b"   # (the same record for both)
  run on a "$data" VGPU_HOST_GPU_LATESITE=1
  [[ "$(state on)" == *"policy=card"*"record=1"*"acted=1"* ]] && break
done
[[ "$(state on)" == *"policy=card"*"record=1"*"acted=1"* ]] || fail "no run was planned on the card from the late record: $(state on)"
run off b "$data" VGPU_HOST_GPU_LATESITE=0
[[ "$(state off)" == *"policy=card"*"record=1"*"acted=1"* ]] || fail "the run without the switch is planned otherwise: $(state off)"
(( $(sent on) >= 5000 )) || fail "$(sent on) launch sites taken with the switch: $(grep -m1 '^host_gpu_launchpath' "$work/on.err")"
(( $(sent off) == 0 )) || fail "$(sent off) launch sites taken without the switch"
(( fails == 0 )) && { echo "PASS: launches from their sites with the switch and without: $(sent first1) and $(sent first0) in a first run, $(sent on) and $(sent off) in a run whose record came late;$(pred first1)"; exit 0; }
exit 1
