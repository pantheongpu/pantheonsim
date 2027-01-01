#!/usr/bin/env bash
# Turbo mode with memory the program maps itself (cuMemAddressReserve / cuMemCreate / cuMemMap; docs/perf-design/12-host-gpu-turbo.md section 25), tested with the
# stand-in driver (host_gpu_stub_driver.c) so that it runs on every machine, card or not. The stand-in card keeps the memory it is sent and "computes" `bump`
# (STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 STUB_CARD_BUMP=1), so the program prints the same lines whether a launch ran on the card or in the simulator, and memory the mode did not
# send, or did not bring back, changes them. What it pins (every output equals the mode-off output):
#   1. VGPU_HOST_GPU_VMM=1: launches on mapped memory and on an ordinary allocation go to the card; the card holds the mapped memory it was sent, and the program reads the
#      card's result;
#   2. VGPU_HOST_GPU_VMM=0, and exact mode: the launches stay in the simulator, as before section 25;
#   3. a mapping unmapped while the card holds bytes the simulator does not: they come back into the handle's memory, and a handle mapped again elsewhere is sent again;
#   4. a handle mapped at two addresses, an exported handle, and a mapping with no write access keep the launches in the simulator;
#   5. a handle released while mapped is still on the card;
#   6. the window is backed range by range while the program holds a reservation: a reservation of 2 GiB, a card that holds 1 GiB, and the launches still go.
#   7. VGPU_HOST_GPU_UNBACK=1 gives the memory of freed allocations back to the card (docs/unback-r36.md); the address space without memory of its own shows a shared block, so no launch finds
#      a hole in it (docs/queues-r37.md); VGPU_HOST_GPU_UNBACK_FILL=0: it does.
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
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-vmm.XXXXXX")"
trap 'rm -rf "$work"' EXIT
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$root/nvidia/tests/e2e/host_gpu_vmm.cu" -L"$shim" -lcuda -o "$work/prog" || { echo "FAIL: host_gpu_vmm.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_UNMAP -o "$work/libstubunmap.so" "$root/nvidia/tests/e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver (STUB_UNMAP) does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -o "$work/libstubcuda.so" "$root/nvidia/tests/e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
off() {   # <program argument>
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" "$1" > "$work/off_$1.out" 2> "$work/off_$1.err" || { echo "FAIL: the $1 run with the mode off failed"; tail -5 "$work/off_$1.err"; exit 1; }
}
run() {   # <tag> <program argument> [env...]: the turbo run; stdout $work/<tag>.out, stderr .err, driver calls .log
  local tag=$1 arg=$2
  shift 2
  : > "$work/$tag.log"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP="$mp" \
      STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 STUB_CARD_BUMP=1 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU=turbo \
      VGPU_HOST_GPU_LOG=1 "$@" "$work/prog" "$arg" > "$work/$tag.out" 2> "$work/$tag.err" || { echo "FAIL: the $tag run failed"; tail -5 "$work/$tag.err"; fails=1; }
}
same() { diff -q "$work/off_$2.out" "$work/$1.out" > /dev/null || { echo "FAIL: $1: the output is not the mode-off output:"; diff "$work/off_$2.out" "$work/$1.out" | head -6; fails=1; }; }
sent() { grep -qx 'cuLaunchKernel' "$work/$1.log" || { echo "FAIL: $1: no launch reached the card: $(sort "$work/$1.log" | uniq -c | tr -s ' ' | tr '\n' ';'); $(grep -m3 host_gpu "$work/$1.err")"; fails=1; }; }
kept() { ! grep -qx 'cuLaunchKernel' "$work/$1.log" || { echo "FAIL: $1: a launch reached the card ($2)"; fails=1; }; }
for m in map release unmap alias export ro big churn; do off "$m"; done
# 1. mapped memory goes to the card and comes back.
run vm_map map VGPU_HOST_GPU_VMM=1
same vm_map map; sent vm_map
n="$(grep -c '^cuLaunchKernel$' "$work/vm_map.log")"
(( n == 3 )) || { echo "FAIL: vm_map: expected 3 launches on the card, got $n"; fails=1; }
# 2. the switch off, and exact mode, keep the rule of before.
run vm_off map VGPU_HOST_GPU_VMM=0
same vm_off map; kept vm_off "VGPU_HOST_GPU_VMM=0"
run vm_exact map VGPU_HOST_GPU=exact VGPU_HOST_GPU_VMM=1
same vm_exact map; kept vm_exact "exact mode"
# 3. an unmap brings back what only the card holds.
run vm_unmap unmap VGPU_HOST_GPU_VMM=1
same vm_unmap unmap; sent vm_unmap
# 4. mappings the card copy cannot hold.
run vm_alias alias VGPU_HOST_GPU_VMM=1
same vm_alias alias; kept vm_alias "a handle mapped at two addresses"
run vm_export export VGPU_HOST_GPU_VMM=1
same vm_export export; kept vm_export "an exported handle"
run vm_ro ro VGPU_HOST_GPU_VMM=1
same vm_ro ro; kept vm_ro "a read-only mapping"
# 5. a released handle that is still mapped.
run vm_release release VGPU_HOST_GPU_VMM=1
same vm_release release; sent vm_release
# 6. the window is backed range by range.
run vm_big big VGPU_HOST_GPU_VMM=1 STUB_TOTAL_MIB=1024
same vm_big big; sent vm_big
run vm_big_off big VGPU_HOST_GPU_VMM=0 STUB_TOTAL_MIB=1024
same vm_big_off big; kept vm_big_off "VGPU_HOST_GPU_VMM=0"
# 7. VGPU_HOST_GPU_UNBACK=1 (round 36 part B7, patch 0194): what the program freed goes back to a card that holds 1.5 GiB, so all 180 launches run there; off, the card fills and they do not.
run ub_on churn VGPU_HOST_GPU_VMM=1 VGPU_HOST_GPU_UNBACK=1 STUB_HOLES=1 STUB_TOTAL_MIB=1536 VGPU_HOST_GPU_LIBCUDA="$work/libstubunmap.so"
same ub_on churn
n="$(grep -c '^cuLaunchKernel$' "$work/ub_on.log")"; m="$(sed -n 's/^most mapped \([0-9]*\) MiB$/\1/p' "$work/ub_on.log" | tail -1)"
(( n == 180 )) || { echo "FAIL: ub_on: expected 180 launches on the card, got $n"; fails=1; }
[[ -n "$m" ]] && (( m <= 512 )) || { echo "FAIL: ub_on: the card held ${m:-?} MiB at most, expected 512 or less"; fails=1; }
! grep -qE '^(unmap of no mapping|unmap under a launch|map over a mapping|map of a part of a handle)$' "$work/ub_on.log" || { echo "FAIL: ub_on: $(grep -m1 -E '^(unmap of|unmap under|map over|map of)' "$work/ub_on.log")"; fails=1; }
! grep -qx 'hole in the window' "$work/ub_on.log" || { echo "FAIL: ub_on: $(grep -cx 'hole in the window' "$work/ub_on.log") launches with a hole in the window"; fails=1; }
run ub_nofill churn VGPU_HOST_GPU_VMM=1 VGPU_HOST_GPU_UNBACK=1 VGPU_HOST_GPU_UNBACK_FILL=0 STUB_HOLES=1 STUB_TOTAL_MIB=1536 VGPU_HOST_GPU_LIBCUDA="$work/libstubunmap.so"
same ub_nofill churn
[[ "$(grep -c '^cuMemUnmap$' "$work/ub_nofill.log")" == "$(grep -c '^cuMemRelease$' "$work/ub_nofill.log")" ]] || { echo "FAIL: ub_nofill: a mapping was unmapped and not released"; fails=1; }
grep -qx 'hole in the window' "$work/ub_nofill.log" || { echo "FAIL: ub_nofill: no hole without the shared block: the check sees nothing"; fails=1; }
run ub_off churn VGPU_HOST_GPU_VMM=1 VGPU_HOST_GPU_UNBACK=0 STUB_TOTAL_MIB=1536 VGPU_HOST_GPU_LIBCUDA="$work/libstubunmap.so"
same ub_off churn
n="$(grep -c '^cuLaunchKernel$' "$work/ub_off.log")"
(( n < 180 )) || { echo "FAIL: ub_off: the card should have filled"; fails=1; }
! grep -qx 'cuMemUnmap' "$work/ub_off.log" || { echo "FAIL: ub_off: something was unmapped with the switch off"; fails=1; }
(( fails == 0 )) && { echo "PASS: mapped memory on the card: $(sort "$work/vm_map.log" | uniq -c | tr -s ' ' | tr '\n' ';')"; exit 0; }
exit 1
