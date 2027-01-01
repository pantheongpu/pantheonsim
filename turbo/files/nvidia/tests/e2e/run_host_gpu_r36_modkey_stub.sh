#!/usr/bin/env bash
# Round 36 part C7 (patch 0193, docs/modkey-r36.md): a module the program loads after unloading another is never taken for it on the card. On the stand-in driver
# (host_gpu_stub_driver.c), with no card: 150 modules, each unloaded before the next is loaded, all with a kernel of the same name. The card must be given each
# module's own image: 150 loads. (Without the patch: 1, because the next module got the address the tables knew the last one by.) And the card's copies of
# unloaded modules are unloaded, 64 at a time.
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/rtx3060}"
yaml="$root/nvidia/profiles/${profile#nvidia/}.yaml"
[[ -f "$yaml" ]] || { echo "SKIP: no profile $profile"; exit 0; }
cc="$(sed -n 's/^compute_capability: "\([0-9]*\)\.\([0-9]*\)".*/\1\2/p' "$yaml" | head -1)"
mp="$(sed -n 's/^  multiprocessors: \([0-9]*\).*/\1/p' "$yaml" | head -1)"
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r36-modkey.XXXXXX")"
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$cc_bin" -O1 -o "$work/prog" "$e2e/host_gpu_r36_modkey.c" "$shim/libcuda.so.1" || { echo "FAIL: host_gpu_r36_modkey.c does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
n=150
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" $n 1 > "$work/off.out" 2>&1 || { echo "FAIL: the run with the mode off failed: $(tail -3 "$work/off.out")"; exit 1; }
# (The stand-in card computes nothing, so the program finds the answers wrong: what is checked is what the card was given.)
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/log" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1 \
    VGPU_HOST_GPU_ROUTE_DIR=off VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_SAMPLE=0 VGPU_HOST_GPU=turbo VGPU_HOST_GPU_ALL=1 "$work/prog" $n 1 > "$work/on.out" 2> "$work/on.err"
launches=$(grep -c '^cuLaunchKernel' "$work/log"); loads=$(grep -c '^image ptx' "$work/log")
(( launches == n )) || { echo "FAIL: $launches of $n launches on the stand-in card, this test would test nothing"; tail -5 "$work/on.err"; exit 1; }
(( loads >= n )) || { echo "FAIL: the card was given $loads images for $n modules: a launch ran another module's kernel"; exit 1; }
gone=$(grep -c '^cuModuleUnload' "$work/log")
(( gone >= 64 )) || { echo "FAIL: $gone of the card's $n modules were unloaded: a program that compiles as it runs grows without end"; exit 1; }
echo "PASS: $n modules loaded and unloaded in turn, $loads images given to the card, $launches launches, $gone unloaded from the card"
