#!/usr/bin/env bash
# The HSA runtime and AMD SMI functions that ROCm 7.14 to 10.2 export and the shim lacked (45 and 68 of them; the lists are
# amd/tests/data/hsa-newer-symbols.txt and amdsmi-newer-symbols.txt, read from 10.2.0's libraries): each is defined, the
# ones the simulator can answer answer, the rest answer the status ROCm's own library gives a feature the machine lacks. Also
# the ROCm SMI library under both its names (librocm_smi64.so.7 of ROCm 7 and .so.1 of the new stream). Needs no ROCm.
set -uo pipefail
build="${VGPU_BUILD_DIR:-build}"
root="$(cd "$(dirname "$0")/../../.." && pwd)"
shim="$build/shim"
[[ -e "$shim/libamdhip64.so.7" ]] || { echo "SKIP: no HIP shim in $shim"; exit 0; }
command -v gcc >/dev/null || { echo "SKIP: no C compiler"; exit 0; }
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
# A sanitizer-instrumented shim needs its runtime loaded first.
preload=""
if command -v objdump >/dev/null; then
  preload=$(objdump -p "$shim/libamdhip64.so.7" 2>/dev/null | awk '/NEEDED/ && /lib(asan|tsan)\.so/ {print $2}')
fi
gcc -O1 -o "$tmp/probe" "$root/amd/tests/e2e/hsa_smi_new.c" -ldl || { echo "FAIL  could not build the probe"; exit 1; }
out=$(LD_PRELOAD="$preload" ASAN_OPTIONS=detect_leaks=0 VGPU_QUIET=1 VGPU_GPU=amd/mi300x VGPU_DEVICE_COUNT=2 \
      LD_LIBRARY_PATH="$shim" timeout 120 "$tmp/probe" "$shim" "$root/amd/tests/data" 2>&1)
status=$?
echo "$out"
exit $status
