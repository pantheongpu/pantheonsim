#!/usr/bin/env bash
# Round 36 part C7 (patch 0193, docs/modkey-r36.md), on a real card: host_gpu_r36_modkey.c, whose modules each write their own number, under turbo mode with every launch on the card.
#   VGPU_BUILD_DIR=<engine build> run_host_gpu_r36_modkey_card.sh [modules, 48]        VGPU_HOST_GPU_TEST_PROFILE: the simulated card (nvidia/a10g)
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"; n=${1:-48}
[[ -e /dev/nvidia0 ]] || { echo "SKIP: no card"; exit 0; }
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r36-modkey-card.XXXXXX")"
trap 'rm -rf "$work"' EXIT
cc -O1 -o "$work/prog" "$root/nvidia/tests/e2e/host_gpu_r36_modkey.c" "$shim/libcuda.so.1" || { echo "FAIL: host_gpu_r36_modkey.c does not compile"; exit 1; }
env VGPU_GPU="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/a10g}" LD_LIBRARY_PATH="$shim" VGPU_HOST_GPU=turbo VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_ROUTE_DIR=off "$work/prog" "$n" > "$work/out" 2> "$work/err"; rc=$?
grep -E '^rss_kib|launches ran' "$work/err"
on=$(sed -n 's/^host_gpu: \([0-9]*\) launches ran on the card.*/\1/p' "$work/err")
(( ${on:-0} == n )) || { echo "FAIL: ${on:-0} of $n launches ran on the card, this test would test nothing"; tail -5 "$work/err"; exit 1; }
(( rc == 0 )) || { echo "FAIL: $(tr '\n' ';' < "$work/out")"; exit 1; }
echo "PASS: $(tail -1 "$work/out")"
