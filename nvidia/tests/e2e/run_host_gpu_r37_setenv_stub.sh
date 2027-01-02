#!/usr/bin/env bash
# Round 37 part M (patch 0207, docs/setenv-r37.md): a program that sets variables on a second thread while the simulator works. No card and no stand-in driver.
#   1. no library of the simulator takes getenv from the C library but through vgpu/env_r37.hpp (--wrap=getenv leaves no undefined `getenv` in it);
#   2. host_gpu_r37_setenv.cu, VGPU_TEST_RUNS (6) runs in exact mode and as many in turbo: every run ends well, and all with the same output.
# Before the patch most runs of step 2 died in getenv or in a walk over environ.
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/rtx3060}"
yaml="$root/nvidia/profiles/${profile#nvidia/}.yaml"
[[ -f "$yaml" ]] || { echo "SKIP: no profile $profile"; exit 0; }
cc="$(sed -n 's/^compute_capability: "\([0-9]*\)\.\([0-9]*\)".*/\1\2/p' "$yaml" | head -1)"
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r37-setenv.XXXXXX")"
trap 'rm -rf "$work"' EXIT
fails=0
fail() { echo "FAIL: $*"; fails=1; }
if command -v nm > /dev/null; then
  n=0
  for so in $(for f in "$shim"/*.so*; do readlink -f "$f"; done | sort -u); do
    n=$((n + 1))
    nm -D --undefined-only "$so" | grep -qE ' (secure_)?getenv(@|$)' && fail "$(basename "$so") takes getenv from the C library"
  done
  (( n > 5 )) || fail "$n libraries in $shim, this step would test nothing"
fi
# (round 38, docs/proofs-a10g-r38.md) no walk over `environ` itself in the shims' sources: entries() and generation() are for that
walks="$(grep -nE '^[^/]*\benviron\b' "$root"/nvidia/src/*.cpp "$root"/nvidia/src/*.inc 2> /dev/null)"
[[ -z "$walks" ]] || fail "a shim reads environ itself, not through vgpu/env_r37.hpp: $(head -3 <<< "$walks" | cut -c1-200)"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$root/nvidia/tests/e2e/host_gpu_r37_setenv.cu" -o "$work/prog" -L"$shim" -lcuda -lpthread \
  || { echo "FAIL: host_gpu_r37_setenv.cu does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
ulimit -S -c 0
runs=${VGPU_TEST_RUNS:-6}
for mode in exact turbo; do
  e=(VGPU_ENTERPRISE_MODE=simple); [[ $mode == turbo ]] && e=(VGPU_ENTERPRISE_MODE=turbo VGPU_HOST_GPU=turbo VGPU_HOST_GPU_ROUTE_DIR="$work/route")
  bad=0 want=
  for ((i = 0; i < runs; ++i)); do
    env "${e[@]}" VGPU_GPU="$profile" VGPU_THREADS=4 VGPU_JIT_CACHE="$work/jit" LD_LIBRARY_PATH="$shim" timeout -s KILL 300 "$work/prog" "${VGPU_TEST_SECONDS:-2}" > "$work/$mode-$i.out" 2> "$work/$mode-$i.err"
    rc=$?
    if (( rc != 0 )); then bad=$((bad + 1)); echo "$mode, run $i: status $rc: $(tail -1 "$work/$mode-$i.err" | cut -c1-200)"; continue; fi
    [[ -n $want ]] || want="$(cat "$work/$mode-$i.out")"
    [[ "$(cat "$work/$mode-$i.out")" == "$want" ]] || fail "$mode, run $i: other results than the run before"
  done
  echo "$mode: $bad of $runs runs died"
  (( bad == 0 )) || fail "$mode: $bad of $runs runs died"
done
(( fails == 0 )) && { echo "PASS: a second thread that sets variables, exact mode and turbo"; exit 0; }
exit 1
