#!/usr/bin/env bash
# ci/external/suites.sh's verdicts, on stand-in programs: gpu-burn's progress line "errors: 0" is not an error and
# "errors: 5" is one, and a HeCBench benchmark that needs more memory than there is available is reported as not run.
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
d="$(mktemp -d "${TMPDIR:-/tmp}/vgpu_suites.XXXXXX")"
trap 'rm -rf "$d"' EXIT
unset CI_MEM_LIMIT_GIB SUITE_ONLY SUITE_TIMEOUT SUITE_GPU
fails=0
fail() { echo "FAIL: $*"; fails=$((fails + 1)); }
mkdir -p "$d/shim" "$d/burn"

burn() {  # burn <errors> <last line>
  printf '#!/bin/sh\necho "100.0%%  proc'"'"'d: 3 (354 Gflop/s)   errors: %s   temps: 36 C"\necho "GPU 0: %s"\n' "$1" "$2" > "$d/burn/gpu_burn"
  chmod +x "$d/burn/gpu_burn"
  SUITE_ONLY='^float$' "$root/ci/external/suites.sh" run gpu-burn "$d/burn" "$d/shim" "$d/report-burn" 2>&1
}
out=$(burn 0 OK) || fail "gpu-burn without an error was failed: $out"
out=$(burn 5 OK) && fail "gpu-burn with errors: 5 passed: $out"
out=$(burn 0 FAULTY) && fail "a FAULTY gpu-burn passed: $out"

mkdir -p "$d/hec/src/car-cuda"
printf 'program = main\n' > "$d/hec/src/car-cuda/Makefile"
printf '#!/bin/sh\necho PASS\ntouch ran\n' > "$d/hec/src/car-cuda/main"; chmod +x "$d/hec/src/car-cuda/main"
printf 'MemTotal: 67108864 kB\nMemAvailable: 4194304 kB\n' > "$d/small"
printf 'MemTotal: 67108864 kB\nMemAvailable: 62914560 kB\n' > "$d/large"
mkdir -p "$d/cg/ci"; echo "0::/ci" > "$d/proc_cgroup"
hec() { CI_MEMINFO="$d/$1" CI_CGROUP_ROOT="$d/cg" CI_PROC_CGROUP="$d/proc_cgroup" SUITE_ONLY='^car-cuda$' \
          "$root/ci/external/suites.sh" run hecbench "$d/hec" "$d/shim" "$d/report-hec" 2>&1; }
out=$(hec small) || fail "too little memory failed the suite: $out"
grep -q 'not run: it needs 14 GiB' <<< "$out" || fail "too little memory: $out"
[[ ! -e $d/hec/src/car-cuda/ran ]] || fail "the benchmark ran without the memory it needs"
out=$(hec large) || fail "enough memory: $out"
[[ -e $d/hec/src/car-cuda/ran ]] || fail "the benchmark did not run with enough memory: $out"

((fails == 0)) && echo "ok: external suites' verdicts"
exit $((fails > 0))
