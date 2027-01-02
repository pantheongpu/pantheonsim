#!/usr/bin/env bash
# Round 37 part S (patch 0212, docs/jitexit-r37.md): what a program leaves running with VGPU_TURBO_JITEXIT's bounded form. A real program on the simulator's libraries; no card and no
# stand-in driver. The compiler is a script that sleeps before it runs the real one, so that the compile is never done when the program ends.
#   1. the program ends at once, also for a reader of its output; the compile goes on, ends, and the next run installs the object; every output is the same;
#   2. a compile that takes too long is ended at the cap and leaves no file; 2b. also where every CPU is busy;
#   3. a program ended by a signal leaves nothing;
#   4. in CI, in a batch job and as an MPI rank nothing is left; 5. nor is anything when a container (a PID namespace, where one can be made) ends.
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
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r37-jitbound.XXXXXX")"
trap 'rm -rf "$work"' EXIT
fails=0
fail() { echo "FAIL: $*"; fails=1; }
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$root/nvidia/tests/e2e/host_gpu_r37_jitbound.cu" -o "$work/prog" -L"$shim" -lcuda \
  || { echo "FAIL: host_gpu_r37_jitbound.cu does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
printf '#!/bin/sh\ncase "$1" in --version|-dumpmachine) exec c++ "$@";; esac\necho x >> %q\nsleep "$(cat %q)"\nexec c++ "$@"\n' "$work/starts" "$work/sleep" > "$work/cxx"
chmod +x "$work/cxx"; : > "$work/starts"
now() { date +%s%N | cut -c1-13; }
# (CI and batch variables are taken away: this test runs in CI.)
clean=(env -u CI -u GITHUB_ACTIONS -u JENKINS_URL -u TF_BUILD -u TEAMCITY_VERSION -u SLURM_JOB_ID -u PBS_JOBID -u LSB_JOBID)
prog() {   # <JITEXIT> <cache> <launches> [VAR=value..]
  local sw=$1 c=$2 n=$3; shift 3
  "${clean[@]}" VGPU_ENTERPRISE_MODE=simple VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent VGPU_GPU="$profile" VGPU_THREADS=2 VGPU_MEMO=0 VGPU_JIT=1 VGPU_JIT_PCH=0 VGPU_JIT_MIN_SHARE=10 VGPU_JIT_THRESHOLD=2000000 VGPU_JIT_PROFILE=0 \
    VGPU_JIT_CXX="$work/cxx" VGPU_JIT_CACHE="$work/$c" VGPU_JIT_STATS=1 VGPU_JIT_STATS_FILE="$work/stats" VGPU_TURBO_JITEXIT="$sw" LD_LIBRARY_PATH="$shim" "$@" "$work/prog" "$n"
}
left() { { grep -lF -- "$work/$1" /proc/[0-9]*/cmdline; find /proc/[0-9]*/cwd -maxdepth 0 -lname "$work/$1*"; } 2> /dev/null | cut -d/ -f3 | sort -u | wc -l; }
gone() {   # <cache> <limit ms>: ms until nothing of the cache's compiles runs
  local t0 t=0 none=0; t0=$(now)   # (six looks in a row: a process between its fork and its exec names nothing)
  while (( none < 6 )); do
    if (( $(left "$1") > 0 )); then none=0; t=$(( $(now) - t0 )); (( t > $2 )) && break; else none=$((none + 1)); fi
    sleep 0.05
  done
  echo "$t"
}
files() { find "$work/$1" -maxdepth 1 -name "*.$2" 2> /dev/null | wc -l; }
L=${VGPU_TEST_LAUNCHES:-12}
echo 0 > "$work/sleep"
want=$(prog 0 c0 "$L" VGPU_JIT=0) || fail "the program does not run"
[[ -n $want ]] || fail "the program printed nothing"

echo 2 > "$work/sleep"
got=$(prog detach,cap=180,busy c1 "$L" | cat)   # (a cap far off: the compile has to get done on a busy machine too)
[[ $got == "$want" ]] || fail "1: other output with the switch: $got, not $want"
(( $(wc -l < "$work/starts") == 1 )) || fail "1: $(wc -l < "$work/starts") compiles started, not 1: $(cat "$work/stats" 2> /dev/null | tail -3)"
(( $(left c1) > 0 )) || fail "1: nothing went on after the program"
ms=$(gone c1 190000); echo "1: the compile ended $ms ms after the program"
(( $(files c1 fin) == 1 && $(files c1 cpp) == 0 )) || fail "1: no finished object, or files left: $(ls "$work/c1")"
rm -f "$work/stats"; got=$(prog detach,cap=180,busy c1 "$L")
[[ $got == "$want" ]] || fail "1: other output with the object: $got, not $want"
grep -q '1 objects an earlier process left installed' "$work/stats" || fail "1: the next run did not install the object: $(cat "$work/stats")"
(( $(wc -l < "$work/starts") == 1 )) || fail "1: the next run compiled again"

late=300   # ms: what this script's own look at /proc may add
echo 60 > "$work/sleep"
prog detach,cap=7 c2 "$L" > /dev/null   # (by its source it would be done in time; with a shorter cap it is ended at the exit)
ms=$(gone c2 30000); echo "2: ended $ms ms after the program (cap 7 s)"
(( ms > 4000 && ms <= 7000 + late )) || fail "2: the cap is not kept"
(( $(files c2 fin) + $(files c2 so) + $(files c2 cpp) == 0 )) || fail "2: files left: $(ls "$work/c2")"

# 2b: the same with the real compiler at work and two busy loops a CPU: a killed compiler has to run to be gone (docs/jitexit-r39.md).
echo 0 > "$work/sleep"; loops=()
for ((i = 0; i < 2 * $(nproc); ++i)); do ( while :; do :; done ) & loops+=($!); done
prog detach,cap=7 c2b "$L" > /dev/null; n=$(left c2b)
ms=$(gone c2b 60000); echo "2b: ended $ms ms after the program (cap 7 s, $((2 * $(nproc))) busy loops, $n processes at its end)"
kill "${loops[@]}"; wait "${loops[@]}" 2> /dev/null
(( ms <= 7000 + late )) || fail "2b: the cap is not kept on a busy machine"
(( $(files c2b cpp) == 0 && $(files c2b fin) + $(files c2b so) <= 1 )) || fail "2b: files left: $(ls "$work/c2b")"
echo 60 > "$work/sleep"

: > "$work/starts"
prog detach,cap=60 c3 100000 > /dev/null 2>&1 & p=$!
for ((i = 0; i < 600; ++i)); do [[ -s $work/starts ]] && break; sleep 0.1; done
[[ -s $work/starts ]] || fail "3: no compile started"
for q in /proc/[0-9]*; do [[ "$({ tr '\0' ' ' < "$q/cmdline"; } 2> /dev/null)" == "$work/prog 100000 " ]] && kill -KILL "${q#/proc/}"; done; wait $p 2> /dev/null
ms=$(gone c3 30000); echo "3: nothing left $ms ms after the program was killed"
(( ms < 6000 && $(files c3 cpp) == 0 )) || fail "3: a killed program left its compiler"

for v in CI=true SLURM_JOB_ID=9 OMPI_COMM_WORLD_SIZE=2; do
  : > "$work/starts"; prog bounded c4 "$L" "$v" > /dev/null; n=$(left c4)
  (( n == 0 )) || fail "4: $v: $n processes left"
done
echo "4: nothing left in CI, a batch job, an MPI rank"

if unshare -rpf --mount-proc true 2> /dev/null; then
  : > "$work/starts"; got=$(prog detach,cap=60 c5 "$L" unshare -rpf --mount-proc sh -c '"$0" "$@"; exit $?')
  [[ $got == "$want" ]] || fail "5: other output in a PID namespace: $got"
  ms=$(gone c5 10000); echo "5: nothing left $ms ms after the namespace ended"
  (( ms < 2000 )) || fail "5: a compiler outlived its PID namespace"
else
  echo "5: not run: no PID namespace can be made here"
fi
(( fails == 0 )) && { echo "PASS: what a program leaves running is bounded"; exit 0; }
exit 1
