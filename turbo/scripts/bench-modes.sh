#!/usr/bin/env bash
# Times fixed-work programs in simple mode and in turbo mode (no card: CPU turbo) and writes one table per set: simple s, turbo s, speed-up.
#
#   scripts/bench-modes.sh <engine-build-dir> <out-dir>          (the `bench-modes` workflow runs this inside the toolchain image)
#
# Three sets (SET=kernels|programs|hip|all):
#   kernels   the 19 workloads of turbo/files/tools/bench/kernels/bench_turbo.cu (tensor sums, packed f16/bf16, conversions, MUFU, division,
#             a mix): one instruction family in a loop each. What a turbo kernel is worth at best.
#   programs  the whole programs of scripts/bench-programs/programs.txt: this repository's own (built from scripts/bench-programs/*.cu) and
#             HeCBench programs fetched at the commit the public engine pins (engine/ci/external/suites.sh; nothing of it is kept here).
#             What turbo is worth to a program that also loads, stores, branches and computes on the host.
#   hip       the ROCm whole programs of scripts/bench-programs/hip.txt on a simulated MI300X: this repository's own HIP programs, built with
#             ROCm 7.2's hipcc by scripts/bench-programs/hip/build.sh and CHECKED IN (the CI image has no ROCm). What turbo is worth to a ROCm
#             program (patch 0010: v_exp_f32, v_log_f32, v_sin_f32, v_cos_f32); docs/turbo-amd.md.
# The work of every program is FIXED (sizes and iteration counts, not a time box) and each checks its own result (a host reference within
# a stated tolerance, PASS or FAIL), so a run that is fast and wrong is a failure, not a speed-up. Harness: turbo/tools/cpu-bench.sh (one
# process per run, the two modes alternating, one simulator thread, pinned, process CPU time: the whole process, host part included).
# Two passes per set:
#   1. control: simple against simple. The largest |B/A - 1| is the noise of THIS machine at THIS hour; shared runners are not quiet hosts.
#   2. simple against turbo, PAIRS pairs, the median of the per-pair ratio.
# Out: <out-dir>/bench-modes.md (the tables and the raw cpu-bench tables), <out-dir>/<set>/control.json and modes.json (every run).
# Exit 1 when a program fails its own check in either mode, or (kernels only) turbo is more than 10% slower than simple on a workload.
# A whole program that is slower in turbo is reported, not failed: that is a finding to read, and a shared runner can produce it by itself.
#
# Variables: SET (all), PAIRS (5), CONTROL_PAIRS (3; 0 skips the control), CPU (the CPU to pin to; default the last one), WORKLOADS (names of
# either set, default all), SCALE (1; multiplies the work of the kernels), TIMEOUT (seconds per run of a program, 900), HECBENCH_ARCH (sm_90),
# GPU (the simulated profile, nvidia/h100) and ARCH (the nvcc -arch of the own programs and of the kernels, sm_90; HECBENCH_ARCH defaults to it):
# set both to measure another profile, e.g. GPU=nvidia/a100 ARCH=sm_80.
# Needs nvcc, the engine's shim/ in <engine-build-dir> and, for the programs, git and the network (one shallow fetch from github.com).
set -uo pipefail
build=$(cd "${1:?usage: bench-modes.sh <engine-build-dir> <out-dir>}" && pwd)
out=${2:?usage: bench-modes.sh <engine-build-dir> <out-dir>}
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$out" && out=$(cd "$out" && pwd)
set_=${SET:-all}
case $set_ in kernels|programs|hip|all) ;; *) echo "SET must be kernels, programs, hip or all" >&2; exit 2 ;; esac
list="$root/scripts/bench-programs/programs.txt"
hiplist="$root/scripts/bench-programs/hip.txt"

# What the wrapper sets for the engine in each mode (src/mode.cpp), as the `workloads` workflow spells it. The result cache (VGPU_MEMO) is left
# off in both: with it a repeat of the same fixed work is a lookup, and the table would time the cache, not the mode.
jit=VGPU_JIT=1,VGPU_JIT_LINK=1,VGPU_JIT_FUSE=1
simple=VGPU_ENTERPRISE_MODE=simple,$jit
turbo=VGPU_ENTERPRISE_MODE=turbo,VGPU_TC_EXACT=0,$jit
common=(--gpu "${GPU:-nvidia/h100}" --arch "${ARCH:-sm_90}" --build "$build" --cpu "${CPU:-$(($(nproc) - 1))}" --commit "${GITHUB_SHA:-}")
rc=0
: > "$out/bench-modes.md"

# The names of WORKLOADS that belong to a set (programs: in programs.txt; hip: in hip.txt; kernels: in neither). Empty WORKLOADS or `all`: every one.
wanted() {  # wanted kernels|programs|hip -> the names on stdout, or `all`
  [[ -z ${WORKLOADS:-} || ${WORKLOADS} == all ]] && { echo all; return; }
  local w names=() home
  for w in $WORKLOADS; do
    if grep -q "^$w|" "$list"; then home=programs; elif grep -q "^$w|" "$hiplist"; then home=hip; else home=kernels; fi
    [[ $1 == "$home" ]] && names+=("$w")
  done
  echo "${names[*]:-}"
}

# The two passes of one set and its table: run_set <set> <cpu-bench arguments...>
run_set() {
  local name=$1 dir="$out/$1" tlist=$list; shift
  [[ $name == hip ]] && tlist=$hiplist
  mkdir -p "$dir"
  if (( ${CONTROL_PAIRS:-3} > 0 )); then
    "$root/turbo/tools/cpu-bench.sh" "${common[@]}" "$@" --a "$simple" --b "$simple" --pairs "${CONTROL_PAIRS:-3}" --no-counters \
      --title "control" --out "$dir/control.md" --json "$dir/control.json" >/dev/null || rc=1
  fi
  "$root/turbo/tools/cpu-bench.sh" "${common[@]}" "$@" --a "$simple" --b "$turbo" --pairs "${PAIRS:-5}" \
    --title "simple against turbo" --out "$dir/modes.md" --json "$dir/modes.json" >/dev/null || rc=1
  python3 -I "$root/scripts/bench-programs/table.py" "$name" "$dir" "$tlist" >> "$out/bench-modes.md" || rc=1
}

# Builds the listed programs and writes <out>/programs/programs.json for cpu-bench (name, argv, cwd).
# List columns: name | own or hecbench | source file or HeCBench directory | arguments | licence | what it is.
build_programs() {
  local src="$out/src" bin="$out/bin" want name kind target args rest dirs=() exe prog cwd sass failed=0
  want=" $(wanted programs) "
  mkdir -p "$src" "$bin" "$out/programs"
  while IFS='|' read -r name kind target args rest; do
    [[ $want == " all " || $want == *" $name "* ]] || continue
    [[ $kind == hecbench ]] && dirs+=("$target")
  done < <(grep -vE '^(#|$)' "$list")
  if (( ${#dirs[@]} )); then
    # The public engine's own fetcher: the pinned commit, a sparse checkout of the listed directories. Built as that script builds them, but
    # for HECBENCH_ARCH (sm_90, the architecture of the simulated H100): its sm_86 builds run from PTX on this profile, where turbo has no kernels.
    SUITE_ONLY="^($(printf '%s\n' "${dirs[@]}" | sort -u | paste -sd'|'))\$"
    export SUITE_ONLY
    "$root/engine/ci/external/suites.sh" fetch hecbench "$src/hecbench" || failed=1
    for target in $(printf '%s\n' "${dirs[@]}" | sort -u); do
      (cd "$src/hecbench/src/$target" && make -s CC="nvcc -cudart shared" ARCH="${HECBENCH_ARCH:-${ARCH:-sm_90}}" EXTRA_CFLAGS="-w" > build.log 2>&1)
    done
  fi
  echo "[" > "$out/programs/programs.json"
  local sep=""
  while IFS='|' read -r name kind target args rest; do
    [[ $want == " all " || $want == *" $name "* ]] || continue
    if [[ $kind == own ]]; then
      exe="$bin/${target%.cu}"
      [[ -x $exe ]] || nvcc -std=c++17 -O2 -arch="${ARCH:-sm_90}" -cudart shared -Wno-deprecated-gpu-targets \
        "$root/scripts/bench-programs/$target" -o "$exe" || { echo "$name: build failed" >&2; failed=1; continue; }
      cwd="$bin"
    else
      cwd="$src/hecbench/src/$target"
      prog=$(awk -F'= *' '/^program/{print $2; exit}' "$cwd/Makefile" 2>/dev/null)
      exe=${prog:-main}; [[ -x $cwd/$exe ]] || exe=main
      [[ -x $cwd/$exe ]] || { echo "$name: build failed" >&2; tail -8 "$cwd/build.log" >&2; failed=1; continue; }
      exe="$cwd/$exe"
    fi
    # What the binary holds of the instructions turbo has a kernel for (static counts over its SASS; n/a without cuobjdump).
    sass=$(cuobjdump -sass "$exe" 2>/dev/null | awk '/HMMA/{t++} /HFMA2|HADD2|HMUL2/{h++} /MUFU/{m++} /FCHK/{f++} /F2F|F2FP/{c++} {n++}
      END {if (n) printf "tensor %d, packed half %d, MUFU %d, FCHK %d, float conversions %d", t, h, m, f, c; else printf "n/a"}')
    # shellcheck disable=SC2086
    printf '%s{"name": "%s", "cwd": "%s", "sass": "%s", "argv": [%s]}\n' "$sep" "$name" "$cwd" "${sass:-n/a}" \
      "$(printf '"%s"\n' "$exe" $args | paste -sd,)" >> "$out/programs/programs.json"
    sep=","
  done < <(grep -vE '^(#|$)' "$list")
  echo "]" >> "$out/programs/programs.json"
  return $failed
}

# The ROCm programs are checked in, so there is nothing to build: the list for cpu-bench names each binary, the simulated MI300X, and the
# static count of the four instructions turbo has a kernel for (bin/<name>.isa, written by hip/build.sh from the code object).
hip_list() {  # hip_list -> <out>/hip/programs.json
  local want name kind target args rest exe sep=""
  want=" $(wanted hip) "
  mkdir -p "$out/hip"
  echo "[" > "$out/hip/programs.json"
  while IFS='|' read -r name kind target args rest; do
    [[ $want == " all " || $want == *" $name "* ]] || continue
    exe="$root/scripts/bench-programs/hip/bin/$name.gfx942"
    [[ -x $exe ]] || { echo "$name: $exe is missing" >&2; return 1; }
    # shellcheck disable=SC2086
    printf '%s{"name": "%s", "cwd": "%s", "gpu": "amd/mi300x", "sass": "%s", "argv": [%s]}\n' "$sep" "$name" "$out/hip" \
      "$(cat "${exe%.gfx942}.isa" 2>/dev/null || echo n/a)" "$(printf '"%s"\n' "$exe" $args | paste -sd,)" >> "$out/hip/programs.json"
    sep=","
  done < <(grep -vE '^(#|$)' "$hiplist")
  echo "]" >> "$out/hip/programs.json"
}

if [[ $set_ != programs && $set_ != hip ]]; then
  k=$(wanted kernels)
  if [[ -n $k ]]; then
    args=(--scale "${SCALE:-1}" --cache "$out/bin")
    # shellcheck disable=SC2206
    [[ $k != all ]] && args+=(--workloads $k)
    run_set kernels "${args[@]}"
  fi
fi
if [[ $set_ == hip || $set_ == all ]]; then
  if [[ -n $(wanted hip) ]]; then
    hip_list || rc=1
    run_set hip --programs "$out/hip/programs.json" --timeout "${TIMEOUT:-900}" --no-counters
  fi
fi
if [[ $set_ == programs || $set_ == all ]]; then
  if [[ -n $(wanted programs) ]]; then
    build_programs || rc=1   # a program that did not build is missing from the table, and the job fails
    run_set programs --programs "$out/programs/programs.json" --timeout "${TIMEOUT:-900}"
  fi
fi
rm -rf "${out:?}/bin" "${out:?}/src"
[[ -s $out/bench-modes.md ]] || { echo "nothing ran (SET=$set_, WORKLOADS=${WORKLOADS:-all})" | tee "$out/bench-modes.md"; rc=1; }
cat "$out/bench-modes.md"
exit $rc
