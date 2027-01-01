#!/usr/bin/env bash
# Runs the open project's benchmark programs through two runners and fails on any difference.
#
#   scripts/compare-modes.sh <build-dir> <a> <b> [--counters] [--no-tensor]
#
#   <build-dir>   the enterprise build tree (it holds vgpu-enterprise, vgpu and the open engine's tree)
#   <a>, <b>      vgpu | simple | turbo   (simple and turbo run `vgpu-enterprise --mode <name>`)
#   --counters    also compare the instruction counters (turns the result cache off, so not for turbo)
#   --no-tensor   leave out the tensor-core workloads (turbo mode may legitimately differ on those)
#
# The corpus is tools/bench/kernels/bench.cu of the open engine in engine/: self-checking
# programs that print PASS. It needs nvcc matching the shim's CUDA major (the programs are compiled here)
# and the engine's shim libraries (vgpucuda, vgpucudart) built. No GPU is needed. Each workload runs twice per
# runner so that turbo mode's cache is cold on the first run and warm on the second; both are compared.
# Needs a license in the environment when a runner is turbo mode (VGPU_ENTERPRISE_LICENSE).
# Everything it makes is under one temporary directory that is removed on exit.
set -uo pipefail
build=${1:?usage: compare-modes.sh <build-dir> <a> <b> [--counters] [--no-tensor]}
a=${2:?runner a}; b=${3:?runner b}
shift 3
counters=0; no_tensor=0
for flag in "$@"; do
  case $flag in
    --counters) counters=1 ;;
    --no-tensor) no_tensor=1 ;;
    *) echo "compare-modes: unknown argument $flag" >&2; exit 2 ;;
  esac
done

build=$(cd "$build" && pwd)
open_src="$(dirname "$0")/../engine"       # the open engine (git subtree), built by cmake/pantheonsim.cmake
open_build="$build/engine-build"
gpu=nvidia/rtx3060   # sm_86: the architecture bench.cu is compiled for
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# The command words that run a program under runner $1.
runner() {
  case $1 in
    vgpu) echo "$build/vgpu" ;;
    simple|turbo) echo "$build/vgpu-enterprise --mode $1" ;;
    *) echo "compare-modes: unknown runner $1 (vgpu, simple or turbo)" >&2; return 1 ;;
  esac
}
cmd_a=$(runner "$a") && cmd_b=$(runner "$b") || exit 2

prog=$("$open_src/tools/bench/bench.sh" --build "$open_build" --build-only --cache "$work/prog") || exit 1
opts=(run --threads 1 --gpu "$gpu")
(( counters )) && opts+=(--counters)

# One run: stdout and exit code, minus the timing line, plus the counter blocks when asked.
# $1 runner words, $2 workload, $3 cache directory (turbo mode's result cache).
once() {
  local out rc
  out=$(XDG_CACHE_HOME="$3" timeout 600 $1 "${opts[@]}" "$prog" "$2" quick 2>"$work/err"); rc=$?
  echo "exit=$rc"
  grep -v '^BENCH ' <<<"$out"
  (( counters )) && grep -E '^(\[vgpu\]\[counters\]|[[:space:]]*(blocks|inst_executed|divergent_branches)=)' "$work/err"
  return 0
}

mapfile -t names < <($cmd_a "${opts[@]}" "$prog" --list 2>/dev/null)
if (( no_tensor )); then
  mapfile -t tensor < <(grep -oE '^    "[a-z_0-9]+": \("tensor"' "$open_src/tools/bench/bench.py" | cut -d'"' -f2)
  mapfile -t names < <(printf '%s\n' "${names[@]}" | grep -vxF -f <(printf '%s\n' "${tensor[@]}"))
fi
(( ${#names[@]} )) || { echo "compare-modes: no workloads found" >&2; exit 1; }

fail=0
for w in "${names[@]}"; do
  for pass in cold warm; do
    once "$cmd_a" "$w" "$work/cache-a" >"$work/a.txt"
    once "$cmd_b" "$w" "$work/cache-b" >"$work/b.txt"
    if cmp -s "$work/a.txt" "$work/b.txt" && grep -q '^PASS$' "$work/a.txt"; then
      echo "same $w ($pass)"
    else
      echo "DIFF $w ($pass): $a vs $b"; diff "$work/a.txt" "$work/b.txt" | head -10; fail=1
    fi
  done
done
exit $fail
