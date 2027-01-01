#!/usr/bin/env bash
# Run-to-run determinism of the two modes on several host threads (docs/performance.md, "Host threads"; docs/modes.md).
#
#   scripts/determinism.sh <engine-build-dir> [out-dir]         (the `workloads` workflow runs this inside the toolchain image)
#
# Program: scripts/determinism/order.cu, three kernels, one hash line each: `independent` (blocks that share nothing), `intsum` (integer
# atomics that hand nothing back) and `ordered` (a float atomic sum and a slot counter: the result follows the order of the blocks).
# It is run RUNS times at each of THREADS host threads in each mode. Checked:
#   1. turbo: every line is the same in every run at every thread count (turbo is reproducible, and does not depend on the thread count);
#   2. simple: `independent` and `intsum` are the same in every run at every thread count, and `ordered` is the same in every run
#      at one thread;
#   3. turbo's `ordered` and `intsum` lines are simple's at one thread (blocks in order; integer and float adds are not turbo arithmetic).
# Reported, not checked: how many different `ordered` lines simple gave on several threads. More than one is the engine's documented
# behaviour (blocks on several threads, VGPU_THREADS=1 for the order); it also shows that this run could have caught a turbo that
# forgot the rule. One only means the blocks happened not to overlap (few CPUs, a loaded host).
#
# Variables: RUNS (5), THREADS ("1 2 4 8"), BLOCKS (512), ROUNDS (2000). Needs nvcc and the engine's shim/ in <engine-build-dir>.
set -uo pipefail
build=$(cd "${1:?usage: determinism.sh <engine-build-dir> [out-dir]}" && pwd)
out=${2:-$(mktemp -d)}
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$out"
runs=${RUNS:-5} threads=${THREADS:-1 2 4 8}

nvcc -std=c++17 -O2 -arch=sm_90 -cudart shared -Wno-deprecated-gpu-targets "$root/scripts/determinism/order.cu" -o "$out/order" || { echo "determinism: nvcc failed"; exit 1; }

# What the wrapper sets for the engine in each mode (src/mode.cpp), as the `workloads` workflow spells it; the result cache is left off so that
# every run is a real run.
jit="VGPU_JIT=1 VGPU_JIT_LINK=1 VGPU_JIT_FUSE=1"
: > "$out/lines.txt"
rc=0
for mode in simple turbo; do
  [[ $mode == turbo ]] && envs="VGPU_ENTERPRISE_MODE=turbo VGPU_TC_EXACT=0 $jit" || envs="VGPU_ENTERPRISE_MODE=simple $jit"
  for t in $threads; do
    for ((r = 1; r <= runs; r++)); do
      # shellcheck disable=SC2086
      if ! res=$(env -u VGPU_MEMO -u VGPU_HOST_GPU $envs VGPU_THREADS="$t" VGPU_QUIET=1 VGPU_GPU=nvidia/h100 LD_LIBRARY_PATH="$build/shim" \
                 "$out/order" "${BLOCKS:-512}" "${ROUNDS:-2000}"); then
        echo "determinism: the program failed ($mode, $t threads, run $r)"; rc=1; continue
      fi
      while read -r kernel hash; do echo "$mode $t $r $kernel $hash" >> "$out/lines.txt"; done <<< "$res"
    done
  done
done

# shellcheck disable=SC2086
python3 -I - "$out/lines.txt" "$runs" $threads <<'PY' || rc=1
import sys
path, runs, threads = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
seen = {}   # (mode, kernel, threads) -> list of hashes
for line in open(path):
    mode, t, _, kernel, h = line.split()
    seen.setdefault((mode, kernel, t), []).append(h)
kernels = ["independent", "intsum", "ordered"]
bad = []
def distinct(mode, kernel, ts):
    return sorted({h for t in ts for h in seen.get((mode, kernel, t), [])})
for mode in ("simple", "turbo"):
    for k in kernels:
        for t in threads:
            if len(seen.get((mode, k, t), [])) != runs:
                bad.append("%s %s at %s threads: %d of %d runs gave a line" % (mode, k, t, len(seen.get((mode, k, t), [])), runs))
print("| mode | kernel | different results over %d runs at each of %s threads | |" % (runs, ", ".join(threads)))
print("| --- | --- | ---: | --- |")
for mode in ("simple", "turbo"):
    for k in kernels:
        d = distinct(mode, k, threads)
        must = mode == "turbo" or k != "ordered"
        note = "must be 1" if must else "not checked: follows the order of the blocks on several threads (one thread: %d)" % len(distinct(mode, k, ["1"]))
        print("| %s | %s | %d | %s |" % (mode, k, len(d), note))
        if must and len(d) != 1:
            bad.append("%s %s: %d different results (%s)" % (mode, k, len(d), ", ".join(d)))
if "1" in threads:
    if len(distinct("simple", "ordered", ["1"])) != 1:
        bad.append("simple ordered at one thread: %d different results" % len(distinct("simple", "ordered", ["1"])))
    for k in ("intsum", "ordered"):
        if distinct("turbo", k, threads) != distinct("simple", k, ["1"]):
            bad.append("turbo %s is not simple's at one thread" % k)
print()
print("**%s**" % ("FAILED: " + "; ".join(bad) if bad else "Turbo gave one result per kernel on every run and thread count; simple did wherever it must."))
sys.exit(1 if bad else 0)
PY
rm -f "$out/order"
exit $rc
