#!/usr/bin/env bash
# tools/fttn/amd_matrix_probe.cpp, the program a rented AMD card runs for the matrix-core numerics (#730), built by a ROCm hipcc and run on the
# simulated MI300X, MI250X, MI350X (MFMA, wave64), RX 7900 XTX and RX 9070 XT (WMMA, wave32): the inputs of tools/numerics/block_fma.py, one matrix
# instruction each, and tools/fttn/amd_card_report.py's verdict. The simulator sums an instruction's products and accumulator in double and
# rounds once, a rule of the block-FMA family (block 16, every bit kept, to nearest), so the verdict must be "agrees" with no mismatch: a
# probe that loaded its operands into the wrong lanes or read the wrong result lane would not be in the family at all. The same program
# on a card is what card-run-amd.sh runs. The MI300X and the MI350X are the exception (#730): a card gave the CDNA3 model's words, not the double sum's, so their
# probe runs on the card's recorded inputs (amd/tests/data/card/<profile>/matrix) and must give the card's recorded words. Skips where no ROCm hipcc is installed.
set -uo pipefail
build="${VGPU_BUILD_DIR:-build}"
root="$(cd "$(dirname "$0")/../../.." && pwd)"
[[ -x "$build/vgpu" ]] || { echo "SKIP: no $build/vgpu"; exit 0; }
[[ -e "$build/shim/libamdhip64.so.7" ]] || { echo "SKIP: no HIP shim in $build/shim"; exit 0; }
command -v python3 >/dev/null || { echo "SKIP: no python3"; exit 0; }
rocm=""
for c in "${VGPU_ROCM_PATH:-}" "${ROCM_PATH:-}" /opt/rocm; do
  [[ -n "$c" && -x "$c/bin/hipcc" ]] && { rocm=$c; break; }
done
[[ -n "$rocm" ]] || { echo "SKIP: no ROCm hipcc found (set VGPU_ROCM_PATH)"; exit 0; }
export ROCM_PATH=$rocm HIP_PATH=$rocm
export HIP_CLANG_PATH=$([[ -d $rocm/lib/llvm/bin ]] && echo "$rocm/lib/llvm/bin" || echo "$rocm/llvm/bin")
export HIP_DEVICE_LIB_PATH=$([[ -d $rocm/amdgcn/bitcode ]] && echo "$rocm/amdgcn/bitcode" ||
                             ls -d "$rocm"/llvm/lib/clang/*/lib/amdgcn/bitcode "$rocm"/lib/llvm/lib/clang/*/lib/amdgcn/bitcode 2>/dev/null | head -1)
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
# A sanitizer-instrumented shim needs its runtime loaded first (and --preload would replace it).
preload=""
if command -v objdump >/dev/null; then
  preload=$(objdump -p "$build/shim/libamdhip64.so.7" 2>/dev/null | awk '/NEEDED/ && /lib(asan|tsan)\.so/ {print $2}')
fi
python3 -I "$root/tools/numerics/block_fma.py" gen --out "$tmp/vectors.txt" 2>/dev/null || { echo "FAIL  block_fma.py gen"; exit 1; }
fail=0
for p in mi300x:gfx942 mi250x:gfx90a mi350x:gfx950 rx7900xtx:gfx1100 rx9070xt:gfx1201; do
  prof=${p%%:*} gfx=${p#*:}
  d="$tmp/$prof"; mkdir -p "$d"
  if ! "$rocm/bin/hipcc" -O1 -w --offload-arch="$gfx" -I"$rocm/include" "$root/tools/fttn/amd_matrix_probe.cpp" -o "$d/probe" -L"$rocm/lib" -Wl,-rpath,"$rocm/lib" 2>"$d/err"; then
    echo "FAIL  $rocm's hipcc builds the probe for $gfx: $(grep -m1 error "$d/err")"; fail=1; continue
  fi
  rec="$root/amd/tests/data/card/$prof/matrix"; recorded=0
  sets="$tmp/vectors.txt:$d/results.txt"
  if [[ -r "$rec/results.txt" ]]; then
    recorded=1; sets="$rec/vectors.txt:$d/results.txt:$rec/results.txt"
    mv="$rec/model-vectors.txt"; [[ -r "$mv" ]] || mv="$root/amd/tests/data/card/mi300x/matrix/model-vectors.txt"   # (the MI350X's words are on the MI300X's inputs)
    [[ -r "$rec/model-results.txt" ]] && sets="$sets $mv:$d/model-results.txt:$rec/model-results.txt"
  fi
  rc=0
  for set in $sets; do
    IFS=: read -r vin vout vwant <<< "$set"
    if [[ -n "$preload" ]]; then
      LD_PRELOAD="$preload" VGPU_QUIET=1 VGPU_GPU="amd/$prof" LD_LIBRARY_PATH="$build/shim:$rocm/lib" timeout 600 "$d/probe" "$vin" "$vout" 2>"$d/run.err"
    else
      LD_LIBRARY_PATH="$rocm/lib" VGPU_QUIET=1 "$build/vgpu" run --preload --gpu "amd/$prof" -- "$d/probe" "$vin" "$vout" 2>"$d/run.err"
    fi
    rc=$?
    (( rc == 0 )) || break
    if [[ -n "$vwant" ]] && ! cmp -s "$vout" "$vwant"; then rc=99; echo "FAIL  $prof ($gfx): $(diff "$vout" "$vwant" | grep -c '^<') of $(wc -l < "$vwant") words differ from the card's in $(basename "$vwant")"; break; fi
  done
  if (( rc != 0 )); then echo "FAIL  the probe on the simulated $prof ($gfx): rc=$rc"; tail -25 "$d/run.err" | sed 's/^/        /'; fail=1; continue; fi
  if (( recorded )); then echo "ok    $prof ($gfx): every word of the card's recorded run (the CDNA3 model's)"; continue; fi
  cp "$tmp/vectors.txt" "$d/vectors.txt"; echo "gfx $gfx" > "$d/gpu.txt"
  bash "$root/tools/fttn/card-run-amd.sh" --analyze "$d" > "$d/report.txt" 2>&1
  verdict=$(python3 -I -c 'import json,sys; j=json.load(open(sys.argv[1])); print(j["verdict"], j["mismatches_of_today"])' "$d/matrix-sum.json" 2>/dev/null)
  if [[ "$verdict" == "agrees 0" ]]; then echo "ok    $prof ($gfx): the probe's results are the simulator's rule on every input"; else
    echo "FAIL  $prof ($gfx): verdict '$verdict'"; sed 's/^/        /' "$d/report.txt" | tail -8; fail=1; fi
done
exit $fail
