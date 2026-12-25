#!/usr/bin/env bash
# What a rented AMD card is asked for the matrix-core numerics (#730), in one run. Needs the card, ROCm (hipcc) and this repository; no simulator
# build. Makes no cloud call: launch the machine, run this on it, copy <out-dir> back.
#
#   tools/fttn/card-run-amd.sh <out-dir>              run on the card
#   tools/fttn/card-run-amd.sh --analyze <out-dir>    only the analysis half, on a directory with gpu.txt, vectors.txt and results.txt
#
# What it runs: the inputs of tools/numerics/block_fma.py (about 17 inputs that tell every rule of its family apart, each pair by three of them),
# one matrix instruction each (tools/fttn/amd_matrix_probe.cpp: MFMA 16x16x16 f16 on gfx908/90a/942/950, WMMA on gfx11 and gfx12), and the rules
# that reproduce the card's results (tools/fttn/amd_card_report.py): <out>/matrix-sum.json and matrix-sum.md. Copy the directory back.
#
# Cards still wanted (nothing here launches them):
#   MI210 or MI250X (gfx90a), RX 7900 XTX (gfx1100), RX 9070 XT (gfx1201), MI100 (gfx908, CDNA1; no profile yet). Run 2026-12-17: MI300X and MI350X, f16 only (docs/matrix-numerics.md)
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
if [[ "${1:-}" == "--analyze" ]]; then
  d="${2:?usage: $0 --analyze <out-dir>}"
  exec python3 -I "$root/tools/fttn/amd_card_report.py" "$d"
fi
out="$(mkdir -p "${1:?usage: $0 <out-dir>}" && cd "$1" && pwd)"
rocm="${ROCM_PATH:-/opt/rocm}"
hipcc="${HIPCC:-$rocm/bin/hipcc}"
[[ -x "$hipcc" ]] || hipcc="$(command -v hipcc || true)"
[[ -n "$hipcc" ]] || { echo "no hipcc (set ROCM_PATH)"; exit 1; }
gfx="$("$rocm/bin/rocminfo" 2>/dev/null | awk '/^ *Name: *gfx/ {print $2; exit}')"
[[ -n "$gfx" ]] || { echo "no AMD GPU (rocminfo shows none)"; exit 1; }
{ echo "gfx $gfx"; "$rocm/bin/rocminfo" 2>/dev/null | awk '/Marketing Name/ {print; exit}'; "$hipcc" --version | head -1; date -u +%Y-%m-%d; } > "$out/gpu.txt"
cat "$out/gpu.txt"
python3 -I "$root/tools/numerics/block_fma.py" gen --out "$out/vectors.txt" || exit 1
"$hipcc" --offload-arch="$gfx" -O1 -w -o "$out/amd_matrix_probe" "$root/tools/fttn/amd_matrix_probe.cpp" 2> "$out/probe.build.err" \
  || { echo "the probe does not build for $gfx: $out/probe.build.err"; exit 1; }
"$out/amd_matrix_probe" "$out/vectors.txt" "$out/results.txt" 2> "$out/probe.err"; rc=$?
cat "$out/probe.err"
(( rc == 0 )) || { echo "the probe failed (rc=$rc)"; exit 1; }
python3 -I "$root/tools/fttn/amd_card_report.py" "$out"
echo "done: $out"
