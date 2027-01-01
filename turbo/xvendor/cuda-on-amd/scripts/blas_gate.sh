#!/bin/bash
# blas_gate.sh [--no-run] -- the cuBLAS-on-hipBLAS numeric gate. Runs scripts/run_blas.sh (A10G + server2, see the rules in its header) and then judges the results
# with scripts/blas_gate.py: integer-valued cases and the hashed enum/variant/Lt programs are strict pass/fail, the random-float table is report-only.
# --no-run judges the existing results/ only (no machine needed). Deterministic: fixed seeds, no tolerance in the strict part. Exit status 0 = pass.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
if [ "${1:-}" != "--no-run" ]; then bash "$HERE/run_blas.sh" > "$HERE/../results/blas_gate_run.log" 2>&1 || { echo "run_blas.sh failed, see results/blas_gate_run.log"; exit 2; }; fi
python3 -I "$HERE/blas_gate.py"
