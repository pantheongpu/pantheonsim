#!/bin/bash
# run_matrix.sh -- full round-2 matrix from WSL (text only here): A10G oracle once, then the RX 6800 in
# wave32 {strict,trust,check} and wave64 {trust,check}; each compared byte for byte with the oracle.
# Result: results/matrix.txt.   usage: NVIP=<ip> scripts/run_matrix.sh
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$HERE"
OUTTXT=results/matrix.txt
: > $OUTTXT
scripts/run_nv.sh 2>&1 | tail -2 | sed 's/^/oracle: /' | tee -a $OUTTXT
for cfg in "32 strict" "32 trust" "32 check" "64 trust" "64 check"; do
  set -- $cfg
  W=$1; MM=$2
  OUT=out_amd; [ "$W" = 64 ] && OUT=out_amd_w64
  rm -rf results/$OUT
  echo "=== RX 6800 wave$W membermask=$MM" | tee -a $OUTTXT
  WAVE=$W KEEP=0 scripts/run_r2.sh $MM 2>&1 | grep -E 'VIOL|ran|LAUNCH|rror|SKIP|vendor' | tee -a $OUTTXT
  python3 scripts/compare.py results/out_nv results/$OUT | grep -v ' IDENTICAL' | tee -a $OUTTXT
done
