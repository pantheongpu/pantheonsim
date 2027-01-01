#!/bin/bash
# int_regression.sh -- the whole on-card regression of the integration round, in order, from WSL (every build/run is remote):
#   r1's 23 tests (xvrun), r2's 74-case matrix (wave32 strict/trust/check, wave64 trust/check), M1's tests + probe_run, then the benchmark
#   pass on the RX 6800 through the shim. Needs NVIP (A10G) and the A10G-built benchmark binaries in ~/xv-int/bench/bin.
cd "$(dirname "$0")/.."
export NVIP=${NVIP:?set NVIP} XV_NV_IP=$NVIP
OUT=${OUT:-/tmp/xv_int_regression}; mkdir -p $OUT; : > $OUT/chain.log
python3 tools/xvrun.py --md results/int_r1_tests.md $(ls tests/cases/*.spec | xargs -n1 basename | sed 's/.spec//') > $OUT/r1.log 2>&1; echo "r1 rc=$?" >> $OUT/chain.log
scripts/run_matrix.sh > $OUT/matrix.log 2>&1; echo "matrix rc=$?" >> $OUT/chain.log
KEEP=1 scripts/run_m1.sh > $OUT/m1.log 2>&1; echo "m1 rc=$? (non-zero is expected while probe_run kernels differ)" >> $OUT/chain.log
bench/run_amd.sh "" ${TAG:-amd} > $OUT/amd.log 2>&1; echo "bench rc=$?" >> $OUT/chain.log
echo chain-done >> $OUT/chain.log
