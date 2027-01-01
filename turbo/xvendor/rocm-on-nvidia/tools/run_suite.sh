#!/bin/bash
# ON THE RIG: the whole regression suite, one summary per group.  Lifter switches pass through the environment
# (AMD2PTX_CHECK_UNIFORM=1, AMD2PTX_NO_UNROLL=1, AMD2PTX_NOOPT=1); the shim cache key includes them.
cd "$(dirname "$0")/.."
export AMD2PTX_HOME=$PWD LD_LIBRARY_PATH=$PWD/shim/build
echo "switches: uniform-check=${AMD2PTX_CHECK_UNIFORM:-0} no-unroll=${AMD2PTX_NO_UNROLL:-0} no-opt=${AMD2PTX_NOOPT:-0}"
echo "M0:   $(PYTHONPATH=. python3 -m amd2ptx $( [ -n "$AMD2PTX_CHECK_UNIFORM" ] && echo --check-uniform ) data/kernels.co -o /tmp/suite_m0.ptx && timeout -s KILL 100 python3 harness/run_nv.py /tmp/suite_m0.ptx data/native 2>&1 | tail -1)"
echo "shim: $(tools/run_shim_tests.sh 2>&1 | grep -E 'IDENTICAL|identical' | tr '\n' ';')"
echo "k2:   $(tools/run_k2.sh 2>&1 | tail -1)"
tools/run_m2b_tests.sh 2>&1 | grep -E "IDENTICAL|DIFFERENT|mismatch" | sed "s/^/m2b: /"
tools/run_rod_cmp.sh 2>&1 | grep -E "^[a-z_0-9]+:" | grep -vE "^(lud|srad_v2)" | sed 's/ shim-stderr.*//' | cut -c1-110
[ -n "$SKIP_PB" ] || tools/run_pb.sh 2>&1 | grep -E "^[A-Z0-9-]+ rc" | sed 's/nonmatching(program self-check)://; s/ stderr-lines//' | cut -c1-120
echo "xid since boot: $(sudo dmesg | grep -ci xid)"
