#!/bin/bash
# M1 end to end.  Nothing builds or runs on the dev box except ssh/scp/rsync.
#   server2 (server2, shared GPU lock, files under /tmp/xvendor-b):  build with stock hipcc + run natively on the RX 6800
#   A10G rig (ubuntu@$RIGIP):                                               build the shim, run the same binaries through it
set -euo pipefail
cd "$(dirname "$0")/.."
AMD=user@server2; RIG="ssh -i $HOME/.ssh/id_rsa ubuntu@${RIGIP:-203.0.113.1}"
echo "== server2: kernels, runners, PolyBench, Rodinia (native results land in data/)"
ssh $AMD 'mkdir -p /tmp/xvendor-b'
scp -q src/*.hip src/*.cpp tools/build_k2.sh tools/build_polybench.sh tools/build_rodinia.sh tools/run_rod.sh tools/dumpmemcpy.cpp bench/k3.inc bench/k3.hip $AMD:/tmp/xvendor-b/
ssh $AMD 'bash /tmp/xvendor-b/build_k2.sh'                    # kernels2.co + casesrun + native outputs (flock'd GPU launch)
# (PolyBench/Rodinia: stage the sources, then build_polybench.sh / build_rodinia.sh, then run the binaries under LD_PRELOAD=libdump.so with flock)
echo "== rig: shim, lifter checks, tests"
tools/sync.sh
$RIG 'cd xvb && tools/build_shim.sh && python3 tools/check_decode.py data/kernels.co data/kernels.objdump.txt \
  && tools/run_shim_tests.sh && tools/run_k2.sh && python3 tools/ulp_report.py data/k2/native out_k2 && tools/run_rod_cmp.sh && tools/run_pb.sh && tools/run_bench.sh && tools/run_bench3.sh'
