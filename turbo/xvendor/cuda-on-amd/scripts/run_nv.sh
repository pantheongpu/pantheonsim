#!/bin/bash
# run_nv.sh -- from WSL: build the test PTX with nvcc on the A10G box, run the oracle there, fetch
# kernels/warp_tests.ptx and results/out_nv/.  usage: NVIP=<ip> scripts/run_nv.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
A=ubuntu@${NVIP:?set NVIP}
SSH="ssh -i $HOME/.ssh/id_rsa -o StrictHostKeyChecking=no"
SCP="scp -q -i $HOME/.ssh/id_rsa"
$SSH $A 'mkdir -p ~/xv-int/a2/kernels ~/xv-int/a2/host ~/xv-int/a2/cuda ~/xv-int/a2/scripts'
$SCP "$HERE/cuda/warp_tests.cu" $A:xv-int/a2/cuda/; $SCP "$HERE/host/xvhost.cpp" $A:xv-int/a2/host/
$SCP "$HERE/kernels/raw.ptx" $A:xv-int/a2/kernels/; $SCP "$HERE/scripts/gen_ptx.sh" $A:xv-int/a2/scripts/
$SSH $A 'cd ~/xv-int/a2 && nice scripts/gen_ptx.sh cuda/warp_tests.cu kernels/warp_tests.ptx && nice nvcc -O2 -o xvhost host/xvhost.cpp -lcuda 2>&1 | grep -i " error" || true
  rm -rf out_nv; mkdir -p out_nv; timeout -s KILL 60 ./xvhost kernels/warp_tests.ptx,kernels/raw.ptx out_nv > run_nv.log; tail -1 run_nv.log; sudo dmesg | grep -ci xid || true'
$SCP $A:xv-int/a2/kernels/warp_tests.ptx "$HERE/kernels/"
rm -rf "$HERE/results/out_nv"; $SCP -r $A:xv-int/a2/out_nv "$HERE/results/"; $SCP $A:xv-int/a2/run_nv.log "$HERE/results/run_nv.log"
