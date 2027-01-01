#!/bin/bash
# build the sweep on the A10G and copy it to server2 (same binary, md5 checked)
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd); NV=ubuntu@${NVIP:?set NVIP}; R=user@server2
ssh -i ~/.ssh/id_rsa $NV 'mkdir -p ~/xv-int/mufu'
scp -q -i ~/.ssh/id_rsa "$HERE/cuda_tests/mufu_sweep.cu" $NV:xv-int/mufu/
ssh -i ~/.ssh/id_rsa $NV 'cd ~/xv-int/mufu && export PATH=/usr/local/cuda-13.2/bin:$PATH && nvcc -O2 -cudart shared -gencode arch=compute_86,code=[sm_86,compute_86] -w mufu_sweep.cu -o mufu_sweep && md5sum mufu_sweep'
T=$(mktemp -d); scp -q -i ~/.ssh/id_rsa $NV:xv-int/mufu/mufu_sweep $T/; ssh $R 'mkdir -p /tmp/xvendor-int/mufu'; scp -q $T/mufu_sweep $R:/tmp/xvendor-int/mufu/; ssh $R 'md5sum /tmp/xvendor-int/mufu/mufu_sweep'; rm -rf $T
