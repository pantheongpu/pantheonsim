#!/bin/bash
# End-to-end M0 (direction B): HIP kernels -> gfx1030 code object -> lifted PTX -> A10G, compared
# byte for byte with the same code object run natively on the RX 6800.
# Nothing builds or runs on the machine this script is started from except ssh/scp/rsync.
set -euo pipefail
cd "$(dirname "$0")/.."
AMD=user@server2
RIGKEY=$HOME/.ssh/id_rsa
RIGIP=${RIGIP:-$(aws --profile pantheon ec2 describe-instances --region us-east-1 --instance-ids i-0xxxxxxxxxxxxxxxx --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)}
RIG="ssh -i $RIGKEY -o StrictHostKeyChecking=no ubuntu@$RIGIP"

echo "== 1. AMD side (server2, RX 6800 = HIP device 0): build code object, run it natively"
ssh $AMD 'free -g | head -2; uptime; mkdir -p /tmp/xvendor-b'
scp -q src/kernels.hip src/run_native.cpp $AMD:/tmp/xvendor-b/
ssh $AMD 'cd /tmp/xvendor-b && export PATH=/opt/rocm-7.2.0/bin:$PATH && L=/opt/rocm-7.2.0/lib/llvm/bin &&
  nice -n 10 timeout 300 hipcc --offload-arch=gfx1030 --cuda-device-only --no-gpu-bundle-output -O2 kernels.hip -o kernels.co &&
  $L/llvm-objdump -d kernels.co > kernels.objdump.txt &&
  nice -n 10 timeout 300 hipcc -O1 run_native.cpp -o run_native &&
  rm -rf out_native && mkdir out_native &&
  HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 nice -n 10 timeout -s KILL 60 ./run_native kernels.co out_native'
mkdir -p data && rm -rf data/native && mkdir data/native
scp -q $AMD:/tmp/xvendor-b/kernels.co $AMD:/tmp/xvendor-b/kernels.objdump.txt data/
scp -q $AMD:/tmp/xvendor-b/out_native/* data/native/
ssh $AMD 'rm -rf /tmp/xvendor-b; ls /tmp/xvendor-b 2>&1 | head -1'

echo "== 2. NVIDIA side (A10G): decode check, lift, ptxas, run lifted PTX through the driver JIT"
rsync -az --delete -e "ssh -i $RIGKEY -o StrictHostKeyChecking=no" --exclude .git --exclude __pycache__ ./ ubuntu@$RIGIP:/home/ubuntu/xvb/
$RIG 'cd xvb &&
  python3 tools/check_decode.py data/kernels.co data/kernels.objdump.txt &&
  PYTHONPATH=. python3 -m amd2ptx data/kernels.co --ir -o data/kernels.ptx 2> data/kernels.ir.txt &&
  /usr/local/cuda-13.0/bin/ptxas -arch=sm_86 -v data/kernels.ptx -o /tmp/k.cubin 2>&1 | grep -E "Used|error" &&
  timeout -s KILL 120 python3 harness/run_nv.py data/kernels.ptx data/native;
  echo "xid lines in dmesg: $(sudo dmesg | grep -ci xid || true)"'
scp -q -i $RIGKEY ubuntu@$RIGIP:xvb/data/kernels.ptx ubuntu@$RIGIP:xvb/data/kernels.ir.txt data/
