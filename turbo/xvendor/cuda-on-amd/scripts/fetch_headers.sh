#!/bin/bash
# fetch_headers.sh -- copy the CUDA 13.2 and ROCm 7.2 headers that `xvtable.py build` reads into /tmp/xvm1hdr (not committed:
# the CUDA headers are NVIDIA's). Needs the A10G (IP via aws) and server2.
set -euo pipefail
IP=${NVIP:-$(aws --profile pantheon ec2 describe-instances --region us-east-1 --instance-ids ${AWS_INSTANCE:-i-0xxxxxxxxxxxxxxxx} --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)}
mkdir -p /tmp/xvm1hdr/cuda /tmp/xvm1hdr/hip
for f in cuda_runtime_api.h driver_types.h cuda.h; do scp -q -i ~/.ssh/id_rsa -o StrictHostKeyChecking=no ubuntu@$IP:/usr/local/cuda-13.2/include/$f /tmp/xvm1hdr/cuda/; done
for f in hip_runtime_api.h driver_types.h; do scp -q user@server2:/opt/rocm-7.2.0/include/hip/$f /tmp/xvm1hdr/hip/; done
echo "headers in /tmp/xvm1hdr; then: python3 table/xvtable.py build --cuda-hdr /tmp/xvm1hdr/cuda --hip-hdr /tmp/xvm1hdr/hip"
