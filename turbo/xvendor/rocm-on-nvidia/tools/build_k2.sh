#!/bin/bash
# ON server2: build kernels2 code object + case runner + the globals program, run natively on the RX 6800 (gfx1030) under the shared GPU lock.
export PATH=/opt/rocm-7.2.0/bin:$PATH
cd /tmp/xvendor-b || exit 1
nice -n 10 timeout 300 hipcc --offload-arch=gfx1030 --cuda-device-only --no-gpu-bundle-output -O2 kernels2.hip -o kernels2.co 2>&1 | grep -E "error"
/opt/rocm-7.2.0/lib/llvm/bin/llvm-objdump -d kernels2.co > kernels2.objdump.txt
nice -n 10 timeout 300 hipcc -O1 casesrun.cpp -o casesrun 2>&1 | grep -E "error"
nice -n 10 timeout 300 hipcc --offload-arch=gfx1030 -O2 hip_globals.cpp -o hip_globals 2>&1 | grep -E "error"
nice -n 10 timeout 300 hipcc --offload-arch=gfx1030 -O2 hip_extra.cpp -o hip_extra 2>&1 | grep -E "error"
rm -rf out_k2 out_glob out_extra; mkdir out_k2 out_glob out_extra
export HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0
flock /tmp/xvendor-gpu.lock nice -n 10 timeout -s KILL 60 ./casesrun kernels2.co out_k2
flock /tmp/xvendor-gpu.lock nice -n 10 timeout -s KILL 60 ./hip_globals out_glob
flock /tmp/xvendor-gpu.lock nice -n 10 timeout -s KILL 60 ./hip_extra kernels.co out_extra
