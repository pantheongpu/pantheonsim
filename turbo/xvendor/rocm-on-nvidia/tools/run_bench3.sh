#!/bin/bash
# ON THE RIG (needs data/k3/k3.co built on server2 from bench/k3.hip)
cd "$(dirname "$0")/.."
PYTHONPATH=. python3 -m amd2ptx data/k3/k3.co -o /tmp/k3_opt.ptx
PYTHONPATH=. python3 -m amd2ptx --no-opt data/k3/k3.co -o /tmp/k3_noopt.ptx
/usr/local/cuda-13.0/bin/nvcc -arch=sm_86 -cubin -O3 -Ibench bench/k3.cu -o /tmp/k3_ref.cubin
g++ -O2 bench/bench3.cpp -I/usr/local/cuda-13.0/include -o /tmp/bench3 -l:libcuda.so.1 -L/usr/lib/x86_64-linux-gnu
echo "== lifted WITH passes vs nvcc"; timeout -s KILL 300 /tmp/bench3 /tmp/k3_opt.ptx /tmp/k3_ref.cubin
echo "== lifted WITHOUT passes vs nvcc"; timeout -s KILL 300 /tmp/bench3 /tmp/k3_noopt.ptx /tmp/k3_ref.cubin
