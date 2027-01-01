#!/bin/bash
# ON THE RIG
cd "$(dirname "$0")/.."
PYTHONPATH=. python3 -m amd2ptx data/kernels.co -o /tmp/bench_opt.ptx
PYTHONPATH=. python3 -m amd2ptx data/kernels.co --no-opt -o /tmp/bench_noopt.ptx
NVCC=/usr/local/cuda-13.0/bin/nvcc
$NVCC -arch=sm_86 -cubin -O3 bench/ref.cu -o /tmp/bench_ref.cubin
g++ -O2 bench/bench.cpp -I/usr/local/cuda-13.0/include -o /tmp/bench -l:libcuda.so.1 -L/usr/lib/x86_64-linux-gnu
echo "== lifted WITH passes vs hand-written CUDA"; timeout -s KILL 300 /tmp/bench /tmp/bench_opt.ptx /tmp/bench_ref.cubin
echo "== lifted WITHOUT passes vs hand-written CUDA"; timeout -s KILL 300 /tmp/bench /tmp/bench_noopt.ptx /tmp/bench_ref.cubin
