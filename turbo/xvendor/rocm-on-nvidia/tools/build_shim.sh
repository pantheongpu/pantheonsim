#!/bin/bash
# run ON THE RIG: builds the HIP shim (needs g++, CUDA headers, libcuda.so.1, shim/hip_include copied from ROCm)
set -e; cd "$(dirname "$0")/../shim"; mkdir -p build
python3 ../tools/gen_shim_stubs.py
g++ -std=c++17 -O1 -fPIC -shared -D__HIP_PLATFORM_AMD__ -Ihip_include -I/usr/local/cuda-13.0/include shim.cpp stubs.cpp \
  -o build/libamdhip64.so.7 -Wl,--version-script=shim.map -Wl,-soname,libamdhip64.so.7 -l:libcuda.so.1 -L/usr/lib/x86_64-linux-gnu
ls -la build
