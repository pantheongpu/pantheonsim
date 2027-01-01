#!/bin/bash
# gen_ptx.sh -- run ON THE NVIDIA BOX (nvcc there): cuda/warp_tests.cu -> kernels/warp_tests.ptx
# (the PTX nvcc emits is the translator's input AND is JIT'd by the CUDA driver as the oracle).
set -euo pipefail
nvcc -ptx -arch=compute_86 -O3 "$1" -o "$2" -diag-suppress 177
