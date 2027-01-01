#!/usr/bin/env bash
# hipcc builds for gfx1030 (RX 6800): probes and the decides programs. nice 10, one at a time.
set -euo pipefail
cd ~/r30-amdcard/probe
H=/opt/rocm-7.2.0/bin/hipcc
B=~/r30-amdcard/src/scripts/bench-programs/hip
mkdir -p bin
nice -n 10 $H -O2 --offload-arch=gfx1030 vadd.cpp -o bin/vadd
nice -n 10 $H -O2 --offload-arch=gfx1030 vmmprobe.cpp -o bin/vmmprobe
nice -n 10 $H -O2 --offload-arch=gfx1030 gemm.cpp -o bin/gemm
nice -n 10 $H -O2 --offload-arch=gfx1030 rbgemm.cpp -o bin/rbgemm -lrocblas
for p in "rope_precise rope.cpp -DFAST=0" "rope_fast rope.cpp -DFAST=1" "softmax softmax.cpp" "kernel_sums kernel_sums.cpp" "gelu_tanh gelu_tanh.cpp" "stencil stencil.cpp"; do
  set -- $p; o=$1 s=$2; shift 2
  nice -n 10 $H -O2 -std=c++17 --offload-arch=gfx1030 "$@" $B/$s -o bin/$o
done
ls bin
