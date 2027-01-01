#!/bin/bash
# ON server2: hipify the PolyBench/GPU CUDA sources and build each benchmark with stock hipcc for gfx1030.
# Produces /tmp/xvendor-b/pb/bin/<name> (full host program) and /tmp/xvendor-b/pb/co/<name>.co (device code only).
export PATH=/opt/rocm-7.2.0/bin:$PATH
cd /tmp/xvendor-b/pb/polybenchGpu || exit 1
mkdir -p ../bin ../co
find . -name '*.cu' -o -name '*.cuh' -o -name '*.h' -o -name '*.c' | xargs -r hipify-perl -inplace -quiet-warnings >/dev/null 2>&1
for d in CUDA/*/; do
  n=$(basename $d); src=$(ls $d*.cu | head -1)
  # *.cu is compiled as HIP with -x hip; polybench.c is compiled as C++ too
  nice -n 10 timeout 600 hipcc --offload-arch=gfx1030 -O2 -w -x hip -I common -I $d $src -o ../bin/$n 2>../bin/$n.log || echo "BUILD FAIL $n"
  nice -n 10 timeout 600 hipcc --offload-arch=gfx1030 --cuda-device-only --no-gpu-bundle-output -O2 -w -x hip -I common -I $d $src -o ../co/$n.co 2>>../bin/$n.log || echo "CO FAIL $n"
done
ls ../bin | grep -v log | wc -l; ls ../co | wc -l
