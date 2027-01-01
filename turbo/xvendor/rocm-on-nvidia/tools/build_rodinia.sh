#!/bin/bash
# ON server2: hipify the Rodinia CUDA apps and build each with stock hipcc for gfx1030 (same defines as the earlier CUDA build).
export PATH=/opt/rocm-7.2.0/bin:$PATH
cd /tmp/xvendor-b/rod || exit 1
mkdir -p bin co
find . \( -name '*.cu' -o -name '*.cuh' -o -name '*.h' \) | xargs -r hipify-perl -inplace -quiet-warnings >/dev/null 2>&1
H="nice -n 10 timeout 600 hipcc --offload-arch=gfx1030 -O2 -w"
build() { name=$1; shift; $H "$@" -o bin/$name 2>bin/$name.log || echo "BUILD FAIL $name: $(grep -m2 error bin/$name.log)"; }
co() { name=$1; shift; $H --cuda-device-only --no-gpu-bundle-output "$@" -o co/$name.co 2>>bin/$name.log || echo "CO FAIL $name"; }
for f in backprop facetrain imagenet; do nice -n 10 hipcc -x c -std=gnu89 -O2 -w -c backprop/$f.c -o bin/bp_$f.o -Ibackprop; done
build backprop bin/bp_backprop.o bin/bp_facetrain.o bin/bp_imagenet.o -x hip backprop/backprop_cuda.cu -Ibackprop -lm
co backprop -x hip backprop/backprop_cuda.cu -Ibackprop
build gaussian -x hip gaussian/gaussian.cu
co gaussian -x hip gaussian/gaussian.cu
build lud -x hip lud/cuda/lud.cu lud/cuda/lud_kernel.cu -x c lud/common/common.c -Ilud/common -Ilud/cuda
co lud -x hip lud/cuda/lud.cu -Ilud/common -Ilud/cuda
build needle -x hip -DTRACEBACK nw/needle.cu -Inw
co needle -x hip -DTRACEBACK nw/needle.cu -Inw
build pathfinder -x hip -DBENCH_PRINT pathfinder/pathfinder.cu
co pathfinder -x hip -DBENCH_PRINT pathfinder/pathfinder.cu
build srad_v2 -x hip -DOUTPUT srad/srad_v2/srad.cu -Israd/srad_v2
co srad_v2 -x hip -DOUTPUT srad/srad_v2/srad.cu -Israd/srad_v2
build hotspot -x hip hotspot/hotspot.cu
co hotspot -x hip hotspot/hotspot.cu
build bfs -x hip bfs/bfs.cu -Ibfs
co bfs -x hip bfs/bfs.cu -Ibfs
build nn -x hip -include string.h nn/nn_cuda.cu
co nn -x hip -include string.h nn/nn_cuda.cu
ls bin | grep -v log | tr '\n' ' '; echo; ls co | tr '\n' ' '
