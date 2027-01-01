#!/bin/bash
# compile every .cu under src dirs to PTX (sm_86), one file at a time
cd ~/xv-a; mkdir -p ptx; : > ptx/fail.txt
for f in $(find polybenchGpu/CUDA gpu-rodinia/cuda -name "*.cu"); do
  d=$(dirname $f); n=$(echo $f | sed "s#/#__#g; s#\.cu\$##")
  ( cd $d && timeout 300 nice nvcc -O3 -w -arch=sm_86 -ptx -I. -I../../common -I../common -I../../../common -I../util -I../../util $(basename $f) -o ~/xv-a/ptx/$n.ptx ) > ptx/$n.log 2>&1 || echo $f >> ptx/fail.txt
done
echo done > ptx/DONE
