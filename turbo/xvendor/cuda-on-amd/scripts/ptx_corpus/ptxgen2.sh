#!/bin/bash
cd ~/xv-a; : > ptx/fail2.txt
for f in $(cat fail1.txt); do
  d=$(dirname $f); n=$(echo $f | sed "s#/#__#g; s#\.cu\$##")
  ( cd $d && timeout 300 nice nvcc -O3 -w -arch=sm_86 -ptx -DcudaThreadSynchronize=cudaDeviceSynchronize -DcudaThreadExit=cudaDeviceReset -I. -I../../common -I../common -I../../../common -I../util -I../../util -I ~/xv-a/gpu-rodinia/cuda/hybridsort $(basename $f) -o ~/xv-a/ptx/$n.ptx ) > ptx/$n.log 2>&1 || echo $f >> ptx/fail2.txt
done
echo done > ptx/DONE2
