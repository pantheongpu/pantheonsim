#!/bin/bash
cd ~/xv-a
F="-O3 -w -arch=sm_86 -ptx -use_fast_math -DcudaThreadSynchronize=cudaDeviceSynchronize -DcudaThreadExit=cudaDeviceReset -I. -I../../common -I../common -I../../../common -I../util -I../../util -I$HOME/xv-a/stub"
for p in ptx/*.ptx; do
  n=$(basename $p .ptx); f=$(echo $n | sed "s#__#/#g").cu
  [ -f "$f" ] || continue
  (cd $(dirname $f) && nice nvcc $F -include sys/time.h -include $HOME/xv-a/stub/rt.h $(basename $f) -o ~/xv-a/ptxfm/$n.ptx) > /dev/null 2>&1
done
echo done > ptxfm/DONE
