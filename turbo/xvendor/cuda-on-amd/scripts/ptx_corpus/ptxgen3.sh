#!/bin/bash
cd ~/xv-a
F="-O3 -w -arch=sm_86 -ptx -DcudaThreadSynchronize=cudaDeviceSynchronize -DcudaThreadExit=cudaDeviceReset -I. -I../../common -I../common -I../../../common -I../util -I../../util -I$HOME/xv-a/stub"
for f in gpu-rodinia/cuda/cfd/euler3d.cu gpu-rodinia/cuda/cfd/pre_euler3d.cu gpu-rodinia/cuda/cfd/euler3d_double.cu gpu-rodinia/cuda/cfd/pre_euler3d_double.cu; do
  n=$(echo $f | sed "s#/#__#g; s#\.cu\$##"); (cd $(dirname $f) && nice nvcc $F $(basename $f) -o ~/xv-a/ptx/$n.ptx) > ptx/$n.log 2>&1
done
(cd gpu-rodinia/cuda/heartwall && nice nvcc $F -I../AVI -I./AVI -include stdio.h main.cu -o ~/xv-a/ptx/gpu-rodinia__cuda__heartwall__main.ptx) > ptx/hw.log 2>&1
(cd polybenchGpu/CUDA/DOITGEN && nice nvcc $F -include sys/time.h doitgen.cu -o ~/xv-a/ptx/polybenchGpu__CUDA__DOITGEN__doitgen.ptx) > ptx/doitgen.log 2>&1
echo done > ptx/DONE3
