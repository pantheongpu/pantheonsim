#!/bin/bash
# build_nv.sh -- runs ON THE A10G in ~/xv-int/bench: builds the benchmark programs with nvcc (dynamic cudart, PTX + SASS in the
# fatbin) into bin/. PolyBench/GPU each in two variants:
#   NAME_sc    the program as shipped (CPU reference run inside, prints its own CPU-vs-GPU self check; timing lines vary)
#   NAME_dump  the same host code with only the two benchmark config defines removed (POLYBENCH_TIME, RUN_ON_CPU), so the program
#              prints the whole GPU result array to stderr (hex floats, %a = exact bits) and no timing. Kernels untouched.
# Rodinia programs are built as they are (compat.h only maps the removed cudaThreadSynchronize).
set -uo pipefail
export PATH=/usr/local/cuda-13.2/bin:$PATH
B=$HOME/xv-int/bench; mkdir -p $B/bin; cd $B
GEN="-gencode arch=compute_86,code=[sm_86,compute_86]"
COMMON="-O3 -cudart shared $GEN -w -include $B/compat.h"
PB=$B/polybenchGpu/CUDA
# name:dir:source
PBLIST=${PBLIST:-"2DCONV:2DConvolution 3MM:3mm GEMM:gemm JACOBI2D:jacobi2D GESUMMV:gesummv MVT:mvt SYRK:syrk CORR:correlation ATAX:atax BICG:bicg 2MM:2mm"}
for e in $PBLIST; do
  d=${e%%:*}; src=${e#*:}
  [ -f $PB/$d/$src.cu ] || { echo "NOSRC $d/$src.cu"; continue; }
  # sc: as shipped
  ( cd $PB/$d && nvcc $COMMON -DDATA_TYPE=float "-DDATA_PRINTF_MODIFIER=\"%a \"" $src.cu -o $B/bin/pb_${d}_sc 2>&1 | grep -E "error" | head -3 )
  # dump: config defines removed (the only edit; kernels and host code are otherwise untouched)
  mkdir -p $B/polybenchGpu/CUDA_dump/$d && cp $PB/$d/* $B/polybenchGpu/CUDA_dump/$d/ && sed -i 's/^#define POLYBENCH_TIME.*$//; s/^#define RUN_ON_CPU.*$//' $B/polybenchGpu/CUDA_dump/$d/$src.cu
  ( cd $B/polybenchGpu/CUDA_dump/$d && nvcc $COMMON -DDATA_TYPE=float "-DDATA_PRINTF_MODIFIER=\"%a \"" $src.cu -o $B/bin/pb_${d}_dump 2>&1 | grep -E "error" | head -3 )
  ls -la $B/bin/pb_${d}_sc $B/bin/pb_${d}_dump 2>&1 | awk '{print $NF, $5}'
done

# ---- *_dumpS: the dump variant at small problem sizes (the simulator runs on one CPU). Only the dataset size #defines in the
# ---- benchmark's own .cuh are rewritten (-DN on the command line clashes with identifiers in cuda.h).
declare -A SMALL=( [2DCONV]="NI=64 NJ=64" [3MM]="NI=64 NJ=64 NK=64 NL=64 NM=64" [GEMM]="NI=64 NJ=64 NK=64" [JACOBI2D]="N=64 TSTEPS=2"
  [GESUMMV]="N=256" [MVT]="N=256" [SYRK]="NI=64 NJ=64" [CORR]="N=64 M=64" [ATAX]="NX=256 NY=256" [BICG]="NX=256 NY=256" [2MM]="NI=64 NJ=64 NK=64 NL=64" )
for e in $PBLIST; do
  d=${e%%:*}; src=${e#*:}
  D=$B/polybenchGpu/CUDA_dumpS/$d; rm -rf $D; mkdir -p $D; cp $B/polybenchGpu/CUDA_dump/$d/* $D/
  for kv in ${SMALL[$d]}; do k=${kv%%=*}; v=${kv#*=}; sed -i -E "s/^(\s*#\s*define\s+$k\s+)[0-9]+/\1$v/" $D/*.cuh; done
  ( cd $D && nvcc $COMMON -DDATA_TYPE=float "-DDATA_PRINTF_MODIFIER=\"%a \"" $src.cu -o $B/bin/pb_${d}_dumpS 2>&1 | grep -E "error" | head -3 )
  [ -x $B/bin/pb_${d}_dumpS ] && echo "built pb_${d}_dumpS" || echo "FAILED pb_${d}_dumpS"
done
