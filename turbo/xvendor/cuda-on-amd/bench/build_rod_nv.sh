#!/bin/bash
# build_rod_nv.sh -- ON THE A10G: Rodinia CUDA programs, dynamic cudart, PTX+SASS in the fatbin, source untouched.
set -uo pipefail
export PATH=/usr/local/cuda-13.2/bin:$PATH
B=$HOME/xv-int/bench; R=$B/gpu-rodinia/cuda; mkdir -p $B/bin
GEN="-gencode arch=compute_86,code=[sm_86,compute_86]"
F="-O2 -cudart shared $GEN -w -include $B/compat.h -I$R/util"
chk() { [ -x "$1" ] && echo "built $(basename $1)" || echo "FAILED $(basename $1)"; }
# CUDA 13 removed cudaDeviceProp::clockRate and ::deviceOverlap; gaussian only prints them in its device-info block, which bench/norm.sed drops
# from the comparison. Replace the two reads by constants (idempotent; the only source edit besides the *_out print switches below).
sed -i 's/deviceProp\.clockRate/0/; s/deviceProp\. deviceOverlap/1/' $R/gaussian/gaussian.cu
# This gpu-rodinia revision (9c10d3e) never calls bpnn_save; the earlier comparison covered backprop's output.dat (bench/digest.sh compares its first
# 1,114,183 bytes), so call it once after training (idempotent edit of the facetrain.c host code; kernels untouched).
grep -q 'bpnn_save(net, "output.dat")' $R/backprop/facetrain.c || sed -i 's|^  bpnn_free(net);|  bpnn_save(net, "output.dat");\n  bpnn_free(net);|' $R/backprop/facetrain.c
cd $R/backprop && gcc -O2 -w -c backprop.c facetrain.c imagenet.c -I/usr/local/cuda-13.2/include && nvcc $F -c backprop_cuda.cu -o backprop_cuda.o 2>&1 | grep error | head -3; nvcc -cudart shared -o $B/bin/rod_backprop backprop.o facetrain.o imagenet.o backprop_cuda.o -lm 2>&1 | head -3; chk $B/bin/rod_backprop
cd $R/bfs && nvcc $F bfs.cu -o $B/bin/rod_bfs 2>&1 | grep error | head -3; chk $B/bin/rod_bfs
cd $R/gaussian && nvcc $F gaussian.cu -o $B/bin/rod_gaussian 2>&1 | grep error | head -3; chk $B/bin/rod_gaussian
cd $R/hotspot && nvcc $F hotspot.cu -o $B/bin/rod_hotspot 2>&1 | grep error | head -3; chk $B/bin/rod_hotspot
cd $R/nw && nvcc $F needle.cu -o $B/bin/rod_nw 2>&1 | grep error | head -3; chk $B/bin/rod_nw
cd $R/pathfinder && nvcc $F pathfinder.cu -o $B/bin/rod_pathfinder 2>&1 | grep error | head -3; chk $B/bin/rod_pathfinder
cd $R/srad/srad_v2 && nvcc $F srad.cu -o $B/bin/rod_srad_v2 2>&1 | grep error | head -3; chk $B/bin/rod_srad_v2
cd $R/lud/cuda && nvcc $F -I../common lud.cu lud_kernel.cu ../common/common.c -o $B/bin/rod_lud 2>&1 | grep error | head -3; chk $B/bin/rod_lud

# ---- *_out variants: the same programs with their own result-printing switches turned on and exact (hex-float) formats, so the
# ---- comparison covers the computed data and not just "it ran". Only host-side print switches/formats are edited.
O=$B/rod_out; rm -rf $O; mkdir -p $O; cp -r $R/gaussian $R/lud $R/nw $R/pathfinder $R/srad $O/
cd $O/gaussian && sed -i 's/int verbose = 0;/int verbose = 1;/; s/printf("%8.2f "/printf("%a "/; s/printf("%.2f "/printf("%a "/' gaussian.cu && nvcc $F gaussian.cu -o $B/bin/rod_gaussian_out 2>&1 | grep error | head -3; chk $B/bin/rod_gaussian_out
cd $O/lud/cuda && sed -i '176s#// print_matrix#print_matrix#' lud.cu && sed -i 's/printf("%f ", m\[i\*matrix_dim+j\])/printf("%a ", m[i*matrix_dim+j])/' ../common/common.c && nvcc $F -I../common lud.cu lud_kernel.cu ../common/common.c -o $B/bin/rod_lud_out 2>&1 | grep error | head -3; chk $B/bin/rod_lud_out
cd $O/nw && nvcc $F -DTRACEBACK needle.cu -o $B/bin/rod_nw_out 2>&1 | grep error | head -3; chk $B/bin/rod_nw_out
cd $O/pathfinder && nvcc $F -DBENCH_PRINT pathfinder.cu -o $B/bin/rod_pathfinder_out 2>&1 | grep error | head -3; chk $B/bin/rod_pathfinder_out
cd $O/srad/srad_v2 && sed -i 's/printf("%.5f ", J\[i \* cols + j\])/printf("%a ", J[i * cols + j])/' srad.cu && nvcc $F -DOUTPUT srad.cu -o $B/bin/rod_srad_v2_out 2>&1 | grep error | head -3; chk $B/bin/rod_srad_v2_out
