#!/bin/bash
# build_blas.sh SRC_DIR OUT_DIR -- on the AMD box: libcublas.so.13 over hipBLAS (ROCm 7.2) and the libcublasLt.so.13 stub library; table/xvblas.py gen must have produced xv_gen_blas.inc
set -euo pipefail
S=$1; O=$2; mkdir -p "$O"
R=${ROCM:-/opt/rocm-7.2.0}
nice g++ -std=c++17 -O1 -fPIC -shared -fvisibility=hidden -Wall -Wno-unused-function -Wno-deprecated-declarations -I$R/include -D__HIP_PLATFORM_AMD__ -I$S \
  "$S/xv_blas.cpp" -o "$O/libcublas.so.13" -Wl,-soname,libcublas.so.13 -Wl,--version-script="$S/libcublas.map" -L$R/lib -lhipblas -lamdhip64 -Wl,-rpath,$R/lib -ldl -lpthread
ls -l "$O"/libcublas.so.13
nice g++ -std=c++17 -O1 -fPIC -shared -fvisibility=hidden -Wall -Wno-unused-function -Wno-deprecated-declarations -I$R/include -D__HIP_PLATFORM_AMD__ -I$S "$S/xv_blaslt.cpp" -o "$O/libcublasLt.so.13" \
  -Wl,-soname,libcublasLt.so.13 -Wl,--version-script="$S/libcublasLt.map" -L$R/lib -lhipblas -lamdhip64 -Wl,-rpath,$R/lib -ldl -lpthread
ls -l "$O"/libcublasLt.so.13
