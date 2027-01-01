#!/bin/bash
# build_shim.sh SRC_DIR OUT_DIR -- on the AMD box: libcudart.so.13 and libcuda.so.1 against the ROCm 7.2 headers
set -euo pipefail
S=$1; O=$2; mkdir -p "$O"
R=${ROCM:-/opt/rocm-7.2.0}
F="-std=c++17 -O2 -fPIC -shared -fvisibility=hidden -Wall -Wno-unused-function -Wno-deprecated-declarations -I$R/include -D__HIP_PLATFORM_AMD__ -I$S"
L="-L$R/lib -lamdhip64 -Wl,-rpath,$R/lib -ldl -lpthread"
nice g++ $F "$S/xv_rt.cpp" -o "$O/libcudart.so.13" -Wl,-soname,libcudart.so.13 -Wl,--version-script="$S/libcudart.map" $L
nice g++ $F "$S/xv_drv.cpp" -o "$O/libcuda.so.1" -Wl,-soname,libcuda.so.1 $L
ls -l "$O"/*.so*
