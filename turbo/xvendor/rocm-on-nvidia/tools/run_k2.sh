#!/bin/bash
# ON THE RIG: run the directed cases through the shim, compare each dumped buffer with the RX 6800 output.
cd "$(dirname "$0")/.."
export AMD2PTX_HOME=$PWD LD_LIBRARY_PATH=$PWD/shim/build
rm -rf out_k2; mkdir -p out_k2
timeout -s KILL 120 data/bin/casesrun data/k2/kernels2.co out_k2
python3 tools/compare_dirs.py data/k2/native out_k2
