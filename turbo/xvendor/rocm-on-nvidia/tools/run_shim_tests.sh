#!/bin/bash
# ON THE RIG: run the unmodified hipcc-built binaries (data/bin) through the shim and compare with the RX 6800 outputs.
cd "$(dirname "$0")/.."
export AMD2PTX_HOME=$PWD LD_LIBRARY_PATH=$PWD/shim/build
rm -rf out_app out_mod; mkdir -p out_app out_mod
timeout -s KILL 120 data/bin/hip_app out_app
for f in app_vector_add app_block_sum app_fill; do cmp out_app/$f.bin data/native_app/$f.bin && echo "$f IDENTICAL to RX 6800"; done
timeout -s KILL 120 data/bin/run_native data/kernels.co out_mod > /dev/null
n=0; for f in data/native/*.bin; do cmp -s $f out_mod/$(basename $f) && n=$((n+1)) || echo "DIFF $f"; done; echo "$n module-API outputs identical to RX 6800"
data/bin/hip_unsupported
