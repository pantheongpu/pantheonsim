#!/bin/bash
# ON THE RIG: __device__/__constant__ globals + symbol memcpy, dynamic LDS through <<<>>>, and the hipModuleLaunchKernel `extra` form,
# unmodified hipcc binaries through the shim, compared byte for byte with the RX 6800 outputs.
cd "$(dirname "$0")/.."
export AMD2PTX_HOME=$PWD LD_LIBRARY_PATH=$PWD/shim/build
rm -rf out_glob out_extra; mkdir -p out_glob out_extra
timeout -s KILL 60 data/bin/hip_globals out_glob; for f in data/glob/*.bin; do cmp -s $f out_glob/$(basename $f) && echo "globals $(basename $f) IDENTICAL" || echo "globals $(basename $f) DIFFERENT"; done
timeout -s KILL 60 data/bin/hip_extra data/kernels.co out_extra; for f in data/extra/*.bin; do cmp -s $f out_extra/$(basename $f) && echo "extra $(basename $f) IDENTICAL" || echo "extra $(basename $f) DIFFERENT"; done
