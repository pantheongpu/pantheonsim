#!/bin/bash
# on_amd.sh PROGRAM [args] -- run a CUDA binary against the shim on the RX 6800 (sourced env, GPU lock, hard timeout)
D=${XV_ROOT:-/tmp/xvendor-int/m1}
export LD_LIBRARY_PATH=$D/lib XV_TRANSLATE=$D/scripts/xv_translate.sh XV_TRANSLATOR_DIR=$D/translator XV_CACHE_DIR=$D/cache
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}
exec flock /tmp/xvendor-gpu.lock timeout -s KILL 60 nice "$@"
