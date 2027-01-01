#!/bin/bash
# round3_sweeps.sh -- the forms added in rounds 2 and 3, exhaustive/sampled hash sweeps, A10G vs RX 6800 through the shim (needs staged shim + sweep binaries)
cd "$(dirname "$0")/.."; export NVIP=${NVIP:?}
ssh user@server2 'rm -rf /tmp/xvendor-int/m1/cache_mufu'
for f in "$@"; do printf "%s\t" $f; STRIDE=1 scripts/run_mufu.sh $f 0 4194304 2>&1 | grep -v "nvrc=0\|amdrc=0" | tail -1 | sed 's/mismatching threads/mismatching-1024-input-blocks/'; done
