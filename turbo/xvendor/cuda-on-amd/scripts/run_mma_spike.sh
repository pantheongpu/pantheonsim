#!/bin/bash
# run_mma_spike.sh [N] -- real mma.sync on the A10G vs the integer emulation on the RX 6800 (hipcc code, not the shim), per kind and input class
set -uo pipefail
NVIP=${NVIP:?}; N=${1:-20000}; W=/tmp/xvmma; mkdir -p $W
for kind in tf32 f16; do for cls in 0 1 2 3 4 5; do
  ssh -i ~/.ssh/id_rsa ubuntu@$NVIP "cd ~/xv-int/mma && timeout -s KILL 60 ./mma_ref $kind $cls $N" > $W/nv.txt 2>/dev/null
  ssh user@server2 "cd /tmp/xvendor-int/mma && HIP_VISIBLE_DEVICES=0 flock /tmp/xvendor-gpu.lock timeout -s KILL 60 nice ./mma_emu $kind $cls $N" > $W/amd.txt 2> $W/amd.err
  python3 - $W/nv.txt $W/amd.txt $kind $cls "$(tail -1 $W/amd.err)" <<'P'
import sys
a=open(sys.argv[1]).read().split(); b=open(sys.argv[2]).read().split()
bad=[i for i,(x,y) in enumerate(zip(a,b)) if x!=y]
print(f'{sys.argv[3]:5s} class {sys.argv[4]}: {len(a)-len(bad)} of {len(a)} mma ({len(a)*128} outputs) byte-identical; mismatching cases {len(bad)} first {bad[:5]} | {sys.argv[5]}')
open('/tmp/xvmma/bad_'+sys.argv[3]+sys.argv[4],'w').write(' '.join(map(str,bad)))
P
done; done
