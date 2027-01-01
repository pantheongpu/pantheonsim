#!/bin/bash
# run_mufu.sh FORM LO HI [MODE]  -- sweep one PTX .approx form on the A10G (reference) and on the RX 6800 through the shim, compare the per-thread hashes.
#   needs ~/xv-int/mufu/mufu_sweep on the A10G (scripts/build_mufu_nv.sh) and the staged shim (scripts/stage_amd.sh). One 60 s-capped process per launch.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd); R=user@server2; D=/tmp/xvendor-int
NV=ubuntu@${NVIP:?set NVIP}; SSHNV="ssh -i $HOME/.ssh/id_rsa $NV"
FORM=$1; LO=$2; HI=$3; W=${W:-/tmp/xvmufu}; mkdir -p $W
$SSHNV "cd ~/xv-int/mufu && timeout -s KILL 60 ./mufu_sweep $FORM $LO $HI HASH nv_$FORM.bin ${STRIDE:-1}; echo nvrc=\$?" | sed 's/^/A10G /'
scp -q -i ~/.ssh/id_rsa $NV:xv-int/mufu/nv_$FORM.bin $W/nv_$FORM.bin
ssh $R "mkdir -p $D/mufu && cd $D/mufu && export LD_LIBRARY_PATH=$D/m1/lib XV_TRANSLATE=$D/m1/scripts/xv_translate.sh XV_TRANSLATOR_DIR=$D/m1/translator XV_CACHE_DIR=$D/m1/cache_mufu${CSUF:-} XV_VOCAB=$D/m1/scripts/vocab_hipcc.txt HIP_VISIBLE_DEVICES=0 ${XVENV:-} && s=\$(date +%s.%N); flock /tmp/xvendor-gpu.lock timeout -s KILL 60 nice ./mufu_sweep $FORM $LO $HI HASH amd_$FORM.bin ${STRIDE:-1}; echo amdrc=\$? t=\$(echo \"\$(date +%s.%N) - \$s\" | bc)" | sed 's/^/AMD /'
scp -q $R:$D/mufu/amd_$FORM.bin $W/amd_$FORM.bin
python3 - $W/nv_$FORM.bin $W/amd_$FORM.bin ${STRIDE:-1} $LO <<'P'
import sys
a=open(sys.argv[1],'rb').read(); b=open(sys.argv[2],'rb').read()
n=len(a)//4; stride=int(sys.argv[3]); lo=int(sys.argv[4],0)
bad=[lo+i*stride for i in range(n) if a[4*i:4*i+4]!=b[4*i:4*i+4]]
print(f'stride={stride} threads={n} (inputs={n*1024}) mismatching threads={len(bad)} first={bad[:8]}')
open(sys.argv[1]+'.bad','w').write(' '.join(map(str,bad)))
P
