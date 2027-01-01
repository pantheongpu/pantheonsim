#!/bin/bash
# run_r2.sh [membermask-mode]   -- from the WSL side (text only here).  Translates the PTX test modules,
# builds + runs them on server2 (RX 6800), compares the output buffers byte for byte against the A10G
# oracle outputs in results/out_nv/ (produced by scripts/run_nv.sh).  Everything on server2 lives in
# /tmp/xvendor-int/a2 and is deleted at the end (KEEP=1 to keep).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
MM=${1:-check}
R=user@server2
D=/tmp/xvendor-int/a2
MODS=${MODS:-"warp_tests raw"}
WAVE=${WAVE:-32}
OUT=out_amd; [ "$WAVE" = 64 ] && OUT=out_amd_w64
mkdir -p "$HERE/build" "$HERE/results/$OUT"
rm -f "$HERE"/build/*.ll
for m in $MODS; do
  ONLY=""
  if [ "$MM" = strict ]; then   # strict rejects whole modules on the first unsupported kernel: translate the accepted ones
    ACC=$(python3 "$HERE/scripts/accepted.py" "$HERE/kernels/$m.ptx" strict 2>"$HERE/results/rejected_$m.txt"); ONLY=""; for k in ${ACC//,/ }; do ONLY="$ONLY --kernel $k"; done
  fi
  python3 "$HERE/ptx2gcn.py" "$HERE/kernels/$m.ptx" -o "$HERE/build/$m.ll" --membermask=$MM --wave $WAVE $ONLY
done
ssh $R "mkdir -p $D/out_amd"
scp -q "$HERE"/build/*.ll "$HERE/host/xvhost.cpp" "$HERE/scripts/build_co.sh" $R:$D/
ssh $R "cd $D && nice hipcc -O2 --offload-arch=gfx1030 -o xvhost xvhost.cpp 2>&1 | grep -v warning | head -5"
LIST=""
for m in $MODS; do ssh $R "cd $D && nice ./build_co.sh $m.ll $m.co"; LIST="$LIST,$m.co"; done
LIST=${LIST#,}
ssh $R "cd $D && rm -f out_amd/* && HIP_VISIBLE_DEVICES=0 flock /tmp/xvendor-gpu.lock timeout -s KILL 60 nice ./xvhost $LIST out_amd ${CASES:-}" | tee "$HERE/results/run_${OUT}_$MM.log"
scp -q -r $R:$D/out_amd/. "$HERE/results/$OUT/"
for m in $MODS; do ssh $R "cd $D && cp $m.s /dev/null && cp $m.s $D/out_amd/$m.s" ; done || true
mkdir -p "$HERE/results/asm_${OUT}_$MM"; scp -q $R:$D/out_amd/*.s "$HERE/results/asm_${OUT}_$MM/" || true; rm -f "$HERE"/results/$OUT/*.s
[ "${KEEP:-0}" = 1 ] || ssh $R "rm -rf $D"
