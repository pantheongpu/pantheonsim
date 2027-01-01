#!/bin/bash
# run_m0.sh -- from the WSL side (text-only work happens here; every compile/run is on server2):
# translate PTX, copy to server2, build the harness and code objects, run on the RX 6800, fetch the
# asm + log into results/, then delete /tmp/xvendor-a on server2 (set KEEP=1 to keep it).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
R=user@server2
D=/tmp/xvendor-a
mkdir -p "$HERE/build" "$HERE/results"
for k in vadd reduce; do python3 "$HERE/ptx2gcn.py" "$HERE/kernels/$k.ptx" -o "$HERE/build/$k.ll"; done
ssh $R "uptime; free -m | sed -n 2p; mkdir -p $D"
scp -q "$HERE"/build/*.ll "$HERE/host/harness.hip" "$HERE/scripts/build_co.sh" $R:$D/
ssh $R "cd $D && nice hipcc -O2 --offload-arch=gfx1030 -o harness harness.hip 2>&1 | tail -5"
{
for k in vadd reduce; do
  ssh $R "cd $D && ./build_co.sh $k.ll $k.co && ls -l $k.co && \
    HIP_VISIBLE_DEVICES=0 timeout -s KILL 60 nice ./harness $k $k.co && cmp out_${k}_native.bin out_${k}_xlat.bin && echo 'cmp out_${k}_native.bin out_${k}_xlat.bin: identical'"
done
for b in 32 96 128; do ssh $R "cd $D && HIP_VISIBLE_DEVICES=0 timeout -s KILL 60 nice ./harness reduce reduce.co $b | grep -E 'block=|RESULT'"; done
for b in 1 33 1024; do ssh $R "cd $D && HIP_VISIBLE_DEVICES=0 timeout -s KILL 60 nice ./harness vadd vadd.co $b | grep -E 'block=|RESULT'"; done
} 2>&1 | tee "$HERE/results/run.log"
ssh $R "cd $D && nice hipcc --offload-arch=gfx1030 --cuda-device-only -S -O2 harness.hip -o native.s 2>/dev/null; true"
scp -q $R:$D/vadd.s $R:$D/reduce.s $R:$D/native.s "$HERE/results/"
[ "${KEEP:-0}" = 1 ] || ssh $R "rm -rf $D"
