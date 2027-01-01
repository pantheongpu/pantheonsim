#!/bin/bash
# vocab_seed.sh -- from WSL (text here, everything else on server2): compile host/vocab_seed.hip with hipcc, REFUSE if its assembly has
# any ds_*b96/dwordx3, run it once on the RX 6800 (flock, timeout, nice, HIP_VISIBLE_DEVICES), and add its memory/ALU mnemonics to
# results/vocab_hipcc.txt. These are mnemonics hipcc's own code ran on this card, the launch gate's allowed set.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd); R=user@server2; D=/tmp/xvendor-int/seed
ssh $R "rm -rf $D; mkdir -p $D" && scp -q "$HERE/host/vocab_seed.hip" $R:$D/
ssh $R "cd $D && nice hipcc -x hip -O2 --offload-arch=gfx1030 -w -o seed vocab_seed.hip && nice hipcc -x hip --cuda-device-only -S -O2 --offload-arch=gfx1030 -w vocab_seed.hip -o seed.s && \
  if grep -E '^\s+ds_[a-z0-9_]*(b96|dwordx3)' seed.s; then echo B96_IN_SEED_REFUSING; exit 3; fi; \
  grep -E '^\s+[sv]_|^\s+(ds|global|buffer|flat|scratch)_' seed.s | awk '{print \$1}' | sort -u > seed.mn; \
  HIP_VISIBLE_DEVICES=0 flock /tmp/xvendor-gpu.lock timeout -s KILL 60 nice ./seed; echo rc=\$?" | tee "$HERE/results/vocab_seed.log"
scp -q $R:$D/seed.mn /tmp/seed.mn && cat /tmp/seed.mn "$HERE/results/vocab_hipcc.txt" | sort -u > /tmp/vocab.new && cp /tmp/vocab.new "$HERE/results/vocab_hipcc.txt"; rm -f /tmp/seed.mn /tmp/vocab.new
scp -q $R:$D/seed.s "$HERE/results/vocab_seed.s"; ssh $R "rm -rf $D"
wc -l "$HERE/results/vocab_hipcc.txt"
