#!/bin/bash
# run_amd.sh -- from WSL: copy the A10G-built benchmark binaries (byte for byte, md5 checked) to server2 and run them against the shim
# on the RX 6800 only (HIP_VISIBLE_DEVICES=0, flock, nice, timeout 60 per run). The shim must already be staged in /tmp/xvendor-int/m1
# (run_m1.sh with KEEP=1, or scripts/stage_amd.sh). Digests stay on server2 next to the outputs; digest.tsv is copied back.
#   usage: NVIP=<ip> bench/run_amd.sh [prefix-filter] [tag]
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname $HERE)
NV=ubuntu@${NVIP:?set NVIP}; R=user@server2; D=/tmp/xvendor-int
FILT=${1:-}; TAG=${2:-amd}
STAGE=$(mktemp -d /tmp/xvbench.XXXXXX)
scp -q -i ~/.ssh/id_rsa -r $NV:xv-int/bench/bin $STAGE/bin
ssh -i ~/.ssh/id_rsa $NV 'cd ~/xv-int/bench/bin && md5sum *' > $STAGE/bin.md5
scp -q $ROOT/results/vocab_hipcc.txt $R:$D/m1/scripts/vocab_hipcc.txt
ssh $R "mkdir -p $D/bench/data && rm -rf $D/bench/bin $D/bench/out_$TAG"
scp -q -r $STAGE/bin $R:$D/bench/bin && scp -q $STAGE/bin.md5 $HERE/run_bench.sh $HERE/runs.sh $HERE/digest.sh $HERE/norm.sh $HERE/norm.sed $R:$D/bench/
scp -q -i ~/.ssh/id_rsa $NV:xv-int/bench/gpu-rodinia/bin/data/* $STAGE/ 2>/dev/null; scp -q $STAGE/{cane4_*.db,filelist4,graph4096.txt,power_64,temp_64} $R:$D/bench/data/ 2>/dev/null
ssh $R "cd $D/bench/bin && md5sum -c ../bin.md5 2>&1 | grep -vc ': OK$'" | sed "s/^/binaries whose md5 differs from the A10G build: /"
ssh $R "cd $D/bench && chmod +x bin/* *.sh && export LD_LIBRARY_PATH=$D/m1/lib XV_TRANSLATE=$D/m1/scripts/xv_translate.sh XV_TRANSLATOR_DIR=$D/m1/translator XV_CACHE_DIR=$D/m1/cache_$TAG XV_VOCAB=$D/m1/scripts/vocab_hipcc.txt HIP_VISIBLE_DEVICES=0 && \
  PRE='flock /tmp/xvendor-gpu.lock nice ${PREX:-}' ONLY='${ONLY:-}' ./run_bench.sh $D/bench/bin $D/bench/data $D/bench/out_$TAG $FILT 2>&1 | tee run_$TAG.log; ./digest.sh out_$TAG > dig_$TAG.tsv; ls /tmp/xvendor-int/m1/cache_$TAG/*.err 2>/dev/null | wc -l" | tee $HERE/../results/bench_run_$TAG.log
scp -q $R:$D/bench/dig_$TAG.tsv $HERE/../results/bench_digest_$TAG.tsv
ssh $R "cd $D/m1/cache_$TAG && cat *.err 2>/dev/null | sort | uniq -c | sort -rn | head -40" > $HERE/../results/bench_translate_errors_$TAG.txt; cat $HERE/../results/bench_translate_errors_$TAG.txt
rm -rf $STAGE
