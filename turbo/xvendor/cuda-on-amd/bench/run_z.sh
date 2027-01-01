#!/bin/bash
# run_z.sh -- the canonical benchmark comparison, from WSL: every program on the A10G (twice), on the pantheonsim simulator (A10G host CPU)
# and on the RX 6800 through the shim, with host heap memory zeroed (MALLOC_PERTURB_=255 zeroes malloc; zmem.so zeroes posix_memalign &
# co.) so that benchmarks that read host arrays they never initialise see the same bytes everywhere.
#   usage: NVIP=<ip> bench/run_z.sh        -> results/bench_digest_{nv_za,nv_zb,sim_z,amd_z}.tsv and results/bench_3way.md
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname $HERE)
NV=ubuntu@${NVIP:?set NVIP}; SSHNV="ssh -i $HOME/.ssh/id_rsa $NV"; R=user@server2
scp -q -i ~/.ssh/id_rsa $HERE/{run_bench.sh,runs.sh,digest.sh,norm.sh,norm.sed,zmem.c} $NV:xv-int/bench/
$SSHNV 'cd ~/xv-int/bench && gcc -O1 -shared -fPIC -o zmem.so zmem.c -ldl && rm -rf out_nv_za out_nv_zb out_sim_z
  Z="env LD_PRELOAD=$HOME/xv-int/bench/zmem.so MALLOC_PERTURB_=255"
  for r in za zb; do PRE="$Z" ./run_bench.sh ~/xv-int/bench/bin ~/xv-int/bench/gpu-rodinia/bin/data ~/xv-int/bench/out_nv_$r > run_nv_$r.log 2>&1; ./digest.sh out_nv_$r > dig_nv_$r.tsv; done
  ONLY="pb_2DCONV_dumpS pb_3MM_dumpS pb_GEMM_dumpS pb_GESUMMV_dumpS pb_MVT_dumpS pb_SYRK_dumpS pb_CORR_dumpS pb_ATAX_dumpS pb_BICG_dumpS pb_2MM_dumpS pb_JACOBI2D_dumpS rod_backprop rod_bfs rod_gaussian rod_hotspot rod_nw rod_pathfinder rod_srad_v2 rod_lud rod_gaussian_out rod_lud_out rod_nw_out rod_pathfinder_out rod_srad_v2_out"
  export ONLY TMO=900
  PRE="$Z systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 nice" POST="$HOME/xv-int/sim/vgpu run --quiet --gpu nvidia/a10g --threads 3" ./run_bench.sh ~/xv-int/bench/bin ~/xv-int/bench/gpu-rodinia/bin/data ~/xv-int/bench/out_sim_z > run_sim_z.log 2>&1; ./digest.sh out_sim_z > dig_sim_z.tsv'
for r in za zb; do scp -q -i ~/.ssh/id_rsa $NV:xv-int/bench/dig_nv_$r.tsv $ROOT/results/bench_digest_nv_$r.tsv; done
scp -q -i ~/.ssh/id_rsa $NV:xv-int/bench/dig_sim_z.tsv $ROOT/results/bench_digest_sim_z.tsv
scp -q -i ~/.ssh/id_rsa $NV:xv-int/bench/zmem.so /tmp/xv_zmem.so && scp -q /tmp/xv_zmem.so $R:/tmp/xvendor-int/zmem.so && rm -f /tmp/xv_zmem.so
PREX="env LD_PRELOAD=/tmp/xvendor-int/zmem.so MALLOC_PERTURB_=255" ONLY="" $HERE/run_amd.sh "" amdz > /dev/null 2>&1
cp $ROOT/results/bench_digest_amdz.tsv $ROOT/results/bench_digest_amd_z.tsv 2>/dev/null
python3 $HERE/compare3.py $ROOT/results/bench_digest_nv_za.tsv $ROOT/results/bench_digest_nv_zb.tsv $ROOT/results/bench_digest_amdz.tsv $ROOT/results/bench_digest_sim_z.tsv | tee $ROOT/results/bench_3way.md
