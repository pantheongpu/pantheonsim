#!/bin/bash
# Differential driver for docs/accuracy/amd-rocjitsu-comparison.md: runs each checked-in hipcc program on AMD's rocjitsu and on pantheonsim. Our own script; needs both built (see the document). Not wired into CI: it needs a ROCm install and rocjitsu.

# usage: diff_run.sh exe... (names under amd/tests/hipcc). Runs each on rocjitsu (real ROCm runtime + emulated KMD) and on pantheonsim.
RJROOT=$HOME/w/rocm-systems/emulation/rocjitsu; RJ=$RJROOT/build/tools/rocjitsu/rocjitsu
SRC=$HOME/w/pantheonsim; B=$HOME/w/psim-build
OUT=${OUT:-$HOME/out}; mkdir -p $OUT; TMO=${TMO:-240}
declare -A CFG=( [gfx942]=gfx942_cdna3_kmd [gfx950]=gfx950_mi350x_kmd [gfx90a]=gfx90a_mi210_kmd [gfx1030]=gfx1030_rx6800xt [gfx1100]=gfx1100_w7900 [gfx1201]=gfx1201_r9700 [gfx1250]=gfx1250_mi455x_kmd_4gpu )
declare -A GPU=( [gfx942]=amd/mi300x [gfx950]=amd/mi350x [gfx90a]=amd/mi250x [gfx1030]=amd/rx6800 [gfx1100]=amd/rx7900xtx [gfx1201]=amd/rx9070xt [gfx1250]=amd/mi455x )
for n in "$@"; do
  arch=${n##*.}; exe=$SRC/amd/tests/hipcc/$n
  [ -n "${CFG[$arch]}" ] || { echo "$n SKIP-no-rocjitsu-config"; continue; }
  s=$(date +%s)
  ( cd $SRC/amd/tests/hipcc; LD_LIBRARY_PATH=/opt/rocm/lib timeout $TMO $RJ --config $RJROOT/configs/${CFG[$arch]}.json -- $exe ) > $OUT/$n.rj.out 2>&1; rc=$?
  t1=$(( $(date +%s) - s )); s=$(date +%s)
  ( cd $SRC/amd/tests/hipcc; VGPU_GPU=${GPU[$arch]} VGPU_DEVICE_COUNT=${DEVCOUNT:-1} LD_LIBRARY_PATH=$B/shim timeout $TMO $exe ) > $OUT/$n.ps.out 2>&1; rp=$?
  t2=$(( $(date +%s) - s ))
  echo "$n rj_rc=$rc ps_rc=$rp rj_t=${t1}s ps_t=${t2}s $(cmp -s $OUT/$n.rj.out $OUT/$n.ps.out && echo SAME || echo DIFF)"
done
