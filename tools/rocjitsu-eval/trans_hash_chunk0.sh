cd ~/box; N=~/w/pantheonsim/tools/numerics; RJROOT=$HOME/w/rocm-systems/emulation/rocjitsu; RJ=$RJROOT/build/tools/rocjitsu/rocjitsu; B=$HOME/w/psim-build
[ -x trans.gfx1030 ] || /opt/rocm/bin/hipcc -O2 --offload-arch=gfx1030 $N/amd_trans_probe.cpp -o trans.gfx1030 2>/dev/null
for op in RCP RSQ SQRT EXP LOG SIN COS; do
  s=$(date +%s)
  a=$(LD_LIBRARY_PATH=/opt/rocm/lib timeout 600 $RJ --config $RJROOT/configs/gfx1030_rx6800xt.json -- ./trans.gfx1030 $op hash 26 2>/dev/null | grep -a -m1 "^$op ")
  t1=$(( $(date +%s) - s )); s=$(date +%s)
  b=$(VGPU_GPU=amd/rx6800 LD_LIBRARY_PATH=$B/shim timeout 600 ./trans.gfx1030 $op hash 26 2>/dev/null | grep -a -m1 "^$op ")
  t2=$(( $(date +%s) - s ))
  c=$(grep -m1 "^$op " $N/amd/gfx1030.hashes.txt)
  echo "$op card=[$c] rj=[$a]($t1 s) ps=[$b]($t2 s)"
done
