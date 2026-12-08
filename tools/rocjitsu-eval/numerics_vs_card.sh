#!/bin/bash
cd ~/box; N=~/w/pantheonsim/tools/numerics/amd; RJROOT=$HOME/w/rocm-systems/emulation/rocjitsu; RJ=$RJROOT/build/tools/rocjitsu/rocjitsu; B=$HOME/w/psim-build
mkdir -p ~/out3
grep -v '^#' $N/gfx1030.vectors.txt | awk '{print $1}' > ~/out3/vec.in
grep -v '^#' $N/gfx1030.dot2.txt | awk '{print $1,$2,$3}' > ~/out3/dot2.in
grep -v '^#' $N/gfx1030.vectors.txt | awk '{print $1,$2,$3,$4,$5,$6,$7,$8}' > ~/out3/vec.card
grep -v '^#' $N/gfx1030.dot2.txt | awk '{print $1,$2,$3,$4,$5}' > ~/out3/dot2.card
rjrun() { LD_LIBRARY_PATH=/opt/rocm/lib $RJ --config $RJROOT/configs/$1.json -- "${@:2}"; }
psrun() { VGPU_GPU=$1 LD_LIBRARY_PATH=$B/shim "${@:2}"; }
rjrun gfx1030_rx6800xt ./vec.gfx1030 < ~/out3/vec.in 2>/dev/null | grep -v '^\[rj' > ~/out3/vec.rj
psrun amd/rx6800 ./vec.gfx1030 < ~/out3/vec.in 2>/dev/null > ~/out3/vec.ps
rjrun gfx1030_rx6800xt ./dot2.gfx1030 < ~/out3/dot2.in 2>/dev/null | grep -v -E '^\[rj|^#' > ~/out3/dot2.rj
psrun amd/rx6800 ./dot2.gfx1030 < ~/out3/dot2.in 2>/dev/null | grep -v '^#' > ~/out3/dot2.ps
for k in vec dot2; do for s in rj ps; do echo "$k $s vs card: $(diff ~/out3/$k.card ~/out3/$k.$s | grep -c '^<') rows differ of $(wc -l < ~/out3/$k.card)"; done; done
