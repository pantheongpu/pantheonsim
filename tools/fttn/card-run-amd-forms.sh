#!/bin/bash
# on the pod: build every form for this card, run each on its vectors, leave results in out/
cd "$(dirname "$0")"; mkdir -p out bin
gfx=$(rocminfo | awk '/^ *Name: *gfx/ {print $2; exit}'); echo "gfx $gfx" | tee out/gpu.txt; rocminfo | grep -m1 "Marketing Name" >> out/gpu.txt; hipcc --version | head -1 >> out/gpu.txt; date -u +%F >> out/gpu.txt
ids="${IDS:-1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21}"
for i in $ids; do ( hipcc --offload-arch=$gfx -O1 -w -DFORM=$i -o bin/p$i probe.cpp 2> out/build$i.err && echo built $i || echo "build $i failed: $(grep -m1 error out/build$i.err)" ) & while (( $(jobs -r | wc -l) >= 6 )); do sleep 1; done; done; wait
for i in $ids; do [[ -x bin/p$i ]] || continue; timeout 300 bin/p$i v/f$i.txt out/f$i.res 2> out/f$i.err; echo "form $i rc=$? $(head -1 out/f$i.err)"; done
[[ -x bin/p1 ]] && timeout 600 bin/p1 v/f1-3300.txt out/f1-3300.res 2> out/f1-3300.err; echo "3300 rc=$? $(wc -l < out/f1-3300.res)"
echo ALLDONE
