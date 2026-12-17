#!/bin/bash
# on the pod: build and run every probe of the session, results in out/ (never aborts on one failure)
cd "$(dirname "$0")"; mkdir -p out bin
gfx=$(rocminfo | awk '/^ *Name: *gfx/ {print $2; exit}'); echo "gfx $gfx" | tee out/gpu.txt; rocminfo | grep -m1 "Marketing Name" >> out/gpu.txt; hipcc --version | head -1 >> out/gpu.txt; date -u +%F >> out/gpu.txt
FL="--offload-arch=$gfx -O1 -w"
jobs_list=out/builds.txt; : > $jobs_list
if [[ $gfx == gfx950 ]]; then PF="8 9 13 14 15 16 17 25 26 27 22 23 24 20 21 D15 D16 D17"; else PF="8 9 18 19 22 23 24 25 26 27"; fi
for i in $PF; do [[ $i == D* ]] && continue; echo "bin/p$i|-DFORM=$i|probe.cpp" >> $jobs_list; done
for i in 1 2; do echo "bin/q$i|-DFORM=$i|probe64.cpp" >> $jobs_list; done
for cb in 0 1 2 3; do for ab in 0 1 2 3; do echo "bin/s1_${cb}_${ab}|-DFORM=1 -DCB=$cb -DAB=$ab|smfmac.cpp" >> $jobs_list; done; done
for ab in 0 1 2 3; do echo "bin/s2_0_${ab}|-DFORM=2 -DCB=0 -DAB=$ab|smfmac.cpp" >> $jobs_list; done
echo "bin/scalar||scalar.cpp" >> $jobs_list
build() { IFS='|' read -r out defs src <<< "$1"; hipcc $FL $defs -o $out $src 2> out/$(basename $out).err && echo "built $out" || echo "BUILD FAILED $out: $(grep -m1 error out/$(basename $out).err)"; }
export -f build; export FL
xargs -a $jobs_list -d '\n' -P "$(nproc)" -I{} bash -c 'build "{}"'
for i in $PF; do
  if [[ $i == D* ]]; then n=${i#D}; [[ -x bin/p$n && -f v/od$n.txt ]] && { timeout 300 bin/p$n v/od$n.txt out/pd$n.res 2> out/pd$n.err; echo "directed form $n rc=$?"; }; continue; fi
  case $i in 15|16|17|25|26|27) if [[ $gfx == gfx950 ]]; then v=v/o$i.txt; else v=v/n$i.txt; fi;; 8|9|13|14) v=v/t$i.txt;; *) v=v/f$i.txt;; esac
  [[ -x bin/p$i && -f $v ]] && { timeout 300 bin/p$i $v out/p$i.res 2> out/p$i.err; echo "form $i rc=$? $(head -1 out/p$i.err)"; }
done
for i in 1 2; do [[ -x bin/q$i ]] && { timeout 300 bin/q$i v/d$i.bin out/d$i.out 2> out/d$i.err; echo "f64 form $i rc=$?"; }; done
for b in bin/s1_* bin/s2_*; do n=$(basename $b); f=${n:1:1}; [[ -x $b ]] && { timeout 120 $b v/s$f.bin out/$n.out 2> out/$n.err; echo "smfmac $n rc=$?"; }; done
[[ -x bin/scalar ]] && { timeout 300 bin/scalar > out/scalar.txt 2> out/scalar.err; echo "scalar rc=$? lines $(wc -l < out/scalar.txt)"; }
# the repository's model against the words just recorded (bfloat16, xf32), CPU only
if g++ -std=c++20 -O1 -I. -o bin/modelcheck modelcheck.cpp 2> out/modelcheck.err; then
  for f in "8 b 16 t8" "9 b 8 t9" "13 b 32 t13" "14 b 16 t14" "18 F 8 f18" "19 F 4 f19"; do set -- $f; [[ -f out/p$1.res ]] && bin/modelcheck $2 $3 v/$4.txt out/p$1.res; done > out/modelcheck.txt 2>&1; cat out/modelcheck.txt
else echo "modelcheck build failed: $(grep -m1 error out/modelcheck.err)"; fi
echo ALLDONE
