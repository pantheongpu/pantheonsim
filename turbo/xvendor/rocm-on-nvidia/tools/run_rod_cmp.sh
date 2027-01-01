#!/bin/bash
# ON THE RIG: run the hipified Rodinia apps through the shim, compare dumps / output files / stdout with the RX 6800 run.
cd "$(dirname "$0")/.."
export AMD2PTX_HOME=$PWD LD_LIBRARY_PATH=$PWD/shim/build
[ -f /tmp/libdump.so ] || g++ -shared -fPIC -O1 -D__HIP_PLATFORM_AMD__ -Ishim/hip_include tools/dumpmemcpy.cpp -o /tmp/libdump.so -ldl
R=$PWD/data/rod; mkdir -p $R/rod; ln -sfn $R/bin $R/rod/bin; ln -sfn $R/data $R/rod/data
chmod +x $R/bin/*
bash tools/run_rod.sh $R/rod $PWD/rod_out /tmp/libdump.so
for a in $(cd rod_out && ls -d */ | tr -d "/"); do
  d=$(python3 tools/compare_dirs.py $R/nat/$a/dump rod_out/$a/dump 2>&1 | tail -1)
  o=""; for f in $(cd $R/nat/$a && ls | grep -vE "^(dump|stdout.txt|stderr.txt|rc.txt)$"); do cmp -s $R/nat/$a/$f rod_out/$a/$f && o="$o $f:same" || o="$o $f:DIFF"; done
  grep -vEi "time|seconds|device|WG size|[0-9]+ ms" $R/nat/$a/stdout.txt > /tmp/n.txt; grep -vEi "time|seconds|device|WG size|[0-9]+ ms" rod_out/$a/stdout.txt > /tmp/s.txt
  cmp -s /tmp/n.txt /tmp/s.txt && so="stdout-same" || so="stdout-DIFF($(diff /tmp/n.txt /tmp/s.txt | wc -l) lines)"
  echo "$a: dumps[$d] files[$o ] $so shim-stderr: $(head -c 150 rod_out/$a/stderr.txt | tr '\n' ' ')"
done
