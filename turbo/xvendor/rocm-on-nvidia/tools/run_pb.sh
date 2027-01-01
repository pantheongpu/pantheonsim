#!/bin/bash
# ON THE RIG: run every hipified PolyBench/GPU binary (built by stock hipcc on server2) through the shim, dump all DeviceToHost
# copies, and compare them with the dumps taken from the RX 6800.
cd "$(dirname "$0")/.."
export AMD2PTX_HOME=$PWD LD_LIBRARY_PATH=$PWD/shim/build
[ -f /tmp/libdump.so ] || g++ -shared -fPIC -O1 -D__HIP_PLATFORM_AMD__ -Ishim/hip_include tools/dumpmemcpy.cpp -o /tmp/libdump.so -ldl
rm -rf out_pb; mkdir -p out_pb
for n in ${@:-$(ls data/pb/bin)}; do
  mkdir -p out_pb/$n; s=$(date +%s)
  DUMP_DIR=out_pb/$n LD_PRELOAD=/tmp/libdump.so timeout -s KILL 240 data/pb/bin/$n > out_pb/$n.txt 2> out_pb/$n.err; rc=$?
  nm=$(grep -o "Threshold of 0.50 Percent: [0-9]*" out_pb/$n.txt | tail -1 | grep -o "[0-9]*$"); nn=$(grep -o "Threshold of 0.50 Percent: [0-9]*" data/pb/natd/$n.txt | tail -1 | grep -o "[0-9]*$")
  res=$(python3 tools/compare_dirs.py data/pb/natd/$n out_pb/$n | tail -1)
  echo "$n rc=$rc $(( $(date +%s)-s ))s nonmatching(program self-check): nvidia-shim=${nm:-?} amd-native=${nn:-?} | dumps: $res $(grep -c . out_pb/$n.err) stderr-lines"
done
