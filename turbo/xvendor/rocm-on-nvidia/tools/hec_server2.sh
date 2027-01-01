#!/bin/bash
# ON server2 (nice'd, one job at a time, GPU launches under the shared lock): hipify + build each HeCBench CUDA benchmark for gfx1030 with
# stock hipcc, run it natively on the RX 6800 with all DeviceToHost copies dumped.   usage: hec_server2.sh list.txt
export PATH=/opt/rocm-7.2.0/bin:$PATH HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0
B=/tmp/xvendor-b; cd $B/hec || exit 1
[ -f $B/libdump.so ] || g++ -shared -fPIC -O1 -D__HIP_PLATFORM_AMD__ -I/opt/rocm-7.2.0/include $B/dumpmemcpy.cpp -o $B/libdump.so -ldl
mkdir -p $B/natd $B/bins
while IFS='|' read -r d args; do
  [ -d $d ] || continue
  cd $B/hec/$d
  find . \( -name '*.cu' -o -name '*.cuh' -o -name '*.h' -o -name '*.hpp' -o -name '*.cpp' -o -name '*.c' \) | xargs -r hipify-perl -inplace -quiet-warnings >/dev/null 2>&1
  srcs=$(ls *.cu 2>/dev/null | tr '\n' ' ')
  [ -n "$srcs" ] || { echo "$d build=NOSRC"; continue; }
  others=$(ls *.cpp *.c 2>/dev/null | tr '\n' ' ')
  [ -n "$others" ] && others="-x c++ $others"
  if nice -n 10 timeout 150 hipcc --offload-arch=gfx1030 -O2 -w -I. -x hip $srcs $others -o main 2>build.err </dev/null; then
    cp main $B/bins/$d
    mkdir -p $B/natd/$d
    DUMP_DIR=$B/natd/$d LD_PRELOAD=$B/libdump.so flock /tmp/xvendor-gpu.lock nice -n 10 timeout -s KILL 60 ./main $args > $B/natd/$d.out 2> $B/natd/$d.err </dev/null; rc=$?
    echo "$d build=ok run_rc=$rc dumps=$(ls $B/natd/$d | wc -l)"
  else
    echo "$d build=FAIL $(grep -m1 -E 'error' build.err | cut -c1-120)"
  fi
  cd $B/hec
done < "/tmp/xvendor-b/$1"
echo ALLDONE
