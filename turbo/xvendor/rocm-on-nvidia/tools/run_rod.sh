#!/bin/bash
# usage: run_rod.sh <rod dir with bin/ and data/> <out dir> [LD_PRELOAD lib]   (works on server2 natively and on the rig through the shim)
R=$1; O=$2; P=$3; D=$R/data
rm -rf $O; mkdir -p $O
sed "s#.*/#$D/#" $D/filelist4 > $O/filelist4     # the shipped list has absolute paths of another machine
run() { name=$1; shift; mkdir -p $O/$name/dump; (cd $O/$name && DUMP_DIR=$PWD/dump LD_PRELOAD=$P timeout -s KILL 200 "$@" > stdout.txt 2> stderr.txt; echo $? > rc.txt); echo "$name rc=$(cat $O/$name/rc.txt) dumps=$(ls $O/$name/dump | wc -l)"; }
run backprop $R/bin/backprop 16384
run gaussian $R/bin/gaussian -s 64
run lud $R/bin/lud -s 256 -v
run needle $R/bin/needle 256 10
run pathfinder $R/bin/pathfinder 1000 50 20
run srad_v2 $R/bin/srad_v2 64 64 0 31 0 31 0.5 2
run hotspot $R/bin/hotspot 64 2 20 $D/temp_64 $D/power_64 output.out
run bfs $R/bin/bfs $D/graph4096.txt
run nn $R/bin/nn $O/filelist4 -r 10 -lat 30 -lng 90
