#!/bin/bash
# run_bench.sh BINDIR DATADIR OUTDIR [prefix-filter] -- run every entry of runs.sh (sourced from the same dir) with `timeout -s KILL 60`
# (the caller adds flock/nice/LD_LIBRARY_PATH/vgpu as needed through $WRAP). Each run gets OUTDIR/<tag>/{stdout,stderr,rc,files...}.
BIN=$1; DATA=$2; OUT=$3; FILT=${4:-}
HERE=$(cd "$(dirname "$0")" && pwd); source $HERE/runs.sh
PRE=${PRE:-}; POST=${POST:-}; TMO=${TMO:-60}   # PRE: flock/nice/systemd-run before timeout; POST: e.g. `vgpu run --quiet` between timeout and the program
mkdir -p $OUT
for r in "${RUNS[@]}"; do
  set -- $r; prog=$1; shift
  [ -n "$FILT" ] && [[ "$prog" != $FILT* ]] && continue
  [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $prog "* ]] && continue   # ONLY: space separated program names
  tag=$prog; [ $# -gt 0 ] && [[ "$prog" == rod_* ]] && tag=$prog
  d=$OUT/$tag; rm -rf $d; mkdir -p $d; cd $d
  for f in $DATA/*; do ln -s $f .; done 2>/dev/null
  s=$(date +%s.%N)
  $PRE timeout -s KILL $TMO $POST $BIN/$prog "$@" > stdout 2> stderr; rc=$?
  e=$(date +%s.%N)
  echo $rc > rc; echo "$(echo "$e - $s" | bc) s" > walltime
  # files the program wrote (not our data symlinks)
  find . -maxdepth 1 -type f ! -name stdout ! -name stderr ! -name rc ! -name walltime | sed 's#^\./##' | sort > files.list
  echo "$tag rc=$rc stdout=$(wc -c < stdout)B stderr=$(wc -c < stderr)B files=$(wc -l < files.list) $(cat walltime)"
  cd - > /dev/null
done
