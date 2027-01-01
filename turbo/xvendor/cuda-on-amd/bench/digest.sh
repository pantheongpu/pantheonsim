#!/bin/bash
# digest.sh OUTDIR > digest.tsv  -- one line per kept artefact:  tag <TAB> artefact <TAB> sha256 <TAB> bytes
# artefacts: stdout (normalised by norm.sh), stdout.raw, stderr, rc, and every file the program wrote.
HERE=$(cd "$(dirname "$0")" && pwd)
for d in "$1"/*/; do
  t=$(basename $d)
  n=$($HERE/norm.sh < $d/stdout | sha256sum | cut -c1-64); nb=$($HERE/norm.sh < $d/stdout | wc -c)
  printf "%s\tstdout\t%s\t%s\n" $t $n $nb
  printf "%s\tstdout.raw\t%s\t%s\n" $t $(sha256sum < $d/stdout | cut -c1-64) $(wc -c < $d/stdout)
  printf "%s\tstderr\t%s\t%s\n" $t $(sha256sum < $d/stderr | cut -c1-64) $(wc -c < $d/stderr)
  printf "%s\trc\t%s\t-\n" $t $(cat $d/rc)
  while read f; do [ "$f" = files.list ] && continue
    # rodinia backprop's bpnn_save writes ~4x more floats than the network has: everything past the first 1,114,183 bytes is heap garbage
    if [ "$t" = rod_backprop ] && [ "$f" = output.dat ]; then printf "%s\tfile:output.dat[first 1114183 bytes]\t%s\t1114183\n" $t $(head -c 1114183 $d/$f | sha256sum | cut -c1-64); continue; fi
    printf "%s\tfile:%s\t%s\t%s\n" $t $f $(sha256sum < $d/$f | cut -c1-64) $(wc -c < $d/$f); done < $d/files.list
done
