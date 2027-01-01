#!/bin/bash
# assemble_corpus.sh DIR_OF_LL  -- on the AMD box: opt + llc every .ll for gfx1030, print TSV  name<TAB>ok|fail<TAB>msg
# Denies ds_*_b96 / ds_*_dwordx3 (the 2026-11-14 wedge) and counts distinct mnemonics.
B=/opt/rocm-7.2.0/lib/llvm/bin
D=$1
for f in $D/*.ll; do
  n=$(basename $f .ll)
  if ! timeout -s KILL 300 nice $B/opt -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1030 -passes='default<O2>' -S $f -o $D/$n.opt.ll 2> $D/$n.err; then
    printf '%s\tfail\topt: %s\n' $n "$(head -c 300 $D/$n.err | tr '\n\t' '  ')"; continue; fi
  if ! timeout -s KILL 300 nice $B/llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1030 -O2 -filetype=asm $D/$n.opt.ll -o $D/$n.s 2> $D/$n.err; then
    printf '%s\tfail\tllc: %s\n' $n "$(head -c 300 $D/$n.err | tr '\n\t' '  ')"; continue; fi
  if grep -q 'ds_[a-z0-9_]*\(b96\|dwordx3\)' $D/$n.s; then printf '%s\tfail\tcontains b96/x3 instruction (denied)\n' $n; continue; fi
  printf '%s\tok\t%s mnemonics\n' $n "$(grep -E '^\s+[sv]_|^\s+(ds|global|buffer|flat|scratch)_' $D/$n.s | awk '{print $1}' | sort -u | wc -l)"
done
