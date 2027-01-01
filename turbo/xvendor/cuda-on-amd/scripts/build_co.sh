#!/bin/bash
# build_co.sh kernel.ll out.co   -- runs on the AMD box: LLVM IR -> gfx1030 code object
set -euo pipefail
LL=$1; CO=$2
B=/opt/rocm-7.2.0/lib/llvm/bin
CPU=${CPU:-gfx1030}
OPT=${OPT:-'default<O2>'}
T=${LL%.ll}
nice $B/opt -mtriple=amdgcn-amd-amdhsa -mcpu=$CPU -passes="$OPT" -S $LL -o $T.opt.ll
nice $B/llc -mtriple=amdgcn-amd-amdhsa -mcpu=$CPU -O2 -filetype=asm $T.opt.ll -o $T.s
nice $B/llc -mtriple=amdgcn-amd-amdhsa -mcpu=$CPU -O2 -filetype=obj $T.opt.ll -o $T.o
nice $B/ld.lld -shared $T.o -o $CO
