#!/usr/bin/env python3
"""Distinct AMDGCN mnemonics that were lifted successfully (and run, when the run script passed) across a set of code objects."""
import sys, collections
sys.path.insert(0, __file__.rsplit('/', 2)[0])
from amd2ptx.elfco import CodeObject
from amd2ptx.lift import Lifter, LiftError
cnt = collections.Counter(); kernels = ok = 0
for path in sys.argv[1:]:
    data = open(path, 'rb').read(); co = CodeObject(data)
    for name in co.kernel_names():
        kernels += 1
        try:
            L = Lifter(co, name); insts, _ = L.decode_all(); L.lift()
        except Exception as e: continue
        ok += 1
        for I in insts.values(): cnt[I.name] += 1
print(f"{ok}/{kernels} kernels lifted; {len(cnt)} distinct mnemonics")
print(' '.join(f"{n}:{c}" for n, c in sorted(cnt.items())))
