#!/usr/bin/env python3
"""Compare every *.bin in two directories: byte-identical, or (for float data) the max ulp distance."""
import sys, os, numpy as np
a, b = sys.argv[1], sys.argv[2]
tot = ident = 0
for f in sorted(os.listdir(a)):
    if not f.endswith('.bin') or f.startswith('in_'): continue
    tot += 1
    pa = os.path.join(a, f); pb = os.path.join(b, f)
    if not os.path.exists(pb): print(f"{f:34s} MISSING"); continue
    x = np.fromfile(pa, np.uint8); y = np.fromfile(pb, np.uint8)
    if x.tobytes() == y.tobytes(): ident += 1; print(f"{f:34s} IDENTICAL ({x.size} B)"); continue
    if x.size == y.size and x.size % 4 == 0:
        fa0 = np.fromfile(pa, np.float32); fb0 = np.fromfile(pb, np.float32); ua = np.fromfile(pa, np.uint32); ub = np.fromfile(pb, np.uint32)
        bad = (ua != ub) & ~(np.isnan(fa0) & np.isnan(fb0))
        if not bad.any():
            ident += 1; print(f"{f:34s} IDENTICAL except NaN sign/payload bits ({int((ua != ub).sum())} NaN words, {x.size} B)"); continue
    xf = np.fromfile(pa, np.uint32).astype(np.int64); yf = np.fromfile(pb, np.uint32).astype(np.int64)
    fa = np.fromfile(pa, np.float32); fb = np.fromfile(pb, np.float32)
    # ulp distance on the ordered-integer image of the floats; NaNs compared as class
    def key(u): return np.where(u >= 0x80000000, 0x80000000 - (u & 0x7fffffff) - 0 , u + 0x80000000 - 0x80000000)
    bothnan = np.isnan(fa) & np.isnan(fb)
    ka = np.where(xf >= 0x80000000, -(xf & 0x7fffffff), xf); kb = np.where(yf >= 0x80000000, -(yf & 0x7fffffff), yf)
    d = np.abs(ka - kb); d[bothnan] = 0
    nd = int((d > 0).sum()); mx = int(d.max())
    print(f"{f:34s} DIFFERENT: {nd}/{xf.size} words differ, max distance {mx} (ulp if float data)")
print(f"{ident}/{tot} files byte-identical")
