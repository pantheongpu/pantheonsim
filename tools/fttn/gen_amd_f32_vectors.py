#!/usr/bin/env python3
"""Random binary32 x binary32 + binary32 inputs of K products for tools/fttn/amd_mfma_probe.cpp's f32 forms (20: K = 4, 21: K = 2), the same file format as
gen_amd_model_vectors.py. gen_amd_f32_vectors.py <out> <K> [count=720] [seed=731]. Our own script; python3 -I."""
import random, struct, sys
out, K = sys.argv[1], int(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 720; r = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 731)
def f32(ex, sub=False):
    if sub and r.random() < .3: return r.getrandbits(1) << 31 | r.getrandbits(23)
    return r.getrandbits(1) << 31 | (max(1, min(254, 127 + ex)) << 23) | r.getrandbits(23)
def w(x): return "%08x" % x
with open(out, "w") as f:
    for i in range(n):
        cls = i % 6; spread = [3, 8, 20, 40, 1, 8][cls]
        a = [f32(r.randint(-spread, spread), cls == 2) for _ in range(K)]; b = [f32(r.randint(-spread, spread), cls == 2) for _ in range(K)]
        if cls == 3:   # C cancels the exact sum
            from fractions import Fraction as F
            fv = lambda x: F(struct.unpack("<f", struct.pack("<I", x))[0])
            t = -sum((fv(x) * fv(y) for x, y in zip(a, b)), F(0)); c = struct.unpack("<I", struct.pack("<f", float(t)))[0] + r.choice([-1, 0, 1])
        elif cls == 4: c = r.choice([0, 0x80000000, f32(r.randint(-30, 30))])
        elif cls == 5 and i % 12 == 5: a[r.randrange(K)] = r.choice([0x7f800000, 0xff800000, 0x7fc00000]); c = f32(0)
        else: c = f32(r.randint(-spread - 4, spread + 4))
        f.write(" ".join(w(x) for x in a) + " | " + " ".join(w(x) for x in b) + " | " + w(c & 0xFFFFFFFF) + "\n")
