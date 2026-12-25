# smfmac 16x16x32 f16 index-source rule per (CBSZ, ABID). python3 -I fit/smfmac_fit.py <out dir> <vec dir>
import sys, struct, collections
D, V = sys.argv[1], sys.argv[2]
def load(path, fmt):
    d = open(path, "rb").read(); return struct.unpack("<%d%s" % (len(d)//struct.calcsize(fmt), fmt), d)
vin = load("%s/s1.bin" % V, "I"); vec = lambda v: vin[v*448:(v+1)*448]
def selected(out, r, pas):
    val = struct.unpack("<f", struct.pack("<I", out[(16*(r//4))*4 + r % 4]))[0]
    scaled = round(val * 256); return [k + (16 if pas else 0) for k in range(16) if (scaled >> k) & 1], abs(val*256 - scaled) < 1e-6
def valid_vectors(): return [(v, 0) for v in range(0, 6)] + [(v, 1) for v in range(6, 12)]
res = {}
for cb in range(4):
    for ab in range(4):
        out = load("%s/s1_%d_%d.out" % (D, cb, ab), "I"); o = lambda v: out[v*256:(v+1)*256]
        table = {}
        for r in range(16):
            for g in range(4):
                cands = None
                for v, pas in valid_vectors():
                    if (g < 2) == bool(pas): continue
                    sel, ok = selected(o(v), r, pas)
                    mine = [k for k in sel if 8*g <= k < 8*g + 8]
                    if not ok or len(mine) != 4: cands = set(); break
                    pos = tuple(sorted(mine)); idx = tuple(k - 8*g for k in pos)   # dense positions within the 8-wide chunk, ascending
                    want = (idx[0] % 4) | ((idx[1] % 4) << 2) | ((idx[2] % 4) << 4) | ((idx[3] % 4) << 6)
                    c = set()
                    w = vec(v)
                    for S in range(64):
                        for b in range(4):
                            if (w[S*7+6] >> (8*b)) & 255 == want: c.add((S, b))
                    cands = c if cands is None else cands & c
                table[(r, g)] = sorted(cands)
        res[(cb, ab)] = table
        # summary: is it (own lane, byte ab)?
        own = sum(((r + 16*g), ab) in table[(r, g)] for r in range(16) for g in range(4))
        print("cbsz", cb, "abid", ab, "cells where (own lane, byte abid) fits:", own, "/64;", "example (row0,g0):", table[(0, 0)][:4], "(row1,g1):", table[(1, 1)][:4])
