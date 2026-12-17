# f64 MFMA numerics: models against every output of the random vectors of v/d<form>.bin. python3 -I fit/f64fit.py <out dir> <vec dir> <form>
import sys, struct, math
from fractions import Fraction as F
D, V, form = sys.argv[1], sys.argv[2], int(sys.argv[3]); nreg = 4 if form == 1 else 1; per = 128 + 64*nreg
I = struct.unpack("<%dQ" % (len(open("%s/d%d.bin" % (V, form), "rb").read())//8), open("%s/d%d.bin" % (V, form), "rb").read())
O = struct.unpack("<%dQ" % (len(open("%s/d%d.out" % (D, form), "rb").read())//8), open("%s/d%d.out" % (D, form), "rb").read())
n = len(I)//per
def dv(u): return struct.unpack("<d", struct.pack("<Q", u))[0]
def db(x): return struct.unpack("<Q", struct.pack("<d", x))[0]
def isn(u): return (u >> 52) & 0x7ff == 0x7ff
def exact(x): return F(x)
def rd(fr):   # correct RNE of a Fraction to double (float() of a Fraction is correctly rounded); overflow -> inf
    try: return float(fr)
    except OverflowError: return math.inf if fr > 0 else -math.inf
def fma(a, b, c):
    if a != a or b != b or c != c or math.isinf(a) or math.isinf(b) or math.isinf(c): return a*b + c   # specials: IEEE
    v = F(a)*F(b)+F(c); return rd(v) if v != 0 else (a*b + c)
if form == 1:
    # lane x of A: row x%16, k = x//16; B lane y: column y%16, k = y//16; D(lane j, reg r): column j%16, row 4r + j//16 (the simulator's out_place, confirmed by f64layout.py)
    def terms(A, B, C, j, r): row = 4*r + j//16; col = j % 16; return [(A[row + 16*k], B[col + 16*k]) for k in range(4)], C[j*4 + r]
else:
    # card layout: A lane = i + 4b + 16k, B lane = c + 4b + 16k, D lane = c + 4b + 16 i (f64layout.py)
    def terms(A, B, C, j, r): i, b, c = j//16, (j % 16)//4, j % 4; return [(A[i + 4*b + 16*k], B[c + 4*b + 16*k]) for k in range(4)], C[j]
models = {}
def chain(ts, c, order, fused=True):
    acc = c
    for k in order: acc = fma(ts[k][0], ts[k][1], acc) if fused else ts[k][0]*ts[k][1] + acc
    return acc
def single(ts, c):
    if any(x != x or math.isinf(x) for t in ts for x in t) or c != c or math.isinf(c): return chain(ts, c, range(4))
    return rd(sum((F(a)*F(b) for a, b in ts), F(c)))
M = {"fma-chain k up": lambda ts, c: chain(ts, c, range(4)), "fma-chain k down": lambda ts, c: chain(ts, c, range(3, -1, -1)), "exact single rounding": single,
     "mul then add up": lambda ts, c: chain(ts, c, range(4), False)}
ok = {m: 0 for m in M}; tot = 0; okn = {m: 0 for m in M}; totn = 0; bad = {m: [] for m in M}
for v in range(n):
    base = v*per; A = I[base:base+64]; B = I[base+64:base+128]; C = I[base+128:base+per]; out = O[v*64*nreg:(v+1)*64*nreg]
    if v < 128 + 64*nreg: continue
    for j in range(64):
        for r in range(nreg):
            ts, c = terms([dv(x) for x in A], [dv(x) for x in B], [dv(x) for x in C], j, r); want = out[j*nreg + r]
            special = any(isn(x) for x in A) or any(isn(x) for x in B)
            for m, f in M.items():
                got = f(ts, c); g = db(got) if got == got else 0x7ff8000000000000
                good = bool((g == want) or (got != got and isn(want) and (want & 0xfffffffffffff)))
                if special: okn[m] += good
                else: ok[m] += good
            if special: totn += 1
            else: tot += 1
print("form", form, "random (no inf/NaN input anywhere in the vector):", tot, {m: "%d" % v for m, v in ok.items()}, "| vectors with specials:", totn, {m: "%d" % v for m, v in okn.items()})
