#!/usr/bin/env python3
"""Builds every input file of the AMD session kit under v/ (our own script; python3 -I gen_all.py <repo-root>). Deterministic."""
import os, random, struct, sys
ROOT = sys.argv[1]
sys.path.insert(0, os.path.join(ROOT, "tools", "mfma-models"))
import model_ref as M
os.makedirs("v", exist_ok=True)
INF = float("inf")

# --- f32 K=1 forms (22 4x4x1_16b, 23 16x16x1_4b, 24 32x32x1_2b)
for f in (22, 23, 24):
    os.system("python3 -I %s/tools/fttn/gen_amd_f32_vectors.py v/f%d.txt 1 720 %d >/dev/null" % (ROOT, f, 740 + f))

# --- fp8 / bf8: OCP (gfx950: o<n>) and mixed FNUZ (gfx942: n<n>)
FORMS8 = {15: ("e", "e", 32), 16: ("g", "g", 32), 17: ("e", "e", 16), 25: ("e", "g", 32), 26: ("g", "e", 32), 27: ("g", "g", 16)}
def ocp_ok(fmt, code):
    return not ((fmt == "e" and (code & 0x7f) == 0x7f) or (fmt == "g" and ((code >> 2) & 31) == 31))
for n, (ta, tb, K) in FORMS8.items():
    for tag in ("o", "n"):
        if tag == "n" and n in (15, 16, 17): continue
        r = random.Random(950 + n if tag == "o" else 942 + n)
        lines = []
        for cls in (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11):
            for _ in range(80):
                ac, bc, c, a, b = M.make(r, "cdna3", ta, tb, K, cls)
                if tag == "o" and not (all(ocp_ok(ta, x) for x in ac) and all(ocp_ok(tb, x) for x in bc)): continue
                if c != c or abs(c) == INF: continue
                lines.append(" ".join("%02x" % x for x in ac) + " | " + " ".join("%02x" % x for x in bc) + " | %08x\n" % M.f32bits(c))
        open("v/%s%d.txt" % (tag, n), "w").writelines(lines[:880])

# --- bf16 overflow / NaN targeted vectors (forms 8 K16, 9 K8, 13 K32, 14 K16)
def bf(sign, ex, man): return sign << 15 | ex << 7 | man
BF1 = 0x3f80
def targeted(K, seed, n=720):
    r = random.Random(seed); out = []
    def code(ex): return bf(r.getrandbits(1), max(1, min(254, ex)), r.getrandbits(7))
    def fin(a, b, c): out.append((a + [0] * (K - len(a)), b + [0] * (K - len(b)), c))
    def cbig(): return r.choice([0, 0x80000000, 0x7f7fffff, 0xff7fffff, 0x7f000000, 0xff000000, 0x3f800000, 0x7f7ffffe])
    while len(out) < n:
        t = len(out) % 12
        if t < 3:   # one product around +-2^127..2^129, split of the exponents random
            e = 127 + r.randint(-3, 3); ea = r.randint(max(1, e - 120), min(254, e + 127 - 1)); eb = e + 127 - ea
            eb = max(1, min(254, eb)); fin([code(ea)], [code(eb)], cbig() if t else 0)
        elif t < 6:  # two or more products each below the limit whose sum overflows (and cancelling ones)
            a, b = [], []
            m = r.randint(2, K)
            for i in range(m):
                e = 127 + r.randint(-2, 0); ea = r.randint(max(1, e - 100), min(254, e + 100)); eb = max(1, min(254, e + 127 - ea))
                a.append(code(ea)); b.append(code(eb))
                if t == 5 and i % 2: a[-1] ^= 0x8000   # opposite signs: overflow only in the order of accumulation
            fin(a, b, cbig())
        elif t < 8:  # infinities, NaNs and zeros
            a = [r.choice([0x7f80, 0xff80, 0x7fc0, 0xffc0, 0x7f81, 0x7fff, 0, 0x8000, BF1]) for _ in range(r.randint(1, 3))]
            b = [r.choice([0x7f80, 0xff80, BF1, 0xbf80, 0, 0x8000, 0x7fc1, 0x3f00]) for _ in a]
            fin(a, b, r.choice([0, 0x7f800000, 0xff800000, 0x7fc00000, 0x7fa00000, 0xffc00001, 0x3f800000]))
        elif t < 10:  # one infinity or NaN operand against ordinary finite products
            a = [code(127 + r.randint(-6, 6)) for _ in range(K)]; b = [code(127 + r.randint(-6, 6)) for _ in range(K)]
            i = r.randrange(K); a[i] = r.choice([0x7f80, 0xff80, 0x7fc0, 0x7f81]); b[i] = r.choice([BF1, 0x3f00, 0, 0xbf80])
            fin(a, b, r.choice([0, 0x3f800000, 0x7f800000, 0xff800000]))
        else:        # products at the very top, a subnormal-heavy neighbour
            a = [code(r.randint(190, 254)) for _ in range(K)]; b = [code(r.randint(1, 64) + (254 - 190) if r.random() < .5 else r.randint(30, 70)) for _ in range(K)]
            fin(a, b, cbig())
    return out
for form, K, seed in ((8, 16, 801), (9, 8, 809), (13, 32, 813), (14, 16, 814)):
    with open("v/t%d.txt" % form, "w") as f:
        for a, b, c in targeted(K, seed):
            f.write(" ".join("%04x" % x for x in a) + " | " + " ".join("%04x" % x for x in b) + " | %08x\n" % c)

# --- f64 lane files: <form> layout (one-hot A, one-hot B, one-hot C) then numerics
def d(x): return struct.unpack("<Q", struct.pack("<d", x))[0]
def rnd_d(r, spread):
    k = r.random()
    if k < .05: return 0
    if k < .08: return r.getrandbits(52)   # subnormal
    return r.getrandbits(1) << 63 | (max(1, min(2046, 1023 + r.randint(-spread, spread))) << 52) | r.getrandbits(52)
for form, nreg in ((1, 4), (2, 1)):
    r = random.Random(64 + form); vecs = []
    one = d(1.0)
    for i in range(64): vecs.append(([one if l == i else 0 for l in range(64)], [one] * 64, [0] * (64 * nreg)))
    for i in range(64): vecs.append(([one] * 64, [one if l == i else 0 for l in range(64)], [0] * (64 * nreg)))
    for i in range(64 * nreg): vecs.append(([0] * 64, [0] * 64, [one if j == i else 0 for j in range(64 * nreg)]))
    for i in range(64):   # distinct A (1,2,4..) and B = 1 to separate sums from rows: lane i -> 2^(i%50)
        pass
    for v in range(600):
        sp = [2, 6, 20, 40][v % 4]
        vecs.append(([rnd_d(r, sp) for _ in range(64)], [rnd_d(r, sp) for _ in range(64)], [rnd_d(r, sp + 4) for _ in range(64 * nreg)]))
    for v in range(120):   # specials
        a = [rnd_d(r, 4) for _ in range(64)]; b = [rnd_d(r, 4) for _ in range(64)]
        for _ in range(3): a[r.randrange(64)] = r.choice([0x7ff0000000000000, 0xfff0000000000000, 0x7ff8000000000000, 0x7ff0000000000001, 0])
        vecs.append((a, b, [rnd_d(r, 6) for _ in range(64 * nreg)]))
    with open("v/d%d.bin" % form, "wb") as f:
        for a, b, c in vecs: f.write(struct.pack("<%dQ" % (128 + 64 * nreg), *(a + b + c)))

# --- smfmac dumps (form 1: 16x16x32, K 32; form 2: 32x32x16, K 16)
def h(e): return (e + 15) << 10
def f16_small(r): return r.choice([0x3c00, 0x4000, 0xbc00, 0xc000, 0x4200, 0xbe00, 0x3800, 0])   # +-1, +-2, 3, -1.5, .5, 0
def valid_byte(r):
    s = 0
    for g in range(2):
        i0, i1 = sorted(r.sample(range(4), 2)); s |= (i0 | i1 << 2) << (4 * g)
    return s
for form, K, rows in ((1, 32, 16), (2, 16, 32)):
    r = random.Random(2000 + form); vecs = []
    nk = K
    for pas in range(2 if K == 32 else 1):
        for seed in range(6 if form == 1 else 4):
            vecs.append(("one", pas, "valid"))
    for seed in range(4): vecs.append(("one", 0, "rand"))
    for seed in range(8): vecs.append(("val", 0, "valid"))
    with open("v/s%d.bin" % form, "wb") as f:
        for kind, pas, idxk in vecs:
            words = []
            for l in range(64):
                row = l % rows; g = l // rows
                if kind == "one": a = [0x3c00] * 4
                else: a = [f16_small(r) for _ in range(4)]
                bh = []
                for j in range(8):
                    k = 8 * g + j
                    if kind == "one":
                        e = (k - 8) if (pas == 0 and K == 32 and k < 16) else (k - 24) if (K == 32 and pas == 1 and k >= 16) else (k - 8 if K == 16 else None)
                        bh.append(h(e) if e is not None and -14 <= e <= 15 else 0)
                    else: bh.append(f16_small(r))
                idx = (valid_byte(r) | valid_byte(r) << 8 | valid_byte(r) << 16 | valid_byte(r) << 24) if idxk == "valid" else r.getrandbits(32)
                words += [a[0] | a[1] << 16, a[2] | a[3] << 16] + [bh[2 * i] | bh[2 * i + 1] << 16 for i in range(4)] + [idx]
            f.write(struct.pack("<%dI" % len(words), *words))

# --- directed fp8 / bf8 vectors (gfx950, OCP codes): od<form>: one or two products at chosen positions with exact powers of two times random mantissas, and c at a chosen gap
def code8(fmt, ex, man):   # value (1 + man/2^mb) * 2^ex as an OCP code (normal numbers only), or None
    if fmt == "e": e = ex + 7; return (e << 3 | man) if 1 <= e <= 15 and not (e == 15 and man == 7) else None
    e = ex + 15; return (e << 2 | man) if 1 <= e <= 30 else None
for n, fmt, K, seed in ((15, "e", 32, 1501), (16, "g", 32, 1601), (17, "e", 16, 1701)):
    r = random.Random(seed); mb = 3 if fmt == "e" else 2; lo, hi = (-6, 8) if fmt == "e" else (-14, 15)
    lines = []
    def prod_pair(pe, mant_a, mant_b):   # codes (a, b) whose product is about 2^pe (mantissas given): a gets exponent ea, b the rest
        for _ in range(50):
            ea = r.randint(lo, hi); eb = pe - ea
            ca, cb = code8(fmt, ea, mant_a), code8(fmt, eb, mant_b)
            if ca is not None and cb is not None: return ca, cb
        return None
    def put(a, b, pos, pair):
        if pair is not None: a[pos], b[pos] = pair
    while len(lines) < 800:
        t = len(lines) % 4
        a = [0] * K; b = [0] * K
        p0 = r.randrange(K); e0 = r.randint(-3, 6)
        pr0 = prod_pair(e0, r.randrange(1 << mb), r.randrange(1 << mb)); put(a, b, p0, pr0)
        c = 0
        if t in (0, 1):   # a second product at another position, gap d below the first
            p1 = r.randrange(K)
            if p1 == p0: continue
            d = r.randint(0, 30 if fmt == "e" else 40); pr1 = prod_pair(e0 - d, r.randrange(1 << mb), r.randrange(1 << mb))
            if pr1 is None: continue
            put(a, b, p1, pr1)
            if r.random() < .5: a[p1] ^= 0x80
        if t == 2:        # c below or above the product by d
            d = r.randint(-12, 36); ce = e0 - d; cf = 1.0 + r.getrandbits(23) / 2.0**23
            c = M.f32bits(cf * 2.0**ce) | (r.getrandbits(1) << 31)
        if t == 3:        # three products at three positions with gaps
            ps = r.sample(range(K), 3)
            if p0 not in ps: ps[0] = p0
            for q in ps:
                if q == p0: continue
                pr = prod_pair(e0 - r.randint(0, 24), r.randrange(1 << mb), r.randrange(1 << mb)); put(a, b, q, pr)
                if r.random() < .5: a[q] ^= 0x80
        if pr0 is None: continue
        lines.append(" ".join("%02x" % x for x in a) + " | " + " ".join("%02x" % x for x in b) + " | %08x\n" % c)
    open("v/od%d.txt" % n, "w").writelines(lines)
