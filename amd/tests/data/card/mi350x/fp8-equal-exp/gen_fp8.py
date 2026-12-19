import random, struct
r = random.Random(20261219)
def code(fmt, ex, man, sign):   # normal OCP code with true exponent ex
    if fmt == "e4m3": return sign << 7 | (ex + 7) << 3 | man
    return sign << 7 | (ex + 15) << 2 | man
RNG = {"e4m3": (-6, 7), "e5m2": (-14, 15)}; MB = {"e4m3": 3, "e5m2": 2}
def f32(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def vec(fmt, K, cclass):
    lo, hi = RNG[fmt]; mb = MB[fmt]; a = [0] * K; b = [0] * K
    S = r.randint(lo + 6 + lo, hi + hi - 6)   # group product exponent (sum of true exponents), same for all groups
    S = r.randint(2 * lo + 6, 2 * hi - 6) if False else S
    for g in range(K // 8):
        top = r.randrange(8)
        for j in range(8):
            s = S if j == top else S - r.randint(0, 6)
            # split s = ea + eb inside [lo, hi]
            while True:
                ea = r.randint(max(lo, s - hi), min(hi, s - lo)); eb = s - ea
                if lo <= eb <= hi: break
            a[8 * g + j] = code(fmt, ea, r.randrange(1 << mb), r.getrandbits(1)); b[8 * g + j] = code(fmt, eb, r.randrange(1 << mb), r.getrandbits(1))
    if cclass == 0: c = 0
    else:
        d, sg = [(-4, 0), (0, 0), (4, 0), (-4, 1), (0, 1), (4, 1)][cclass - 1]
        m = r.getrandbits(23); e = S + d + 127
        c = sg << 31 | e << 23 | m
    return a, b, c
for name, fmt, K in [("x15", "e4m3", 32), ("x16", "e5m2", 32), ("x17", "e4m3", 16), ("x27", "e5m2", 16)]:
    with open("%s.vec" % name, "w") as f:
        for cl in range(7):
            for _ in range(256):
                a, b, c = vec(fmt, K, cl)
                f.write(" ".join("%02x" % x for x in a) + " | " + " ".join("%02x" % x for x in b) + " | %08x\n" % c)
