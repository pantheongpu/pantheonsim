# scalar facts from out/scalar.txt (scalar.cpp). python3 -I fit/scalar_fit.py <scalar.txt>
import sys, struct, math
from fractions import Fraction as F
L = [l.split() for l in open(sys.argv[1])]
def f32(u): return struct.unpack("<f", struct.pack("<I", u & 0xffffffff))[0]
def d64(u): return struct.unpack("<d", struct.pack("<Q", u))[0]
by = {}
for l in L: by.setdefault(int(l[0]), []).append([int(x, 16) for x in l[1:]])
# 1 rpi
print("rpi NaN-ish inputs:", [("%08x" % r[0], "%08x" % r[2]) for r in by[1][:8]])
bad = 0
for x, _, o in by[1]:
    v = f32(x)
    if v != v: continue
    e = max(-2**31, min(2**31-1, math.floor(F(v) + F(1, 2)))) if abs(v) != math.inf else (2**31-1 if v > 0 else -2**31)
    if (e & 0xffffffff) != o: bad += 1; print(" rpi miss", "%08x" % x, "%08x" % o, "%d" % e) if bad < 5 else None
print("rpi: non-NaN inputs", sum(1 for r in by[1] if f32(r[0]) == f32(r[0])), "misses vs floor(x+0.5) clamp:", bad)
# 2,3 fp8 / bf8 conversions (byte of the first input)
def e4m3fnuz_val(c):
    if c == 0x80: return None
    s = -1 if c & 0x80 else 1; ex, m = (c >> 3) & 15, c & 7
    return s * (F(m, 8) * F(2)**-7 if ex == 0 else (1 + F(m, 8)) * F(2)**(ex - 8))
def e5m2fnuz_val(c):
    if c == 0x80: return None
    s = -1 if c & 0x80 else 1; ex, m = (c >> 2) & 31, c & 3
    return s * (F(m, 4) * F(2)**-15 if ex == 0 else (1 + F(m, 4)) * F(2)**(ex - 16))
def e4m3fn_val(c):
    if c & 0x7f == 0x7f: return None
    s = -1 if c & 0x80 else 1; ex, m = (c >> 3) & 15, c & 7
    return s * (F(m, 8) * F(2)**-6 if ex == 0 else (1 + F(m, 8)) * F(2)**(ex - 7))
def e5m2_val(c):
    if (c >> 2) & 31 == 31: return None
    s = -1 if c & 0x80 else 1; ex, m = (c >> 2) & 31, c & 3
    return s * (F(m, 4) * F(2)**-14 if ex == 0 else (1 + F(m, 4)) * F(2)**(ex - 15))
def rne_to(vals, x):   # nearest value (ties to even code); clamp none
    best = None
    for c, v in vals:
        d = abs(F(x) - v)
        if best is None or d < best[0] or (d == best[0] and c % 2 == 0 and best[1] % 2 == 1): best = (d, c)
    return best[1]
for w, nm in ((2, "fp8"), (3, "bf8")):
    for tag, fn in ((("fnuz"), e4m3fnuz_val if w == 2 else e5m2fnuz_val), (("ocp"), e4m3fn_val if w == 2 else e5m2_val)):
        vals = [(c, fn(c)) for c in range(256) if fn(c) is not None]
        pos = sorted(vals, key=lambda t: t[1]); mx = max(v for _, v in vals)
        ok = n = 0; miss = []
        for x, y, o in by[w]:
            v = f32(x)
            if v != v or abs(v) == math.inf or abs(F(v)) > mx * 2: continue
            n += 1; c = rne_to(vals, v); good = (o & 0xff) == c or (c in (0, 0x80) and (o & 0xff) in (0, 0x80) and F(v) == 0)
            ok += good
            if not good and len(miss) < 6: miss.append(("%.6g" % v, "%02x" % c, "%02x" % (o & 0xff)))
        print(nm, tag, "RNE finite in-range inputs", n, "match", ok, miss)
    print(nm, "specials:", [("%08x" % r[0], "%02x" % (r[2] & 0xff)) for r in by[w] if (r[0] & 0x7fffffff) >= 0x7f800000][:9])
    print(nm, "inputs 240..250 step 1/32 near 241-248 (value -> byte):", [("%g" % f32(r[0]), "%02x" % (r[2] & 0xff)) for r in by[w] if 240 <= f32(r[0]) <= 249 and abs(f32(r[0]) - round(f32(r[0]))) < 1e-9][:12])
# 4 sqrt f64
exact = approx = 0; mis = []
for x, _, o in by[4]:
    v = d64(x)
    if v != v or v < 0 or v == math.inf: continue
    s = math.sqrt(v)
    if struct.unpack("<Q", struct.pack("<d", s))[0] == o: exact += 1
    else: approx += 1; mis.append((x, o, struct.unpack("<Q", struct.pack("<d", s))[0]))
print("sqrt f64: correctly rounded", exact, "differs", approx, [("%016x" % a, "%016x" % b, "%016x" % c, b - c) for a, b, c in mis[:6]])
print("sqrt specials:", [("%016x" % r[0], "%016x" % r[2]) for r in by[4][:12]])
# 5,6 dot2: expected with exact arithmetic, denormals kept vs flushed
def h(u):
    return struct.unpack("<e", struct.pack("<H", u & 0xffff))[0]
def flush_h(v): return 0.0 if v != 0 and abs(v) < 2.0**-14 else v
def fl32(v): return 0.0 if v != 0 and abs(v) < 2.0**-126 else v
def rnd32(fr):
    try: return struct.unpack("<f", struct.pack("<f", float(fr)))[0]
    except OverflowError: return math.inf
for w in (5, 6):
    res = {"keep": 0, "flush in": 0, "flush in+addend": 0}; n = 0; ex = []
    for x, y, o in by[w]:
        a0, a1, b0, b1 = h(x), h(x >> 16), h(x >> 32), h(x >> 48); c = f32(y)
        if any(v != v or abs(v) == math.inf for v in (a0, a1, b0, b1, c)): continue
        n += 1
        for name, fi, fc in (("keep", lambda v: v, lambda v: v), ("flush in", flush_h, lambda v: v), ("flush in+addend", flush_h, fl32)):
            v = rnd32(F(fi(a0)) * F(fi(b0)) + F(fi(a1)) * F(fi(b1)) + F(fc(c)))
            for post in (0,):
                if struct.unpack("<I", struct.pack("<f", v))[0] == o or (v == 0 and o & 0x7fffffff == 0): res[name] += 1
    print("dot2" if w == 5 else "dot2c", "n", n, res)
# 7 s_max / s_min with SCC
rows = by[7]; names = ["s_max_i32", "s_max_u32", "s_min_i32", "s_min_u32"]
for k, nm in enumerate(names):
    sels = set()
    for x, y, *outs in rows:
        r = (outs[0] if k == 0 else outs[k]); m, s = r & 0xffffffff, r >> 32
        if x == y: sels.add(("tie", m == x, s))
        else:
            sx = x - (1 << 32) if (k % 2 == 0 and x >> 31) else x; sy = y - (1 << 32) if (k % 2 == 0 and y >> 31) else y
            first = (sx > sy) if k < 2 else (sx < sy); sels.add(("x wins" if first else "y wins", s))
    print(nm, "SCC by case:", sorted(sels, key=str))
