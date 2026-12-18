import sys, math, itertools; sys.path.insert(0,__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "mfma-models")); sys.path.insert(0,"fit")
import model_ref as M
from model_ref import *
import ocp
def block(ta, tb, a, b, c, G, eabc, rdn=True, fracbits=23, emins=(-6,-14)):
    EM = {'e': emins[0], 'g': emins[1]}
    r = limit_check("cdna3", a, b)
    if r is not None: return r
    if abs(c) == INF: return c
    items = []
    for x, y in zip(a, b):
        if x == 0 or y == 0: items.append((F(0), -1024, False)); continue
        ex = max(exp2floor(x), EM[ta]); ey = max(exp2floor(y), EM[tb])
        sig = F(x) / F(2) ** ex * (F(y) / F(2) ** ey); items.append((sig, ex + ey, sig < 0))
    neab = [1]
    def gsum(group):
        if not group: return (0, 0)
        mx = max(e for _, e, _ in group); total = 0
        for sig, e, neg in group:
            v = int(abs(sig) * 2 ** fracbits) << neab[0]; sh = mx - e; v = v >> sh if sh <= 63 else 0; total += -v if neg else v
        return (mx, total)
    def two(p1, p2, eab1, eab2, check, rd_norm=False):
        (e1, s1), (e2, s2) = p1, p2; n1, n2 = s1 < 0, s2 < 0; m1, m2 = abs(s1), abs(s2); mx = max(e1, e2); sh = abs(e1 - e2)
        if sh > 512: sh = 0
        if e1 < mx:
            neab[0] += eab1; m1 <<= eab1; m2 <<= eab1; m1 = (m1 >> sh) + (1 if (m1 & ((1 << sh) - 1)) and n1 else 0)
        elif e2 < mx:
            rd_norm = False; neab[0] += eab2; m1 <<= eab2; m2 <<= eab2
            adj = bool(m2 & ((1 << sh) - 1)) and n2
            if check and e2 < mx - 25: adj = False
            m2 = (m2 >> sh) + (1 if adj else 0)
        total = (-m1 if n1 else m1) + (-m2 if n2 else m2)
        if rd_norm and total != 0 and rdn:
            u = mx - fracbits - neab[0]; lead = abs(total).bit_length() - 1 + u; g = max(lead - 31, -157)
            if g > u: total = total // (1 << (g - u)); neab[0] -= g - u
        return (mx, total)
    parts = [gsum(items[i::G]) for i in range(G)]
    while len(parts) > 1: parts = [two(parts[i], parts[i+1], 0, 0, False) for i in range(0, len(parts), 2)]
    prod = parts[0]
    if c == 0: cp = (-126, 0)
    else:
        ce = max(exp2floor(c), -126); cm = int(abs(F(c)) / F(2) ** ce * 2 ** (fracbits + neab[0])); cp = (ce, -cm if c < 0 else cm)
    e, total = two(prod, cp, eabc, 0, True, True)
    return f32_round(F(total) * F(2) ** (e - fracbits - neab[0]))
def dot(ta, tb, a, b, c, NB, G, eabc, **kw):
    ps = [x*y for x, y in zip(a, b)]; allv = ps + [c]
    if any(v != v for v in allv) or (INF in allv and -INF in allv): return float('nan')
    if INF in allv: return INF
    if -INF in allv: return -INF
    d = c
    for i in range(0, len(a), NB):
        x, y = list(a[i:i+NB]), list(b[i:i+NB]); x += [0.0]*(NB-len(x)); y += [0.0]*(NB-len(y))
        d = block(ta, tb, x, y, d, G, eabc, **kw)
        if d != d: return d
    return d
def score(n, ta, tb, K, NB, G, eabc, lim=200, **kw):
    V = [l for l in open("kit/v/o%d.txt" % n) if l.strip()][:lim]; R = [l.strip() for l in open("o350/x/out/p%d.res" % n) if l.strip()]
    ok = 0
    for l, r in zip(V, R):
        p = l.replace('|', ' ').split()
        a = [ocp.dec_ocp(ta, int(x, 16)) for x in p[:K]]; b = [ocp.dec_ocp(tb, int(x, 16)) for x in p[K:2*K]]; c = M.f32val(int(p[2*K], 16))
        d = dot(ta, tb, a, b, c, NB, G, eabc, **kw); g = M.f32bits(d) if d == d else 0x7fc00000; want = int(r, 16)
        ok += bool(g == want or (d != d and (want & 0x7f800000) == 0x7f800000 and want & 0x7fffff))
    return ok, len(V)
if __name__ == "__main__":
    for NB, G, eabc in itertools.product((8, 16, 32), (1, 2, 4), (0, 8, 16)):
        print(NB, G, eabc, score(15, 'e', 'e', 32, NB, G, eabc), flush=True)
