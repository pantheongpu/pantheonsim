import sys, math, struct; sys.path.insert(0,__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "mfma-models"))
import model_ref as M
from fractions import Fraction as F
def dec_ocp(fmt, c):
    s = -1.0 if c & 0x80 else 1.0
    if fmt == 'e':
        ex, m = (c >> 3) & 15, c & 7
        return s * ((m/8) * 2.0**-6 if ex == 0 else (1 + m/8) * 2.0**(ex-7))
    ex, m = (c >> 2) & 31, c & 3
    return s * ((m/4) * 2.0**-14 if ex == 0 else (1 + m/4) * 2.0**(ex-15))
def fit(vec, res, ta, tb, K, emin_e=-6, emin_g=-14, variant=0):
    M.EMIN = dict(M.EMIN); M.EMIN['e'] = emin_e; M.EMIN['g'] = emin_g
    V = [l for l in open(vec) if l.strip()]; R = [l.strip() for l in open(res) if l.strip()]
    ok = 0; miss = []
    for i, (l, r) in enumerate(zip(V, R)):
        p = l.replace('|', ' ').split()
        a = [dec_ocp(ta, int(x, 16)) for x in p[:K]]; b = [dec_ocp(tb, int(x, 16)) for x in p[K:2*K]]; c = M.f32val(int(p[2*K], 16))
        try: d = M.model_dot('cdna3', ta, tb, a, b, c)
        except Exception as e: d = float('nan')
        g = M.f32bits(d) if d == d else 0x7fc00000; want = int(r, 16)
        good = g == want or (d != d and (want & 0x7f800000) == 0x7f800000 and want & 0x7fffff)
        ok += bool(good)
        if not good and len(miss) < 3: miss.append((i+1, "%08x" % g, "%08x" % want))
    return ok, len(V), miss
if __name__ == "__main__":
    for n, ta, tb, K in ((15,'e','e',32),(16,'g','g',32),(17,'e','e',16),(25,'e','g',32),(26,'g','e',32),(27,'g','g',16)):
        print(n, fit("kit/v/o%d.txt" % n, "o350/x/out/p%d.res" % n, ta, tb, K))
