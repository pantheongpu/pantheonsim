# gfx950 fp8 / bf8 MFMA (OCP): groups of 8 consecutive k, each aligned to its largest operand-exponent sum and truncated toward zero w bits below it; the groups' sums exact; c floored to the grid 2^(E-24), E the largest of all group exponents; RNE to binary32.
import sys, math; sys.path.insert(0,"fit")
import fp8dir as X, model_ref as M
from fractions import Fraction as F
def model(it, c, w=13, wc=24, gs=8):
    groups = {}
    for j, v, e in it: groups.setdefault(j // gs, []).append((v, e))
    tot = F(0); pe = []
    for g, vs in groups.items():
        emax = max(e for _, e in vs); pe.append(emax); q = F(2) ** (emax - w); tot += sum((math.trunc(v / q) * q for v, _ in vs), F(0))
    if c != 0:
        E = max(pe + [M.exp2floor(c)]) if pe else M.exp2floor(c); q = F(2) ** (E - wc); tot += math.floor(F(c) / q) * q
    return M.f32_round(tot)
def check(vec, res, ta, tb, K, w=13, wc=24, ea=None, eb=None):
    em = {'e': -6, 'g': -14}
    rows = X.loadx(vec, res, ta, tb, K, em[ta], em[tb]); ok = 0; miss = []; n = 0
    for i, it, c, want, prods in rows:
        if want != want: continue   # NaN words (no NaN/inf inputs here anyway)
        n += 1; g = model(it, c, w, wc)
        if g == want or (g == 0 and want == 0): ok += 1
        elif len(miss) < 3: miss.append((i + 1, g, want, c))
    return ok, n, miss
if __name__ == "__main__":
    for tag, vec, res, ta, tb, K in (("directed15", "kit/v/od15.txt", "o350b/x/out/pd15.res", 'e', 'e', 32), ("directed16", "kit/v/od16.txt", "o350b/x/out/pd16.res", 'g', 'g', 32), ("directed17", "kit/v/od17.txt", "o350b/x/out/pd17.res", 'e', 'e', 16),
                                      ("rand15", "kit/v/o15.txt", "o350/x/out/p15.res", 'e', 'e', 32), ("rand16", "kit/v/o16.txt", "o350/x/out/p16.res", 'g', 'g', 32), ("rand17", "kit/v/o17.txt", "o350/x/out/p17.res", 'e', 'e', 16),
                                      ("rand25", "kit/v/o25.txt", "o350/x/out/p25.res", 'e', 'g', 32), ("rand26", "kit/v/o26.txt", "o350/x/out/p26.res", 'g', 'e', 32), ("rand27", "kit/v/o27.txt", "o350/x/out/p27.res", 'g', 'g', 16)):
        print(tag, check(vec, res, ta, tb, K))
