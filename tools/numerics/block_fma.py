#!/usr/bin/env python3
"""Adversarial inputs for the block fused multiply-add of a matrix engine (f16 products, f32 accumulator), after Mikaitis, "Modeling
block fused multiply-add units of matrix engines" (2023), and FTTN's four features (Li et al., CCGrid 2024).

The unit under test is modelled by a small family of rules, every member of which sums a dot product of K f16 pairs and an f32 C in
blocks of `chunk` products:

  chunk  products added before one rounding (1, 2, 4, 8, 16)
  extra  bits kept below the f32 significand when the block's terms are aligned to the largest exponent (the rest are cut toward
         zero): 0, 1, 2, 3, 4, 8, 16
  rnd    how the block's exact sum becomes an f32: rz (toward zero) or rn (to nearest even)
  sub    subnormals: f16 inputs and f32 results kept (True) or flushed to zero (False)

Each block adds its terms (the running accumulator and the block's exact products) exactly after the alignment cut, rounds once,
and hands the result to the next block. Arithmetic is on Python integers in units of 2^-149, so it is exact and fast.

  block_fma.py gen   [--out FILE] [--size N]    pick the smallest set of inputs that tells every pair of rules apart, and write it
  block_fma.py infer VECTORS RESULTS            which rules reproduce a unit's results on those inputs (RESULTS: one f32 hex word per line)
  block_fma.py infer-inc FILE.inc               the same on a tests/unit/tc*_card_vectors.inc file of a card (kind 0, f32 accumulator)
  block_fma.py selftest                         soundness of the generator (also run by ctest)

Vector file: one input per line, `a0 .. a15 | b0 .. b15 | c`, a and b as 4 hex digits (f16 bits), c as 8 (f32 bits).
A unit that is not in the family (a tree of f32 roundings, say) leaves no survivors; that is a result, not an error.

Our own script. Run it with python3 -I. Standard library only.
"""
import itertools
import json
import random
import sys

U = 149                      # values are integers in units of 2^-149
K = 16

CHUNKS = (1, 2, 4, 8, 16)
EXTRAS = (0, 1, 2, 3, 4, 8, 16)
FAMILY = [dict(chunk=c, extra=e, rnd=r, sub=s) for c in CHUNKS for e in EXTRAS for r in ("rz", "rn") for s in (True, False)]


def key(m):
    return (m["chunk"], m["extra"], m["rnd"], m["sub"])


def f16_units(h, sub):
    """f16 bits -> integer in units of 2^-149 (a multiple of 2^125); subnormals flushed unless sub"""
    s, e, f = (h >> 15) & 1, (h >> 10) & 31, h & 1023
    if e == 31:
        raise ValueError("inf/nan input")
    if e == 0:
        if not sub or f == 0:
            return 0
        v = f << (149 - 24)
    else:
        v = (1024 | f) << (149 - 25 + e)
    return -v if s else v


def f32_units(w, sub):
    s, e, f = (w >> 31) & 1, (w >> 23) & 255, w & 0x7FFFFF
    if e == 255:
        raise ValueError("inf/nan input")
    if e == 0:
        v = f if sub else 0
    else:
        v = (0x800000 | f) << (e - 1)
    return -v if s else v


def to_f32_bits(n):
    """integer in units of 2^-149 (exactly an f32) -> f32 bits; -0 is not produced (zero is +0)"""
    if n == 0:
        return 0
    s = 0x80000000 if n < 0 else 0
    a = abs(n)
    if a < 0x800000:
        return s | a
    e2 = a.bit_length() - 1
    return s | ((e2 - 23 + 1) << 23) | ((a >> (e2 - 23)) & 0x7FFFFF)


def trunc_to(n, k):
    """toward zero to a multiple of 2^k"""
    if k <= 0:
        return n
    return (n >> k) << k if n >= 0 else -((-n >> k) << k)


def round_f32(n, rnd, sub):
    if n == 0:
        return 0
    a = abs(n)
    e = a.bit_length() - 1                      # a in [2^e, 2^(e+1)) units of 2^-149
    k = max(e - 23, 0)                          # an f32 spacing is 2^k units (k = 0 below 2^23: the subnormals)
    if k == 0:
        q = a
    elif rnd == "rz":
        q = (a >> k) << k
    else:
        q, r = a >> k, a & ((1 << k) - 1)
        half = 1 << (k - 1)
        if r > half or (r == half and (q & 1)):
            q += 1
        q <<= k
    if not sub and q < (1 << 23):               # below 2^-126: flushed
        q = 0
    return -q if n < 0 else q


def f16_exp(h):
    """the exponent an f16 contributes to a product's frame: its own, a subnormal's counted as 2^-14 (the format's smallest normal)"""
    return max(((h >> 10) & 31) - 15, -14)


def run(m, a, b, c):
    """the unit's result as f32 bits, for f16 bit patterns a[], b[] and f32 bits c. A product's place in the alignment is the sum of
    its factors' exponents (+1 for the carry of their significands), whatever the significands are -- as on the cards measured
    (include/vgpu/exec/tc_ampere.hpp); the accumulator's is its own leading bit."""
    sub = m["sub"]
    acc = f32_units(c, sub)
    prods = [(f16_units(x, sub) * f16_units(y, sub) >> 149, f16_exp(x) + f16_exp(y) + 149) for x, y in zip(a, b)]
    for i in range(0, len(prods), m["chunk"]):
        terms = [(acc, abs(acc).bit_length() - 1)] if acc else []
        terms += [(v, e) for v, e in prods[i:i + m["chunk"]] if v]
        if not terms:
            acc = 0
            continue
        cut = max(e for _, e in terms) - 23 - m["extra"]
        acc = round_f32(sum(trunc_to(v, cut) for v, _ in terms), m["rnd"], sub)
    return to_f32_bits(acc)


# ---- the pool of candidate inputs -------------------------------------------------------------------------------------------

def f16_of(sign, e, frac=0):
    """f16 bits of (-1)^sign * 1.frac * 2^e for -14 <= e <= 15, or the subnormal frac*2^-24 for e = -15"""
    if e == -15:
        return (sign << 15) | (frac & 1023)
    return (sign << 15) | ((e + 15) << 10) | (frac & 1023)


def f32_of(sign, e, frac=0):
    return (sign << 31) | ((e + 127) << 23) | (frac & 0x7FFFFF)


def pool(n, seed):
    rnd = random.Random(seed)
    out = []

    def pad(a, b):
        return a + [0] * (K - len(a)), b + [0] * (K - len(b))

    def one():
        t = rnd.randrange(7)
        if t == 0:      # a carry into the accumulator: many equal products against a large C (block width, extra bits)
            e = rnd.randrange(-2, 3)
            a = [f16_of(0, e, rnd.getrandbits(10) & ~rnd.getrandbits(10)) for _ in range(K)]
            b = [f16_of(0, rnd.randrange(-3, 3), rnd.getrandbits(10)) for _ in range(K)]
            c = f32_of(rnd.randrange(2), rnd.randrange(10, 28), rnd.getrandbits(23))
        elif t == 1:    # one big product against small ones: the alignment cut (extra bits)
            big = rnd.randrange(0, 12)
            a, b = [f16_of(0, big, rnd.getrandbits(10))], [f16_of(0, rnd.randrange(0, 3), rnd.getrandbits(10))]
            for _ in range(rnd.randrange(1, K)):
                a.append(f16_of(rnd.randrange(2), rnd.randrange(-14, big - 6), rnd.getrandbits(10)))
                b.append(f16_of(rnd.randrange(2), rnd.randrange(-6, 1), rnd.getrandbits(10)))
            a, b = pad(a, b)
            perm = list(range(K)); rnd.shuffle(perm)
            a, b = [a[i] for i in perm], [b[i] for i in perm]
            c = f32_of(rnd.randrange(2), rnd.randrange(-30, 10), rnd.getrandbits(23)) if rnd.random() < 0.5 else 0
        elif t == 2:    # cancellation: big + (-big) + small (normalisation after the sum, block width)
            g = rnd.randrange(2, 14)
            h = f16_of(0, g, rnd.getrandbits(10))
            a, b = [h, h ^ 0x8000], [f16_of(0, 0), f16_of(0, 0)]
            for _ in range(rnd.randrange(1, 6)):
                a.append(f16_of(rnd.randrange(2), rnd.randrange(-14, 2), rnd.getrandbits(10)))
                b.append(f16_of(rnd.randrange(2), rnd.randrange(-14, 2), rnd.getrandbits(10)))
            a, b = pad(a, b)
            perm = list(range(K)); rnd.shuffle(perm)
            a, b = [a[i] for i in perm], [b[i] for i in perm]
            c = 0
        elif t == 3:    # rounding direction: a sum just past a tie
            a, b = pad([f16_of(0, 0, 0)] * rnd.randrange(1, 5), [f16_of(0, 0, 0)] * 4)
            a[rnd.randrange(K)] = f16_of(0, rnd.randrange(-14, -4), rnd.getrandbits(10))
            b[0] = f16_of(0, 0, 0)
            c = f32_of(rnd.randrange(2), rnd.randrange(-3, 4), rnd.getrandbits(23))
        elif t == 4:    # subnormal f16 inputs
            a = [f16_of(rnd.randrange(2), -15, rnd.getrandbits(10)) if rnd.random() < 0.6 else f16_of(0, rnd.randrange(-2, 9), rnd.getrandbits(10)) for _ in range(K)]
            b = [f16_of(rnd.randrange(2), rnd.randrange(0, 12), rnd.getrandbits(10)) if rnd.random() < 0.7 else f16_of(0, -15, rnd.getrandbits(10)) for _ in range(K)]
            c = 0 if rnd.random() < 0.5 else f32_of(rnd.randrange(2), rnd.randrange(-24, 0), rnd.getrandbits(23))
        elif t == 5:    # subnormal f32 C and results
            a = [f16_of(rnd.randrange(2), -15, rnd.getrandbits(10)) for _ in range(rnd.randrange(0, 3))] + [0] * K
            b = [f16_of(rnd.randrange(2), -15, rnd.getrandbits(10)) for _ in range(K)]
            a, b = a[:K], b[:K]
            c = (rnd.randrange(2) << 31) | rnd.getrandbits(23)          # an f32 subnormal
        else:           # plain random mix of scales
            a = [f16_of(rnd.randrange(2), rnd.randrange(-8, 8), rnd.getrandbits(10)) for _ in range(K)]
            b = [f16_of(rnd.randrange(2), rnd.randrange(-8, 8), rnd.getrandbits(10)) for _ in range(K)]
            c = f32_of(rnd.randrange(2), rnd.randrange(-20, 20), rnd.getrandbits(23))
        return a, b, c

    while len(out) < n:
        out.append(one())
    return out


def select(models, vectors, limit=200, rounds=3):
    """greedy: the vector that splits the most pairs of still-equivalent models, until no vector splits any; then again from the
    start without the vectors already chosen, `rounds` times, so that a pair is told apart by several independent inputs (a card
    that is not exactly in the family is less likely to match a wrong rule by luck). Returns the chosen vectors and the classes of
    models that none of the pool tells apart"""
    outs = [[run(m, a, b, c) for m in models] for a, b, c in vectors]
    chosen = []
    for _ in range(rounds):
        classes = _round(outs, len(models), chosen, limit)
    return [vectors[i] for i in chosen], classes


def _round(outs, n, chosen, limit):
    """one greedy pass; appends to `chosen`, skipping vectors already in it; returns the classes it ends with"""
    classes = [list(range(n))]
    taken = set(chosen)
    start = len(chosen)
    while len(chosen) - start < limit:
        best, best_gain = None, 0
        for vi, row in enumerate(outs):
            if vi in taken:
                continue
            gain = 0
            for cl in classes:
                if len(cl) < 2:
                    continue
                cnt = {}
                for mi in cl:
                    cnt[row[mi]] = cnt.get(row[mi], 0) + 1
                gain += (len(cl) * (len(cl) - 1) - sum(v * (v - 1) for v in cnt.values())) // 2
            if gain > best_gain:
                best, best_gain = vi, gain
        if best is None:
            break
        chosen.append(best)
        taken.add(best)
        nc = []
        for cl in classes:
            g = {}
            for mi in cl:
                g.setdefault(outs[best][mi], []).append(mi)
            nc.extend(g.values())
        classes = nc
    return classes


# ---- files ------------------------------------------------------------------------------------------------------------------

def write_vectors(path, vecs):
    with open(path, "w") as f:
        for a, b, c in vecs:
            f.write(" ".join("%04x" % x for x in a) + " | " + " ".join("%04x" % x for x in b) + " | %08x\n" % c)


def read_vectors(path):
    vecs = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        a, b, c = line.split("|")
        vecs.append(([int(x, 16) for x in a.split()], [int(x, 16) for x in b.split()], int(c.split()[0], 16)))
    return vecs


def read_results(path):
    return [int(l.split()[0], 16) for l in open(path) if l.strip() and not l.startswith("#")]


def survivors(vecs, results, models=FAMILY):
    live = list(models)
    for (a, b, c), want in zip(vecs, results):
        live = [m for m in live if run(m, a, b, c) == want]
    return live


def summarize(live, n):
    common = {k: sorted({str(m[k]) for m in live}) for k in ("chunk", "extra", "rnd", "sub")} if live else {}
    return {"inputs": n, "survivors": [key(m) for m in live], "in_family": bool(live), "values_seen": common}


# ---- cards' recorded vectors (tests/unit/tc*_card_vectors.inc) --------------------------------------------------------------

def f32_to_f16_bits(w):
    """an f32 word holding an exact f16 value -> its f16 bits"""
    s, e, f = (w >> 31) & 1, (w >> 23) & 255, w & 0x7FFFFF
    if e == 0 and f == 0:
        return s << 15
    ex = e - 127
    if ex >= -14:
        return (s << 15) | ((ex + 15) << 10) | (f >> 13)
    return (s << 15) | ((((1 << 23) | f) >> (-14 - ex + 13)) & 1023)      # f16 subnormal


def read_inc(path):
    import re
    vecs, res = [], []
    for line in open(path):
        if not line.startswith("{0, 16,"):
            continue                                   # kind 0 (f16), K 16 only
        if int(line.split(",")[3]) != 0:
            continue                                   # an f16 accumulator: another rule
        w = [int(x[:-1], 16) for x in re.findall(r"0x[0-9a-fA-F]+u", line)]
        if len(w) != 34:
            sys.exit("%s: a line with %d words, not 34" % (path, len(w)))
        vecs.append(([f32_to_f16_bits(x) for x in w[:16]], [f32_to_f16_bits(x) for x in w[16:32]], w[32]))
        res.append(w[33])
    return vecs, res


# ---- tests ------------------------------------------------------------------------------------------------------------------

def selftest():
    fail = 0

    def check(ok, what):
        nonlocal fail
        print(("ok    " if ok else "FAIL  ") + what)
        fail += 0 if ok else 1

    # the arithmetic: exact where it must be
    one = f16_of(0, 0)
    m0 = dict(chunk=16, extra=16, rnd="rn", sub=True)
    check(to_f32_bits(f32_units(f32_of(0, 3, 0x123456), True)) == f32_of(0, 3, 0x123456), "f32 units round-trip")
    check(run(m0, [one] * 16, [one] * 16, 0) == f32_of(0, 4), "16 ones sum to 16")
    check(run(m0, [], [], f32_of(0, 1)) == f32_of(0, 1), "an empty product list returns C")
    # block width: 2^24 + sixteen ones, blocks of 1 lose every one (the result stays a tie-to-even), blocks of 2 and up keep them
    c24 = f32_of(0, 24)
    w1 = run(dict(chunk=1, extra=0, rnd="rn", sub=True), [one] * 16, [one] * 16, c24)
    w2 = run(dict(chunk=2, extra=1, rnd="rn", sub=True), [one] * 16, [one] * 16, c24)
    check(w1 == c24 and w2 == f32_of(0, 24, 8), "block width 1 loses the ones against 2^24, width 2 with one extra bit keeps them")
    # subnormal inputs
    tiny = f16_of(0, -15, 1)                      # 2^-24
    check(run(dict(chunk=16, extra=0, rnd="rn", sub=True), [tiny] + [0] * 15, [one] + [0] * 15, 0) == f32_of(0, -24), "a subnormal f16 input is kept")
    check(run(dict(chunk=16, extra=0, rnd="rn", sub=False), [tiny] + [0] * 15, [one] + [0] * 15, 0) == 0, "and flushed when subnormals are off")
    # rounding direction: 1 + 2^-24 + 2^-25 is past the tie between 1 and 1 + 2^-23: rn goes up, rz stays
    h12, h13 = f16_of(0, -12), f16_of(0, -13)
    rn_ = run(dict(chunk=16, extra=16, rnd="rn", sub=True), [h12, h13] + [0] * 14, [h12] * 2 + [0] * 14, f32_of(0, 0))
    rz_ = run(dict(chunk=16, extra=16, rnd="rz", sub=True), [h12, h13] + [0] * 14, [h12] * 2 + [0] * 14, f32_of(0, 0))
    check(rn_ == f32_of(0, 0, 1) and rz_ == f32_of(0, 0, 0), "rn rounds a sum past the tie up, rz cuts it")
    # the alignment cut: 1 + 2^-24 against 2^0: with no extra bits the small term is cut off, with 1 it is kept (then rz still drops it)
    cut0 = run(dict(chunk=16, extra=0, rnd="rn", sub=True), [h12] + [0] * 15, [h12] + [0] * 15, f32_of(0, 0))
    check(cut0 == f32_of(0, 0), "a term below the alignment grid is cut off")

    # the generator: every pair of rules in a small family the pool can separate is separated by the chosen set, and survivors of
    # a rule's own results contain it
    small = [m for m in FAMILY if m["chunk"] in (1, 4, 16) and m["extra"] in (0, 2, 8)]
    vecs = pool(600, 7)
    chosen, classes = select(small, vecs, 80)
    check(len(chosen) < 80, "the selected set is small (%d inputs)" % len(chosen))
    check(len(classes) >= len(small) * 0.8, "the pool tells at least 80%% of %d rules apart (%d classes)" % (len(small), len(classes)))
    bad = 0
    for m in small:
        res = [run(m, a, b, c) for a, b, c in chosen]
        live = survivors(chosen, res, small)
        if m not in live or any(key(x) != key(m) and not all(run(x, a, b, c) == run(m, a, b, c) for a, b, c in vecs) for x in live):
            bad += 1
    check(bad == 0, "a rule's own results leave it and only rules the pool cannot tell from it")
    # a unit outside the family leaves no survivors
    alien = lambda a, b, c: (c ^ 1)
    res = [alien(a, b, c) for a, b, c in chosen]
    check(not survivors(chosen, res, small), "a unit outside the family leaves no survivor")
    # file round trip
    import os, tempfile
    d = tempfile.mkdtemp()
    p = os.path.join(d, "v.txt")
    write_vectors(p, chosen)
    check(read_vectors(p) == chosen, "vector file round trip")
    return fail


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cmd = sys.argv[1]
    if cmd == "selftest":
        sys.exit(1 if selftest() else 0)
    if cmd == "gen":
        out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "/dev/stdout"
        size = int(sys.argv[sys.argv.index("--size") + 1]) if "--size" in sys.argv else 3000
        chosen, classes = select(FAMILY, pool(size, 1))
        write_vectors(out, chosen)
        sizes = sorted((len(c) for c in classes), reverse=True)
        print("%d inputs; %d rules in %d classes the pool cannot tell apart (largest %d)" % (len(chosen), len(FAMILY), len(classes), sizes[0]), file=sys.stderr)
        return
    if cmd == "infer":
        vecs, res = read_vectors(sys.argv[2]), read_results(sys.argv[3])
        if len(res) != len(vecs):
            sys.exit("%d results for %d inputs" % (len(res), len(vecs)))
        print(json.dumps(summarize(survivors(vecs, res), len(vecs)), indent=1))
        return
    if cmd == "infer-inc":
        vecs, res = read_inc(sys.argv[2])
        print(json.dumps(summarize(survivors(vecs, res), len(vecs)), indent=1))
        return
    sys.exit(__doc__)


if __name__ == "__main__":
    main()
