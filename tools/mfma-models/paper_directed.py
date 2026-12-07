#!/usr/bin/env python3
"""The directed test vectors of Khattak and Mikaitis, "Accurate Models of AMD Matrix Cores" (arXiv 2609.14845, CC BY 4.0), section 4,
as the file amd/tests/data/mfma_models/paper_directed.txt: (input, expected d) pairs the paper's authors say they ran on cards
(MI100, MI210, MI250, MI300A, MI300X). The expected d is the paper's own number, written here as an exact fraction; nothing in this
file calls the models of amd/src/mfma_models.hpp or of model_ref.py. Where the paper says "p1, ..., pK" without saying which
operands make the products, the products are split into the fewest operand pairs the format holds, and the split is checked to
add up to the paper's sum exactly. Where a vector cannot be built in the format the paper names (2^35 in binary16), the file says so
and uses a wider one.

  paper_directed.py <file>      write the vectors
A line: section | model A-format B-format K | A codes | B codes | C bits | D bits | status | what it is
status "ok": the model of this repository is held to the vector. "known-diff <why>": it is known to differ; the expectation stays the
paper's, and the test fails if the model ever starts to agree (so the entry is looked at again).
Standard library only.
"""
import struct
import sys
from fractions import Fraction as F

import model_ref as mr   # (only decode(): the code -> value table of each format)

U = F(1, 2 ** 24)
INF = float("inf")
NAN = float("nan")


def P2(n):
    return F(2) ** n


# ---- formats ---------------------------------------------------------------------------------------------------------------
SIGBITS = {"h": 11, "b": 8, "F": 11, "e": 4, "g": 3}
WIDTH = {"h": 4, "b": 4, "F": 5, "e": 2, "g": 2, "f": 8}


def f32_exact(x):
    """Fraction -> float32 bits, only if exact."""
    f = float(x)
    if F(f) != x:
        return None
    try:
        u = struct.unpack("<I", struct.pack("<f", f))[0]
    except OverflowError:
        return None
    return u if F(struct.unpack("<f", struct.pack("<I", u))[0]) == x else None


_TABLES = {}


def table(fmt):
    """value -> code for the formats with few codes."""
    if fmt not in _TABLES:
        t = {}
        for c in range(1 << (16 if fmt in "hb" else 8)):
            v = mr.decode(fmt, c)
            if v == v and abs(v) != INF:
                t.setdefault(F(v), c)
        _TABLES[fmt] = t
    return _TABLES[fmt]


def encode(fmt, x):
    """The code of the value x (Fraction, or +-inf / nan) in the format, or None if x is not one of its values."""
    if isinstance(x, float):
        if x != x:
            return {"h": 0x7e00, "b": 0x7fc0, "F": 0x7fc00000 >> 13, "f": 0x7fc00000}.get(fmt)
        neg = x < 0
        if fmt == "h":
            return 0xfc00 if neg else 0x7c00
        if fmt == "b":
            return 0xff80 if neg else 0x7f80
        if fmt == "F":
            return (0x7f800000 | (0x80000000 if neg else 0)) >> 13
        if fmt == "f":
            return 0xff800000 if neg else 0x7f800000
        return None
    if fmt in "hb" or fmt in "eg":
        if x == 0:
            return 0
        return table(fmt).get(x)
    u = f32_exact(x)
    if u is None:
        return None
    if fmt == "f":
        return u
    if u & 0x1fff:
        return None
    return (u >> 31) << 18 | ((u >> 23) & 255) << 10 | ((u >> 13) & 1023)   # xf32: 1 + 8 + 10 bits


EMIN = {"h": -14, "b": -126, "F": -126, "f": -126, "e": -7, "g": -15}   # the smallest normal exponent of each format


def normal(fmt, x):
    return x == 0 or abs(x) >= P2(EMIN[fmt])


def split(fmt_a, fmt_b, v):
    """One pair (a, b) of values of the two formats with a * b == v, preferring operands that are normal numbers (the models of CDNA2
    flush a subnormal input, and the others keep a subnormal product's significand short) and b a power of two near 1; None if there is none."""
    cands = [P2(k) for k in sorted(range(-140, 141), key=lambda k: (abs(k), k))]
    for want_normal in (True, False):
        for b in cands:
            a = v / b
            if encode(fmt_a, a) is not None and encode(fmt_b, b) is not None and (not want_normal or (normal(fmt_a, a) and normal(fmt_b, b))):
                return a, b
    return None


def products(fmt_a, fmt_b, v):
    """v as a sum of products of the fewest operand pairs: [(a, b)]."""
    if v == 0:
        return [(F(0), F(1))]
    one = split(fmt_a, fmt_b, v)
    if one:
        return [one]
    s = -1 if v < 0 else 1
    m = abs(v)
    e = m.numerator.bit_length() - m.denominator.bit_length()
    top = None
    # the leading SIGBITS bits as one product, the rest as the next ones
    n = min(SIGBITS.get(fmt_a, 11), SIGBITS.get(fmt_b, 11))
    for lead in range(n, 0, -1):
        # keep `lead` significant bits starting at the leading one
        ex = m.numerator.bit_length() - m.denominator.bit_length()
        if m < P2(ex):
            ex -= 1
        unit = P2(ex - lead + 1)
        head = (m // unit) * unit
        if head and split(fmt_a, fmt_b, s * head):
            return [split(fmt_a, fmt_b, s * head)] + (products(fmt_a, fmt_b, s * (m - head)) if m - head else [])
    raise ValueError("cannot split %s" % v)


# ---- the cases -------------------------------------------------------------------------------------------------------------
CASES = []
# id -> why the model of this repository differs from the paper's vector (found by running the vectors; the expectation is never changed)
KNOWN = {
    "g2-pair-j3": "the paper gives group size 2 for bf16 without _1k, the MATLAB code (and so this model) 4: an upstream discrepancy, kept as the code has it",
    "g2-pair-j4": "the paper gives group size 2 for bf16 without _1k, the MATLAB code (and so this model) 4: an upstream discrepancy, kept as the code has it",
    "expfloor--i23": "the 25th fractional bit of the second product: the model cuts each product at 24 fractional bits (toward zero), the paper's d needs the bit kept",
}


class Case:
    def __init__(self, section, model, ta, tb, k, prods, c, d, what, cid, note=""):
        self.section, self.model, self.ta, self.tb, self.k = section, model, ta, tb, k
        self.prods, self.c, self.d, self.what, self.cid = prods, c, d, what, cid


def add(section, cid, model, ta, k, prods, c, d, what, tb=None, ab=None):
    """prods: {index: value} (a sum of products at that index, split into pairs at the following indices if need be) or, with ab,
    the explicit pairs {index: (a, b)}."""
    tb = tb or ta
    av, bv = [F(0)] * k, [F(0)] * k
    taken = set((prods or {}).keys()) | set((ab or {}).keys())
    for i, v in sorted((prods or {}).items()):
        ps = products(ta, tb, F(v))
        assert sum(a * b for a, b in ps) == F(v), cid
        av[i], bv[i] = ps[0]
        for a, b in ps[1:]:   # the rest of a split value goes to the first free places
            j = min(x for x in range(k) if x not in taken)
            taken.add(j)
            av[j], bv[j] = a, b
            assert ta == "h" or ta == "b" or ta == "F", (cid, "a split value in a format where the position matters")
    for i, (a, b) in (ab or {}).items():
        av[i], bv[i] = (a if isinstance(a, float) else F(a)), (b if isinstance(b, float) else F(b))
    CASES.append(Case(section, model, ta, tb, k, (av, bv), c, d, what, cid))
    return CASES[-1]


def hexs(fmt, v):
    code = encode(fmt, v)
    assert code is not None, (fmt, v)
    return "%0*x" % (WIDTH[fmt], code)


def dbits(d):
    if isinstance(d, float):
        if d != d:
            return 0xffc00000   # the paper: "-NaN"
        return 0xff800000 if d < 0 else 0x7f800000
    u = f32_exact(F(d))
    assert u is not None, d
    return u


def cbits(c):
    return dbits(c) if not isinstance(c, float) or c == c else 0xffc00000


def line(cs):
    av, bv = cs.prods
    fa = "f" if cs.ta == "f" else cs.ta
    return "%s | %s %s %s %d | %s | %s | %08x | %08x | %s | %s" % (
        cs.section + " " + cs.cid, cs.model, cs.ta, cs.tb, cs.k,
        " ".join(hexs(cs.ta, x) for x in av), " ".join(hexs(cs.tb, x) for x in bv), cbits(cs.c), dbits(cs.d),
        ("known-diff " + KNOWN[cs.cid]) if cs.cid in KNOWN else "ok", cs.what)


def sgn(s, v):
    return s * v


def build():
    one = F(1)
    # ---------------------------------------------------------------------------------------------------------------- CDNA1 -----
    S = "4.1.2"
    for s in (1, -1):
        add(S, "sub-in%+d" % s, "cdna1", "h", 16, None, F(0), s * P2(-48), "subnormal inputs: a1 = 2^-24, b1 = +-2^-24, d = +-2^-48",
            ab={0: (P2(-24), s * P2(-24))})
    for e in (-130, -149):
        for s in (1, -1):
            add(S, "sub-out%d%+d" % (e, s), "cdna1", "h", 16, {}, s * P2(e), s * P2(e), "subnormal output: d = c for c = +-2^%d, products zero" % e)
    for s in (1, -1):
        for c, d, w in ((P2(-24), 1, "2^-24"), (P2(-23) + P2(-24), 1 + P2(-22), "2^-23 + 2^-24")):
            add(S, "rne%+d-%s" % (s, w[:5]), "cdna1", "h", 16, {0: s * one}, s * c, s * d, "RNE: p1 = +-1, c = +-(%s), d = +-(%s)" % (w, "1" if d == 1 else "1 + 2^-22"))
    # NFMA = 4: c = 1 and p1 = 2^-23 + 2^-24 permuted, pj = 2^-23 + 2^-24
    T = P2(-23) + P2(-24)
    for j in (2, 3, 4, 5, 8, 16):
        d = 1 + P2(-22) + P2(-23) if j <= 4 else 1 + P2(-21)
        add(S, "nfma4-j%d" % j, "cdna1", "h", 16, {0: T, j - 1: T}, one, d, "NFMA = 4: c = 1, p1 = pj = 2^-23 + 2^-24, j = %d: d = %s" % (j, "1 + 2^-22 + 2^-23" if j <= 4 else "1 + 2^-21"))
    for j in (4, 5):
        d = 1 + P2(-22) + P2(-23) if j <= 4 else 1 + P2(-21)
        add(S, "nfma4-swap-j%d" % j, "cdna1", "h", 16, {0: one, j - 1: T}, T, d, "NFMA = 4: c = 2^-23 + 2^-24, p1 = 1, pj = 2^-23 + 2^-24, j = %d" % j)
    for n in (0, 12, 23):
        add(S, "kulisch-%d" % n, "cdna1", "h", 16, {0: P2(-24), 1: P2(-25 - n)}, one, 1 + P2(-23), "neab = infinity: c = 1, p1 = 2^-24, p2 = 2^-%d: d = 1 + 2^-23" % (25 + n))
        add(S, "kulisch2-%d" % n, "cdna1", "h", 16, {0: T, 1: -P2(-25 - n)}, one, 1 + P2(-23), "neab = infinity: c = 1, p1 = 2^-23 + 2^-24, p2 = -2^-%d: d = 1 + 2^-23" % (25 + n))
    add(S, "inf-nan", "cdna1", "h", 16, None, F(0), NAN, "a1 = -a2 = Inf, b1 = b2 = 1: -NaN", ab={0: (INF, 1), 1: (-INF, 1)})
    add(S, "inf+", "cdna1", "h", 16, None, F(0), INF, "a1 = Inf, b1 = 1: +Inf", ab={0: (INF, 1)})
    add(S, "inf-", "cdna1", "h", 16, None, F(0), -INF, "a1 = -Inf, b1 = 1: -Inf", ab={0: (-INF, 1)})

    S = "4.1.3"
    for j in (2, 3):
        d = 1 + P2(-22) + P2(-23) if j <= 2 else 1 + P2(-21)
        add(S, "nfma2-j%d" % j, "cdna1", "b", 8, {0: T, j - 1: T}, one, d, "NFMA = 2: c = 1, p1 = pj = 2^-23 + 2^-24, j = %d" % j)
    for s in (1, -1):
        add(S, "full-prod-a%+d" % s, "cdna1", "b", 8, {0: s * (P2(-149) + P2(-150)), 1: s * P2(-149)}, F(0), s * P2(-148),
            "products in full precision: p1 = +-(2^-149 + 2^-150), p2 = +-2^-149: d = +-2^-148")
        add(S, "full-prod-b%+d" % s, "cdna1", "b", 8, {0: s * (P2(-148) + P2(-150)), 1: s * P2(-149)}, F(0), s * P2(-147),
            "products in full precision: p1 = +-(2^-148 + 2^-150), p2 = +-2^-149: d = +-2^-147")
        for n in (0, 100, 241):
            add(S, "kulisch%+d-%d" % (s, n), "cdna1", "b", 8, {0: s * T, 1: -s * P2(-25 - n)}, s * one, s * (1 + P2(-23)),
                "c = +-1, p1 = +-(2^-23 + 2^-24), p2 = -+2^-%d: d = +-(1 + 2^-23)" % (25 + n))
        tail = sum(P2(-l) for l in range(151, 157))
        add(S, "tiny%+d" % s, "cdna1", "b", 8, {0: s * tail, 1: s * P2(-156)}, s * P2(-149), s * P2(-148),
            "c = +-2^-149, p1 = +-(2^-151 + ... + 2^-156), p2 = +-2^-156: d = +-2^-148 (products below 2^-149 take part)")
    add(S, "no-overflow", "cdna1", "b", 8, None, F(0), F(0), "p1 = 2^129, p2 = -2^129 (a1 = a2 = 2^65, b1 = -b2 = 2^64): d = 0, no overflow in products",
        ab={0: (P2(65), P2(64)), 1: (P2(65), -P2(64))})

    # ---------------------------------------------------------------------------------------------------------------- CDNA2 -----
    S = "4.2.1"
    add(S, "sub-in", "cdna2", "h", 16, None, F(0), F(0), "c = 0, a1 = 2^-24, b1 = 1: d = 0 (subnormal input flushed)", ab={0: (P2(-24), 1)})
    add(S, "sub-c", "cdna2", "h", 16, {}, P2(-130), F(0), "products zero, c = 2^-130 < 2^-126: d = 0")
    for s in (1, -1):
        for c, d, w in ((P2(-24), 1, "2^-24"), (P2(-23) + P2(-24), 1 + P2(-22), "2^-23 + 2^-24")):
            add(S, "rne%+d-%s" % (s, w[:5]), "cdna2", "h", 16, {0: s * one}, s * c, s * d, "RNE: p1 = +-1, c = +-(%s)" % w)
    for j in (2, 3, 4, 5, 8, 16):
        d = 1 + P2(-22) + P2(-23) if j < 5 else 1 + P2(-21)
        add(S, "pair-j%d" % j, "cdna2", "h", 16, {0: T, j - 1: T}, one, d, "c = 1, p1 = pj = 2^-23 + 2^-24, j = %d: fl(c + fl(p1 + pj)) for j < 5" % j)
    for first in (0, 1):
        add(S, "tree-p%d" % (first + 1), "cdna2", "h", 16, {first: one, 2: T, 3: T}, F(0), 1 + P2(-22) + P2(-23),
            "p%d = 1, p3 = p4 = 2^-23 + 2^-24, c = 0: fl(pj + fl(p3 + p4)): d = 1 + 2^-22 + 2^-23" % (first + 1))
    add(S, "tree-4", "cdna2", "h", 16, {0: one, 1: T, 2: one, 3: T}, F(0), 2 + P2(-21), "p1 = p3 = 1, p2 = p4 = 2^-23 + 2^-24: fl(p1 + p2) + fl(p3 + p4) = 2 + 2^-21")
    add(S, "tree-4c", "cdna2", "h", 16, {0: one, 1: T, 2: one, 3: T}, P2(-23) + P2(-25), 2 + P2(-21) + P2(-22),
        "same with c = 2^-23 + 2^-25: fl(c + fl(fl(p1 + p2) + fl(p3 + p4))) = 2 + 2^-21 + 2^-22")
    add(S, "inf-nan", "cdna2", "h", 16, None, F(0), NAN, "a1 = a2 = 1, b1 = -b2 = Inf: -NaN", ab={0: (1, INF), 1: (1, -INF)})

    S = "4.2.2"
    add(S, "overflow-nan", "cdna2", "b", 16, None, F(0), NAN, "p1 = 2^128, p2 = -2^128 (a1 = a2 = 2^64, b1 = -b2 = 2^64): -NaN, products go to fp32 first",
        ab={0: (P2(64), P2(64)), 1: (P2(64), -P2(64))})
    add(S, "flush", "cdna2", "b", 16, None, F(0), F(0), "a1 = b2 = 2^-64, a2 = b1 = 2^-63: p1 = p2 = 2^-127, subnormal, flushed: d = 0",
        ab={0: (P2(-64), P2(-63)), 1: (P2(-63), P2(-64))})
    for j in (4, 5):
        d = 1 + P2(-22) + P2(-23) if j < 5 else 1 + P2(-21)
        add(S, "1k-pair-j%d" % j, "cdna2", "b", 16, {0: T, j - 1: T}, one, d, "bf16_1k (group of 4): c = 1, p1 = pj = 2^-23 + 2^-24, j = %d" % j)
    add(S, "1k-tree-4c", "cdna2", "b", 16, {0: one, 1: T, 2: one, 3: T}, P2(-23) + P2(-25), 2 + P2(-21) + P2(-22), "bf16_1k: fl(c + fl(fl(p1 + p2) + fl(p3 + p4)))")
    # the paper says group size 2 without _1k (16x16x8: K = 8); the MATLAB code of the same authors uses 4 (docs/matrix-numerics.md)
    for j in (3, 4):
        add(S, "g2-pair-j%d" % j, "cdna2", "b", 8, {0: T, j - 1: T}, one, 1 + P2(-21),
            "bf16 without _1k (group of 2; the paper gives the rule, not a number): c = 1, p1 = pj = 2^-23 + 2^-24, j = %d: fl(fl(c + p1) + pj) = 1 + 2^-21" % j)

    # ---------------------------------------------------------------------------------------------------------------- CDNA3 -----
    S = "4.3.1"
    for s in (1, -1):
        for cc, p1, p2, w in ((one, U, U, "c = 1, p1 = p2 = 2^-24"), (U, one, U, "c = 2^-24, p1 = 1, p2 = 2^-24"), (U, U, one, "c = 2^-24, p1 = 2^-24, p2 = 1")):
            add(S, "neab-%s%+d" % (("c1" if cc == one else "c2" if p1 == one else "c3"), s), "cdna3", "h", 16, {0: s * p1, 1: s * p2}, s * cc, s * (1 + P2(-23)),
                "an extra alignment bit: %s, signs +-: d = +-(1 + 2^-23)" % w)
    for j in (2, 8):
        add(S, "nfma8-j%d" % j, "cdna3", "h", 16, {0: U, j - 1: U}, one, 1 + P2(-23), "NFMA = 8: c = 1, p1 = pj = 2^-24, j = %d: d = 1 + 2^-23" % j)
    V3 = P2(-24) + P2(-25)
    import itertools
    for s in (1, -1):
        for perm in itertools.permutations([one, F(0), V3]):
            idx = "".join({1: "a", 0: "z", V3: "t"}[x] for x in perm)
            add(S, "nointerleave%+d-%s" % (s, idx), "cdna3", "h", 16, {i: s * x for i, x in enumerate(perm) if x}, F(0), s * one,
                "no interleaving: p1, p2, p3 = a permutation of 1, 0, 2^-24 + 2^-25 (%s), sign %+d: d = +-1" % (idx, s))
    for s in (1, -1):
        for j in range(1, 11):
            add(S, "neab1%+d-j%d" % (s, j), "cdna3", "h", 16, {0: s * one, 1: s * (U + P2(-24 - j))}, F(0), s * one, "neab = 1: p1 = +-1, p2 = +-(2^-24 + 2^-%d): d = +-1" % (24 + j))
    add(S, "denorm-prod", "cdna3", "h", 16, None, F(0), F(9, 4) + P2(-22), "products kept denormalised: a1 = b1 = 1.5 (p1 = 2.25), p2 = 2^-23, p3 = p4 = 2^-24: d = 2.25 + 2^-22",
        ab={0: (F(3, 2), F(3, 2)), 1: (P2(-23), 1), 2: (U, 1), 3: (U, 1)})
    add(S, "denorm-prod2", "cdna3", "h", 16, None, F(0), F(9, 4), "a1 = 2.25, b1 = 1 (same p1, a different exponent): d = 2.25",
        ab={0: (F(9, 4), 1), 1: (P2(-23), 1), 2: (U, 1), 3: (U, 1)})
    add(S, "late-c", "cdna3", "h", 16, {0: P2(-25), 1: P2(-25), 2: U}, one, 1 + P2(-23), "c is added after the products: c = 1, p1 = p2 = 2^-25, p3 = 2^-24: d = 1 + 2^-23")
    for s in (1, -1):
        for j in range(1, 11):
            add(S, "c-shift%+d-j%d" % (s, j), "cdna3", "h", 16, {0: s * one}, s * (U + P2(-24 - j)), one if s > 0 else -(1 + P2(-23)),
                "c shifted: p1 = +-1, c = +-(2^-24 + 2^-%d): d = 1 (+), -(1 + 2^-23) (-): RD to 24 fractional bits" % (24 + j))
    add(S, "c-shift-sum", "cdna3", "h", 16, {0: one, 1: U}, U, 1 + P2(-23), "p1 = 1, p2 = 2^-24, c = 2^-24: d = 1 + 2^-23 (the product sum is not rounded first)")
    for s in (1, -1):
        for j in range(1, 11):
            d = (1 + P2(-23) if j < 8 else one) if s > 0 else -(1 + P2(-23))
            add(S, "psum-shift%+d-j%d" % (s, j), "cdna3", "h", 16, {0: s * (U + P2(-24 - j))}, s * one, d,
                "products shifted against c: c = +-1, p1 = +-(2^-24 + 2^-%d): d = 1 + 2^-23 (j < 8), 1 (j >= 8) positive; -(1 + 2^-23) negative" % (24 + j))
    for j in range(0, 11):
        v = -(U + sum(P2(-l) for l in range(26, 31 + j)))
        add(S, "rd32-j%d" % j, "cdna3", "h", 16, {0: v}, one, 1 - P2(-24) if j <= 2 else 1 - P2(-23),
            "c = 1, p1 + ... = -(2^-24 + sum 2^-l, l = 26..%d), j = %d: d = 1 - 2^-24 (j <= 2), 1 - 2^-23" % (30 + j, j))
    v = -(U + sum(P2(-l) for l in range(26, 32))) + P2(-33)
    add(S, "rd32-bit32", "cdna3", "h", 16, {0: v}, one, 1 - P2(-24), "c = 1, p1 + ... = -(2^-24 + sum 2^-l, l = 26..31) + 2^-33: d = 1 - 2^-24")
    for j in range(24, 33):
        add(S, "rd2-1-j%d" % j, "cdna3", "h", 16, {0: P2(-22), 1: P2(-23) + P2(-j)}, 2 - P2(-22), 2 + P2(-22) if j <= 30 else F(2),
            "second RD: c = 2 - 2^-22, p1 = 2^-22, p2 = 2^-23 + 2^-%d: d = 2 + 2^-22 (j <= 30), 2 (j > 30)" % j)
    for j in range(28, 33):
        add(S, "rd2-2-j%d" % j, "cdna3", "h", 16, {0: -P2(-21), 1: -P2(-22), 2: -sum(P2(-l) for l in range(24, j + 1))}, -2 + P2(-21),
            -2 - P2(-22) if j <= 30 else -2 - P2(-21),
            "second RD: c = -2 + 2^-21, p1 = -2^-21, p2 = -2^-22, p3 = -sum 2^-l, l = 24..%d: d = -2 - 2^-22 (j <= 30), -2 - 2^-21" % j)
    for j in (31, 32):
        add(S, "rd2-3-j%d" % j, "cdna3", "h", 16, {0: U, 1: P2(-j)}, one, 1 + P2(-23) if j == 31 else one, "c = 1, p1 = 2^-24, p2 = 2^-%d: d = 1 + 2^-23 (j = 31), 1 (j = 32)" % j)
    add(S, "norm-rd", "cdna3", "h", 16, {0: -(U + sum(P2(-l) for l in range(26, 33)))}, one, 1 - P2(-24),
        "normalise before RD: c = 1, p1 + ... = -(2^-24 + sum 2^-l, l = 26..32): d = 1 - 2^-24, not 1 - 2^-23")
    for fmt in ("b", "F"):
        add(S, "cancel-" + fmt, "cdna3", fmt, 16 if fmt == "b" else 8, {0: P2(35), 1: -P2(35)}, P2(10), F(0),
            "cancellation: c = 2^10, p1 = -p2 = 2^35: d = 0 (the paper puts this under binary16, where 2^35 cannot be a product, 65504^2 < 2^32; built in %s)" % ("bfloat16" if fmt == "b" else "xf32"))

    S = "4.3.2"
    for s in (1, -1):
        add(S, "overflow%+d" % s, "cdna3", "b", 16, None, F(0), s * INF, "abs(p1) >= 2^128: +-Inf (a1 = +-2^64, b1 = 2^64)", ab={0: (s * P2(64), P2(64))})
    add(S, "overflow-nan", "cdna3", "b", 16, None, F(0), NAN, "a1 = a2 = 1.5 x 2^64, b1 = -b2 = 1.5 x 2^63: p = +-2.25 x 2^127, overflow by magnitude: -NaN",
        ab={0: (F(3, 2) * P2(64), F(3, 2) * P2(63)), 1: (F(3, 2) * P2(64), -F(3, 2) * P2(63))})
    for i in range(24):
        add(S, "expfloor+-i%d" % i, "cdna3", "b", 16, {0: P2(-150), 1: P2(-152 - i)}, F(0), P2(-149) if i < 6 else F(0),
            "exponent floor, c = 0: p1 = 2^-150, p2 = 2^-%d: d = 2^-149 (i < 6), 0" % (152 + i))
        add(S, "expfloor--i%d" % i, "cdna3", "b", 16, {0: -P2(-150), 1: -P2(-152 - i)}, F(0), -P2(-149),
            "exponent floor, c = 0: p1 = -2^-150, p2 = -2^-%d: d = -2^-149 for every i" % (152 + i))
    for j in range(0, 11):
        add(S, "subc-j%d" % j, "cdna3", "b", 16, {0: P2(-140) + P2(-150), 1: P2(-154 - j)}, P2(-127) - P2(-140), P2(-127) + P2(-149) if j <= 3 else P2(-127),
            "subnormal c = 2^-127 - 2^-140, p1 + ... = 2^-140 + 2^-150 + 2^-%d: d = 2^-127 + 2^-149 (j <= 3), 2^-127" % (154 + j))

    S = "4.3.3"
    for s in (1, -1):
        add(S, "trunc10%+d" % s, "cdna3", "f", 8, None, F(0), s * (1 + P2(-10)),
            "xf32 cuts to 10 bits: a1 = 1 + 2^-10 + 2^-11 (a binary32), b1 = +-1: d = +-(1 + 2^-10), not +-(1 + 2^-9). Instruction path only",
            ab={0: (1 + P2(-10) + P2(-11), s)}, tb="f")
        add(S, "trunc10-cut%+d" % s, "cdna3", "F", 8, None, F(0), s * (1 + P2(-10)), "the same after the cut: a1 = 1 + 2^-10, b1 = +-1 (function path)", ab={0: (1 + P2(-10), s)})
    for i in (0, 6):
        add(S, "c0exp-i%d" % i, "cdna3", "F", 8, {0: P2(-150), 1: P2(-152 - i)}, F(0), P2(-149) if i < 6 else F(0),
            "c = 0 has the exponent -126 here too (the paper repeats the test of 4.3.2, gives no numbers): p1 = 2^-150, p2 = 2^-%d" % (152 + i))

    S = "4.3.4"
    for fmt in ("g",):
        for s in (1, -1):
            for perm in itertools.permutations([one, F(0), V3]):
                idx = "".join({1: "a", 0: "z", V3: "t"}[x] for x in perm)
                zero_mid = perm[1] == 0
                d = s * one if zero_mid else (one if s > 0 else -(1 + P2(-23)))
                add(S, "oddeven%+d-%s" % (s, idx), "cdna3", fmt, 32, {i: s * x for i, x in enumerate(perm) if x}, F(0), d,
                    "even and odd products apart: p1, p2, p3 = a permutation of 1, 0, 2^-24 + 2^-25 (%s), sign %+d: d = +-1 when p2 = 0, else 1 (+), -(1 + 2^-23) (-)" % (idx, s))
        for s in (1, -1):
            for i in (1, 2, 5):
                d = (one if s > 0 else -(1 + P2(-23))) if i == 1 else s * one
                add(S, "c-beyond%+d-i%d" % (s, i), "cdna3", fmt, 32, {0: s * one, 1: s * U}, s * P2(-24 - i), d,
                    "c shifted out: p1 = +-1, p2 = +-2^-24 (sign read as the same), c = +-2^-%d: d = 1 / -(1 + 2^-23) for i = 1, +-1 for i > 1" % (24 + i))
            for i in (0, 3, 8):
                add(S, "c-partly%+d-i%d" % (s, i), "cdna3", fmt, 32, {0: s * one}, s * (U + P2(-25 - i)), one if s > 0 else -(1 + P2(-23)),
                    "part of c inside: p1 = +-1, c = +-(2^-24 + 2^-%d): d = 1 (+), -(1 + 2^-23) (-)" % (25 + i))
            for perm in ((one, P2(-25)), (P2(-25), one)):
                add(S, "pairs%+d-%s" % (s, "a" if perm[0] == one else "b"), "cdna3", fmt, 32, {0: s * perm[0], 1: s * perm[1]}, s * (U + P2(-25)),
                    one if s > 0 else -(1 + P2(-22)), "odd and even sums first: c = +-(2^-24 + 2^-25), p1, p2 = +-1, +-2^-25 (%s): d = 1 (+), -(1 + 2^-22) (-)" % ("1 first" if perm[0] == one else "2^-25 first"))
    for fmt in ("e", "g"):
        add(S, "maxexp-" + fmt, "cdna3", fmt, 32, None, P2(-20), one, "max exponent although a half-sum is zero: c = 2^-20, a1 = b1 = 2^0, a2 = -a4 = 2^5, b2 = b4 = 1: d = 1, not 1 + 2^-20",
            ab={0: (1, 1), 1: (P2(5), 1), 3: (-P2(5), 1)})


def main():
    out = sys.argv[1]
    build()
    seen = set()
    with open(out, "w") as f:
        f.write("# The directed vectors of Khattak and Mikaitis, \"Accurate Models of AMD Matrix Cores\" (arXiv 2609.14845, CC BY 4.0), section 4: inputs the authors\n"
                "# ran on MI100, MI210, MI250, MI300A and MI300X, and the d they report (the values are theirs; see NOTICE). Written by tools/mfma-models/paper_directed.py.\n"
                "# section id | model A-format B-format K | A codes | B codes | C bits | D bits (\"-NaN\" is ffc00000; any NaN matches) | status | what\n"
                "# A format f: raw binary32 bits (xf32 only; the cut to 10 bits is the instruction's, so this vector runs on the instruction path only).\n")
        for cs in CASES:
            assert cs.section + cs.cid not in seen, cs.cid
            seen.add(cs.section + cs.cid)
            f.write(line(cs) + "\n")
    print(len(CASES), "vectors")


if __name__ == "__main__":
    main()
