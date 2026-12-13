#!/usr/bin/env python3
"""Builds amd/src/rdna2_log_data.inc: the RX 6800's v_log_f32 as one smooth function P of the operand's mantissa plus two tables for the results near zero
(docs/numerics/math-functions.md, "AMD"; issue #729).

What the card does (measured, 2026-12-08; the check is test_amd_rdna2_log over all 2^32 operands):
  * An operand 2^k (1 + j / 2^23) gives the float result "k + P(j)" rounded DOWN (toward minus infinity) to the float lattice, for one function P of j:
    a positive result is truncated, a negative one has its magnitude rounded up. P is on the 2^-23 lattice for |k + P| >= 1, which is every k but 0 and -1, so the
    dump of the binade [2, 4) (k = 1) is floor(P 2^23) for all j, and every other binade of |k| >= 1 follows from it (verified on k = 2, 3, 10, 27, -2, -27).
  * For k = 0 (result P, a float of any size) and k = -1 (result P - 1) the float lattice is finer than that where the result is small. For j >= 2^18 (P >= 0.0445)
    the k = 0 results are floor-to-float of the same P (all 2^23 - 2^18 of them), and for j < 31 2^18 (P <= 0.9555) the k = -1 results are of the same P.
    Where the result is near zero the card does something else, with float precision relative to the result (j < 2^18 for k = 0, j >= 31 2^18 for k = -1: 2^18 mantissas
    each): those two ranges are stored as tables of the card's results (second differences of the bit patterns, mostly -1, 0, 1).
  * P is not a closed form either: a cubic per 2^16 mantissas (the least-squares fit to the middle of the interval that the three lattices allow) is inside the interval
    for 98.3 percent of the mantissas, and a list of the others (j, correction) puts it inside. No cubic of fewer segments gets the same.
Input: a directory with the card's results of three binades of operands, 2^23 results each (little-endian uint32), named lg_<first operand, hex>.bin:
  for S in 3f000000 3f800000 40000000: amd_trans_probe LOG dump $S 8388608 > lg_$S.bin
Usage: amd_log_table_fit.py <dir> > amd/src/rdna2_log_data.inc          (needs numpy; about a minute)
Our own code."""
import base64
import sys
import numpy as np

SEG = 16
N = 1 << SEG
M = 1 << 23
S = 88            # the cubic is evaluated in 128-bit integers scaled by 2^S, in units of 2^-36
U = 36
LO = 1 << 18      # k = 0: j below this is the table A; k = -1: j from 31 * LO is the table B


def load(d, first):
    return np.fromfile("%s/lg_%08x.bin" % (d, first), dtype="<u4")


def intervals(d):
    y0 = load(d, 0x3f800000).view("<f4")
    ym = load(d, 0x3f000000).view("<f4")
    t1 = load(d, 0x40000000).astype(np.int64) - 0x3f800000
    inf = np.float32(np.inf)
    j = np.arange(M)
    lo = t1 / 2.0 ** 23
    hi = (t1 + 1) / 2.0 ** 23
    u0 = j >= LO
    lo = np.where(u0, np.maximum(lo, y0.astype(np.float64)), lo)
    hi = np.where(u0, np.minimum(hi, np.nextafter(y0, inf).astype(np.float64)), hi)
    um = j < 31 * LO
    lo = np.where(um, np.maximum(lo, 1 + ym.astype(np.float64)), lo)
    hi = np.where(um, np.minimum(hi, 1 + np.nextafter(ym, inf).astype(np.float64)), hi)
    assert (lo < hi).all(), "the three lattices disagree"
    return lo, hi, y0, ym


def fit(lo, hi):
    c = (lo + hi) / 2
    w = 1 / (hi - lo)
    f = np.arange(N)
    t = f / N
    a = np.stack([np.ones(N), t, t ** 2, t ** 3], 1)
    segs, exc = [], []
    for s in range(M // N):
        sl = slice(s * N, (s + 1) * N)
        co, *_ = np.linalg.lstsq(a * w[sl, None], c[sl] * w[sl], rcond=None)
        base = int(np.floor(co[0] * 2.0 ** U))
        ci = [int(round((co[0] * 2.0 ** U - base) * 2.0 ** S)), int(round(co[1] * 2.0 ** (U + S - SEG))), int(round(co[2] * 2.0 ** (U + S - 2 * SEG))), int(round(co[3] * 2.0 ** (U + S - 3 * SEG)))]
        segs.append((base, ci))
        ff = np.arange(N, dtype=object)
        # the exact integer value the C++ evaluates
        acc = [ci[0] + ci[1] * int(x) + ci[2] * int(x) ** 2 + ci[3] * int(x) ** 3 for x in range(0, N)]
        p = np.array([base + (v >> S) for v in acc], dtype=np.int64)
        pf = p / 2.0 ** U
        bad = np.nonzero((pf <= lo[sl]) | (pf >= hi[sl]))[0]
        for b in bad.tolist():
            j = s * N + b
            if j == 0:
                continue
            want = int(round(c[j] * 2.0 ** U))
            exc.append((j, want - int(p[b])))
    return segs, exc


def zig(v):
    return v << 1 if v >= 0 else ((-v) << 1) - 1


def varint(v, out):
    while v >= 128:
        out.append(128 | (v & 127))
        v >>= 7
    out.append(v)


def encode_exc(exc):
    out, prev = bytearray(), -1
    for j, dlt in exc:
        varint(j - prev - 1, out)
        prev = j
        varint(zig(dlt), out)
    return bytes(out)


def encode_table(bits):
    """Second differences; the ones in -1..1 as base-3 digits, five a byte; the rest (and the first two values) as (index, value) varints."""
    b = [int(v) for v in bits]
    d2 = [b[i + 1] - 2 * b[i] + b[i - 1] for i in range(1, len(b) - 1)]
    dig, other, prev = [], bytearray(), -1
    for i, v in enumerate(d2):
        if -1 <= v <= 1:
            dig.append(v + 1)
        else:
            dig.append(1)
            varint(i - prev - 1, other)
            prev = i
            varint(zig(v), other)
    packed = bytearray()
    for i in range(0, len(dig), 5):
        g = dig[i:i + 5] + [1] * (5 - len(dig[i:i + 5]))
        packed.append(g[0] + 3 * g[1] + 9 * g[2] + 27 * g[3] + 81 * g[4])
    return b[0], b[1], len(d2), bytes(packed), bytes(other)


def main():
    d = sys.argv[1]
    lo, hi, y0, ym = intervals(d)
    segs, exc = fit(lo, hi)
    sys.stderr.write("exceptions %d (%.3f%%)\n" % (len(exc), 100.0 * len(exc) / M))
    print("// Generated by tools/numerics/amd_log_table_fit.py from an RX 6800's results (gfx1030, ROCm 7.2.0); see that file and docs/numerics/math-functions.md.")
    print("// Do not edit. kLogSeg: per 2^16 mantissas the base (units of 2^-36) and the cubic's four 128-bit coefficients (hi, lo words); kLogExc: gaps and corrections, varints;")
    print("// kLogA, kLogB: the results near zero as two start values, the count of second differences, five base-3 digits a byte, and the large second differences as varints.")
    print("inline constexpr uint32_t kLogExcCount = %d;" % len(exc))
    print("inline constexpr Seg kLogSeg[%d] = {" % len(segs))
    for base, ci in segs:
        words = []
        for v in ci:
            u = v & ((1 << 128) - 1)
            words.append("{0x%016xull, 0x%016xull}" % (u >> 64, u & ((1 << 64) - 1)))
        print("    {%d, {%s}}," % (base, ", ".join(words)))
    print("};")

    def blob(name, data):
        b64 = base64.b64encode(data).decode()
        print("inline constexpr char %s[] =" % name)
        for i in range(0, len(b64), 100):
            print('    "%s"' % b64[i:i + 100])
        print(";")
    blob("kLogExc", encode_exc(exc))
    a = y0.view("<u4").astype(np.int64)[:LO]
    b = (ym.view("<u4").astype(np.int64) & 0x7fffffff)[31 * LO:]
    for name, arr in (("A", a), ("B", b)):
        v0, v1, n, packed, other = encode_table(arr)
        print("inline constexpr uint32_t kLog%sFirst = %d, kLog%sSecond = %d, kLog%sCount = %d;" % (name, v0, name, v1, name, n))
        blob("kLog%sDigits" % name, packed)
        blob("kLog%sOther" % name, other)


if __name__ == "__main__":
    main()
