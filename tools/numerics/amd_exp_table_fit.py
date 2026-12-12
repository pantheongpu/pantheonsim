#!/usr/bin/env python3
"""Builds amd/src/rdna2_exp_data.inc: the RX 6800's v_exp_f32 as a cubic per segment plus a list of the places where the card is one unit
away from the cubic (docs/numerics/math-functions.md, "AMD").

What the card does (measured, 2026-12-07; the check is test_amd_rdna2_exp over all 2^32 operands):
  * The result's mantissa is a function G of one 29-bit fixed-point fraction F (the operand's fractional part, truncated to 2^-29), for
    both signs: a positive operand has F = floor(frac(x) 2^29) and the mantissa G(F); a negative operand -a has F_a = floor(frac(a) 2^29)
    and the mantissa G(2^29 - 1 - F_a) (the fraction complemented), with the exponent -(int(a)) - 1; F_a = 0 is the exact power of two.
    (Over 524,288 operands of [-1, -0.5) the mantissa is exactly G of the complement; for x >= 1 the mantissa depends on frac(x) only,
    exactly, in every binade up to 64.)
  * G is sampled by the operands on 14 sets of F, and each set is one table here (the cubic needs a table of consecutive samples):
      D0  every F < 2^24                       (positive operands below 2^-5: one F for 2^(-6 - e) operands of binade e)
      D1  F = 2^29 - 2^24 + m, m < 2^24        (negative operands below 2^-5)
      PA  F = 64 m   NA  F = 2^29 - 1 - 64 m   (operands of magnitude 1 and above: the fraction has 23 bits)
      P5..P1, N5..N1   binade e = -5 .. -1 of the operand (F = 2^(29 + e) + m 2^(e + 6)); the N tables run in the order of F
  Each table is a cubic per 2^18 consecutive samples (the least-squares fit; 0.8 percent of the samples are one unit away from its floor, the
  noise of the card's truncated terms), and the list of those samples, gaps as 7-bit groups, base64. The direction (up when the fraction
  is half or more) is fixed and checked for every entry.

Input: a directory with the card's results over every binade of operands, 2^23 results each (little-endian uint32), named ex_<first operand, hex>.bin:
  for E in 90..127, S in 0 80000000:  amd_trans_probe EXP dump $(printf %08x $((S | E << 23))) 8388608 > ex_<that>.bin
Usage: amd_exp_table_fit.py <dir> > amd/src/rdna2_exp_data.inc          (needs numpy; some minutes and about 2 GB)
Our own code."""
import base64
import sys
import numpy as np

N = 1 << 18
S = 96
M23 = (1 << 23) - 1


def load(d, sign, e):
    return np.fromfile("%s/ex_%08x.bin" % (d, (sign << 31) | ((127 + e) << 23)), dtype="<u4").astype(np.int64) & M23


def small_table(d, sign):
    """F (positive) or F_a (negative) below 2^24, from the binades e <= -6; the result's mantissa."""
    g = np.full(1 << 24, -1, dtype=np.int64)
    for e in range(-6, -38, -1):
        y = load(d, sign, e)
        i = np.arange(1 << 23, dtype=np.int64)
        if e >= -29:
            f = (1 << (29 + e)) + ((i << (29 + e)) >> 23)
        else:
            f = np.zeros(1 << 23, dtype=np.int64)
        old = g[f]
        assert ((old < 0) | (old == y)).all(), "binades disagree on F (e=%d)" % e
        g[f] = y
    return g


def tables(d):
    out = {}
    g0 = small_table(d, 0)
    assert (g0 >= 0).all()
    out["D0"] = g0
    g1 = small_table(d, 1)           # indexed by F_a
    assert (g1 >= 0).all()
    g1[:32] = g1[32]                 # F_a < 32 (operands above -2^-24) is the exact power of two, 1.0 (mantissa 0), never read as G
    out["D1"] = g1[::-1].copy()      # index 2^24 - 1 - F_a
    out["PA"] = load(d, 0, 0)
    out["NA"] = load(d, 1, 0)[::-1].copy()   # NA[m] = G(2^29 - 1 - 64 (2^23 - 1 - m)); index 2^23 - 1 - frac23
    out["NA"][-1] = 2 * out["NA"][-2] - out["NA"][-3]            # frac23 = 0 is the exact power of two, never read as G
    for e in range(-5, 0):
        out["P%d" % -e] = load(d, 0, e)
        out["N%d" % -e] = load(d, 1, e)[::-1].copy()
    return out


def fit_table(y):
    n = len(y)
    segs, exc = [], []
    for s in range(n // N):
        f = np.arange(N)
        ys = y[s * N:(s + 1) * N].astype(np.float64)
        yref = int(ys[0])
        t = f / N
        a = np.stack([np.ones(N), t, t ** 2, t ** 3], 1)
        c, *_ = np.linalg.lstsq(a, ys - yref + 0.5, rcond=None)
        ci = [int(round(float(c[0]) * 2.0 ** S)), int(round(float(c[1]) * 2.0 ** (S - 18))), int(round(float(c[2]) * 2.0 ** (S - 36))), int(round(float(c[3]) * 2.0 ** (S - 54)))]
        segs.append((yref, ci))
        ff = f.astype(np.float64)
        cf = [float(ci[0]) / 2.0 ** S, float(ci[1]) / 2.0 ** (S - 0), float(ci[2]) / 2.0 ** S, float(ci[3]) / 2.0 ** S]
        accf = cf[0] + cf[1] * ff + cf[2] * ff * ff + cf[3] * ff * ff * ff
        want = ys.astype(np.int64) - yref
        fl = np.floor(accf).astype(np.int64)
        frac = accf - fl
        cand = np.nonzero((fl != want) | (frac < 1e-5) | (frac > 1 - 1e-5) | (np.abs(frac - 0.5) < 1e-5))[0]
        for fi in cand.tolist():
            acc = ci[0] + ci[1] * fi + ci[2] * fi * fi + ci[3] * fi * fi * fi
            got = acc >> S
            if got != want[fi]:
                up = (acc >> (S - 1)) & 1
                assert want[fi] == got + (1 if up else -1), "exception of %d units at %d" % (abs(want[fi] - got), s * N + fi)
                exc.append(s * N + fi)
    return segs, exc


def encode_gaps(exc):
    out, prev = bytearray(), -1
    for m in exc:
        g = m - prev - 1
        prev = m
        while g >= 128:
            out.append(128 | (g & 127))
            g >>= 7
        out.append(g)
    return bytes(out)


def main():
    d = sys.argv[1]
    tabs = tables(d)
    print("// Generated by tools/numerics/amd_exp_table_fit.py from an RX 6800's results (gfx1030, ROCm 7.2.0); see that file and docs/numerics/math-functions.md.")
    print("// Do not edit. One block a table: its sample count, the exception count, the segments {y0, c0..c3 as hi, lo words}, the exception positions as gaps.")
    total = 0
    for name in ["D0", "D1", "PA", "NA"] + ["P%d" % k for k in range(5, 0, -1)] + ["N%d" % k for k in range(5, 0, -1)]:
        y = tabs[name]
        segs, exc = fit_table(y)
        sys.stderr.write("%s: %d samples, %d exceptions (%.3f%%)\n" % (name, len(y), len(exc), 100.0 * len(exc) / len(y)))
        total += len(exc)
        print(f"inline constexpr uint32_t kExp{name}Count = {len(exc)};")
        print(f"inline constexpr Seg kExp{name}Seg[{len(segs)}] = {{")
        for yref, ci in segs:
            words = []
            for v in ci:
                u = v & ((1 << 128) - 1)
                words.append(f"{{0x{u >> 64:016x}ull, 0x{u & ((1 << 64) - 1):016x}ull}}")
            print(f"    {{{yref}, {{{', '.join(words)}}}}},")
        print("};")
        b64 = base64.b64encode(encode_gaps(exc)).decode()
        print(f"inline constexpr char kExp{name}Exc[] =")
        for i in range(0, len(b64), 100):
            print(f'    "{b64[i:i + 100]}"')
        print(";")
    sys.stderr.write("total exceptions %d\n" % total)


if __name__ == "__main__":
    main()
