#!/usr/bin/env python3
"""FP8 dot-product models of Khattak and Mikaitis (arXiv 2512.07004), ported to exact integer arithmetic, next to the simulator's rules.

Our own port, not a copy: the MATLAB source (github.com/north-numerical-computing/MATLAB-tensor-core, BSD-2-Clause, Copyright (c) 2025
Faizan A. Khattak and Mantas Mikaitis; models/B200TC.m, H100TC.m, AdaTC.m, models/tools/GEMM.m, models/tools/Generic_BFMA_TC.m at commit
79143bd29a4a71dc7c2ed47741b63572498b17f6) was read and re-expressed here; no MATLAB code is run or included.

  khattak_fp8_model.py <file from khattak_convert.py> <e4m3|e5m2> <b200|b200_late|h100|ada|via_f16> [--n 5000] [--zero-c] [--show 5]
  khattak_fp8_model.py --check <repository root>      # the 24-vector samples in nvidia/tests/data/tcpapers: exit 1 on any change

Models (for a 32-term vector and the file's accumulator c):
  b200     B200TC.m / RTXPRO6000TC.m, FP8 branch: fma = 32 (ONE block of 32 products and c), neab = 2 (the products' significands keep
           23 + 2 = 25 fraction bits below the block's largest exponent), final rounding rz, f32 output (the model forces outformat to
           fp32 even for an f16 accumulator: `outformat='fp32'` precedes the `ismember(outformat, {'fp16',...})` test), exponent floor -133.
  h100     H100TC.m / H200TC.m: fma = 32, neab = -10 (13 fraction bits, also the result's), rz.   (--zero-c: the wgmma files)
  ada      AdaTC.m / L40STC.m: fma = 16 (two blocks, the first's result is the second's c), neab = -10 (13), rz.
  b200_late  ONE block of 32 products (not interleaved), terms cut 25 bits below the largest, the sum cut to 23 fraction bits, then c added
           on its own by an f32 addition (round to nearest even): the `b200_mma_sync` preset of mmaemu 0.1.0 (github.com/astding/mmaemu,
           Apache-2.0), written again here from its source. f32-accumulator files only.
  via_f16  the simulator's rule for sm_90 / sm_100 mma.sync FP8 (numerics.tensor_sum_fp8: via_f16; include/vgpu/exec/tc_ampere.hpp
           chunk_finite_wide with the Hopper numbers, interpreter.cpp for the K split): f16 operands, two HMMA of 16 products (k = 0 1 4 5 ..
           then 2 3 6 7 ..; the second starts from the first's result), terms cut at 2^(top - 26), result cut toward zero to an f32 (or
           rounded to nearest even to an f16); then c added on its own (f32 FADD, f16 HADD2), round to nearest even.

Note on `b200`: paper section 4.1.7 and Table 3 give those numbers, 25 fraction bits and
N_FMA = 32, for tcgen05.mma kind::f8f6f4 (UTCQMMA) and, as RTX PRO 6000's, for QMMA -- not for B200's mma.sync, which the same section
says is HMMA on f16 with an interleaved pattern. B200TC.m up to 2025-12-19 had that pattern (fma 16, inter_pattern = 1); the
2026-02-12 refactor replaced it with one block of 32. This port is the replacement.

Run with python3 -I on a data file. Needs no packages.
"""
import struct
import sys
from fractions import Fraction

EMIN = {"e4m3": -6, "e5m2": -14}


def f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def floor_log2(m):                      # m a positive Fraction
    e = m.numerator.bit_length() - m.denominator.bit_length()
    if Fraction(2) ** e > m:
        e -= 1
    return e


def trunc_to(m, g):                     # m >= 0 cut toward zero to a multiple of 2^g, as the integer count of 2^g
    q = m / Fraction(2) ** g
    return q.numerator // q.denominator


def to_f32_bits(v, negzero=False):      # v exactly representable in binary32
    if v == 0:
        return 0x80000000 if negzero else 0
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def round_fmt(v, man, emin_out, mode):
    """v to a format of `man` fraction bits and smallest normal exponent emin_out, rz or rne; v a Fraction. Returns a Fraction."""
    if v == 0:
        return Fraction(0)
    s = -1 if v < 0 else 1
    m = abs(v)
    e = max(floor_log2(m), emin_out)
    g = e - man
    q = m / Fraction(2) ** g
    r = q.numerator // q.denominator
    if mode == "rne":
        rem = q - r
        if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and r & 1):
            r += 1
    return s * r * Fraction(2) ** g


def exp_of(x, emin):
    return max(floor_log2(abs(x)), emin)


# ---------------------------------------------------------------- Khattak and Mikaitis: Generic_BFMA_TC.m, global alignment
def km_block(a, b, c, emin_in, params):
    neab, man_out, emin_out, mode, min_exp_limit = params
    terms = []                                             # (aligned magnitude integer, exponent, negative)
    for x, y in zip(a, b):
        if x == 0 or y == 0:
            continue
        ea, eb = exp_of(x, emin_in), exp_of(y, emin_in)
        sig = abs(x) / Fraction(2) ** ea * abs(y) / Fraction(2) ** eb * (1 << 23)    # uint32(prod_sig * 2^23)
        assert sig.denominator == 1
        terms.append((int(sig), ea + eb, (x < 0) != (y < 0)))
    if not terms and c == 0:
        return Fraction(0), False
    if c != 0:                                             # binary32 c: 24-bit integer significand, exponent -126 for a subnormal
        cb = struct.unpack("<I", struct.pack("<f", float(c)))[0]
        raw = (cb >> 23) & 255
        sigc = (cb & 0x7FFFFF) + (0x800000 if raw else 0)
        terms.append((sigc, (raw - 127) if raw else -126, c < 0))
    max_exp = max(max(e for _, e, _ in terms), min_exp_limit)
    S = 0
    for sig, e, neg in terms:
        v = sig << neab if neab >= 0 else sig >> -neab
        sh = max_exp - e
        v = v >> sh if sh <= 31 else 0
        S += -v if neg else v
    if S == 0:
        return Fraction(0), False
    value = Fraction(abs(S)) * Fraction(2) ** (max_exp - 23 - neab)
    out = round_fmt(value, man_out, emin_out, mode)
    return (-out if S < 0 else out), (S < 0 and out == 0)


def km_dot(a, b, c, emin_in, model):
    if model == "b200":
        p, fma = (2, 23, -126, "rz", -133), 32
    elif model == "h100":
        p, fma = (-10, 13, -126, "rz", -133), 32           # H100TC.m: the default min_exp_limit -133
    elif model == "ada":
        p, fma = (-10, 13, -126, "rz", -132), 16           # AdaTC.m: min_exp_limit -132
    else:
        raise ValueError(model)
    nz = False
    for k in range(0, 32, fma):
        c, nz = km_block(a[k:k + fma], b[k:k + fma], c, emin_in, p)
    return c, nz


def late_dot(a, b, c, emin):
    prods = [(x * y, exp_of(x, emin) + exp_of(y, emin)) for x, y in zip(a, b) if x != 0 and y != 0]
    g = max(max((e for _, e in prods), default=-100000), -133) - 25
    d = Fraction(sum(trunc_to(abs(p), g) * (1 if p > 0 else -1) for p, _ in prods)) * Fraction(2) ** g
    if d != 0:
        d = round_fmt(d, 23, -126, "rz")
    tot = d + c
    return (Fraction(0) if tot == 0 else round_fmt(tot, 23, -126, "rne")), False


# ---------------------------------------------------------------- the simulator's via_f16 rule (tc_ampere.hpp chunk_finite_wide, Hopper numbers)
def hmma_chunk(a, b, acc, acc_f16):
    grid = 26
    items = []
    top = None
    for x, y in zip(a, b):
        if x == 0 or y == 0:
            continue
        T = exp_of(x, -14) + exp_of(y, -14) + 1             # operands are f16 here: exponent floor -14 even for an e4m3 subnormal
        items.append(x * y)
        top = T if top is None else max(top, T)
    if acc != 0:
        T = max(floor_log2(abs(acc)) + 1, -13 if acc_f16 else -125)
        items.append(acc)
        top = T if top is None else max(top, T)
    elif top is not None:
        top = max(top, (6 if acc_f16 else -106) - grid)
    if top is None:
        return Fraction(0)
    g = top - grid
    S = 0
    for v in items:
        m = trunc_to(abs(v), g)
        S += -m if v < 0 else m
    val = Fraction(S) * Fraction(2) ** g
    r = round_fmt(val, 10, -14, "rne") if acc_f16 else round_fmt(val, 23, -126, "rz")
    return Fraction(0) if r == 0 else r


def via_f16_dot(a, b, c, acc_f16):
    order = [[(n // 2) * 4 + n % 2 for n in range(16)], [(n // 2) * 4 + 2 + n % 2 for n in range(16)]]
    acc = Fraction(0)
    for ks in order:
        acc = hmma_chunk([a[k] for k in ks], [b[k] for k in ks], acc, acc_f16)
    tot = Fraction(c) + acc
    if tot == 0:
        return Fraction(0)
    return round_fmt(tot, 10 if acc_f16 else 23, -14 if acc_f16 else -126, "rne")


def load(path, n, f16out, zero_c):
    rows = []
    for line in open(path):
        if len(rows) >= n:
            break
        t = [int(x, 16) for x in line.split()]
        if len(t) != 66:
            continue
        v = [f32(x) for x in t]
        if any(x != x or x in (float("inf"), float("-inf")) for x in v):
            continue
        c = Fraction(0 if zero_c else v[64])
        if f16out:                                            # the paper's own program converts c to binary16 first
            c = round_fmt(c, 10, -14, "rne")
        rows.append(([Fraction(x) for x in v[:32]], [Fraction(x) for x in v[32:64]], c, t[65]))
    return rows


def run(path, fmt, model, n=5000, zero_c=False):
    f16out = ".fp16." in path
    rows = load(path, n, f16out, zero_c)
    res = []
    for a, b, c, d in rows:
        if model == "via_f16":
            v, nz = via_f16_dot(a, b, c, f16out), False
        elif model == "b200_late":
            v, nz = late_dot(a, b, c, EMIN[fmt])
        else:
            v, nz = km_dot(a, b, c, EMIN[fmt], model)
        res.append((v, nz, d))
    return rows, res


def count(path, fmt, model, n=5000, zero_c=False):
    rows, res = run(path, fmt, model, n, zero_c)
    return sum(1 for v, nz, d in res if to_f32_bits(v, nz) == d), len(rows)


# What the 24-vector samples must give. via_f16 and the two toolbox rules that fit their cards reproduce every sample; B200TC.m's FP8 branch
# (one block of 32 with c inside, 25 bits) does not reproduce B200's: it is the model of tcgen05 / QMMA, not of mma.sync (docs/numerics/fp8-vectors.md).
CHECKS = [
    ("fp8/B200.e4m3.fp32.txt", "e4m3", "via_f16", False, 24), ("fp8/B200.e5m2.fp32.txt", "e5m2", "via_f16", False, 24),
    ("fp8/B200.e4m3.fp16.txt", "e4m3", "via_f16", False, 24), ("fp8/B200.e5m2.fp16.txt", "e5m2", "via_f16", False, 24),
    ("fp8/H100.e4m3.fp16.txt", "e4m3", "via_f16", False, 24), ("fp8/H100.e5m2.fp16.txt", "e5m2", "via_f16", False, 24),
    ("fp8/B200.e4m3.fp32.txt", "e4m3", "b200_late", False, 24), ("fp8/B200.e5m2.fp32.txt", "e5m2", "b200_late", False, 24),
    ("fp8/Ada.e4m3.fp32.txt", "e4m3", "ada", False, 24), ("fp8/Ada.e5m2.fp32.txt", "e5m2", "ada", False, 24),
    ("fp8-wgmma/H100.e4m3.fp32.txt", "e4m3", "h100", True, 24), ("fp8-wgmma/H100.e5m2.fp32.txt", "e5m2", "h100", True, 24),
    ("fp8-wgmma/H200.e4m3.fp32.txt", "e4m3", "h100", True, 24), ("fp8-wgmma/H200.e5m2.fp32.txt", "e5m2", "h100", True, 24),
    ("fp8/B200.e4m3.fp32.txt", "e4m3", "b200", False, 13), ("fp8/B200.e5m2.fp32.txt", "e5m2", "b200", False, 16),
    ("fp8/B200.e4m3.fp16.txt", "e4m3", "b200", False, 0), ("fp8/B200.e5m2.fp16.txt", "e5m2", "b200", False, 2),
]


def check(root):
    bad = 0
    for rel, fmt, model, zc, want in CHECKS:
        got, n = count(f"{root}/nvidia/tests/data/tcpapers/{rel}", fmt, model, 24, zc)
        flag = "ok" if got == want and n == 24 else "FAIL"
        bad += flag == "FAIL"
        print(f"{flag}: {rel} {model}: {got}/{n} (expected {want})")
    return 1 if bad else 0


def main():
    if sys.argv[1] == "--check":
        sys.exit(check(sys.argv[2]))
    path, fmt, model = sys.argv[1], sys.argv[2], sys.argv[3]
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 5000
    show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 0
    rows, res = run(path, fmt, model, n, "--zero-c" in sys.argv)
    ok = zero_sign = 0
    bad = []
    for i, (v, nz, d) in enumerate(res):
        if to_f32_bits(v, nz) == d:
            ok += 1
        elif v == Fraction(f32(d)):
            zero_sign += 1
        else:
            bad.append((i, float(v), f32(d)))
    print(f"{path} {fmt} {model}: {ok}/{len(rows)} bit for bit; {zero_sign} differ only in the sign of a zero; {len(bad)} differ")
    for i, g, w in bad[:show]:
        print(f"   vector {i}: model {g!r} recorded {w!r}")


if __name__ == "__main__":
    main()
