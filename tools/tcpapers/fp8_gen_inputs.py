#!/usr/bin/env python3
"""Writes the inputs of an FP8 recording: N dot products of 32 e4m3 or e5m2 values with an accumulator, in the one-line-a-vector form of
khattak_convert.py (a_0..a_31 b_0..b_31 c d, 8 hex digits a token, the bits of the float32 that holds the value), with d = 0. Run it
through khattak_fp8_vectors --record (mma.sync) or khattak_fp8_wgmma_vectors --record on a card to get the card's d. Our own script, a
fixed seed: the same inputs on every run.

  fp8_gen_inputs.py <e4m3|e5m2> <N> <seed> [--zero-c]  > inputs.txt

Four kinds of vector in equal numbers: every finite encoding equally likely (a wide exponent range), values of one binade or two
(narrow), cancellation (a product repeated with the opposite sign, a small remainder, and a large accumulator), and the extremes
(the largest and smallest values, subnormals). The accumulator is a float32 of random magnitude, or zero one time in four.
"""
import random, struct, sys

def fp8_values(fmt):
    e, m, bias = (4, 3, 7) if fmt == "e4m3" else (5, 2, 15)
    out = []
    for x in range(256):
        s, ex, mt = x >> 7, (x >> m) & ((1 << e) - 1), x & ((1 << m) - 1)
        if fmt == "e4m3" and ex == 15 and mt == 7:
            continue                                  # NaN
        if fmt == "e5m2" and ex == 31:
            continue                                  # Inf, NaN
        v = (mt / (1 << m)) * 2.0 ** (1 - bias) if ex == 0 else (1 + mt / (1 << m)) * 2.0 ** (ex - bias)
        out.append(-v if s else v)
    return out

def bits(x):
    return "%08x" % struct.unpack("<I", struct.pack("<f", x))[0]

def main():
    fmt, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    zero_c = "--zero-c" in sys.argv
    rnd = random.Random(seed)
    vals = fp8_values(fmt)
    nz = [v for v in vals if v != 0]
    big = sorted(set(abs(v) for v in nz))
    for i in range(n):
        kind = i % 4
        if kind == 0:
            a = [rnd.choice(vals) for _ in range(32)]; b = [rnd.choice(vals) for _ in range(32)]
        elif kind == 1:
            lo = rnd.randrange(len(big) - 8)
            pool = [s * v for v in big[lo:lo + 8] for s in (1, -1)]
            a = [rnd.choice(pool) for _ in range(32)]; b = [rnd.choice(pool) for _ in range(32)]
        elif kind == 2:
            a = [rnd.choice(vals) for _ in range(32)]; b = [rnd.choice(vals) for _ in range(32)]
            for k in range(0, 16):
                a[2 * k + 1] = a[2 * k]; b[2 * k + 1] = -b[2 * k]
            for k in rnd.sample(range(32), 3):
                a[k] = rnd.choice(vals); b[k] = rnd.choice(vals)
        else:
            pool = [big[0], big[1], big[2], big[-1], big[-2], big[-3], 1.0, 0.0]
            a = [rnd.choice(pool) * rnd.choice((1, -1)) for _ in range(32)]; b = [rnd.choice(pool) * rnd.choice((1, -1)) for _ in range(32)]
        if zero_c or rnd.random() < 0.25:
            c = 0.0
        else:
            c = rnd.choice((1, -1)) * rnd.uniform(1, 2) * 2.0 ** rnd.randrange(-30, 30)
            if kind == 2:
                c *= 2.0 ** rnd.randrange(0, 12)
        print(" ".join([bits(x) for x in a] + [bits(x) for x in b] + [bits(c), bits(0.0)]))

main()
