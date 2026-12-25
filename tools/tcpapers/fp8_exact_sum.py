#!/usr/bin/env python3
"""How many vectors of an FP8 recording does "the exact sum of the products and C, cut toward zero to f32" (or, for an fp16 file, rounded to
nearest even to f16) reproduce? The rule of exec::mma_narrow_sum (include/vgpu/exec/numerics.hpp) written again with Fractions: a check
of a card's file against it, not a run of the simulator. Per kind of vector (fp8_gen_inputs.py makes four kinds in turn).

  fp8_exact_sum.py <recording from khattak_fp8_vectors --record>        (python3 -I; the file name holds fp16 for an f16 accumulator)
"""
import struct, sys
from fractions import Fraction

def f32(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]

def cut(v, f16):
    if v == 0:
        return Fraction(0)
    s, m = (-1 if v < 0 else 1), abs(v)
    e = m.numerator.bit_length() - m.denominator.bit_length()
    if Fraction(2) ** e > m:
        e -= 1
    if f16:
        e = max(e, -14); g = Fraction(2) ** (e - 10); q = m / g; r = int(q); rem = q - r
        if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and r & 1):
            r += 1
        return s * r * g
    e = max(e, -126); g = Fraction(2) ** (e - 23)
    return s * int(m / g) * g

def main():
    path = sys.argv[1]; f16 = "fp16" in path
    tot, ok = [0] * 4, [0] * 4
    for i, line in enumerate(open(path)):
        v = [f32(int(x, 16)) for x in line.split()]
        a, b, c, d = v[:32], v[32:64], v[64], v[65]
        if any(x != x or abs(x) == float("inf") for x in a + b + [c, d]):
            continue
        if f16:
            if abs(c) > 65504:
                continue
            c = struct.unpack("<e", struct.pack("<e", c))[0]
        s = sum(Fraction(x) * Fraction(y) for x, y in zip(a, b)) + Fraction(c)
        k = i % 4
        tot[k] += 1
        if cut(s, f16) == Fraction(d):
            ok[k] += 1
    print(f"{path}: reproduced {sum(ok)} of {sum(tot)} vectors with a finite recorded result; per kind {ok} of {tot}")

main()
