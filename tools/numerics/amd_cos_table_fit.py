#!/usr/bin/env python3
"""Builds amd/src/rdna2_cos_data.inc: the RX 6800's v_cos_f32 for the operands whose exponent field is 111 to 123 (|x| in [2^-16, 2^-3)), as one run-length table a binade, range coded
(docs/numerics/math-functions.md, "AMD"; issue #729).

What the card does (measured, 2026-12-12 and 2026-12-13): v_cos_f32 of a small angle is a step function of the operand's magnitude (the cosine is even: the negative operands give the
same bits, checked on all 2^23 operands of exponent fields 111, 115, 119 to 124). It takes 2, 2, 4, 16, 60, 238, 949, 3791, 15157, 60583, 241611, 954850 and 3636843 distinct runs in the
binades of exponent fields 111 to 123; a run is a stretch of consecutive operands with one result. The table is that list, exact by construction (the test
test_amd_rdna2_trans_binades holds every operand of these binades against the card's hash): no polynomial is involved, because the card's results are not within one unit of any
smooth function of the operand there (a polynomial of the best fit matches 89.7 percent; for exponent fields 111 to 119 the results are a function of the operand cut to 2^-24, and
a smooth function of that cut is still 0.01 to 0.2 units off the card's results; from field 120 up the cut is 2^-28 and the distance is 0.16 to 0.8 units).
Per binade, one base64 string: a varint of the first result's bits, then a range coded stream (the LZMA binary coder, 11-bit probabilities, shift 5) of one record for each further run:
the length of the run before it, then the zigzag difference of its result's bits from the run before it; the last run's length is what remains of 2^23.
  length symbol s (a 7-bit tree, context = the two previous lengths, each capped at 31): s = L for L < 96, else 96 + bit_length(L) - 7 followed by the L's bit_length-1 low bits, direct.
  difference symbol z (a 4-bit tree, context = the previous z capped at 7): z = zigzag(difference) for z < 15, else 15 followed by gamma(z - 14): its bit length in 6 direct bits and the low bits direct.
Every binade starts with all probabilities at 1/2. The decoder is amd/src/rdna2_cos.cpp (the two must agree: this script checks its own stream by decoding it).
Input: a directory with the card's results of the binades, 2^23 results each (little-endian uint32), named cos_<first operand, hex>.bin:
  for e in 111..123: amd_trans_probe COS dump <e << 23, hex> 8388608 > cos_<that>.bin
Usage: amd_cos_table_fit.py <dir> > amd/src/rdna2_cos_data.inc          (needs numpy; a few minutes)
Our own code."""
import base64
import sys
import numpy as np

FIRST, LAST = 111, 123
M = 1 << 23
TOP = 1 << 24
LEN_CAP, LEN_ESC, Z_ESC = 31, 96, 15


def varint(x, out):
    while True:
        b = x & 127
        x >>= 7
        if x:
            out.append(b | 128)
        else:
            out.append(b)
            return


def zig(d):
    return (d << 1) if d >= 0 else ((-d) << 1) - 1


class Encoder:
    def __init__(self):
        self.low, self.range, self.cache, self.cache_size, self.out = 0, 0xFFFFFFFF, 0, 1, bytearray()

    def shift_low(self):
        if self.low < 0xFF000000 or self.low >= (1 << 32):
            carry = self.low >> 32
            temp = self.cache
            while True:
                self.out.append((temp + carry) & 0xFF)
                temp = 0xFF
                self.cache_size -= 1
                if self.cache_size == 0:
                    break
            self.cache = (self.low >> 24) & 0xFF
        self.cache_size += 1
        self.low = (self.low & 0x00FFFFFF) << 8

    def bit(self, probs, i, b):
        p = probs[i]
        bound = (self.range >> 11) * p
        if b == 0:
            self.range = bound
            probs[i] = p + ((2048 - p) >> 5)
        else:
            self.low += bound
            self.range -= bound
            probs[i] = p - (p >> 5)
        while self.range < TOP:
            self.range = (self.range << 8) & 0xFFFFFFFF
            self.shift_low()

    def direct(self, value, nbits):
        for k in range(nbits - 1, -1, -1):
            self.range >>= 1
            if (value >> k) & 1:
                self.low += self.range
            while self.range < TOP:
                self.range = (self.range << 8) & 0xFFFFFFFF
                self.shift_low()

    def tree(self, probs, base, nbits, sym):
        m = 1
        for k in range(nbits - 1, -1, -1):
            b = (sym >> k) & 1
            self.bit(probs, base + m, b)
            m = (m << 1) | b

    def finish(self):
        for _ in range(5):
            self.shift_low()
        return bytes(self.out)


class Decoder:
    def __init__(self, data, at):
        self.d, self.at = data, at
        self.range, self.code = 0xFFFFFFFF, 0
        for _ in range(5):
            self.code = ((self.code << 8) | self.next()) & 0xFFFFFFFF

    def next(self):
        b = self.d[self.at] if self.at < len(self.d) else 0
        self.at += 1
        return b

    def bit(self, probs, i):
        p = probs[i]
        bound = (self.range >> 11) * p
        if self.code < bound:
            self.range = bound
            probs[i] = p + ((2048 - p) >> 5)
            b = 0
        else:
            self.code -= bound
            self.range -= bound
            probs[i] = p - (p >> 5)
            b = 1
        while self.range < TOP:
            self.range = (self.range << 8) & 0xFFFFFFFF
            self.code = ((self.code << 8) | self.next()) & 0xFFFFFFFF
        return b

    def direct(self, nbits):
        v = 0
        for _ in range(nbits):
            self.range >>= 1
            b = 0
            if self.code >= self.range:
                self.code -= self.range
                b = 1
            v = (v << 1) | b
            while self.range < TOP:
                self.range = (self.range << 8) & 0xFFFFFFFF
                self.code = ((self.code << 8) | self.next()) & 0xFFFFFFFF
        return v

    def tree(self, probs, base, nbits):
        m = 1
        for _ in range(nbits):
            m = (m << 1) | self.bit(probs, base + m)
        return m - (1 << nbits)


def new_models():
    return [1024] * (1024 * 128), [1024] * (8 * 16)


def encode(r):
    r = r.astype(np.int64)
    cut = np.flatnonzero(r[1:] != r[:-1]) + 1          # the first operand of each run after the first
    starts = np.concatenate([[0], cut])
    lens = np.diff(np.concatenate([starts, [M]]))
    vals = r[starts]
    head = bytearray()
    varint(int(vals[0]), head)
    enc = Encoder()
    lp, zp = new_models()
    p1 = p2 = 0
    zprev = 0
    for k in range(1, len(vals)):
        L = int(lens[k - 1])
        base = ((min(p1, LEN_CAP) << 5) | min(p2, LEN_CAP)) * 128
        if L < LEN_ESC:
            enc.tree(lp, base, 7, L)
        else:
            nb = L.bit_length()
            enc.tree(lp, base, 7, LEN_ESC + nb - 7)
            enc.direct(L & ((1 << (nb - 1)) - 1), nb - 1)
        z = zig(int(vals[k] - vals[k - 1]))
        zb = min(zprev, 7) * 16
        if z < Z_ESC:
            enc.tree(zp, zb, 4, z)
        else:
            enc.tree(zp, zb, 4, Z_ESC)
            v = z - Z_ESC + 1
            nb = v.bit_length()
            enc.direct(nb, 6)
            enc.direct(v & ((1 << (nb - 1)) - 1), nb - 1)
        zprev = z
        p2, p1 = p1, L
    return bytes(head) + enc.finish(), len(vals), r


def decode(blob, runs):
    at, first, shift = 0, 0, 0
    while True:
        b = blob[at]
        at += 1
        first |= (b & 127) << shift
        shift += 7
        if not b & 128:
            break
    dec = Decoder(blob, at)
    lp, zp = new_models()
    out = [first]
    starts = [0]
    p1 = p2 = zprev = 0
    pos = 0
    for _ in range(1, runs):
        base = ((min(p1, LEN_CAP) << 5) | min(p2, LEN_CAP)) * 128
        s = dec.tree(lp, base, 7)
        if s < LEN_ESC:
            L = s
        else:
            nb = s - LEN_ESC + 7
            L = (1 << (nb - 1)) | dec.direct(nb - 1)
        zb = min(zprev, 7) * 16
        z = dec.tree(zp, zb, 4)
        if z == Z_ESC:
            nb = dec.direct(6)
            v = (1 << (nb - 1)) | dec.direct(nb - 1)
            z = v + Z_ESC - 1
        d = -((z + 1) >> 1) if z & 1 else z >> 1
        pos += L
        starts.append(pos)
        out.append(out[-1] + d)
        zprev = z
        p2, p1 = p1, L
    return np.array(starts), np.array(out)


def main():
    d = sys.argv[1]
    print("// Generated by tools/numerics/amd_cos_table_fit.py from an RX 6800's v_cos_f32; do not edit.")
    print("constexpr int kCosFirst = %d, kCosLast = %d;" % (FIRST, LAST))
    print("constexpr const char* kCosRuns[%d] = {" % (LAST - FIRST + 1))
    counts = []
    for e in range(FIRST, LAST + 1):
        r = np.fromfile("%s/cos_%08x.bin" % (d, e << 23), dtype="<u4")
        assert len(r) == M
        blob, n, r64 = encode(r)
        st, vs = decode(blob, n)                      # the stream decodes to the card's results, every operand
        full = np.repeat(vs, np.diff(np.concatenate([st, [M]])))
        assert np.array_equal(full, r64), "round trip failed for exponent field %d" % e
        counts.append(n)
        sys.stderr.write("field %d: %d runs, %d bytes\n" % (e, n, len(blob)))
        print('    "%s",' % base64.b64encode(blob).decode())
    print("};")
    print("constexpr uint32_t kCosRunCounts[%d] = {%s};" % (len(counts), ", ".join(str(c) for c in counts)))


main()
