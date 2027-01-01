#!/usr/bin/env python3
"""Reference model of shfl.sync (PTX ISA pseudo-code, two readings of the `up` clamp) checked against a
vendor's raw_shfl output.  usage: model_shfl.py out_dir"""
import sys, struct
M32 = 0xffffffff
def fnv(s):
    h = 1469598103934665603
    for c in s.encode():
        h ^= c; h = (h * 1099511628211) & (2**64 - 1)
    return h
class L:
    def __init__(s, seed): s.v = seed & M32
    def r(s):
        s.v = (s.v * 1664525 + 1013904223) & M32; return s.v
def inputs(total=1024):
    g = L(0x12345678 ^ (fnv('raw_shfl') & M32))
    nin = total * 3 + 64
    arr = [g.r() for _ in range(nin)]
    for i in range(total):
        r = g.r(); b = r & 63
        if (r >> 8) % 16 == 0: b |= (g.r() & 0xffffffe0)
        arr[total + i] = b
        cl = g.r(); cv = cl & 31; sm = (cl >> 5) & 31; junk = ((cl >> 10) << 13) & M32
        if (cl >> 28) % 4 == 0: cv = 31
        if (cl >> 28) % 4 == 1: sm = 0
        arr[2 * total + i] = cv | (sm << 8) | (0 if (cl >> 30) else junk)
    return arr
def shfl(mode, lane, a_of, b, c, up_uses='min'):
    bval, cval, mask = b & 31, c & 31, (c >> 8) & 31
    maxl = (lane & mask) | (cval & ~mask & 31); minl = lane & mask
    if mode == 'up':
        j = lane - bval; p = j >= (minl if up_uses == 'min' else maxl)
    elif mode == 'down': j = lane + bval; p = j <= maxl
    elif mode == 'bfly': j = lane ^ bval; p = j <= maxl
    else: j = minl | (bval & ~mask & 31); p = j <= maxl
    return (a_of[j] if p else a_of[lane]), int(p)
if __name__ == '__main__':
    d = sys.argv[1]
    raw = open(f'{d}/raw_shfl.bin', 'rb').read(); out = struct.unpack(f'<{len(raw)//4}I', raw)
    arr = inputs(); total = 1024
    for up in ('min', 'max'):
        bad = {m: 0 for m in ('up', 'down', 'bfly', 'idx')}
        for w in range(total // 32):
            a_of = [arr[w * 32 + l] for l in range(32)]
            for l in range(32):
                i = w * 32 + l
                for k, m in enumerate(('up', 'down', 'bfly', 'idx')):
                    dv, p = shfl(m, l, a_of, arr[total + i], arr[2 * total + i], up)
                    if (out[8 * i + 2 * k], out[8 * i + 2 * k + 1]) != (dv, p): bad[m] += 1
        print(f'{d}: model(up uses {up}Lane): mismatching threads per mode {bad}')
