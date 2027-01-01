#!/usr/bin/env python3
# sfu_cmp.py card_prefix sim_prefix : per function and pass, words that differ, with the first few inputs
import sys, struct
names = "ex2 ex2ftz lg2 lg2ftz rcpftz rsqrt rsqrtftz sqrt sqrtftz sin cos tanh divapprox fdividef div_rn fma".split()
NF = 16; n = 1 << 22
for p in (0, 1, 2):
    a = open("%s.p%d.bin" % (sys.argv[1], p), 'rb').read(); b = open("%s.p%d.bin" % (sys.argv[2], p), 'rb').read()
    wa = struct.unpack('<%dI' % (len(a) // 4), a); wb = struct.unpack('<%dI' % (len(b) // 4), b)
    st = 7 if p else 1021; of = 0x80000000 if p == 2 else 0
    for f in range(NF):
        d = [i for i in range(n) if wa[i * NF + f] != wb[i * NF + f]]
        mx = max((abs(wa[i * NF + f] - wb[i * NF + f]) for i in d), default=0)
        ex = ["%08x:%08x/%08x" % ((i * st + of) & 0xffffffff, wa[i * NF + f], wb[i * NF + f]) for i in d[:3]]
        print("pass%d %-10s differ %7d of %d  max ulp %d  %s" % (p, names[f], len(d), n, mx, ex))
