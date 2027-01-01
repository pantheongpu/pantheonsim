#!/usr/bin/env python3
"""probe_compare.py NATIVE.out SHIM.out [SHIM.err] -- per-kernel comparison of probe_run (A10G native vs shim on the RX 6800).
Lines are keyed by their first word (kernel name); a kernel is IDENTICAL only when its whole line (launch status, sync status,
hash and the first output words) is byte-identical. Device printf text ("hi") belongs to k_printf."""
import sys


def load(path):
    d = {}
    for l in open(path).read().splitlines():
        k = l.split()[0] if l.split() else ''
        if k == 'hi':
            k = 'k_printf:device-printf-text'
        d[k] = l
    return d


nat, amd = load(sys.argv[1]), load(sys.argv[2])
err = open(sys.argv[3]).read() if len(sys.argv) > 3 else ''
ident = tot = 0
for k, a in nat.items():
    b = amd.get(k, '(no line)')
    if k.startswith('memcpyToSymbol') or k.endswith('device-printf-text'):
        print(f'{"IDENTICAL " if a == b else "DIFFERENT "} {a[:70]}   |   {b[:70]}')
        continue
    tot += 1
    if a == b:
        ident += 1
        print(f'IDENTICAL  {a[:70]}')
    else:
        print(f'DIFFERENT  native: {a[:110]}\n           shim:   {b[:110]}')
print(f'probe_run: {ident} of {tot} kernels byte-identical on the RX 6800 via the shim vs the A10G')
seen = set()
for l in err.splitlines():
    if l.startswith('xvendor: kernel') and l not in seen:
        seen.add(l)
        print('  ' + l[:260])
