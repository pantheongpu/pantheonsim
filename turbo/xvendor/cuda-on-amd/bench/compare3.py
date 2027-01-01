#!/usr/bin/env python3
"""compare3.py NV_A.tsv NV_B.tsv AMD.tsv [SIM.tsv] -- three-way comparison from the digest files (tag, artefact, sha256, bytes).
A run MATCHES a reference when every artefact (normalised stdout, stderr, rc, every written file) has the same sha256.
NV_A vs NV_B (two runs on the same A10G) says whether the program is deterministic at all."""
import sys, collections


def load(p):
    d = collections.OrderedDict()
    for l in open(p):
        t, a, h, n = l.rstrip('\n').split('\t')
        d.setdefault(t, {})[a] = (h, n)
    return d


def diff(a, b):
    """artefacts that differ (ignoring stdout.raw, which contains timings)"""
    out = []
    for k in sorted(set(a) | set(b)):
        if k == 'stdout.raw':
            continue
        if a.get(k, (None,))[0] != b.get(k, (None,))[0]:
            out.append(k)
    return out


nva, nvb, amd = load(sys.argv[1]), load(sys.argv[2]), load(sys.argv[3])
sim = load(sys.argv[4]) if len(sys.argv) > 4 else None
tags = list(nva)
rows = []
for t in tags:
    r = {'tag': t}
    r['nvdet'] = 'same' if not diff(nva[t], nvb.get(t, {})) else 'DIFFERS ' + ','.join(diff(nva[t], nvb.get(t, {})))
    for name, dd in (('amd', amd), ('sim', sim)):
        if dd is None:
            continue
        if t not in dd:
            r[name] = 'not run'
            continue
        df = diff(nva[t], dd[t])
        rc_n, rc_x = nva[t].get('rc', ('?',))[0], dd[t].get('rc', ('?',))[0]
        bytes_ = sum(int(v[1]) for k, v in nva[t].items() if k not in ('rc', 'stdout.raw') and v[1].isdigit())
        r[name] = 'MATCH' if not df else f'MISMATCH ({",".join(df)}; rc {rc_n} vs {rc_x})'
        r[name + '_bytes'] = bytes_
    rows.append(r)
print('| program | A10G run1 vs run2 | RX 6800 via shim vs A10G |' + (' simulator vs A10G |' if sim else ''))
print('|---|---|---|' + ('---|' if sim else ''))
for r in rows:
    print(f"| {r['tag']} | {r['nvdet']} | {r['amd']} |" + (f" {r.get('sim')} |" if sim else ''))
