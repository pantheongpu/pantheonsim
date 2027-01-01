#!/usr/bin/env python3
"""blas_breakdown.py -- the sgemm/dgemm tables of results/blas_numerics_gemm_breakdown.md from results/blas_numerics_cases.tsv (python3 scripts/blas_breakdown.py > results/...)"""
import csv, re, collections, os
HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(HERE, '..', 'results', 'blas_numerics_cases.tsv')), delimiter='\t'))
f = float
print('sgemm / dgemm, random inputs: by size, then by transpose and alpha/beta (nrm = max error / (eps * sum|a b|), 1.0 = one rounding of the sum; A10G and RX6800 columns are against the long double reference)\n')
print('| routine | size | cases | identical A10G=RX6800 | differing elements (worst case) | A10G nrm | RX6800 nrm | A10G ulp | RX6800 ulp |')
print('|---|---|---|---|---|---|---|---|---|')
G = collections.OrderedDict()
for r in rows:
    m = re.match(r'([sd])gemm_rnd_([NTC][NTC])_(\d+x\d+x\d+)_(a\w+)$', r['case'])
    if m:
        G.setdefault((m.group(1) + 'gemm', m.group(3)), []).append((m.groups(), r))
for (rt, sz), L in G.items():
    ident = sum(1 for _, r in L if r['n_differ'] == '0')
    worst = max(L, key=lambda x: int(x[1]['n_differ']))[1]
    print('| %s | %s | %d | %d | %s of %s | %.3g | %.3g | %.3g | %.3g |' % (rt, sz, len(L), ident, worst['n_differ'], worst['n'], max(f(r['a10g_nrm']) for _, r in L), max(f(r['rx6800_nrm']) for _, r in L), max(f(r['a10g_ulp']) for _, r in L), max(f(r['rx6800_ulp']) for _, r in L)))
print()
print('sgemm 256x256x256 and 257x129x65 (lda=ldb=rows+3), per transpose pair and alpha/beta: differing elements / n, then nrm A10G | RX6800 (alpha,beta = 1,0 | 1,1 | 0.75,-1.3 | 0,1 | 0,0):\n')
print('| size | ops | a1b0 | a1b1 | aXbY | a0b1 | a0b0 |')
print('|---|---|---|---|---|---|---|')
for sz in ('256x256x256', '257x129x65'):
    for ops in ('NN', 'NT', 'TN', 'TT'):
        cells = []
        for tag in ('a1b0', 'a1b1', 'aXbY', 'a0b1', 'a0b0'):
            r = [r for g, r in G[('sgemm', sz)] if g[1] == ops and g[3] == tag][0]
            cells.append('%s/%s nrm %.2f\\|%.2f' % (r['n_differ'], r['n'], f(r['a10g_nrm']), f(r['rx6800_nrm'])))
        print('| %s | %s | %s |' % (sz, ops, ' | '.join(cells)))
