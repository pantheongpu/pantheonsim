#!/usr/bin/env python3
"""blas_gate.py -- the numeric gate over the results of scripts/run_blas.sh (results/blas_*). Deterministic: fixed seeds, no tolerances on the strict part.

STRICT (exit status 1 on any failure):
  1. blas_num, integer-valued inputs and perfect-square nrm2: every case must be bit-identical (by value, -0.0 == +0.0) to the exact result on the RX 6800 and to the
     A10G. The one allowed exception is `snrm2_exact_*`, where the A10G's own cuBLAS is not exact (5.9999995 for 6): there only the RX 6800 must be exact.
  2. blas_extra, blas_variants, blas_trsv, blas_more, blas_lt_gemm, blas_legacy, blas_cplx, blas_xt, blas_api: the diff between the A10G and the RX 6800 output must equal results/expected/NAME.diff
     (the documented differences: error-message text, NaN/negative-size edge cases cuBLAS accepts, Lt features the shim refuses). Anything new fails, and so does a
     documented difference that has gone away (update the expected file when that is intended).
REPORT ONLY: random-float cases (tolerance table); a proposed bound is printed with each row (fp32 <= 8 eps-units, fp64 <= 2) but never fails the gate.
"""
import csv, os, re, sys, subprocess, collections
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
R = lambda *a: os.path.join(ROOT, 'results', *a)
fails = []

# ---- 1. integer rule
rows = list(csv.DictReader(open(R('blas_numerics_cases.tsv')), delimiter='\t'))
rule = [r for r in rows if r['rule_exact'] == '1']
bad = []
for r in rule:
    ok = r['n_differ'] == '0' and r['a10g_exact'] == '1' and r['rx6800_exact'] == '1'
    if not ok and r['case'].startswith('snrm2_exact') and r['rx6800_exact'] == '1':
        continue   # the A10G is the inexact one
    if not ok:
        bad.append(r)
print('STRICT 1: integer-valued / exact-input cases: %d, failures %d' % (len(rule), len(bad)))
for r in bad[:20]:
    print('  FAIL', r['case'], 'n_differ', r['n_differ'], 'a10g_exact', r['a10g_exact'], 'rx6800_exact', r['rx6800_exact'])
    fails.append(r['case'])
xf = [r for r in rule if r['case'].startswith('snrm2_exact') and r['a10g_exact'] != '1']
print('  (known: %d snrm2_exact cases where the A10G is not exact and the RX 6800 is)' % len(xf))

# ---- 2. diffs against the expected ones
for prog in ('blas_api', 'blas_extra', 'blas_variants', 'blas_trsv', 'blas_more', 'blas_lt_gemm', 'blas_legacy', 'blas_cplx', 'blas_xt'):
    got, exp = R(prog + '.diff'), R('expected', prog + '.diff')
    g = open(got).read() if os.path.exists(got) else None
    e = open(exp).read() if os.path.exists(exp) else None
    if g is None:
        print('STRICT 2: %-14s MISSING results (run scripts/run_blas.sh)' % prog); fails.append(prog); continue
    if e is None:
        print('STRICT 2: %-14s no expected file results/expected/%s.diff' % (prog, prog)); fails.append(prog); continue
    # a hunk header like "12c12" depends on line numbers only: compare whole text
    if g == e:
        print('STRICT 2: %-14s diff identical to the expected one (%d lines)' % (prog, len(g.splitlines())))
    else:
        print('STRICT 2: %-14s DIFF CHANGED' % prog); fails.append(prog)
        open('/dev/stdout', 'w').write(''.join(l for l in subprocess.run(['diff', exp, got], capture_output=True, text=True).stdout.splitlines(True)[:30]))

# ---- report only: random-float table (worst case per routine; nrm = max error / (eps * sum|terms|))
print('\nREPORT ONLY: random inputs, worst case per routine (bit-identical cases / cases, nrm on the A10G and the RX 6800; proposed bound fp32 8, fp64 2)')
G = collections.OrderedDict()
for r in rows:
    if '_rnd' not in r['case'] and not r['case'].startswith('hgemm') and not r['case'].startswith('gemmex'):
        continue
    if '_int' in r['case']:
        continue
    key = re.sub(r'_(rnd|int).*', '', r['case']) + (' [%s]' % r['dtype'])
    G.setdefault(key, []).append(r)
print('| routine | cases | identical | A10G nrm | RX6800 nrm | over the proposed bound |')
print('|---|---|---|---|---|---|')
for k, rs in G.items():
    bound = 2 if 'f64' in k else 8
    a = max(float(r['a10g_nrm']) for r in rs); b = max(float(r['rx6800_nrm']) for r in rs)
    over = sum(1 for r in rs if max(float(r['a10g_nrm']), float(r['rx6800_nrm'])) > bound and 'tf32' not in r['case'] and 'tensorop' not in r['case'] and 'fasttf32' not in r['case'])
    print('| %s | %d | %d | %.3g | %.3g | %d |' % (k, len(rs), sum(1 for r in rs if r['n_differ'] == '0'), a, b, over))
print('\nGATE %s' % ('FAILED: ' + ', '.join(sorted(set(fails))) if fails else 'PASSED'))
sys.exit(1 if fails else 0)
