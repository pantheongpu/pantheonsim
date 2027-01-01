#!/usr/bin/env python3
"""blas_compare.py NV_DIR AMD_DIR [NV_DIR2] [--cases FILE.tsv] -- compare two runs of cuda_tests/blas_num (A10G cuBLAS vs RX 6800 shim).

Each dir holds out.bin + index.tsv (see blas_num.cu). The long double CPU reference and the scale (sum of |terms|) come from the A10G run
(the AMD run is started with XV_NOREF=1 and carries zeros there). Per case:
  nd        number of elements that differ bit for bit between the A10G and the RX 6800 result
  *_abs     max |result - ref|            *_rel   max |result - ref| / |ref| over ref != 0
  *_ulp     max |result - ref| / ulp(ref)  over ref != 0 (ulp of the result type at ref)
  *_nrm     max |result - ref| / (eps * scale)   scale = alpha*sum|a||b| + |beta c|: the error in units of the unavoidable rounding
            (a correct dot of length k stays <= ~k/2; 1.0 = one rounding of the largest partial sum)
  d_abs/d_rel/d_ulp  the same measures between the two results (A10G taken as the reference)
Rule per case: names containing '_int' (every input an integer in [-4,4], every partial sum exactly representable) or 'exact' must be bit
identical to the reference on BOTH machines (so also to each other) except nrm2 on integers (sqrt of a non-square: informational);
'_rnd' cases: tolerance report only. Equality with the reference is by value (-0.0 == +0.0); A10G vs RX 6800 is by bits.
"""
import sys, numpy as np, collections

def load(d):
    idx = [l.rstrip('\n').split('\t') for l in open(d + '/index.tsv')]
    buf = np.memmap(d + '/out.bin', dtype=np.uint8, mode='r')
    out = collections.OrderedDict()
    for name, dt, n, off in idx:
        n, off = int(n), int(off)
        esz = {'f32': 4, 'f64': 8, 'i32': 4, 'h16': 4}[dt]
        npdt = {'f32': np.float32, 'f64': np.float64, 'i32': np.int32, 'h16': np.float32}[dt]
        res = np.frombuffer(buf[off:off + esz * n], dtype=npdt)
        ref = np.frombuffer(buf[off + esz * n: off + esz * n + 8 * n], dtype=np.float64)
        sc = np.frombuffer(buf[off + esz * n + 8 * n: off + esz * n + 16 * n], dtype=np.float64)
        out[name] = (dt, res, ref, sc)
    return out

def meas(res, ref, sc, dt):
    if dt == 'i32':
        return dict(abs=float(np.max(np.abs(res.astype(np.float64) - ref))), rel=0.0, ulp=0.0, nrm=0.0)
    r = res.astype(np.float64)
    err = np.abs(r - ref)
    nz = ref != 0
    eps = {'f32': 2.0 ** -24, 'f64': 2.0 ** -53, 'h16': 2.0 ** -11}[dt]
    ty = {'f32': np.float32, 'f64': np.float64, 'h16': np.float16}[dt]
    ulp = np.spacing(np.abs(ref[nz]).astype(ty)).astype(np.float64) if nz.any() else np.array([1.0])
    s = sc > 0
    return dict(abs=float(err.max()) if err.size else 0.0,
                rel=float((err[nz] / np.abs(ref[nz])).max()) if nz.any() else 0.0,
                ulp=float((err[nz] / ulp).max()) if nz.any() else 0.0,
                nrm=float((err[s] / (eps * sc[s])).max()) if s.any() else 0.0)

def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    cases_out = None
    if '--cases' in sys.argv:
        cases_out = sys.argv[sys.argv.index('--cases') + 1]
        args = [a for a in args if a != cases_out]
    nv, amd = load(args[0]), load(args[1])
    nv2 = load(args[2]) if len(args) > 2 else None
    rows = []
    for name, (dt, r1, ref, sc) in nv.items():
        if name not in amd:
            print('missing on AMD:', name); continue
        _, r2, _, _ = amd[name]
        bits1 = r1.view(np.uint32 if dt != 'f64' else np.uint64); bits2 = r2.view(np.uint32 if dt != 'f64' else np.uint64)
        nd = int(np.count_nonzero(bits1 != bits2))
        m1, m2 = meas(r1, ref, sc, dt), meas(r2, ref, sc, dt)
        if dt == 'i32':
            md = dict(abs=float(np.abs(r1.astype(np.float64) - r2).max()), rel=0.0, ulp=0.0)
        else:
            a = r1.astype(np.float64); b = r2.astype(np.float64); e = np.abs(a - b); nzm = a != 0
            ty = {'f32': np.float32, 'f64': np.float64, 'h16': np.float16}[dt]
            ul = np.spacing(np.abs(a[nzm]).astype(ty)).astype(np.float64) if nzm.any() else np.array([1.0])
            md = dict(abs=float(e.max()), rel=float((e[nzm] / np.abs(a[nzm])).max()) if nzm.any() else 0.0, ulp=float((e[nzm] / ul).max()) if nzm.any() else 0.0)
        exact_rule = ('_int' in name or 'exact' in name or name.startswith('isamax')) and not (name.startswith(('snrm2', 'dnrm2')) and 'exact' not in name)
        refcast = ref.astype(np.float32) if dt in ('f32', 'h16') else ref
        exact1 = bool(np.array_equal(r1, refcast.astype(r1.dtype))) if dt != 'i32' else bool(np.array_equal(r1.astype(np.float64), ref))
        exact2 = bool(np.array_equal(r2, refcast.astype(r2.dtype))) if dt != 'i32' else bool(np.array_equal(r2.astype(np.float64), ref))
        det = None
        if nv2 is not None:
            det = bool(np.array_equal(nv2[name][1].view(bits1.dtype), bits1))
        rows.append(dict(name=name, dt=dt, n=len(r1), nd=nd, m1=m1, m2=m2, md=md, rule=exact_rule, ex1=exact1, ex2=exact2, det=det))
    if cases_out:
        with open(cases_out, 'w') as f:
            f.write('case\tdtype\tn\tn_differ\ta10g_abs\ta10g_rel\ta10g_ulp\ta10g_nrm\trx6800_abs\trx6800_rel\trx6800_ulp\trx6800_nrm\tdiff_abs\tdiff_rel\tdiff_ulp\trule_exact\ta10g_exact\trx6800_exact\ta10g_rerun_same\n')
            for r in rows:
                f.write('\t'.join(str(x) for x in [r['name'], r['dt'], r['n'], r['nd'],
                        '%.3g' % r['m1']['abs'], '%.3g' % r['m1']['rel'], '%.3g' % r['m1']['ulp'], '%.3g' % r['m1']['nrm'],
                        '%.3g' % r['m2']['abs'], '%.3g' % r['m2']['rel'], '%.3g' % r['m2']['ulp'], '%.3g' % r['m2']['nrm'],
                        '%.3g' % r['md']['abs'], '%.3g' % r['md']['rel'], '%.3g' % r['md']['ulp'],
                        int(r['rule']), int(r['ex1']), int(r['ex2']), '' if r['det'] is None else int(r['det'])]) + '\n')
    # ---- summary
    def grp(r):
        n = r['name']; p = n.split('_')
        routine = p[0]; mode = 'int' if '_int' in n else ('rnd' if '_rnd' in n else 'other')
        if routine == 'sgemm' and p[-1] in ('default', 'tf32', 'pedantic', 'tensorop'):
            routine = 'sgemm[math=%s]' % p[-1]
        if routine == 'gemmex':
            routine = 'gemmex_' + p[1] + '_' + p[3]
        size = [x for x in p if x[0].isdigit() and ('x' in x)] or [x for x in p if x.startswith('n') and x[1:].isdigit()] or ['']
        return (routine, mode, size[0], r['dt'])
    G = collections.OrderedDict()
    for r in rows:
        G.setdefault(grp(r), []).append(r)
    # compact table first: routine x inputs, worst case over all sizes / transposes / alpha-beta
    A = collections.OrderedDict()
    for (routine, mode, size, dt), rs in G.items():
        A.setdefault((routine, mode), []).extend(rs)
    print('| routine | inputs | cases | identical A10G=RX6800 | worst differing fraction of elements | A10G worst err/(eps*scale) | RX6800 worst err/(eps*scale) | A10G worst ulp | RX6800 worst ulp | worst rel diff between them |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for (routine, mode), rs in A.items():
        same = sum(1 for r in rs if r['nd'] == 0)
        fr = max(r['nd'] / r['n'] for r in rs)
        f = lambda k, m: max(r[m][k] for r in rs)
        print('| %s | %s | %d | %d | %.3g | %.3g | %.3g | %.3g | %.3g | %.2g |' % (routine, mode, len(rs), same, fr, f('nrm', 'm1'), f('nrm', 'm2'), f('ulp', 'm1'), f('ulp', 'm2'), f('rel', 'md')))
    print()
    print('| routine | inputs | size | cases | cases identical A10G=RX6800 | max differing elements (of n) | A10G max abs err | RX6800 max abs err | A10G max ulp | RX6800 max ulp | A10G max err/(eps*scale) | RX6800 max err/(eps*scale) | max rel diff A10G vs RX6800 |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for (routine, mode, size, dt), rs in G.items():
        same = sum(1 for r in rs if r['nd'] == 0)
        mx = max(rs, key=lambda r: r['nd'])
        f = lambda k, m: max(r[m][k] for r in rs)
        print('| %s | %s | %s | %d | %d | %d of %d | %.2g | %.2g | %.3g | %.3g | %.3g | %.3g | %.2g |' % (
            routine, mode, size, len(rs), same, mx['nd'], mx['n'], f('abs', 'm1'), f('abs', 'm2'), f('ulp', 'm1'), f('ulp', 'm2'), f('nrm', 'm1'), f('nrm', 'm2'), f('rel', 'md')))
    # ---- rule check
    ru = [r for r in rows if r['rule']]
    bad = [r for r in ru if not (r['nd'] == 0 and r['ex1'] and r['ex2'])]
    print()
    print('exactness rule (integer-valued or perfect-square inputs): %d cases, %d bit-identical across A10G, RX 6800 and the exact result, %d violations' % (len(ru), len(ru) - len(bad), len(bad)))
    for r in bad[:30]:
        print('  VIOLATION', r['name'], 'n_differ', r['nd'], 'a10g_exact', r['ex1'], 'rx6800_exact', r['ex2'])
    rn = [r for r in rows if not r['rule']]
    print('tolerance-only cases: %d; of them identical A10G=RX6800: %d' % (len(rn), sum(1 for r in rn if r['nd'] == 0)))
    if nv2 is not None:
        print('A10G rerun identical (cases): %d of %d' % (sum(1 for r in rows if r['det']), len(rows)))

main()
