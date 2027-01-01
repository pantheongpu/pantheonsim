#!/usr/bin/env python3
"""Per-function accuracy of the f32 approximation / library-math cases, for the RX 6800 output and the lifted PTX output on the
A10G, against a float64 reference, plus the ulp distance between the two.  usage: ulp_report.py native_dir lifted_dir"""
import sys, numpy as np
nat, lif = sys.argv[1], sys.argv[2]
n = 10000; i = np.arange(n)
F2 = ((i % 131) * np.float32(0.037) + np.float32(0.25)).astype(np.float32)          # same generator as casesrun f32pos
def ulp_of(x):
    x = np.abs(x.astype(np.float32)); return np.spacing(x).astype(np.float64)
def err(out, ref):
    ref32 = ref.astype(np.float32); u = ulp_of(ref32); u[u == 0] = np.float64(2**-149)
    e = np.abs(out.astype(np.float64) - ref) / u
    e[np.isnan(out) & np.isnan(ref32)] = 0
    return e
def dist(a, b):
    ka = a.view(np.int32).astype(np.int64); kb = b.view(np.int32).astype(np.int64)
    ka = np.where(ka < 0, -(ka & 0x7fffffff), ka); kb = np.where(kb < 0, -(kb & 0x7fffffff), kb)
    d = np.abs(ka - kb); d[np.isnan(a) & np.isnan(b)] = 0; return d
def load(d, f, stride): return np.fromfile(f"{d}/{f}.O1.bin", np.float32).reshape(-1, stride)
a64 = F2.astype(np.float64)
tests = {
 'transc': (6, [('v_sqrt_f32 (amdgcn_sqrtf)', np.sqrt(a64)), ('v_rcp_f32', 1.0 / a64), ('v_exp_f32 2^(0.05a)', 2 ** (a64 * np.float32(0.05).astype(np.float64))),
                ('v_log_f32 log2(a)', np.log2(a64)), ('v_sin_f32 sin(2pi*0.01a)', np.sin(2 * np.pi * (F2 * np.float32(0.01)).astype(np.float64))),
                ('v_cos_f32 cos(2pi*0.01a)', np.cos(2 * np.pi * (F2 * np.float32(0.01)).astype(np.float64)))]),
 'libm_a': (4, [('a/b, b special (f32 div)', None), ('sqrtf(a)', np.sqrt(a64)), ('expf(0.01a)', np.exp((F2 * np.float32(0.01)).astype(np.float64))), ('sinf(.1a)+logf(a)+rsqrtf(a)', None)]),
}
for case, (stride, cols) in tests.items():
    try: na, li = load(nat, case, stride), load(lif, case, stride)
    except Exception as ex: print(case, "missing", ex); continue
    na, li = na[:n], li[:n]
    print(f"== {case}")
    for c, (name, ref) in enumerate(cols):
        d = dist(na[:, c], li[:, c]); s = f"  {name:34s} native-vs-lifted: {int((d>0).sum()):5d}/{n} differ, max {int(d.max()):4d} ulp"
        if ref is not None:
            en, el = err(na[:, c], ref), err(li[:, c], ref); s += f" | max err vs float64: AMD {np.nanmax(en):.2f} ulp, lifted {np.nanmax(el):.2f} ulp"
        print(s)

# special values (NaN/inf/denormal/negative/zero inputs): division and sqrtf must be bit-identical apart from NaN payload bits
try:
    na, li = load(nat, "libm_c", 4)[:n], load(lif, "libm_c", 4)[:n]
    for c, name in ((0, "a/b special x special"), (1, "sqrtf(special)")):
        x = na[:, c].view(np.uint32); y = li[:, c].view(np.uint32)
        diff = x != y; nanonly = diff & np.isnan(na[:, c]) & np.isnan(li[:, c])
        print(f"== libm_c {name}: {int(diff.sum())} differing words, of which {int(nanonly.sum())} are NaN-vs-NaN payload/sign only, {int((diff & ~nanonly).sum())} real differences")
except Exception as ex: print("libm_c", ex)
