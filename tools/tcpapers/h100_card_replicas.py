#!/usr/bin/env python3
"""Replicas that hold the H100 session's recorded data (nvidia/tests/data/tcpapers/fp8-card/h100.*) and the RTX PRO 6000's mma_forms hash to rules, with no GPU.
Python ports, not simulator runs. Needs no packages; run with python3 -I.  See docs/accuracy/followups-h100-native-checks.md.

  h100_card_replicas.py <repository root>      exit 1 on any change

  1. nvidia/tests/e2e/mma_forms.cu's `s8_m16n8k32_satfinite` (inputs and FNV hash re-implemented): an int8 m16n8k32 .satfinite that clamps after every 16 products of K
     (what the simulator does for every profile, the RTX 3060's rule) gives the RTX 3060's hash 4168a5c5ce5afb48; one clamp after the whole K gives the hash the RTX PRO 6000
     (sm_120) card recorded, 78eaef8c79913f66. Nothing here says what an H100 does: its mma_forms log was not kept.
  2. the first 200 vectors of each H100 mma.sync file (f32 and f16 accumulator) through khattak_fp8_model.py's `via_f16` rule and of each wgmma file through its `h100` rule.
"""
import gzip
import importlib.util
import os
import sys
import tempfile

M=0xFFFFFFFF
def mix(x):
    x^=x>>16; x=(x*0x7feb352d)&M; x^=x>>15; x=(x*0x846ca68b)&M; x^=x>>16; return x
def H(seed,lane,idx): return mix(((seed*0x9E3779B9)&M) ^ mix((lane*131+idx*7919+17)&M))
def s8(w,i):
    v=(w>>(8*i))&255; return v-256 if v>127 else v
def sat(x): return max(-2**31,min(2**31-1,x))
def i32(u): return u-2**32 if u>=2**31 else u
def fnv(vals):
    h=1469598103934665603
    for v in vals:
        for b in range(8):
            h^=(v>>(8*b))&255; h=(h*1099511628211)&0xFFFFFFFFFFFFFFFF
    return h
def run(rule,groups=None):
    h=1469598103934665603
    for seed in (1,2,3):
        out=[0]*(32*4)
        for lane in range(32):
            g,t=lane>>2,lane&3
            a=[H(seed,lane,i) for i in range(4)]; b=[H(seed+7,lane,i) for i in range(2)]
            c=[]
            for i in range(4):
                hh=H(seed+13,lane,i); c.append(((0x7FFFF000+(hh>>20)) if hh&1 else (0x80000FFF-(hh>>20)))&M)
            # need the whole matrix: A[row][k], B[k][col] from all lanes
            out[lane*4:lane*4+4]=[0]*4
        # build matrices
        A=[[0]*32 for _ in range(16)]; B=[[0]*8 for _ in range(32)]; C=[[0]*8 for _ in range(16)]
        for lane in range(32):
            g,t=lane>>2,lane&3
            a=[H(seed,lane,i) for i in range(4)]; b=[H(seed+7,lane,i) for i in range(2)]
            for e in range(4):
                A[g][t*4+e]=s8(a[0],e); A[g+8][t*4+e]=s8(a[1],e); A[g][16+t*4+e]=s8(a[2],e); A[g+8][16+t*4+e]=s8(a[3],e)
                B[t*4+e][g]=s8(b[0],e); B[16+t*4+e][g]=s8(b[1],e)
            for i in range(4):
                hh=H(seed+13,lane,i); cv=i32(((0x7FFFF000+(hh>>20)) if hh&1 else (0x80000FFF-(hh>>20)))&M)
                C[g+(8 if i>=2 else 0)][2*t+(i&1)]=cv
        out=[0]*128
        for lane in range(32):
            g,t=lane>>2,lane&3
            for i in range(4):
                r=g+(8 if i>=2 else 0); col=2*t+(i&1)
                acc=C[r][col]
                prods=[A[r][k]*B[k][col] for k in range(32)]
                acc=rule(acc,prods)
                out[lane*4+i]=acc&M
        h^=(fnv(out)+seed)&0xFFFFFFFFFFFFFFFF; h=(h*1099511628211)&0xFFFFFFFFFFFFFFFF
    return h

def blocks(n):
    def r(acc, p):
        for s in range(0, 32, n):
            acc = sat(acc + sum(p[s:s + n]))
        return acc
    return r


def one_clamp(acc, p):
    return sat(acc + sum(p))


def check_s8():
    bad = 0
    for name, rule, want in (("clamp every 16 products (simulator, RTX 3060)", blocks(16), 0x4168a5c5ce5afb48), ("one clamp after the whole K (RTX PRO 6000)", one_clamp, 0x78eaef8c79913f66)):
        got = run(rule)
        flag = "ok" if got == want else "FAIL"
        bad += flag == "FAIL"
        print("%s: s8_m16n8k32_satfinite, %s: %016x (want %016x)" % (flag, name, got, want))
    return bad


def check_vectors(root):
    spec = importlib.util.spec_from_file_location("khattak_fp8_model", os.path.join(root, "tools/tcpapers/khattak_fp8_model.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    data = os.path.join(root, "nvidia/tests/data/tcpapers/fp8-card")
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for kind, model, zc, accs in (("mma", "via_f16", False, ("fp32", "fp16")), ("wgmma", "h100", True, ("fp32",))):
            for fmt in ("e4m3", "e5m2"):
                for acc in accs:
                    name = "h100.%s.%s.%s.txt" % (kind, fmt, acc)
                    path = os.path.join(tmp, name)
                    with gzip.open(os.path.join(data, name + ".gz"), "rt") as f, open(path, "w") as o:
                        for i, line in enumerate(f):
                            if i >= 400:
                                break
                            o.write(line)
                    got, n = m.count(path, fmt, model, 200, zc)
                    flag = "ok" if got == n and n >= 50 else "FAIL"
                    bad += flag == "FAIL"
                    print("%s: %s %s: %d of %d finite vectors, %s" % (flag, name, model, got, n, "bit for bit" if got == n else "NOT bit for bit"))
    return bad


def check_h100_log(root):
    """The H100's own recorded mma_forms output (nvidia/tests/data/card/h100/logs/native/mma_forms.txt.gz, 2026-12-15): the one failing form
    and its card hash must be the one-clamp rule's hash, and the one-clamp replica must give it. Measured on an H100 80GB HBM3 (sm_90)."""
    with gzip.open(os.path.join(root, "nvidia/tests/data/card/h100/logs/native/mma_forms.txt.gz"), "rt", errors="replace") as f:
        lines = [l for l in f.read().splitlines() if l.startswith("FAIL")]
    want = ["FAIL s8_m16n8k32_satfinite: 78eaef8c79913f66, the RTX 3060 gives 4168a5c5ce5afb48", "FAIL: 122 of 123 mma forms match the RTX 3060"]
    ok = lines == want and run(one_clamp) == 0x78eaef8c79913f66
    print("%s: H100 mma_forms log: exactly one form fails (s8_m16n8k32_satfinite, card 78eaef8c79913f66 = one clamp after the whole K)" % ("ok" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    sys.exit(1 if check_s8() + check_vectors(root) + check_h100_log(root) else 0)
