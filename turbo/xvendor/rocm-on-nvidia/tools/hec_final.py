#!/usr/bin/env python3
"""Merge the sweep runs (later runs override earlier ones for the same program), attach the kernel-time ratios, print the summary."""
import re, collections, sys, glob
def load(p):
    out = {}
    for l in open(p):
        f = l.rstrip("\n").split("\t")
        if len(f) >= 3: out[f[0]] = (f + [""] * 6)[:6]
    return out
runs = [load(p) for p in ("data/hec_results_run1.tsv", "data/hec_results_run2.tsv", "data/hec_results_run3.tsv") if glob.glob(p)]
ratio = load("data/hec_ratio.tsv") if glob.glob("data/hec_ratio.tsv") else {}
final = {}
for r in runs: final.update(r)
build = {}
for l in open("data/hec/build_log.txt"):
    m = re.match(r"(\S+) build=(\S+)(.*)", l)
    if m: build[m.group(1)] = (m.group(2), m.group(3).strip())
for n, r in final.items():
    if n in ratio and ratio[n][1].startswith("MATCH") and ratio[n][5]: r[3], r[4], r[5] = ratio[n][3], ratio[n][4], ratio[n][5]
print(f"HeCBench programs attempted: {len(build)}; hipify+hipcc build ok {sum(1 for v in build.values() if v[0]=='ok')}, build failed {sum(1 for v in build.values() if v[0]=='FAIL')}, no source {sum(1 for v in build.values() if v[0]=='NOSRC')}")
c = collections.Counter(re.sub(r" rc=.*", "", r[1]) for r in final.values())
print("through the shim on the A10G:", dict(c))
for key, title in (("MATCH", "matched byte for byte (MATCH, MATCH-NaNbits, MATCH-stdout)"), ("MISMATCH", "mismatched"), ("FAIL-LIFT", "failed to lift"), ("FAIL-RUN", "failed to run"), ("FAIL-API", "unsupported API")):
    rows = sorted(r for r in final.values() if r[1].startswith(key))
    print(f"\n== {title}: {len(rows)}")
    for r in rows: print(f"  {r[0]:26s} {r[1][:14]:14s} {r[2][:100]:100s} ratio={r[5] or '-'}")
rs = sorted(float(r[5]) for r in final.values() if r[1].startswith("MATCH") and r[5])
if rs: print(f"\nkernel-time ratio (lifted/nvcc) over {len(rs)} matched programs: min {rs[0]:.2f} median {rs[len(rs)//2]:.2f} p90 {rs[int(len(rs)*0.9)]:.2f} max {rs[-1]:.2f}; <=1.2: {sum(x<=1.2 for x in rs)}")
bf = collections.Counter(re.sub(r"[0-9]+:[0-9]+", "", v[1])[:70] for v in build.values() if v[0] == "FAIL")
print("\nbuild-failure reasons:", bf.most_common(6))
