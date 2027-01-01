#!/usr/bin/env python3
"""Summarise the HeCBench sweep: build failures (server2/hipcc), shim results (rig), ratios."""
import re, collections, sys
build = {}
for l in open("data/hec/build_log.txt"):
    m = re.match(r"(\S+) build=(\S+)(.*)", l)
    if m: build[m.group(1)] = (m.group(2), m.group(3).strip())
res = {}
for l in open("data/hec_results_all.tsv"):
    f = l.rstrip("\n").split("\t")
    if len(f) >= 6: res[f[0]] = f
print(f"programs attempted: {len(build)}")
print("build (hipify + hipcc gfx1030):", dict(collections.Counter(v[0] for v in build.values())))
why = collections.Counter()
for n, (st, d) in build.items():
    if st == "FAIL": why[re.sub(r"[0-9]+:[0-9]+", "", d)[:80]] += 1
for w, c in why.most_common(8): print(f"   {c:3d}  {w}")
print("shim run:", dict(collections.Counter(re.sub(r" rc=.*", "", r[1]) for r in res.values())))
for key in ("MATCH", "MATCH-NaNbits", "MATCH-stdout", "MISMATCH", "MISMATCH-stdout", "NODATA", "FAIL-API", "FAIL-RUN", "FAIL-LIFT"):
    rows = [r for r in res.values() if r[1].startswith(key) and (key != "MATCH" or r[1] == "MATCH")]
    if not rows: continue
    print(f"\n== {key} ({len(rows)})")
    for r in sorted(rows): print(f"  {r[0]:28s} {r[2][:110]:110s} lifted_ms={r[3] or '-':>9} cuda_ms={r[4] or '-':>9} ratio={r[5] or '-'}")
blk = collections.Counter()
for r in res.values():
    if r[1] == "FAIL-LIFT":
        for m in re.findall(r"unsupported instruction (\S+)", r[2]): blk[m] += 1
        for m in re.findall(r"(explicit kernarg|wave64|VOP3 modifiers|decode:[^;]{0,40})", r[2]): blk[m] += 1
print("\nlift blockers:", blk.most_common(20))
