#!/usr/bin/env python3
"""Compare the per-workload verdicts of a simple-mode run and a turbo-mode run of the Pantheon workloads.

usage: compare_workloads.py <simple report dir> <turbo report dir> <gpu count> [label]

Each directory is a VGPU_WORKLOAD_REPORT of tests/workloads/run_pantheon_workloads.sh (results.tsv: workload, result, seconds, detail;
one <workload>.log each). Prints a Markdown table on stdout. Exit status 1 when
  * a workload passes in simple and does not pass in turbo (a finding: either a turbo bug or a documented bit-exact assumption of the workload),
  * a workload fails in both (the workload or the simulator is broken, independent of turbo), or
  * with 2 or more GPUs, all_reduce or p2p_thrasher was skipped, missing, or its log does not show the devices (a multi-GPU path that did not run).
"""
import os, re, sys

def load(d):
    rows = {}
    p = os.path.join(d, "results.tsv")
    if os.path.exists(p):
        for ln in open(p, encoding="utf-8", errors="replace"):
            f = ln.rstrip("\n").split("\t")
            if len(f) >= 3:
                rows[f[0]] = (f[1], f[2], f[3] if len(f) > 3 else "")
    return rows

def log(d, w):
    p = os.path.join(d, w + ".log")
    return open(p, encoding="utf-8", errors="replace").read() if os.path.exists(p) else ""

def multigpu_evidence(text):
    keep = [l.strip() for l in text.splitlines() if re.search(r"(?i)\b(peer|p2p|nccl|devices?|gpus?)\b", l)]
    return keep[:3]

simple_d, turbo_d, count = sys.argv[1], sys.argv[2], int(sys.argv[3])
label = sys.argv[4] if len(sys.argv) > 4 else ""
s, t = load(simple_d), load(turbo_d)
names = sorted(set(s) | set(t))
bad = []
out = ["### %s%d GPU: simple vs turbo, per workload" % (label + ", " if label else "", count), "",
       "| Workload | Simple | s | Turbo | s | Class |", "| --- | --- | ---: | --- | ---: | --- |"]
npass = {"simple": 0, "turbo": 0}
for w in names:
    a = s.get(w, ("MISSING", "0", "")); b = t.get(w, ("MISSING", "0", ""))
    ok = lambda r: r in ("PASS", "SKIP")
    if a[0] == "PASS": npass["simple"] += 1
    if b[0] == "PASS": npass["turbo"] += 1
    if a[0] == "PASS" and b[0] != "PASS" and b[0] != "SKIP":
        cls = "**TURBO-ONLY FAILURE**"; bad.append("%s: simple PASS, turbo %s (%s)" % (w, b[0], b[2]))
    elif a[0] == "SKIP" and b[0] == "SKIP": cls = "skipped in both"
    elif not ok(a[0]) and not ok(b[0]): cls = "**FAILS IN BOTH**"; bad.append("%s fails in both: %s / %s" % (w, a[0], b[0]))
    elif not ok(a[0]): cls = "simple-only failure (turbo passes)"; bad.append("%s: simple %s, turbo passes" % (w, a[0]))
    else: cls = "same"
    out.append("| %s | %s | %s | %s | %s | %s |" % (w, a[0], a[1], b[0], b[1], cls))
tot = lambda r: sum(int(v[1]) for v in r.values() if v[1].isdigit())
out += ["", "Passed: simple %d, turbo %d, of %d workloads. Total workload seconds: simple %d, turbo %d." % (npass["simple"], npass["turbo"], len(names), tot(s), tot(t))]
if count >= 2:
    out += ["", "Multi-GPU workloads (must have run on %d devices, not skipped):" % count, ""]
    for w in ("all_reduce", "p2p_thrasher"):
        for mode, d, r in (("simple", simple_d, s), ("turbo", turbo_d, t)):
            res = r.get(w, ("MISSING", "0", ""))
            ev = multigpu_evidence(log(d, w))
            out.append("- `%s` %s: %s; log: %s" % (w, mode, res[0], " / ".join(e[:110] for e in ev) or "(no device lines)"))
            if res[0] != "PASS": bad.append("%s did not run to PASS in %s mode with %d GPUs (%s)" % (w, mode, count, res[0]))
            elif not ev: bad.append("%s %s: log shows no device or peer lines" % (w, mode))
if bad:
    out += ["", "**Findings:**", ""] + ["- " + b for b in bad]
print("\n".join(out))
sys.exit(1 if bad else 0)
