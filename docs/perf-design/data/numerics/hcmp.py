#!/usr/bin/env python3
# hcmp.py a.h b.h : first (launch, allocation) whose hash differs, and how many differ
import sys
def load(p):
    d = {}
    for l in open(p):
        t = l.split()
        if len(t) == 5: d[(int(t[1][1:]), int(t[2][1:]))] = (t[3], t[4])
    return d
a, b = load(sys.argv[1]), load(sys.argv[2])
keys = sorted(set(a) & set(b))
diff = [k for k in keys if a[k] != b[k]]
print("compared", len(keys), "differ", len(diff), "only-in-a", len(set(a) - set(b)), "only-in-b", len(set(b) - set(a)))
print("first differing (launch, alloc):", diff[:8])
print("launches with a difference:", sorted({k[0] for k in diff})[:20], "...")
