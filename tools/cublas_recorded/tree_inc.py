#!/usr/bin/env python3
"""Write the summation tree a pairwise probe recovered as rows of a C++ table.

tree_inc.py <L.npz> <out.inc> <header line>

The rows are the table nvidia/src/cublas_recorded.hpp reads (cublas_recorded_tree_<arch>.inc).

L.npz holds L, the K x K matrix of lowest-common-ancestor sizes the probe measured (L[i][j] = how many of the K terms
are in the smallest sub-sum that holds both term i and term j; the diagonal is 1). The tree is rebuilt from it bottom
up (all pairs whose LCA has s terms join one node of s terms). Only binary trees are written: every node one f32
addition of two sub-sums. Leaves are 0..K-1 (the products in k order), node i is K + i, nodes are listed children
first, the root last: one row {left, right} per node."""
import sys

import numpy as np

L = np.load(sys.argv[1])['L']
K = L.shape[0]
parent = list(range(K))


def find(u):
    while parent[u] != u:
        parent[u] = parent[parent[u]]
        u = parent[u]
    return u


nid = {u: u for u in range(K)}   # union-find root -> node id
size = {u: 1 for u in range(K)}
rows = []
for s in sorted(set(L[np.triu_indices(K, 1)].tolist())):
    pi, pj = np.nonzero(np.triu(L == s, 1))
    tp = {}

    def tf(u):
        while tp.setdefault(u, u) != u:
            u = tp[u]
        return u
    for i, j in zip(pi.tolist(), pj.tolist()):
        a, b = tf(find(i)), tf(find(j))
        if a != b:
            tp[b] = a
    groups = {}
    for r in tp:
        groups.setdefault(tf(r), set()).add(r)
    for rep, roots in groups.items():
        if len(roots) < 2:
            continue
        if len(roots) != 2:
            raise SystemExit('node of %d sub-sums at size %d: not a binary tree' % (len(roots), s))
        tot = sum(size[k] for k in roots)
        if tot != s:
            raise SystemExit('LCA sizes inconsistent at size %d' % s)
        a, b = sorted(roots, key=lambda r: nid[r])
        rows.append((nid[a], nid[b]))
        new = K + len(rows) - 1
        for k in roots:
            parent[k] = rep
        nid[rep] = new
        size[rep] = tot
if len(rows) != K - 1 or size[find(0)] != K:
    raise SystemExit('not one tree over all %d terms' % K)
with open(sys.argv[2], 'w') as f:
    for line in sys.argv[3].split('\\n'):
        f.write('// ' + line + '\n')
    for i in range(0, len(rows), 8):
        f.write(' '.join('{%d, %d},' % r for r in rows[i:i + 8]) + '\n')
print('%s: K %d, %d binary nodes' % (sys.argv[2], K, len(rows)))
