// Tesla T4 (sm_75), FP16 attention context at 9 tokens (K = 9): ranges 0-2, 3-5, 6-8, each in k order, then (r0 + r1) + r2.
// Not probed: the one layout, of those evaluated against the card's saved outputs, that reproduced every element (2026-12-22 records).
// Written by tools/cublas_recorded/tree_inc.py from the layout's matrix of sub-sum sizes.
{0, 1}, {3, 4}, {6, 7}, {2, 9}, {5, 10}, {8, 11}, {12, 13}, {14, 15},
