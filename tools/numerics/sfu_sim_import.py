#!/usr/bin/env python3
"""Reduce the recorded A100 outputs of SFU-Sim (Xie and Su, arXiv 2611.13879; github.com/hzX40000000/SFU-Sim, MIT licence,
test/offline/a100_sm80.tsv) to nvidia/tests/data/mufu/sfu-sim.a100.vectors.txt: every row of the 8 single-precision and 2 double-precision
paths, every 16th half pattern of the two half paths, and the FNV-1a 64 hash of all 65,536 results of each half path (the hash the
other MUFU half files use: 32-bit words, in operand order).   Usage: sfu_sim_import.py a100_sm80.tsv > sfu-sim.a100.vectors.txt"""
import sys
FNV_BASIS, FNV_PRIME, M = 0xcbf29ce484222325, 0x100000001b3, (1 << 64) - 1
rows = {}
for line in open(sys.argv[1]):
    if line.startswith("#") or line.startswith("ptx_path"):
        continue
    p, i, o = line.split()
    rows.setdefault(p, []).append((int(i, 16), int(o, 16)))
print("""# SFU-Sim's recorded outputs of an NVIDIA A100-SXM4-40GB (sm_80), the PTX approximate paths. NOT measured by this project: Haozhi Xie and Tao Su,
# "SFU-Sim: Bit-Exact Reverse Engineering of NVIDIA MUFU and Validation of PTX Paths", arXiv:2611.13879 (2026-11-10), test/offline/a100_sm80.tsv
# of https://github.com/hzX40000000/SFU-Sim (MIT licence, (c) 2026 SFU-Sim contributors; see THIRD_PARTY_NOTICES.md). Provenance class:
# documented (a published third-party measurement; the rows are theirs, reduced by tools/numerics/sfu_sim_import.py).
# "= <ptx path>" starts a section; a row is "<operand bits> <result bits>" (16, 32 or 64 bits as the path's register width). Single and double
# paths: every row of the source. Half paths: every 16th pattern (0, 16, ...); "= hash <path>" gives the FNV-1a 64 hash of all 65,536 results
# (32-bit words, operand order).""")
for p in sorted(rows):
    r = rows[p]
    if p.endswith("f16"):
        assert [i for i, _ in r] == list(range(65536))
        h = FNV_BASIS
        for _, o in r:
            h = ((h ^ o) * FNV_PRIME) & M
        w = 4
        print(f"= hash {p}\n{h:016x}")
        r = r[::16]
    else:
        w = 16 if p.endswith("f64") else 8
    print(f"= {p}")
    for i, o in r:
        print(f"{i:0{w}x} {o:0{w}x}")
