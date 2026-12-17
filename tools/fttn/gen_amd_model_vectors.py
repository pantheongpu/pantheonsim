#!/usr/bin/env python3
"""Random f16 x f16 + f32 inputs of every class tools/mfma-models/model_ref.py knows (K = 16, no infinities or NaNs), in the vector file format of
tools/numerics/block_fma.py, for tools/fttn/amd_matrix_probe.cpp on a card. The count is per class; the seed fixes them.

  gen_amd_model_vectors.py <out> [per-class=300] [seed=730]

Our own script. Run it with python3 -I.
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mfma-models"))
import model_ref as M  # noqa: E402

CLASSES = (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11)


def main():
    out = sys.argv[1]
    per = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    r = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 730)
    n = 0
    with open(out, "w") as f:
        for cls in CLASSES:
            for _ in range(per):
                ac, bc, c, a, b = M.make(r, "cdna3", "h", "h", 16, cls)
                if c != c or abs(c) == float("inf") or any(x != x or abs(x) == float("inf") for x in a + b):
                    continue
                f.write(" ".join("%04x" % x for x in ac) + " | " + " ".join("%04x" % x for x in bc) + " | %08x\n" % M.f32bits(c))
                n += 1
    print("%d inputs" % n)


if __name__ == "__main__":
    main()
