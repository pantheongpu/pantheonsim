#!/usr/bin/env python3
"""Random f16 x f16 + f32 inputs of every class tools/mfma-models/model_ref.py knows (K = 16, no infinities or NaNs), in the vector file format of
tools/numerics/block_fma.py, for tools/fttn/amd_matrix_probe.cpp on a card. The count is per class; the seed fixes them.

  gen_amd_model_vectors.py <out> [per-class=300] [seed=730] [format=h] [K=16] [special=0]

format: h binary16, b bfloat16, e / g the FNUZ fp8 / bf8 codes, F xf32 (written as the binary32 word the instruction reads); K is the form's k;
special=1 adds class 8, the infinity and NaN inputs (and C), whose words the card's model is checked on too (a NaN by "is a NaN").

Our own script. Run it with python3 -I.
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mfma-models"))
import model_ref as M  # noqa: E402

CLASSES = (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11)


def word(fmt, code):
    if fmt == "F":   # 19-bit code to the binary32 word with the same top bits
        return ((code >> 18) & 1) << 31 | ((code >> 10) & 255) << 23 | (code & 1023) << 13
    return code


def main():
    out = sys.argv[1]
    per = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    r = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 730)
    fmt = sys.argv[4] if len(sys.argv) > 4 else "h"
    K = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    special = len(sys.argv) > 6 and sys.argv[6] == "1"
    classes = CLASSES + ((8,) if special else ())
    wd = 8 if fmt == "F" else 4 if fmt in "hb" else 2
    n = 0
    with open(out, "w") as f:
        for cls in classes:
            for _ in range(per):
                ac, bc, c, a, b = M.make(r, "cdna3", fmt, fmt, K, cls)
                if not special and (c != c or abs(c) == float("inf") or any(x != x or abs(x) == float("inf") for x in a + b)):
                    continue
                pat = "%0" + str(wd) + "x"
                f.write(" ".join(pat % word(fmt, x) for x in ac) + " | " + " ".join(pat % word(fmt, x) for x in bc) + " | %08x\n" % M.f32bits(c))
                n += 1
    print("%d inputs" % n)


if __name__ == "__main__":
    main()
