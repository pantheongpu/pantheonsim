#!/usr/bin/env python3
"""The pinned vector files of the opt-in AMD matrix-core models are what their generators write (seconds, no build, Python 3 standard
library only): amd/tests/data/mfma_models/vectors.txt from `tools/mfma-models/model_ref.py gen --n 60 --seed 1`, and
amd/tests/data/mfma_models/paper_directed.txt from `tools/mfma-models/paper_directed.py`. A change to a generator that is not followed by
the regenerated file (or the other way round) fails here, not in a test that reads one of them.
Usage: check_mfma_vectors.py [repo-root]
"""
import os
import subprocess
import sys
import tempfile


def main():
    root = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data = os.path.join(root, "amd", "tests", "data", "mfma_models")
    tools = os.path.join(root, "tools", "mfma-models")
    jobs = [
        ("vectors.txt", [sys.executable, os.path.join(tools, "model_ref.py"), "gen", "@", "--n", "60", "--seed", "1"]),
        ("paper_directed.txt", [sys.executable, os.path.join(tools, "paper_directed.py"), "@"]),
    ]
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, cmd in jobs:
            out = os.path.join(tmp, name)
            subprocess.run([out if a == "@" else a for a in cmd], check=True, cwd=tools, stdout=subprocess.DEVNULL)
            with open(out, encoding="utf-8") as f, open(os.path.join(data, name), encoding="utf-8") as g:
                want, have = f.read().splitlines(), g.read().splitlines()
            if want != have:
                bad += 1
                n = next((i for i, (x, y) in enumerate(zip(want, have)) if x != y), min(len(want), len(have)))
                print("%s differs from its generator at line %d (generator %d lines, file %d)" % (name, n + 1, len(want), len(have)))
            else:
                print("%s: %d lines, as written by its generator" % (name, len(have)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
