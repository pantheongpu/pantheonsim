#!/usr/bin/env python3
"""Make a copy of the recipe that builds the checkout instead of the release tarball.

The recipe in packaging/conda/recipe is what goes to conda-forge: its source is the GitHub release tarball of its
version, with the sha256. A pull request has no release, so CI builds a copy whose source is a directory (a `git archive`
of the commit under test); everything else is the recipe unchanged.

    ci_recipe.py <source-dir> <out-dir>      writes <out-dir>/meta.yaml and the recipe's other files
"""
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def local_meta(meta, src):
    new, n = re.subn(r"^source:\n  url: .*\n  sha256: .*\n", "source:\n  path: %s\n" % src, meta, count=1, flags=re.M)
    if n != 1:
        raise SystemExit("ci_recipe: the recipe's source: block is not a url and a sha256")
    return new


def main(argv):
    if len(argv) != 3:
        raise SystemExit(__doc__)
    src, out = os.path.abspath(argv[1]), os.path.abspath(argv[2])
    recipe = os.path.join(HERE, "recipe")
    shutil.copytree(recipe, out, dirs_exist_ok=True)
    with open(os.path.join(recipe, "meta.yaml")) as f:
        meta = f.read()
    with open(os.path.join(out, "meta.yaml"), "w") as f:
        f.write(local_meta(meta, src))


if __name__ == "__main__":
    main(sys.argv)
