"""python -m pantheonsim [--bin-dir | --shim-dir | --version | <vgpu arguments>]"""
import sys

from . import __version__, bin_dir, shim_dir
from ._launcher import vgpu


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--bin-dir":
        print(bin_dir())
    elif len(sys.argv) == 2 and sys.argv[1] == "--shim-dir":
        print(shim_dir())
    elif len(sys.argv) == 2 and sys.argv[1] == "--package-version":
        print(__version__)
    else:
        sys.argv[0] = "vgpu"
        vgpu()


if __name__ == "__main__":
    main()
