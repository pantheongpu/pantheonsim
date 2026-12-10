"""PantheonSim: simulated NVIDIA and AMD GPUs on a CPU. The simulator is bundled in this package.

`vgpu` (the console script) is the command; this module says where the bundled files are.
"""
import os

try:
    from ._version import __version__
except ImportError:  # running from a source checkout, not from an installed wheel
    __version__ = "0+unknown"

_SIM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_sim")


def sim_dir():
    """The directory that holds `vgpu`, `shim/` and `bin/` (the layout of scripts/package-build.sh)."""
    return _SIM


def shim_dir():
    """The simulated libraries, under their real sonames (libcuda.so.1, libcudart.so.13, ...)."""
    return os.path.join(_SIM, "shim")


def bin_dir():
    """The drop-in tools under their own names (nvidia-smi, rocm-smi, amd-smi, nvcc): not on PATH by default."""
    return os.path.join(_SIM, "bin")


def vgpu_path():
    return os.path.join(_SIM, "vgpu")
