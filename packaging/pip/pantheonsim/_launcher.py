"""The console scripts. Each one replaces this process with the bundled tool, found relative to this file.

`vgpu` locates its simulated libraries as the `shim/` directory beside its own executable, so it has to
be run from where the wheel put it (not copied, not wrapped in a shell script that moves it): `os.execv`
on the real path does that, and leaves no Python process behind. VGPU_SHIM_DIR is set for the tool and
for anything it starts (the drop-in scripts and programs that read it); the simulated libraries are
deliberately not put on LD_LIBRARY_PATH, which would swap them in for every program the shell runs
afterwards. `vgpu run` does that for the program it starts.
"""
import os
import sys

from . import _SIM


def _tool(name):
    return os.path.join(_SIM, name)


def _exec(path, argv0, args):
    if not os.path.isfile(path):
        sys.stderr.write("pantheonsim: %s is missing from this installation (%s); reinstall the package\n" % (name_of(path), path))
        sys.exit(127)
    os.environ["VGPU_SHIM_DIR"] = os.path.join(_SIM, "shim")
    try:
        os.execv(path, [argv0] + list(args))
    except OSError as e:  # a wheel unpacked without its executable bit, a noexec mount
        sys.stderr.write("pantheonsim: cannot run %s: %s\n" % (path, e))
        sys.exit(126)


def name_of(path):
    return os.path.basename(path)


def vgpu():
    _exec(_tool("vgpu"), "vgpu", sys.argv[1:])


def _drop_in(script):
    # The scripts in bin/ find the executable beside them or one level up; `exec -a` names the process.
    _exec(_tool(os.path.join("bin", script)), script, sys.argv[1:])


def nvidia_smi():
    _drop_in("nvidia-smi")


def rocm_smi():
    _drop_in("rocm-smi")


def amd_smi():
    _drop_in("amd-smi")


def nvcc():
    _drop_in("nvcc")
