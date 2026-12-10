"""A PEP 517 build backend that packs an already built simulator into a platform wheel.

Nothing is compiled here. The input is a staged simulator, the directory scripts/package-build.sh
makes from a build tree (vgpu, bin/, shim/ and the libraries the shim's links lead to):

    scripts/package-build.sh build /tmp/stage
    PANTHEONSIM_STAGE=/tmp/stage python -m pip wheel --no-deps -w dist .

What the wheel is, and why, is in docs/packaging.md. In short:

  * One import package, `pantheonsim`, holding the launcher (Python) and `_sim/`, the staged simulator:
    `_sim/vgpu`, `_sim/shim/<soname>` and `_sim/bin/<tool>`. The shim holds real files, not links
    (a wheel cannot carry symlinks), and only the names a loader asks for (`libcudart.so.13`), not
    the development names (`libcudart.so`).
  * The distribution name follows the CUDA major the shim was built against, read from its
    libcudart: "pantheonsim" for 13, "pantheonsim-cu12" for 12. Both install the same import package,
    so install one.
  * The version is the one in CMakeLists.txt.
  * The platform tag is manylinux_<glibc>_x86_64 with <glibc> the newest glibc symbol version any
    bundled executable or library needs, read from the ELF files themselves. `auditwheel show` in CI
    checks that claim independently.

Environment (or config_settings of the same name, lower case, without the prefix):
    PANTHEONSIM_STAGE         the staged simulator (required)
    PANTHEONSIM_PLAT          override the computed platform tag (for a test)
    PANTHEONSIM_NO_PATCHELF   1: do not rewrite the libraries' RUNPATH (fake files in a test)
Python 3 standard library only, 3.8 or newer.
"""
import base64
import hashlib
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PKG_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pantheonsim")
SUMMARY = "Simulated NVIDIA and AMD GPUs on a CPU: CUDA and HIP programs run unmodified, no GPU needed"
HOME_URL = "https://github.com/pantheongpu/pantheonsim"
CLASSIFIERS = [
    "Development Status :: 4 - Beta",
    "Environment :: Console",
    "Intended Audience :: Developers",
    "License :: OSI Approved :: Apache Software License",
    "Operating System :: POSIX :: Linux",
    "Programming Language :: C++",
    "Topic :: Software Development :: Testing",
    "Topic :: Scientific/Engineering",
]
SCRIPTS = {
    # vgpu is the command. The drop-ins are prefixed: a venv's bin/ comes first on PATH once it is
    # activated, so a bare `nvidia-smi` here would hide the real one on a machine that has a driver.
    "vgpu": "pantheonsim._launcher:vgpu",
    "vgpu-nvidia-smi": "pantheonsim._launcher:nvidia_smi",
    "vgpu-rocm-smi": "pantheonsim._launcher:rocm_smi",
    "vgpu-amd-smi": "pantheonsim._launcher:amd_smi",
    "vgpu-nvcc": "pantheonsim._launcher:nvcc",
}
FIXED_DATE = (2020, 1, 1, 0, 0, 0)  # reproducible archives


class BuildError(RuntimeError):
    pass


# --------------------------------------------------------------------------- the version, the name

def cmake_version(root=ROOT):
    text = open(os.path.join(root, "CMakeLists.txt"), encoding="utf-8").read()
    m = re.search(r"^project\(pantheonsim VERSION ([0-9][0-9.]*)", text, re.M)
    if not m:
        raise BuildError("no project(pantheonsim VERSION ...) in CMakeLists.txt")
    return m.group(1)


def cuda_major(stage):
    """The CUDA major of the stage's runtime shim, from the soname of its libcudart."""
    shim = os.path.join(stage, "shim")
    majors = sorted({int(m.group(1)) for n in os.listdir(shim) for m in [re.fullmatch(r"libcudart\.so\.(\d+)", n)] if m})
    if not majors:
        raise BuildError(
            "the stage has no libcudart.so.<major> in shim/: the CUDA libraries are built only when the toolkit's headers are "
            "found. A build with no toolkit (the 'cudanone' tarballs) is not packed as a wheel; use the tarball or the "
            "conda package for it (docs/packaging.md).")
    if len(majors) > 1:
        raise BuildError("the stage has libcudart for CUDA %s: a wheel carries a build against one toolkit"
                         % " and ".join(map(str, majors)))
    return majors[0]


def distribution_name(major):
    return "pantheonsim" if major == 13 else "pantheonsim-cu%d" % major


def norm(name):
    return re.sub(r"[-_.]+", "_", name).lower()


# --------------------------------------------------------------------------- ELF, in pure Python

def _is_elf(path):
    with open(path, "rb") as f:
        return f.read(4) == b"\x7fELF"


def elf_info(path):
    """(machine, newest glibc version needed as a (major, minor) tuple or None, newest GLIBCXX string or None)."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise BuildError("%s: not a 64-bit little-endian ELF file" % path)
    machine = struct.unpack_from("<H", data, 18)[0]
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    best, cxx = None, None
    for (_name, stype, _flags, _addr, offset, _size, link, info, _align, _entsize) in sections:
        if stype != 0x6FFFFFFE:  # SHT_GNU_verneed
            continue
        strtab = sections[link][4]
        pos = offset
        for _ in range(info):
            _ver, cnt, _file, aux, nxt = struct.unpack_from("<HHIII", data, pos)
            apos = pos + aux
            for _ in range(cnt):
                _hash, _fl, _other, name_off, anext = struct.unpack_from("<IHHII", data, apos)
                end = data.index(b"\0", strtab + name_off)
                name = data[strtab + name_off:end].decode()
                m = re.fullmatch(r"GLIBC_(\d+)\.(\d+)(?:\.\d+)?", name)
                if m:
                    v = (int(m.group(1)), int(m.group(2)))
                    best = v if best is None or v > best else best
                m = re.fullmatch(r"GLIBCXX_(\d+(?:\.\d+)+)", name)
                if m:
                    t = tuple(int(x) for x in m.group(1).split("."))
                    if cxx is None or t > cxx:
                        cxx = t
                if not anext:
                    break
                apos += anext
            if not nxt:
                break
            pos += nxt
    return machine, best, ("GLIBCXX_" + ".".join(map(str, cxx)) if cxx else None)


def platform_tag(elf_files):
    """manylinux_<glibc>_x86_64 for the newest glibc any of the files needs (manylinux2014's 2.17 at the least)."""
    newest = (2, 17)
    for p in elf_files:
        machine, glibc, _ = elf_info(p)
        if machine != 62:
            raise BuildError("%s is not an x86-64 file (e_machine %d); only linux x86_64 is packaged" % (p, machine))
        if glibc and glibc > newest:
            newest = glibc
    return "manylinux_%d_%d_x86_64" % newest


# --------------------------------------------------------------------------- what goes in the wheel

def collect(stage):
    """[(path inside the wheel, bytes source: a file path, mode)] for the staged simulator."""
    if not (os.path.isfile(os.path.join(stage, "vgpu")) and os.path.isdir(os.path.join(stage, "shim"))
            and os.path.isdir(os.path.join(stage, "bin"))):
        raise BuildError("%s is not a staged simulator (no vgpu, bin/ and shim/): run scripts/package-build.sh first" % stage)
    base = "pantheonsim/_sim/"
    out = [(base + "vgpu", os.path.join(stage, "vgpu"), 0o755)]
    shim = os.path.join(stage, "shim")
    for name in sorted(os.listdir(shim)):
        # The names a loader looks for. The unversioned libX.so is a link-time name and would only
        # duplicate a file; a wheel cannot hold the symlink.
        if not re.search(r"\.so\.\d", name):
            continue
        real = os.path.realpath(os.path.join(shim, name))
        if not os.path.isfile(real):
            raise BuildError("shim/%s leads nowhere (%s)" % (name, real))
        out.append((base + "shim/" + name, real, 0o755))
    for name in sorted(os.listdir(os.path.join(stage, "bin"))):
        src = os.path.join(stage, "bin", name)
        if os.path.islink(src) or not os.path.isfile(src):
            continue  # bin/vgpu is a link to ../vgpu, which the launcher runs directly
        out.append((base + "bin/" + name, src, 0o755))
    return out


def patch_runpath(files):
    """The shims need one another (libcublas needs libcudart.so.13); the build tree's RUNPATH names a directory of
    the machine that built them. $ORIGIN is the directory they all sit in now."""
    if os.environ.get("PANTHEONSIM_NO_PATCHELF") == "1":
        return
    patchelf = shutil.which("patchelf")
    if not patchelf:
        raise BuildError("patchelf is not installed (pip install patchelf, or apt-get install patchelf)")
    for p in files:
        subprocess.check_call([patchelf, "--set-rpath", "$ORIGIN", p])


def _b64(digest):
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def metadata_text(name, version):
    readme = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "README.md"), encoding="utf-8").read()
    lines = [
        "Metadata-Version: 2.1",
        "Name: " + name,
        "Version: " + version,
        "Summary: " + SUMMARY,
        "Home-page: " + HOME_URL,
        "Author: PantheonGPU",
        "License: Apache-2.0",
        "Keywords: gpu,cuda,hip,rocm,simulator,emulator,testing",
        "Project-URL: Documentation, " + HOME_URL + "/blob/main/docs/install.md",
        "Project-URL: Source, " + HOME_URL,
        "Project-URL: Issues, " + HOME_URL + "/issues",
    ] + ["Classifier: " + c for c in CLASSIFIERS] + [
        "Requires-Python: >=3.8",
        "Description-Content-Type: text/markdown",
        "License-File: LICENSE",
        "License-File: THIRD_PARTY_NOTICES.md",
        "",
        readme,
    ]
    return "\n".join(lines)


def entry_points_text():
    return "[console_scripts]\n" + "".join("%s = %s\n" % kv for kv in SCRIPTS.items())


def _write_metadata_dir(directory, name, version):
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "METADATA"), "w", encoding="utf-8") as f:
        f.write(metadata_text(name, version))
    with open(os.path.join(directory, "entry_points.txt"), "w", encoding="utf-8") as f:
        f.write(entry_points_text())


def _setting(config_settings, key):
    env = os.environ.get("PANTHEONSIM_" + key.upper())
    if env:
        return env
    return (config_settings or {}).get(key)


def _stage(config_settings):
    stage = _setting(config_settings, "stage")
    if not stage:
        raise BuildError("set PANTHEONSIM_STAGE to the directory scripts/package-build.sh made (docs/packaging.md)")
    return os.path.abspath(stage)


def _add(zf, record, arcname, data, mode=0o644):
    info = zipfile.ZipInfo(arcname, FIXED_DATE)
    info.external_attr = (stat.S_IFREG | mode) << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    zf.writestr(info, data)
    record.append((arcname, "sha256=" + _b64(hashlib.sha256(data).digest()), str(len(data))))


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    stage = _stage(config_settings)
    version = cmake_version()
    files = collect(stage)  # first: it says "not a staged simulator" before anything else can fail
    name = distribution_name(cuda_major(stage))

    work = tempfile.mkdtemp(prefix="pantheonsim-wheel-")
    try:
        # Copies, so the stage is left as it was (patchelf edits in place).
        copies = []
        for arc, src, mode in files:
            dst = os.path.join(work, arc)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
            os.chmod(dst, mode)
            copies.append((arc, dst, mode))
        elf = [dst for arc, dst, _ in copies if _is_elf(dst)]
        patch_runpath([dst for arc, dst, _ in copies if "/shim/" in arc and _is_elf(dst)])
        plat = _setting(config_settings, "plat") or platform_tag(elf)

        dist_info = "%s-%s.dist-info" % (norm(name), version)
        wheel_name = "%s-%s-py3-none-%s.whl" % (norm(name), version, plat)
        record = []
        os.makedirs(wheel_directory, exist_ok=True)
        path = os.path.join(wheel_directory, wheel_name)
        with zipfile.ZipFile(path, "w") as zf:
            for fn in sorted(os.listdir(PKG_SRC)):
                if fn.endswith(".py"):
                    _add(zf, record, "pantheonsim/" + fn, open(os.path.join(PKG_SRC, fn), "rb").read())
            _add(zf, record, "pantheonsim/_version.py", ('__version__ = "%s"\n' % version).encode())
            for arc, dst, mode in copies:
                _add(zf, record, arc, open(dst, "rb").read(), mode)
            _add(zf, record, dist_info + "/METADATA", metadata_text(name, version).encode())
            _add(zf, record, dist_info + "/WHEEL", (
                "Wheel-Version: 1.0\nGenerator: pantheonsim_backend\nRoot-Is-Purelib: false\nTag: py3-none-%s\n" % plat).encode())
            _add(zf, record, dist_info + "/entry_points.txt", entry_points_text().encode())
            _add(zf, record, dist_info + "/top_level.txt", b"pantheonsim\n")
            for lic in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
                _add(zf, record, dist_info + "/" + lic, open(os.path.join(ROOT, lic), "rb").read())
            body = "".join("%s,%s,%s\n" % r for r in record) + "%s/RECORD,,\n" % dist_info
            info = zipfile.ZipInfo(dist_info + "/RECORD", FIXED_DATE)
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            zf.writestr(info, body.encode())
        sys.stderr.write("pantheonsim_backend: %s (%.1f MB)\n" % (wheel_name, os.path.getsize(path) / 1e6))
        return wheel_name
    finally:
        shutil.rmtree(work, ignore_errors=True)


def get_requires_for_build_wheel(config_settings=None):
    return []


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    stage = _stage(config_settings)
    collect(stage)
    name = distribution_name(cuda_major(stage))
    version = cmake_version()
    dist_info = "%s-%s.dist-info" % (norm(name), version)
    _write_metadata_dir(os.path.join(metadata_directory, dist_info), name, version)
    return dist_info


def build_sdist(sdist_directory, config_settings=None):
    raise BuildError(
        "there is no source distribution: the wheel packs a simulator built beforehand. "
        "Build from source with `make`, or use the release tarball (docs/install.md).")
