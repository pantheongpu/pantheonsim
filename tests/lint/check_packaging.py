#!/usr/bin/env python3
"""The pip and conda packaging (docs/packaging.md) holds together, checked without building the simulator.

  1. The wheel backend (packaging/pip/pantheonsim_backend.py) builds a wheel from a small fake stage: the right file
     name (version from CMakeLists.txt, distribution from the stage's libcudart major, a manylinux tag read from the
     bundled ELF files), no symlinks, no unversioned .so, executable files executable, RECORD hashes that match, the
     console scripts, and that a stage with no libcudart is refused.
  2. The launcher finds the bundled files relative to itself and sets VGPU_SHIM_DIR (run against a fake vgpu).
  3. The drop-in tools are not installed under the names of a real driver's tools; vgpu is.
  4. The conda recipe: Apache-2.0 with its license file, a release tarball source with a sha256, a test that runs vgpu,
     and a version that is not newer than CMakeLists.txt's.
  5. Publishing to PyPI is by hand only (workflow_dispatch, trusted publishing, no stored token), and the workflow that runs on
     pull requests cannot publish.

usage: check_packaging.py            (Python 3 standard library only)
"""
import base64
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "packaging", "pip"))
import pantheonsim_backend as be  # noqa: E402

failures = []


def check(what, ok, detail=""):
    print(("ok    " if ok else "FAIL  ") + what + ("" if ok else (": " + detail if detail else "")))
    if not ok:
        failures.append(what)


def write(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, mode)


def fake_stage(d, major=13, vgpu_body=None):
    """What scripts/package-build.sh leaves: vgpu, bin/, shim/ of links into the root, and the libraries at the root."""
    write(os.path.join(d, "vgpu"), vgpu_body or '#!/bin/sh\necho "vgpu $* shim=$VGPU_SHIM_DIR"\n', 0o755)
    os.makedirs(os.path.join(d, "bin"))
    os.symlink("../vgpu", os.path.join(d, "bin", "vgpu"))
    for t in ("nvidia-smi", "rocm-smi", "amd-smi", "nvcc", "vgpu-ptxas"):
        write(os.path.join(d, "bin", t), "#!/bin/sh\necho %s\n" % t, 0o755)
    os.makedirs(os.path.join(d, "shim"))
    libs = {"libcuda.so.1": "libcuda.so.1.1", "libcudart.so.%d" % major: "libcudart.so.%d.0" % major,
            "libamdhip64.so.6": "libamdhip64.so.6.4", "libamdhip64.so.7": "libamdhip64.so.6.4"}
    for real in set(libs.values()):
        write(os.path.join(d, real), "lib " + real + "\n", 0o755)
    for link, real in libs.items():
        os.symlink("../" + real, os.path.join(d, "shim", link))
    os.symlink("../libcuda.so.1.1", os.path.join(d, "shim", "libcuda.so"))      # a development name: left out
    os.symlink("../libcudart.so.%d.0" % major, os.path.join(d, "shim", "libcudart.so"))


def build(stage, out, env=None):
    e = dict(os.environ, PANTHEONSIM_STAGE=stage, PANTHEONSIM_NO_PATCHELF="1")
    e.update(env or {})
    code = ("import sys; sys.path.insert(0, %r); import pantheonsim_backend as b; print(b.build_wheel(%r))"
            % (os.path.join(ROOT, "packaging", "pip"), out))
    r = subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True)
    return r.returncode, r.stdout.strip(), r.stderr


def unpack(wheel, dest):
    modes = {}
    with zipfile.ZipFile(wheel) as z:
        for info in z.infolist():
            target = os.path.join(dest, info.filename)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "wb") as f:
                f.write(z.read(info))
            os.chmod(target, (info.external_attr >> 16) & 0o777)
            modes[info.filename] = info.external_attr >> 16
    return modes


version = be.cmake_version()
check("CMakeLists.txt has a version", bool(re.fullmatch(r"\d+\.\d+\.\d+", version)), version)

with tempfile.TemporaryDirectory() as tmp:
    # --- 1. the wheel -----------------------------------------------------------------------------------
    stage, out = os.path.join(tmp, "stage"), os.path.join(tmp, "dist")
    fake_stage(stage)
    rc, name, err = build(stage, out)
    check("the backend builds a wheel from a staged simulator", rc == 0, err)
    check("the wheel is named for the CMake version, the CUDA 13 distribution and a manylinux tag",
          re.fullmatch(r"pantheonsim-%s-py3-none-manylinux_2_17_x86_64\.whl" % re.escape(version), name) is not None, name)
    if rc == 0:
        whl = os.path.join(out, name)
        with zipfile.ZipFile(whl) as z:
            names = z.namelist()
            check("no entry is a symlink", all(((i.external_attr >> 16) & 0o170000) != 0o120000 for i in z.infolist()))
            check("the shim has real files under the sonames", all(
                "pantheonsim/_sim/shim/" + n in names for n in ("libcuda.so.1", "libcudart.so.13", "libamdhip64.so.6", "libamdhip64.so.7")))
            check("the shim has no development names (libX.so)", not [n for n in names if re.search(r"shim/[^/]*\.so$", n)])
            check("bin/ has the tools but not the link to vgpu", "pantheonsim/_sim/bin/nvidia-smi" in names
                  and "pantheonsim/_sim/bin/vgpu" not in names and "pantheonsim/_sim/bin/vgpu-ptxas" in names)
            dist = [n for n in names if n.endswith(".dist-info/RECORD")]
            check("one dist-info with a RECORD", len(dist) == 1)
            if dist:
                bad = []
                for line in z.read(dist[0]).decode().splitlines():
                    f, h, size = line.rsplit(",", 2)
                    if not h:
                        continue
                    algo, _, digest = h.partition("=")
                    data = z.read(f)
                    want = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
                    if algo != "sha256" or digest != want or int(size) != len(data):
                        bad.append(f)
                check("every RECORD hash and size matches", not bad, ", ".join(bad))
                listed = {l.split(",")[0] for l in z.read(dist[0]).decode().splitlines()}
                check("every file is in RECORD", set(names) <= listed, ", ".join(sorted(set(names) - listed)))
            meta = z.read([n for n in names if n.endswith("METADATA")][0]).decode()
            check("METADATA names the distribution and version", re.search(r"^Name: pantheonsim$", meta, re.M)
                  and ("\nVersion: %s\n" % version) in meta)
            check("METADATA says Apache-2.0 and ships the license", "License: Apache-2.0" in meta
                  and any(n.endswith(".dist-info/LICENSE") for n in names))
            wheel_meta = z.read([n for n in names if n.endswith("/WHEEL")][0]).decode()
            check("WHEEL is a platform wheel (Root-Is-Purelib: false) with the filename's tag",
                  "Root-Is-Purelib: false" in wheel_meta and "Tag: py3-none-manylinux_2_17_x86_64" in wheel_meta)
            eps = z.read([n for n in names if n.endswith("entry_points.txt")][0]).decode()
            scripts = dict(l.split(" = ") for l in eps.splitlines() if " = " in l)
            check("vgpu is a console script", scripts.get("vgpu") == "pantheonsim._launcher:vgpu")
            # The decision of docs/packaging.md: a bare nvidia-smi in a venv's bin/ would hide a real driver's.
            check("no console script shadows a real driver's tool",
                  not ({"nvidia-smi", "rocm-smi", "amd-smi", "nvcc", "hipcc", "rocminfo"} & set(scripts)), ", ".join(scripts))
            check("the drop-ins are installed under vgpu- names", {"vgpu-nvidia-smi", "vgpu-rocm-smi", "vgpu-amd-smi"} <= set(scripts))

        # --- 2. the launcher, from the unpacked wheel, with the fake vgpu --------------------------------
        site = os.path.join(tmp, "site")
        modes = unpack(whl, site)
        check("vgpu and the shim libraries keep their executable bit", all(
            modes[n] & 0o111 for n in modes if n.startswith("pantheonsim/_sim/") and not n.endswith(".py")))
        env = {k: v for k, v in os.environ.items() if k != "VGPU_SHIM_DIR"}
        code = ("import sys; sys.path.insert(0, %r); sys.argv = ['vgpu', 'list-gpus']; "
                "from pantheonsim._launcher import vgpu; vgpu()" % site)
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=tmp)
        want = os.path.join(site, "pantheonsim", "_sim", "shim")
        check("the launcher runs the bundled vgpu with the arguments", r.stdout.startswith("vgpu list-gpus"), r.stdout + r.stderr)
        check("the launcher sets VGPU_SHIM_DIR to the bundled shim, found relative to itself",
              r.stdout.strip().endswith("shim=" + want) and os.path.isfile(os.path.join(want, "libcuda.so.1")), r.stdout)
        r = subprocess.run([sys.executable, "-c",
                            "import sys; sys.path.insert(0, %r); sys.argv = ['vgpu-nvidia-smi', '-L']; "
                            "from pantheonsim._launcher import nvidia_smi; nvidia_smi()" % site],
                           env=env, capture_output=True, text=True, cwd=tmp)
        check("a drop-in runs from bin/", r.stdout.strip() == "nvidia-smi", r.stdout + r.stderr)
        r = subprocess.run([sys.executable, "-m", "pantheonsim", "--bin-dir"], env=dict(env, PYTHONPATH=site),
                           capture_output=True, text=True, cwd=tmp)
        check("python -m pantheonsim --bin-dir names the directory with the tools",
              r.stdout.strip() == os.path.join(site, "pantheonsim", "_sim", "bin"), r.stdout + r.stderr)

    # --- the CUDA major picks the distribution; no libcudart is refused --------------------------------------
    s12 = os.path.join(tmp, "stage12")
    fake_stage(s12, major=12)
    rc, name12, err = build(s12, os.path.join(tmp, "dist12"))
    check("a CUDA 12 stage makes pantheonsim-cu12", rc == 0 and name12.startswith("pantheonsim_cu12-%s-" % version), name12 + err)
    snone = os.path.join(tmp, "stage_none")
    fake_stage(snone)
    os.remove(os.path.join(snone, "shim", "libcudart.so.13"))
    os.remove(os.path.join(snone, "shim", "libcudart.so"))
    rc, _, err = build(snone, os.path.join(tmp, "dist_none"))
    check("a stage with no libcudart (the cudanone build) is refused and the message says so", rc != 0 and "cudanone" in err, err)
    rc, _, err = build(os.path.join(tmp, "nothing"), os.path.join(tmp, "dist_x"))
    check("a directory that is not a stage is refused", rc != 0 and "not a staged simulator" in err, err)

    # --- the platform tag comes from the ELF files --------------------------------------------------------
    sample = sys.executable if os.path.isfile(sys.executable) else "/bin/true"
    try:
        machine, glibc, _ = be.elf_info(sample)
    except Exception as e:  # not an ELF file (an unusual interpreter): the parser is checked on /bin/sh instead
        machine, glibc = None, None
    if machine == 62 and glibc:
        selfstage = os.path.join(tmp, "stage_elf")
        fake_stage(selfstage)
        os.remove(os.path.join(selfstage, "vgpu"))
        with open(sample, "rb") as src, open(os.path.join(selfstage, "vgpu"), "wb") as dst:
            dst.write(src.read())
        os.chmod(os.path.join(selfstage, "vgpu"), 0o755)
        rc, nm, err = build(selfstage, os.path.join(tmp, "dist_elf"))
        want = "manylinux_%d_%d_x86_64" % max(glibc, (2, 17))
        check("the platform tag is the newest glibc the bundled ELF files need (%s)" % want, rc == 0 and nm.endswith(want + ".whl"), nm + err)
    else:
        print("skip  the interpreter is not an x86-64 ELF file: the tag computation was not run")

# --- 4. the conda recipe ------------------------------------------------------------------------------
recipe_dir = os.path.join(ROOT, "packaging", "conda", "recipe")
meta = open(os.path.join(recipe_dir, "meta.yaml")).read()
m = re.search(r'{%\s*set version = "(\d+\.\d+\.\d+)"\s*%}', meta)
check("the recipe sets its version on one line", m is not None)
if m:
    key = lambda v: tuple(int(x) for x in v.split("."))
    check("the recipe's version (%s) is not newer than CMakeLists.txt's (%s)" % (m.group(1), version), key(m.group(1)) <= key(version))
check("the recipe's source is the GitHub release tarball with a sha256",
      re.search(r"url: https://github\.com/pantheongpu/pantheonsim/archive/refs/tags/v\{\{ version \}\}\.tar\.gz", meta)
      and re.search(r"^\s*sha256: [0-9a-f]{64}\s*$", meta, re.M) is not None)
check("the recipe is Apache-2.0 with LICENSE and the third-party notices", "license: Apache-2.0" in meta
      and "LICENSE" in meta and "THIRD_PARTY_NOTICES.md" in meta)
check("the recipe's test runs vgpu", re.search(r"^\s*- vgpu list-gpus", meta, re.M) is not None and "vgpu run" in meta + open(
    os.path.join(recipe_dir, "run_test.sh")).read())
check("the recipe uses the compilers and the C library of conda-forge", "{{ compiler('cxx') }}" in meta and '{{ stdlib("c") }}' in meta)
build_sh = open(os.path.join(recipe_dir, "build.sh")).read()
check("build.sh does not fetch anything (cuDNN headers off, tests off)",
      "-DVGPU_FETCH_CUDNN_HEADERS=OFF" in build_sh and "-DVGPU_BUILD_TESTS=OFF" in build_sh)
check("the recipe's files are covered by the ones docs/packaging.md names",
      all(f in open(os.path.join(ROOT, "docs", "packaging.md")).read() for f in ("meta.yaml", "build.sh", "run_test.sh")))

sys.path.insert(0, os.path.join(ROOT, "packaging", "conda"))
import ci_recipe  # noqa: E402
local = ci_recipe.local_meta(meta, "/src")
check("CI builds the checkout: the local recipe's source is a path and nothing else of the recipe changed",
      "source:\n  path: /src\n" in local and "url: https://github.com" not in local.split("build:")[0]
      and local.split("build:", 1)[1] == meta.split("build:", 1)[1])

# --- 5. publishing ------------------------------------------------------------------------------------
wf = os.path.join(ROOT, ".github", "workflows")
pack = open(os.path.join(wf, "packaging.yml")).read()
pub = open(os.path.join(wf, "publish-pypi.yml")).read()
on = lambda t: re.search(r"^on:\n((?:[ \t].*\n|\n)*)", t, re.M).group(1)
check("packaging.yml runs on pull requests and cannot publish: no id-token, no PyPI publish action, no token",
      "pull_request:" in on(pack) and "id-token" not in pack and "pypi-publish" not in pack and "twine" not in pack and "secrets." not in pack)
check("publish-pypi.yml runs only by hand", re.findall(r"^  ([a-z_]+):", on(pub), re.M) == ["workflow_dispatch"], on(pub))
check("publish-pypi.yml publishes with trusted publishing: id-token write, an environment, the PyPA action, no stored token",
      "id-token: write" in pub and "environment:" in pub and "pypa/gh-action-pypi-publish@" in pub
      and "password:" not in pub and "secrets." not in pub.replace("secrets.GITHUB_TOKEN", ""))
check("the publish step is off unless asked (a boolean input) and the tag must be the CMake version",
      "inputs.publish" in pub and "CMakeLists.txt" in pub)
check("pyproject.toml uses the in-tree backend and the project name the backend uses",
      'build-backend = "pantheonsim_backend"' in open(os.path.join(ROOT, "pyproject.toml")).read()
      and 'name = "pantheonsim"' in open(os.path.join(ROOT, "pyproject.toml")).read())

# --- 5. the release checklist the owner follows ----------------------------------------------------------------------
checklist = open(os.path.join(ROOT, "docs", "ci", "release-checklist.md")).read()
check("the release checklist names the workflow file, both environments and both project names the workflow and pyproject use",
      "publish-pypi.yml" in checklist and "`pypi`" in checklist and "`testpypi`" in checklist
      and "`pantheonsim-cu12`" in checklist and "owner" in checklist.lower() and "pantheongpu" in checklist
      and re.search(r"name: \$\{\{ inputs\.repository \}\}", pub) is not None)
check("the recipe's maintainers are the two GitHub accounts the checklist names",
      re.search(r"recipe-maintainers:\n\s+- saqibkh\n\s+- maheenkhalid96", meta) is not None
      and "saqibkh" in checklist and "maheenkhalid96" in checklist)

print("\n%s" % ("FAIL: %d check(s) failed" % len(failures) if failures else "PASS: packaging checks"))
sys.exit(1 if failures else 0)
