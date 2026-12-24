# Packaging: pip, conda and Docker

How PantheonSim reaches a machine that has not built it, and how to cut each package. For the person installing, start at
[install.md](install.md) or [docker.md](docker.md); this page is for whoever releases.

| Route | What it is | Built by | State |
| --- | --- | --- | --- |
| Docker image | Ubuntu 24.04 plus the staged simulator, CUDA 13.0 and 12.8 | [docker.yml](../.github/workflows/docker.yml) | published |
| Release tarball | the build tree minus objects, per Ubuntu and CUDA version, including `cudanone` | [release-binaries.yml](../.github/workflows/release-binaries.yml) | published (for the setup action) |
| pip wheel | the staged simulator in a platform wheel, `pantheonsim` (CUDA 13) and `pantheonsim-cu12` | [packaging.yml](../.github/workflows/packaging.yml) | built and tested in CI; not on PyPI until the steps under "Releasing" are done |
| conda package | `pantheonsim` from a recipe for conda-forge | [packaging.yml](../.github/workflows/packaging.yml) builds the recipe | recipe ready; nothing submitted |

All of them carry the same thing: `vgpu`, the simulated libraries under their real sonames (`libcuda.so.1`,
`libcudart.so.13`, `libamdhip64.so.6`, ...) and the `nvidia-smi`, `rocm-smi` and `amd-smi` drop-ins. None carries a compiler
(`nvcc`, `hipcc`), because NVIDIA's license does not list `nvcc` among what others may redistribute ([docker.md](docker.md)),
and because a program is built with the toolkit the person already has.

## The staged simulator

`scripts/package-build.sh <build-dir> <dest>` copies what a built simulator needs to run out of its build tree into a directory
of its own, stripped: `vgpu`, `bin/`, `shim/` and the libraries the shim's links lead to. `vgpu` finds its simulated libraries
as `shim/` beside its own (real) executable, and `vgpu run` puts that directory on `LD_LIBRARY_PATH` for the program it starts.
The Docker image, the wheel and the conda package are all this directory in a different container, which is why a layout
change to it (`tests/lint/check_package_build.sh`) is a change to all three.

## The pip wheel

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVGPU_BUILD_TESTS=OFF   # with nvcc on PATH
cmake --build build
scripts/package-build.sh build /tmp/stage
PANTHEONSIM_STAGE=/tmp/stage python -m pip wheel --no-deps -w dist .
python -m pip install patchelf auditwheel      # the backend needs patchelf; auditwheel checks the result
auditwheel show dist/*.whl
```

`pyproject.toml` names an in-tree build backend, [`packaging/pip/pantheonsim_backend.py`](../packaging/pip/pantheonsim_backend.py)
(standard library only). Nothing is compiled by pip: the backend packs the staged directory. What it decides:

**Layout.** One import package, `pantheonsim`: the launcher (`packaging/pip/pantheonsim/`) and `_sim/`, the staged simulator
(`_sim/vgpu`, `_sim/shim/<soname>`, `_sim/bin/<tool>`). A wheel cannot hold symlinks (pip would unpack a link as a file with the
target's name in it), so `shim/` holds real files, and only the names a loader asks for (`libcudart.so.13`); the unversioned
`libcudart.so` is a link-time name and would double the file. The few files the shim names twice (`libamdhip64.so.6` and `.7`,
`libhsa-runtime64.so.1`) are copies.

**The launcher.** `vgpu` is a console script (`pantheonsim._launcher:vgpu`) that sets `VGPU_SHIM_DIR` to the bundled `shim/` and
replaces itself (`os.execv`) with `_sim/vgpu`, found relative to the launcher's own file. It has to be the real executable so that
`vgpu` finds its `shim/` beside itself; nothing is copied at install or first run. The simulated libraries are not put on
`LD_LIBRARY_PATH` by the launcher (that would swap them in for every program the shell starts next).

**RUNPATH.** The build tree's libraries carry the build machine's directory as RUNPATH, so a cuBLAS shim could not find its
`libcudart.so.13` outside `vgpu run`. The backend sets every shim library's RUNPATH to `$ORIGIN` with `patchelf`; the
install test (`packaging/pip/test_wheel.sh`) runs `ldd` on each with no `LD_LIBRARY_PATH`.

**Console scripts, and the drop-ins that are not.** `vgpu` is installed, and so are `vgpu-nvidia-smi`, `vgpu-rocm-smi`,
`vgpu-amd-smi` and `vgpu-nvcc`. Bare `nvidia-smi`, `rocm-smi` and `amd-smi` are deliberately not: a virtual environment's `bin/` is
first on `PATH` once it is activated, so a bare `nvidia-smi` would hide the real one on a machine that has a driver, and a person
who activates the environment to run a test would then read the simulator's numbers as the card's. Someone who wants the bare
names (a container, a CI job) puts the directory `python -m pantheonsim --bin-dir` prints at the front of `PATH`: it holds the tools
under their own names, and its `nvcc` is the real compiler with `-cudart shared` added.

**The CUDA major.** The simulated CUDA libraries are built only when the CUDA toolkit's headers are found, and each carries the
toolkit's soname: `libcudart.so.13`, `libcublas.so.13`, `libcufft.so.12` under CUDA 13; `libcudart.so.12`, `libcublas.so.12`,
`libcufft.so.11` under CUDA 12 (`vgpu_toolkit_soversion` in CMakeLists.txt). A program built with CUDA 12 asks the loader for
`libcudart.so.12`, and `vgpu run` says what is wrong when the shim has only 13. Three ways to cover both were weighed:

1. *One wheel with both majors' shims.* The sonames do not collide, but the two builds are separate: they would share the
   unversioned `libcuda.so.1`, `libnvidia-ml.so.1` and the HIP libraries from one of them, and every shim carries its own copy
   of the engine, which the process shares through one version node (CMakeLists.txt, `VGPU_PROFILING_MAP_NODE`). Two builds in
   one process is not something the tests exercise, so we do not ship it.
2. *The `cudanone` build plus an extra.* A build with no toolkit has no simulated `libcudart` at all (it has the driver API,
   NVML and HIP), so it cannot run a CUDA-runtime program. It is a fine HIP-only package and the smallest tarball, and it is not a
   wheel here.
3. *Two distributions of one build each, chosen by name.* This is what the NVIDIA wheels do (`nvidia-cublas-cu12`). `pantheonsim`
   is the CUDA 13 build (the same as Docker's `latest`), `pantheonsim-cu12` the CUDA 12.6 one. Both install the import package
   `pantheonsim` and the same commands, so a person installs one of them; the backend reads the CUDA major from the stage's
   `libcudart` and names the distribution accordingly, and refuses a stage with no `libcudart`.

We ship the third. A program built with CUDA 12.x or 13.x loads the shim of its major whatever its minor version.

**The platform tag.** `py3-none-manylinux_<glibc>_x86_64`, where `<glibc>` is the newest glibc symbol version any bundled
executable or library needs, read from the ELF files by the backend (no Python ABI: there is no extension module). CI builds on
Ubuntu 22.04 with g++ 12, so it is `manylinux_2_35`: Ubuntu 22.04 and later, Debian 12 and later. `auditwheel show` in CI
must agree with the tag the backend wrote; the job fails if it does not. A machine with an older glibc (RHEL 9 and Amazon Linux 2023
are 2.34) has no matching wheel and uses the Docker image or the tarball. Building in a `manylinux_2_28` container would widen
this; the source has been built on glibc 2.28 (Rocky 8), but the CUDA toolkit step for that image is not set up and not tested.

**Size.** The wheel is the stripped simulator, about the size of a release tarball (35 MB) plus the copies named above; the job
prints it. PyPI's default limit is 100 MB per file.

**Version.** The one in `CMakeLists.txt` (`project(pantheonsim VERSION x.y.z)`); the backend reads it, so nothing else is edited.
A wheel built from a pull request has the release's version (an unpublished one): never upload one.

**What it does not do.** There is no source distribution (`pip install pantheonsim` on another platform says no matching
distribution; build from source there). There is no `vgpu` for Windows or macOS. The stock CUDA runtime must be shared
(`nvcc -cudart shared`), as everywhere else in PantheonSim.

### CI

[packaging.yml](../.github/workflows/packaging.yml) runs on a pull request that touches `pyproject.toml`, `packaging/`,
`scripts/package-build.sh` or itself, and by hand:

- `wheel` (CUDA 13.0 and 12.6, Ubuntu 22.04): builds the simulator, stages it, builds the wheel, runs `auditwheel show`, and uploads
  the wheel and the driver-API vector-add program as artifacts.
- `install`: the wheel in a clean virtual environment on bare `ubuntu:22.04`, `ubuntu:24.04` and `debian:12` containers
  ([`packaging/pip/test_wheel.sh`](../packaging/pip/test_wheel.sh)): no compiler on the machine, no `LD_LIBRARY_PATH`;
  `vgpu list-gpus`, the built-in vector add on a simulated H100 and MI300X, `vgpu run` of the prebuilt vector add, the drop-ins, and
  every shim library's dependencies resolving.
- `conda`: the recipe below, with conda-forge's compilers and pinning, source from `git archive` of the commit
  ([`packaging/conda/ci_recipe.py`](../packaging/conda/ci_recipe.py)); conda-build runs the recipe's tests. The CUDA 12 leg is
  experimental (reported, not required) until a feedstock has built it.

[`tests/lint/check_packaging.py`](../tests/lint/check_packaging.py) (ctest `lint_packaging`, seconds, no build) builds a wheel from a fake
stage and checks it (name, tag, RECORD, no symlinks, executable bits, console scripts, the launcher against a fake `vgpu`), the recipe's
facts, and that only a manual workflow can publish.

## The conda recipe

[`packaging/conda/recipe/`](../packaging/conda/recipe): `meta.yaml`, `build.sh`, `run_test.sh` and `conda_build_config.yaml`.

- **Source:** the GitHub release tarball of the tag, with its sha256, as conda-forge wants. Nothing is fetched during the build:
  cuDNN's headers, which CMake fetches from PyPI by default, are switched off (`-DVGPU_FETCH_CUDNN_HEADERS=OFF`, so a conda
  package has no `libcudnn.so.9`), and the test programs (670 MB) are not built (`-DVGPU_BUILD_TESTS=OFF`).
- **Build:** conda-forge's compilers (g++ 12 or newer is required; the pinning gives 13 or 14), `{{ stdlib("c") }}` at glibc 2.28 (the
  simulator uses `memfd_create`, which the default 2.17 sysroot lacks), CMake and Ninja, then `scripts/package-build.sh` into
  `$PREFIX/lib/pantheonsim`, RUNPATH `$ORIGIN`.
- **Install layout:** everything under `$PREFIX/lib/pantheonsim`, and in `$PREFIX/bin` the links `vgpu` and `vgpu-nvidia-smi`,
  `vgpu-rocm-smi`, `vgpu-amd-smi`, `vgpu-nvcc` (the same names as the wheel, for the same reason). Nothing is put in `$PREFIX/lib`
  with the name of an NVIDIA library: it would overwrite `cuda-cudart`'s `libcudart.so.12` in an environment that has it.
- **Tests:** `vgpu list-gpus` and `vgpu --version` in `meta.yaml`, and `run_test.sh`: the built-in vector add on a simulated NVIDIA and
  a simulated AMD GPU, `vgpu run`, the drop-in, and the bundled files.

**Can conda-forge build it? Yes for part, and the rest is unproven.** The CUDA headers requirement does not make a source build
impossible: conda-forge has the redistributable CUDA packages (`cuda-cudart-dev`, `cuda-nvml-dev`, `cuda-cupti-dev`,
`cuda-nvrtc-dev`, `libcublas-dev` and the others of the recipe's host list) and the compiler package `cuda-nvcc`, which is what
CMakeLists.txt looks for. What the recipe encodes is a design, not a result:

- **`nocuda` variant** (`cuda_compiler_version` is `None`, what a feedstock builds with no CUDA migration): no toolkit, so no simulated
  CUDA runtime or CUDA libraries; it has the driver API, NVML and HIP. This is the one CI builds and tests as required. It cannot run
  a CUDA-runtime program (see "The CUDA major"), so it is the HIP and driver-API package.
- **`cuda12` and `cuda13` variants** (`{{ compiler('cuda') }}`, `cuda-version` pinned, `CUDA_HOME` pointed at the headers by
  `build.sh`): what conda users need to run CUDA programs. The experimental CI leg builds CUDA 12.9. Whether the headers are where
  `build.sh` looks (`targets/x86_64-linux` for CUDA 12, the prefix itself for 13) and whether conda-forge's CI machine has the
  memory for the link-time-optimised build (`VGPU_LTO` is on; `-DVGPU_LTO=OFF` is the lever) is for the feedstock's CI to say.

Prepared and verified here only as far as CI builds it; submission is the user's to make (we hold external repository updates).

### Submitting to conda-forge (not done; for whoever does it)

1. Check the `recipe-maintainers` in `meta.yaml` (GitHub logins of people who agree to maintain the feedstock) and that the tag the
   recipe names exists and its tarball hash is current (`curl -L <url> | sha256sum`).
2. Fork `conda-forge/staged-recipes`; copy `packaging/conda/recipe/` to `recipes/pantheonsim/`; run `conda-smithy recipe-lint recipes/pantheonsim`
   (or `conda lint`) and fix what it says (the recipe has a `conda_build_config.yaml` for the glibc 2.28 sysroot, which staged-recipes accepts).
3. Open the pull request against `staged-recipes`; its CI builds `linux-64` without CUDA. Merge creates `pantheonsim-feedstock`.
4. In the feedstock, add the CUDA variants (conda-forge's `cuda_compiler_version` pinning builds them when the recipe asks for the
   compiler and the feedstock's `conda-forge.yml` does not exclude them), watch the first CUDA build, and fix `build.sh` as it asks.
5. Afterwards the bot opens a version-update pull request for each release; `packaging/conda/recipe/meta.yaml` here is then only
   a copy, kept current by the release checklist below.

## Releasing

Per release, in this order:

1. Bump `project(pantheonsim VERSION x.y.z)` in `CMakeLists.txt`; tag `vx.y.z` and create the GitHub release as before. The tag
   builds the Docker images and the tarballs ([docker.yml](../.github/workflows/docker.yml),
   [release-binaries.yml](../.github/workflows/release-binaries.yml)).
2. PyPI: run [Publish to PyPI](../.github/workflows/publish-pypi.yml) by hand with the tag, `repository: testpypi`, `publish` on.
   Install from TestPyPI in a clean environment (`pip install -i https://test.pypi.org/simple/ pantheonsim`), then run it again
   with `repository: pypi`. The workflow refuses a tag that is not `vX.Y.Z` or is not the version in `CMakeLists.txt` at that tag, and
   an upload of a version PyPI already has fails (files are never overwritten).
3. conda-forge: after the feedstock exists, its bot proposes the update; until then update `version` and `sha256` in
   `packaging/conda/recipe/meta.yaml` (`tests/lint/check_packaging.py` requires the recipe not to be newer than `CMakeLists.txt`).
4. Update the status column of the README's install table, and the pip and conda paragraph of [install.md](install.md), once a route is live.

### One-time steps only the project owner can do

The click-by-click version, with the exact field values, is [release-checklist.md](ci/release-checklist.md).

- **Reserve the PyPI names.** `pantheonsim` and `pantheonsim-cu12` are both free (checked 2026-12-09: pypi.org answers 404 for them,
  and for `pantheon-sim`). A project name is created by its first upload, so reserve them with a *pending trusted publisher*: sign in at
  pypi.org, Account settings, Publishing, "Add a new pending publisher", once for each name, with owner `pantheongpu`, repository
  `pantheonsim`, workflow `publish-pypi.yml` and environment `pypi`. Do the same on test.pypi.org with environment `testpypi`.
  (An unpublished pending publisher does not hold the name until the first upload; if the names must be held sooner, upload a
  `0.0.0.dev0` placeholder by hand to each, which is a decision for the owner.)
- **Create the two GitHub environments** `pypi` and `testpypi` in the repository's settings (add a required reviewer to `pypi`, so a
  publish waits for a person).
- **Submit the conda-forge recipe** as above, when the hold on external repositories is lifted.
