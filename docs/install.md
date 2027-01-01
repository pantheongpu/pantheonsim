# Install on a clean machine

Every command in a marked step on this page is run, as written, by the [clean-install check](ci/ci.md#clean-install-and-version-matrix)
(`tests/install/run_doc_steps.sh`) on a bare `ubuntu:24.04` container, so a missing package or a wrong
command here fails CI. The blocks are for Ubuntu 22.04 and 24.04 on x86-64, with no GPU and no GPU driver. On a
machine that already has `make`, `git` and a C++ compiler, start at the toolkits.

## Prerequisites

A bare machine has none of the tools to fetch and build the simulator. Use `sudo` as your user (leave it out
as root).

<!-- install-step: prereqs -->
```bash
sudo apt-get update
sudo apt-get install -y make git wget gnupg ca-certificates
```

## CUDA toolkit, for `nvcc`

Install the compilers before you build the simulator: it builds its CUDA and HIP libraries against the toolkit it finds, and a simulator built with no toolkit has no `libcudart.so` for a program to load. (Installed later, run `make clean` and `make build` again.) Skip a toolkit you do not need.

Install the toolkit packages only, not the driver (`cuda-toolkit-*`, not `cuda` or `cuda-drivers`). Pick the
version with `CUDA`; 12.4 to 13.5 are the ones checked every night (12.4 is on Ubuntu 22.04 only: NVIDIA's
24.04 repository starts at 12.5). The check is a small program per toolkit; some functions new in 13.3 to 13.5 are
not implemented yet ([newer CUDA](../nvidia/docs/newer-cuda.md#still-missing-found-not-fixed)).

<!-- install-step: cuda -->
```bash
CUDA=${CUDA:-13.0}
. /etc/os-release
wget -q "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${VERSION_ID//./}/x86_64/cuda-keyring_1.1-1_all.deb"
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install -y --no-install-recommends "cuda-toolkit-${CUDA//./-}"
export PATH="/usr/local/cuda-$CUDA/bin:$PATH"
nvcc --version
```

## ROCm, for `hipcc`

Install the user-space compiler packages only, not `amdgpu-dkms` (there is no GPU to drive). Pick the version with
`ROCM`: 6.4, 7.0, 7.1 and 7.2 are the ones checked every night. The 7.2 point releases up to 7.2.4 work the same way
(`ROCM=7.2.4`); ROCm 7.14 and 10.x have their own install routes, below.

<!-- install-step: rocm -->
```bash
ROCM=${ROCM:-7.1}
. /etc/os-release
sudo apt-get install -y --no-install-recommends libnuma1 libxml2 "$(apt-cache policy libelf1t64 | grep -q 'Candidate: [0-9]' && echo libelf1t64 || echo libelf1)"
sudo mkdir -p /etc/apt/keyrings
wget -qO- https://repo.radeon.com/rocm/rocm.gpg.key | gpg --dearmor | sudo tee /etc/apt/keyrings/rocm.gpg > /dev/null
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/$ROCM $VERSION_CODENAME main" | sudo tee /etc/apt/sources.list.d/rocm.list
printf 'Package: *\nPin: origin repo.radeon.com\nPin-Priority: 1001\n' | sudo tee /etc/apt/preferences.d/rocm > /dev/null
sudo apt-get update
sudo apt-get install -y --no-install-recommends hipcc hip-dev rocm-llvm rocm-device-libs
export PATH="/opt/rocm/bin:$PATH"
hipcc --version
```

### ROCm 7.14 and 10.x, the new release stream

AMD now ships ROCm in two streams. The legacy one above ends at 7.2.4. The new one (called the ROCm Core SDK, built by TheRock)
has 7.14.0, 7.14.1, 10.0.0, 10.1.0 and 10.2.0 so far, and PantheonSim runs programs built by every one of them (measured, with
the three ways to install each, in [rocm-newer-releases.md](rocm-newer-releases.md); the nightly matrix covers them). These
blocks are not run by the clean-install check, since each release is several gigabytes. Use one route.

apt packages (Ubuntu 24.04; 10.2 shown, for 7.14 the repository and key are `https://repo.amd.com/rocm/packages-multi-arch/` and the
package is `amdrocm-core-dev7.14-gfx942`). They install to `/opt/rocm/core-10.2` and must not share a machine with the legacy
packages, which also use `/opt/rocm`:

```bash
sudo apt-get install -y libatomic1 libquadmath0
sudo mkdir -p /etc/apt/keyrings
wget -qO- https://stable.repo.amd.com/rocm/gpg/packages.gpg | gpg --dearmor | sudo tee /etc/apt/keyrings/amdrocm.gpg > /dev/null
printf 'X-Repo-Id: amdrocm-stable\nTypes: deb\nURIs: https://stable.repo.amd.com/rocm/core/packages/ubuntu2404/\nSuites: stable\nComponents: main\nArchitectures: amd64\nSigned-By: /etc/apt/keyrings/amdrocm.gpg\nEnabled: yes\n' | sudo tee /etc/apt/sources.list.d/amdrocm-stable.sources
sudo apt-get update
sudo apt-get install -y --no-install-recommends amdrocm-core-dev10.2-gfx942   # hipcc, headers, the libraries, for gfx942
export PATH=/opt/rocm/core-10.2/bin:$PATH ROCM_PATH=/opt/rocm/core-10.2
```

pip (a Python 3.12 virtual environment; `whl-next` is 10.x, `https://repo.amd.com/rocm/whl-multi-arch/` is 7.14):

```bash
python3 -m venv ~/rocm-venv
~/rocm-venv/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel,device-gfx942]==10.2.0"
export ROCM_PATH=$(~/rocm-venv/bin/rocm-sdk path --root) PATH=$(~/rocm-venv/bin/rocm-sdk path --root)/bin:$PATH
```

Tarball (3 to 4 GB for one GPU family; `gfx94X-dcgpu` has the MI300X; 7.14 is at
`https://repo.amd.com/rocm/tarball-multi-arch/`, 10.x at `https://stable.repo.amd.com/rocm/core/tarball/`):

```bash
mkdir -p ~/therock && curl -fsSL https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx94X-dcgpu-10.2.0.tar.gz | tar -xz -C ~/therock
export ROCM_PATH=$HOME/therock PATH=$HOME/therock/bin:$PATH
```

Then build as for any ROCm, and run with `--preload` (the apt packages' `hipcc` gives a program a `DT_RPATH`, which the loader
searches before `LD_LIBRARY_PATH`, so without it the program reaches ROCm's own `libamdhip64` and finds no GPU):

```bash
hipcc --offload-arch=gfx942 hello.hip -o hello_hip
LD_LIBRARY_PATH=$ROCM_PATH/lib vgpu run --preload --gpu amd/mi300x ./hello_hip
```

`hipRuntimeGetVersion` answers the release the loader would have found: the HIP version in the `include/hip/hip_version.h` beside
a library directory on the program's run path or on `LD_LIBRARY_PATH` (7.17.26434 for 10.2.0, 7.14.60850 for 7.14), and 7.2's
7.2.53211 when there is none.

## Build

Run these in a checkout of the repository. `make deps` installs CMake and a C++20 compiler when they are missing
(`YES=1` answers its question), `make doctor` says whether you are ready, and `make build` takes a few minutes.

The compiler must be **g++ 12 or newer, or clang++ 17 or newer**: the AMD code uses the compiler's `_Float16` type, which
g++ 11 (the default on Ubuntu 22.04) does not have on x86-64, and the build stops with `'_Float16' was not declared in this scope`.
On Ubuntu 22.04 `make deps` installs `g++-12` and `make build` uses it; if you run CMake yourself, set `CXX=g++-12`.

<!-- install-step: build -->
```bash
make deps YES=1
make doctor
make build
make demo
```

The demo ends with a line starting `PASS`.

## Hello world

A CUDA program, built with the toolkit's `nvcc` and run on a simulated H100:

<!-- install-file: hello.cu -->
```cuda
#include <cstdio>

__global__ void twice(int* out) { out[threadIdx.x] = 2 * threadIdx.x; }

int main() {
  int* d;
  int h[64];
  cudaMalloc(&d, sizeof h);
  twice<<<1, 64>>>(d);
  cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
  for (int i = 0; i < 64; ++i)
    if (h[i] != 2 * i) { std::printf("wrong at %d\n", i); return 1; }
  std::printf("hello from the simulated GPU: ok\n");
  return 0;
}
```

Build it with `-cudart shared` and run it on a simulated H100:

<!-- install-step: hello-cuda -->
```bash
nvcc -cudart shared hello.cu -o hello_cuda
make run APP=./hello_cuda GPU=nvidia/h100
```

A HIP program, for an AMD GPU:

<!-- install-file: hello.hip -->
```cpp
#include <hip/hip_runtime.h>
#include <cstdio>

__global__ void twice(int* out) { out[threadIdx.x] = 2 * threadIdx.x; }

int main() {
  int* d;
  int h[64];
  if (hipMalloc(&d, sizeof h) != hipSuccess) return 2;
  twice<<<1, 64>>>(d);
  if (hipMemcpy(h, d, sizeof h, hipMemcpyDeviceToHost) != hipSuccess) return 2;
  for (int i = 0; i < 64; ++i)
    if (h[i] != 2 * i) { std::printf("wrong at %d\n", i); return 1; }
  std::printf("hello from the simulated GPU: ok\n");
  return 0;
}
```

Build it for the GPU you simulate (`gfx942` is the MI300X) and run it:

<!-- install-step: hello-hip -->
```bash
hipcc --offload-arch=gfx942 hello.hip -o hello_hip
make run APP=./hello_hip GPU=amd/mi300x
```

## pip or conda instead

If the simulator is only to run programs that are already built, there is nothing to build. The
[README](../README.md#install) lists every route; the status of each is in [packaging.md](packaging.md). Neither of these two is
published yet, so they are not steps CI runs from here (the wheel and the conda recipe are built and tested by their own
[workflow](../.github/workflows/packaging.yml)):

```bash
pip install pantheonsim        # CUDA 13 programs; pantheonsim-cu12 for CUDA 12. Linux x86-64, glibc 2.35 or newer
conda install -c conda-forge pantheonsim
vgpu list-gpus
vgpu run ./my_program          # built with nvcc -cudart shared, or hipcc
```

`vgpu` is the command in both. The `nvidia-smi`, `rocm-smi` and `amd-smi` drop-ins are installed as `vgpu-nvidia-smi` and so on, so they
never hide a real driver's tools; `python -m pantheonsim --bin-dir` (pip) prints a directory that has them under their own names.

## Docker instead

The image carries the simulator and no compiler:

<!-- install-step: docker -->
```bash
docker run --rm ghcr.io/pantheongpu/pantheonsim:latest vgpu list-gpus
```

To check where an image or a release tarball was built, see [verify.md](verify.md).

## In GitHub Actions

The setup action does the toolkit steps above for you: see [github-action.md](github-action.md).
