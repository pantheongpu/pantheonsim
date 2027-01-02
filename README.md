# PantheonSim

[![CI](https://github.com/pantheongpu/pantheonsim/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pantheongpu/pantheonsim/actions/workflows/ci.yml?query=branch%3Amain)

PantheonSim runs CUDA and HIP programs on a CPU, with no GPU. It supplies fake driver, runtime and library files and a profile for each GPU model (T4, H100, MI300X and 45 more), so a program built with the real `nvcc` or `hipcc` runs against it. It checks what a program computes. It does not model how fast a GPU would run it. HIP programs built by ROCm 6.4 to 7.2.4, by the 7.14 line (7.14.0, 7.14.1) and by the 10.x line (10.0.0, 10.1.0, 10.2.0) run on it ([measured per release](docs/rocm-newer-releases.md)).

## Limits

- There is no timing. Timings mean nothing, and `%clock` and `%globaltimer` count instructions (a read of `%globaltimer` also costs 64 ns of it, so a busy-wait on it does not run out of steps). It is also much slower than a GPU.
- CUDA programs must be built with `nvcc -cudart shared`. Static cudart does not work; CuPy, which links it, must be built from source with [scripts/build-cupy.sh](scripts/build-cupy.sh) ([how](nvidia/docs/jit.md#cupy)).
- Kernels run to completion inside the launch call, so an event recorded behind a kernel is complete at once ([#523](https://github.com/pantheongpu/pantheonsim/issues/523)); `cudaLaunchHostFunc` and `cuLaunchHostFunc` are asynchronous ([#487](https://github.com/pantheongpu/pantheonsim/issues/487)).
- The v0.2.0 release has two bugs, both fixed in v0.2.1: `shfl.sync` returned 0 for a lane still in a long loop, with no error ([#488](https://github.com/pantheongpu/pantheonsim/issues/488)), and a kernel could not read another simulated GPU's memory after `cudaDeviceEnablePeerAccess` ([#598](https://github.com/pantheongpu/pantheonsim/issues/598)). Use v0.2.1 or later.
- OptiX and NVIDIA's Nsight tools are not supported.
- 30 of the 49 GPU profiles come from public documents, not from a card. The 19 that were read from one (15 NVIDIA, 4 AMD) are listed in [status and limits](docs/status.md#gpu-profiles); for NVIDIA parts the check is 512 values of two conformance programs diffed against the card.
- The full list is in [status and limits](docs/status.md).

## Install

| Route | Command | For | Status |
| --- | --- | --- | --- |
| Docker | `docker run --rm ghcr.io/pantheongpu/pantheonsim:latest vgpu list-gpus` | CI, any Linux host, no Python needed | published ([docs/docker.md](docs/docker.md)) |
| pip | `pip install pantheonsim` (`pantheonsim-cu12` for CUDA 12) | Python environments, Linux x86-64, glibc 2.35+ | wheel built and tested in CI, not on PyPI yet ([docs/packaging.md](docs/packaging.md)) |
| conda | `conda install -c conda-forge pantheonsim` | conda environments | recipe ready, not on conda-forge yet ([docs/packaging.md](docs/packaging.md)) |
| Release tarball | one per Ubuntu and CUDA version on the [releases page](https://github.com/pantheongpu/pantheonsim/releases) | unpack and run, no build | published |
| Source | `make` | developers, any CUDA or ROCm version | [docs/install.md](docs/install.md) |

None of them carries `nvcc` or `hipcc`: a program arrives built, or is built with your own toolkit ([docs/toolchains.md](docs/toolchains.md)).

## Quickstart

With Docker (no GPU or driver needed):

```bash
docker run --rm ghcr.io/pantheongpu/pantheonsim:latest vgpu list-gpus
docker run --rm -e VGPU_GPU=nvidia/h100 -e VGPU_DEVICE_COUNT=2 ghcr.io/pantheongpu/pantheonsim:latest nvidia-smi
```

The image has no `nvcc` or `hipcc`; see [docs/docker.md](docs/docker.md) to build a program in a container.

From source, on Linux (WSL works) with CMake and a C++20 compiler:

```bash
make     # builds (offers to install missing tools first)
./run    # starts a simulated GPU machine; type exit to leave
```

`./run` reads `pantheonsim.yaml` and writes one on the first run. `make doctor` lists missing tools. `make demo` runs a vectorAdd kernel on a simulated H100 and ends with PASS, `make run APP=./my_app` runs one program, and `make test` runs the tests. `make help` lists every target. To compile your own programs you need `nvcc` or `hipcc` installed ([docs/toolchains.md](docs/toolchains.md)).

## Settings

`build/vgpu list-gpus` prints the GPU ids. Put settings in a file and run `./run my.yaml`; `pantheonsim.example.yaml` is a sample. For example:

```yaml
gpu: nvidia/h100
count: 8
strict: true   # refuse undefined behaviour, such as dividing by zero
```

All settings:

| Key | Values | Default | What it does |
| --- | --- | --- | --- |
| `gpu` | an id from `list-gpus`, such as `nvidia/h100` | `nvidia/h100` | The GPU model to present |
| `count` | 1 to 16 | 1 | How many identical devices |
| `vram_mb` | MiB, at least 1 | the profile's own | Memory per device |
| `cuda_version` | `major.minor`, such as `13.0` | this build's | The CUDA version `nvidia-smi` and NVML report |
| `driver_version` | such as `580.65.06` | this build's | The NVIDIA driver version reported |
| `rocm_version` | such as `6.4.0` | `6.2.0` in the machine shell | The ROCm version `amd-smi version` reports |
| `os` | `ubuntu`, `rocky` or `debian`, with a version (`ubuntu:24.04`) | `ubuntu:22.04` | The operating system the machine presents |
| `ram_mb` | MiB, at least 1 | unlimited | Host RAM device memory may use before it spills to `memory_dir` |
| `memory_dir` | a directory | never spill | Where device memory past `ram_mb` goes (runs at disk speed) |
| `host_reserve_mb` | MiB, 0 or more | 6% of the limit, 1 to 4 GiB | Memory the guard leaves to the rest of your machine |
| `host_guard` | `true` or `false` | `true` | `false` turns the host-memory guard off |
| `threads` | 1 to 65536 | one per core (half under `make run` and `./run`) | Host threads that run blocks |
| `max_steps` | 0 or more | built in | Per-thread instruction budget against a kernel that never ends; `0` removes it |
| `sass` | `auto`, `off` or `only` | `auto` | The engine for NVIDIA kernels: SASS when the binary has it, or force PTX, or insist on SASS |
| `simd` | `auto`, `base`, `avx2` or `off` | `auto` | Caps the vector instruction set; `off` is scalar code |
| `scheduler` | `deterministic`, `random` or `adversarial` | `deterministic` | Warp scheduling order, to find order-dependent bugs (set `sass: off` with the last two) |
| `scheduler_seed` | 0 or more | 0 | Seed for `random` and `adversarial`; the same seed replays the same run |
| `weak_memory` | `true` or `false` | `false` | See plain global stores late and out of order, as PTX allows, to find missing fences (set `sass: off` with it) |
| `weak_memory_seed` | 0 or more | 0 | Seed for `weak_memory`; the same seed replays the same run |
| `hiprtc_cache` | `disk`, `mem` or `off` | `disk` | What is kept of AMD run-time compiles (hiprtc, done by ROCm's compiler): in memory and files, in memory, or nothing |
| `strict` | `true` or `false` | `false` | Refuse undefined behaviour, such as integer division by zero |
| `race` | `off`, `on` or `all` | `off` | Report unordered shared-memory access between warps |
| `counters` | `true` or `false` | `false` | Print exact per-launch performance counters |
| `quiet` | `true` or `false` | `false` | Silence every simulator message on stderr |
| `trace` | `true` or `false` | `false` | Log every runtime and driver entry point |
| `host_gpu` | `off`, `exact` or `turbo` | `off` | Run launches on this machine's real NVIDIA GPU (Turbo mode's card path) |
| `host_gpu_log` | `true` or `false` | `false` | Print each host GPU decision with its numbers |

Each setting is described in [docs/config.md](docs/config.md). It also runs [in a browser](https://pantheonsim.com/play/), [in CI](docs/github-action.md) and [in Docker](docs/docker.md).

## How PantheonSim is developed

PantheonSim is developed by a small maintainer team. Most of its code, tests and documentation were written with AI coding assistants (Anthropic's Claude), directed and reviewed by the maintainers, and pull requests here have no second reviewer. What it is checked against, and what is not checked, is in [CONTRIBUTING.md](CONTRIBUTING.md), "How PantheonSim is developed"; what does not work is in [status and limits](docs/status.md).

## More

[All docs](docs/README.md), [Getting started](docs/getting-started.md), [the machine](docs/machine-simulator.md), [commands](docs/cli.md), [status and limits](docs/status.md), [where things are](ARCHITECTURE.md#where-things-are), [architecture](ARCHITECTURE.md), [contributing](CONTRIBUTING.md), [governance](GOVERNANCE.md), [security](SECURITY.md), [code of conduct](CODE_OF_CONDUCT.md). Questions go in [Discussions](https://github.com/pantheongpu/pantheonsim/discussions), bugs in [issues](https://github.com/pantheongpu/pantheonsim/issues). Apache-2.0. CUDA is a trademark of NVIDIA. This project is not affiliated with NVIDIA or AMD.
