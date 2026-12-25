# PantheonSim in a container

Pull the simulator instead of building it. The image runs on any Linux host with
Docker: no GPU, no NVIDIA or AMD driver, no `--gpus` flag. It is `linux/amd64`
only (on an Arm machine, `docker run --platform linux/amd64` works under
emulation, slowly). Other ways to install: the table in the [README](../README.md#install),
[pip and conda](packaging.md), [from source](install.md).

## Quick start

```bash
docker pull ghcr.io/pantheongpu/pantheonsim:latest
docker run --rm ghcr.io/pantheongpu/pantheonsim:latest vgpu list-gpus
docker run --rm ghcr.io/pantheongpu/pantheonsim:latest vgpu demo vectoradd --gpu nvidia/h100
```

The second command lists the GPU models; the third runs a built-in kernel on a
simulated H100 and ends with a line starting `PASS`. For a program of your own,
mount its directory and run it with `vgpu run`:

```bash
docker run --rm -v "$PWD:/work" -w /work ghcr.io/pantheongpu/pantheonsim:latest vgpu run ./my_program
```

The program must have been built for Linux x86-64 with `nvcc -cudart shared` (CUDA)
or `hipcc` (HIP), against the CUDA major the tag below carries.

## Choosing the GPU

The image is configured through environment variables, so `-e` is all it takes:

```bash
docker run --rm -e VGPU_GPU=nvidia/h100 -e VGPU_DEVICE_COUNT=4 \
  ghcr.io/pantheongpu/pantheonsim:latest nvidia-smi
docker run --rm -e VGPU_GPU=amd/mi300x ghcr.io/pantheongpu/pantheonsim:latest rocm-smi --showproductname
```

`VGPU_GPU` is an id from `vgpu list-gpus` (default `nvidia/t4`), `VGPU_DEVICE_COUNT` is
1 to 16 devices, and `VGPU_THREADS` sets the host threads that run blocks (default: one
per core, which a container with a CPU limit may oversubscribe; set it to the limit).
`vgpu run --gpu <id>` does the same for one run. The other settings are in
[config.md](config.md).

## Mounting files, and running as yourself

The container runs as root by default, so files it writes into a mounted directory
belong to root. Run as your own user to avoid that:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" -w /work \
  ghcr.io/pantheongpu/pantheonsim:latest vgpu run ./my_program > result.txt
```

Nothing needs to be mounted for the simulator itself: it lives in `/opt/pantheonsim`.
A program that reads a model or a data set mounts it the same way, read-only
(`-v "$PWD/data:/data:ro"`).

## Docker Compose

```yaml
# compose.yaml
services:
  sim:
    image: ghcr.io/pantheongpu/pantheonsim:0.2.1   # a version, so the file means the same next month
    environment:
      VGPU_GPU: nvidia/h100
      VGPU_DEVICE_COUNT: "2"
    volumes:
      - ./:/work
    working_dir: /work
    command: vgpu run ./my_program
```

`docker compose run --rm sim` runs it. As a service in a larger stack, give the program's
own image the simulator the way "Compiling inside a container" does and set `command` to the
program.

## Tags

| Tag | CUDA libraries built against |
| --- | --- |
| `<version>-cuda13.0`, `<version>`, `latest` | CUDA 13.0 (`libcudart.so.13`) |
| `<version>-cuda12.8` | CUDA 12.8 (`libcudart.so.12`) |

`<version>` is a release, such as `0.2.1`: pin one in CI. `latest` moves with each release. The
pages of the [package list](https://github.com/orgs/pantheongpu/packages/container/package/pantheonsim)
show every tag. The image is the Ubuntu 24.04 base plus the stripped simulator, a few hundred
megabytes (the exact size is in the summary of each [Docker images](../.github/workflows/docker.yml) run).

Pick the tag whose CUDA major matches the toolkit your program was built with: a
program built with CUDA 12 needs `libcudart.so.12`, and the CUDA 13 image does not
carry it. Every image has the AMD side too (HIP, the sonames of ROCm 6.4, 7.x and the 10.x line).

Images of v0.2.2 and later have a build provenance attestation: `gh attestation verify oci://ghcr.io/pantheongpu/pantheonsim:<version> --repo pantheongpu/pantheonsim` (see [verify.md](verify.md)).

## What is in it, and what is not

It holds the simulator (`vgpu`), the simulated libraries under their real sonames
in `/opt/pantheonsim/shim`, and the `nvidia-smi`, `rocm-smi` and `amd-smi`
drop-ins. `VGPU_GPU` picks the GPU (default `nvidia/t4`; `vgpu list-gpus` lists
them), `VGPU_DEVICE_COUNT` how many.

It has **no compiler**: neither `nvcc` nor `hipcc`. A program has to arrive built,
or be built in an image that has one. The simulator's shim is not on
`LD_LIBRARY_PATH`; `vgpu run` puts it there for the program it starts.

## Compiling inside a container

Copy the simulator into an image that already has your compiler.
[`docker/example/Dockerfile`](../docker/example/Dockerfile) does it for CUDA on
NVIDIA's own `devel` image and builds a program with it:

```bash
docker build -f docker/example/Dockerfile \
  --build-arg CUDA=13.0.0 --build-arg SIM=ghcr.io/pantheongpu/pantheonsim:latest \
  -t my-cuda-sim docker/example
docker run --rm my-cuda-sim
```

The same two lines work on any base image: `COPY --from=<pantheonsim image>
/opt/pantheonsim /opt/pantheonsim`, then `ENV PATH=/opt/pantheonsim/bin:$PATH
VGPU_SHIM_DIR=/opt/pantheonsim/shim`. For HIP, use AMD's `rocm/dev-ubuntu-24.04`
the same way.

The compiler is not in PantheonSim's image because NVIDIA's CUDA Toolkit license
lists the components others may redistribute (its Attachment A), and `nvcc` is not
among them. Pulling NVIDIA's image yourself keeps that between you and NVIDIA.

## Building the image

```bash
docker build --target cuda --build-arg CUDA_VERSION=13.0 -t pantheonsim-ci:cuda13.0 .github/ci-image
docker build -f docker/Dockerfile --build-arg BUILDER=pantheonsim-ci:cuda13.0 -t pantheonsim .
```

The first command makes the toolkit stage (it stays in the build; the final image
copies out only what `scripts/package-build.sh` selects). The
[Docker images workflow](../.github/workflows/docker.yml) does this for each CUDA
version, runs each image, and pushes it when a version tag is pushed.
