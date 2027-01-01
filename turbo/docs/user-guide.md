# PantheonSim Turbo: user guide

PantheonSim Turbo is a GPU simulator for CUDA and ROCm.
It runs GPU programs on a CPU, with no GPU in the machine.
You use one command, `vgpu-enterprise` (also installed as `vgpu-turbo`, the same program), in one of two modes: `simple` (bit accurate, the default) or `turbo` (faster, licensed, results may differ in the last bits).

This guide is for the person who received the tarball. `README.md` beside it is the short version.

Contents: [Requirements](#requirements), [Install and verify](#install-and-verify), [First run](#first-run-simple-mode),
[Turbo mode](#turbo-mode), [CI](#using-it-in-ci), [Containers](#containers), [Exit codes](#exit-codes),
[Environment variables](#environment-variables), [Troubleshooting](#troubleshooting), [Not supported](#what-is-not-supported).

## Requirements

* **Linux on x86-64.** The installer refuses any other system.
* **glibc 2.28 or newer.** The binaries are built on Rocky Linux 8 and need nothing newer.
* **No GPU, no driver, no root, no network.**
* **Your own toolkit to build your programs.** No compiler and no NVIDIA or AMD library is in the tarball.

We run the same binaries, in both modes, in these distribution images every week:

<!-- distros -->
| Distribution | Image tested |
| --- | --- |
| Ubuntu 20.04, 22.04, 24.04 | `ubuntu:20.04`, `ubuntu:22.04`, `ubuntu:24.04` |
| Debian 11, 12 | `debian:11`, `debian:12` |
| Rocky Linux 8, 9 (the RHEL 8 and 9 family) | `rockylinux:8`, `rockylinux:9` |
| CentOS Stream 9 | `quay.io/centos/centos:stream9` |
| Fedora, latest release | `fedora:latest` |
<!-- /distros -->

What that test does not cover: the images run as containers on our own machines, so only our kernels are tested. Other kernel
versions are not. RHEL itself, SUSE, Arch and other distributions are not tested; with glibc 2.28 or newer they are expected to work.

### CPU

Simple mode runs on any x86-64 CPU. It is slower without AVX2. It gives the same bits on every CPU.

Turbo mode chooses its code once, when the program starts, from what the CPU and the operating system really offer:

| The CPU has | Turbo uses |
| --- | --- |
| AVX2, FMA and F16C | its basic fast code. This is the minimum for turbo's CPU speed-up. |
| also AVX-512 (F, BW, DQ, VL) | wider code for the same work |
| also AVX512-BF16 or AVX512-VNNI | faster bf16 code |
| AMX | nothing extra yet. It is detected, and the AVX512-BF16 code runs. |
| none of the above | no fast CPU code. Turbo still runs and still asks for the license. Only the tensor-core change applies (see [What turbo may change](#what-turbo-may-change)). |

A missing feature is never an error and never a crash: the next row down is used. A virtual machine can hide AVX-512 or AMX from
the guest; turbo then uses what is left. The turbo notice does not say which row was chosen. Turbo on a CPU without AVX2 is not
tested on real hardware; our tests force that path on newer CPUs.

Because the code is chosen per CPU, a turbo result can differ in the last bits between two machines with different CPUs.

### Optional

A C++ compiler on `PATH` (`c++`, `g++` or `clang++`) lets the simulator compile hot GPU code while your program runs. Without one
it runs the normal way and may print one notice about it. Results are the same either way.

## Install and verify

You received three files: the tarball, `SHA256SUMS` and `SHA256SUMS.sig`. You also received a file named `allowed_signers` by a
separate route. Put the three files in one directory.

```
sha256sum -c SHA256SUMS
ssh-keygen -Y verify -f allowed_signers -I pantheongpu-release -n pantheonsim-turbo -s SHA256SUMS.sig < SHA256SUMS
```

The first command must print `OK`. It proves the tarball matches the checksum file. The second must print a line that starts with
`Good "pantheonsim-turbo" signature for pantheongpu-release`. It proves the checksum file comes from PantheonGPU. It needs
OpenSSH 8.0 or newer. If either check fails, or there is no `SHA256SUMS.sig`, do not install. Ask your PantheonGPU contact.

Then unpack and install. The installer only copies files.

```
tar -xzf pantheonsim-turbo-<version>-linux-x86_64.tar.gz
cd pantheonsim-turbo-<version>-linux-x86_64
cat VERSION
./install.sh                      # into ~/.local
./install.sh --prefix /opt/psim   # or into a directory you choose
vgpu-enterprise --version
```

`VERSION` must say `license_key=production`. A file that says `test` is an internal test build: do not use it.

The installer puts the product in `<prefix>/lib/pantheonsim-turbo` (the two binaries and the `shim/` libraries, which must stay
together), two links at `<prefix>/bin/vgpu-enterprise` and `<prefix>/bin/vgpu-turbo` (the same program: use either name; this
guide writes `vgpu-enterprise`), and this guide with the license texts in `<prefix>/share/doc/pantheonsim-turbo`. If `<prefix>/bin`
is not on your `PATH`, the installer says so: add it, or use the full path. Before it replaces an older version it runs the new
binary once. If that fails, the old version stays.

The product was called PantheonSim Enterprise before. Installing over a version from then removes its
`<prefix>/lib/pantheonsim-enterprise` and `<prefix>/share/doc/pantheonsim-enterprise`. The command name `vgpu-enterprise`, its flags
and its environment variables (`VGPU_ENTERPRISE_LICENSE` and the others) did not change, so scripts keep working. A license, state file and result cache under the old
`pantheonsim-enterprise` directories are still used (see [Turbo mode](#turbo-mode)); you do not need to move them.

`vgpu-enterprise --version` prints two lines: `vgpu-enterprise <version>`, then the version of the engine inside.

To run without installing, use `./bin/vgpu-enterprise` (or `./bin/vgpu-turbo`) in the unpacked directory. To uninstall, delete the
`lib` and `share/doc` directories and the two links above.

## First run (simple mode)

Simple mode needs no license. Start with two commands that need no program of yours:

```
vgpu-enterprise list-gpus
vgpu-enterprise demo vectoradd
```

The first lists the GPU models you can simulate, such as `nvidia/h100`, `nvidia/t4` and `amd/mi300x`. The second runs a small
built-in kernel, with no compiler and no program of yours.

Now a CUDA program of your own. Save this as `hello.cu`:

<!-- hello.cu -->
```cpp
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>

__global__ void add(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

int main() {
  const int n = 1024;
  const size_t bytes = n * sizeof(float);
  std::vector<float> a(n), b(n), c(n);
  for (int i = 0; i < n; ++i) { a[i] = (float)i; b[i] = 2.0f * i; }
  float *da, *db, *dc;
  if (cudaMalloc(&da, bytes) != cudaSuccess || cudaMalloc(&db, bytes) != cudaSuccess || cudaMalloc(&dc, bytes) != cudaSuccess) {
    std::printf("FAIL: no device memory\n");
    return 1;
  }
  cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice);
  add<<<n / 256, 256>>>(da, db, dc, n);
  cudaError_t err = cudaMemcpy(c.data(), dc, bytes, cudaMemcpyDeviceToHost);
  if (err != cudaSuccess) { std::printf("FAIL: %s\n", cudaGetErrorString(err)); return 1; }
  for (int i = 0; i < n; ++i)
    if (c[i] != 3.0f * i) { std::printf("FAIL: element %d is %g\n", i, c[i]); return 1; }
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  std::printf("PASS: %d sums are right on %s\n", n, prop.name);
  return 0;
}
```

Build it with your CUDA toolkit, then run it on a simulated H100:

```
nvcc -cudart shared -arch=sm_90 -o hello hello.cu
vgpu-enterprise run --gpu nvidia/h100 ./hello
```

It prints a line that starts with `PASS` and names the simulated card. The exit code is your program's own.

Three things to know:

* **Build with `-cudart shared`.** The simulator takes the place of the CUDA runtime library when the program loads. A program
  with the runtime linked in statically never reaches the simulator.
* **Use a CUDA 13 toolkit.** The libraries in this tarball stand in for CUDA 13 (`libcudart.so.13`). A program built with CUDA 12
  is stopped with a message that names both versions.
* **No `--mode` means simple.** `vgpu-enterprise --mode simple run ...` is the same command.

Every other argument is passed on to the engine unchanged and in order. `vgpu-enterprise help` lists the engine's commands, and
`vgpu-enterprise run --help` the options of `run`. The ones you will use most:

| Command | What it does |
| --- | --- |
| `vgpu-enterprise run --gpu <vendor/model> <program> [args...]` | Runs your program on that simulated GPU. The default is `nvidia/h100`. |
| `vgpu-enterprise run --count <n> ...` | Presents `<n>` identical GPUs. |
| `vgpu-enterprise run --threads <n> ...` | Sets how many CPU threads the simulator uses. |
| `vgpu-enterprise run --strict ...`, `--race`, `--counters`, `--trace` | Checks and exact counters. Use them in simple mode. |
| `vgpu-enterprise info --gpu <vendor/model>` | Shows one GPU model. |

**Order matters.** `--mode` and `--license` belong to `vgpu-enterprise` only when they come before the first engine word (`run`,
`info`, `list-gpus` and so on):

```
vgpu-enterprise --mode turbo --license <file> run --gpu nvidia/h100 ./your-program <its own options>
```

From the first engine word on, everything is passed on untouched. So your program may have its own `--mode` or `--license`
option. It also means that a `--mode turbo` written after `run` does not select turbo. The run is then in simple mode, and no
error is printed. If a run you meant to be turbo does not print the two turbo lines, check the order.

For a ROCm program, name an AMD model: `vgpu-enterprise run --gpu amd/mi300x ./your-hip-program`. Honest status: our weekly
test of the packaged binaries runs a CUDA program only. ROCm programs (built with ROCm 6.4, 7.0, 7.1 and 7.2) are tested in both
modes on another build of the same source, not on the tarball.

## Turbo mode

Turbo is one setting: `--mode turbo`. There is nothing else to tune. It needs a license file, checked offline. Nothing is sent
anywhere, so it works on machines with no network.

### 1. Get the machine id

On each machine that will run turbo:

```
vgpu-enterprise --machine-id
```

It prints 32 hex digits. Send that line to your PantheonGPU contact. It needs no license.

The id is a hash made from `/etc/machine-id` (or `/var/lib/dbus/machine-id` when the first is missing or empty). The raw value
never leaves your machine, and no hardware is probed. What follows from that:

* The id stays the same until the operating system is reinstalled. Hardware changes do not change it.
* A virtual machine has its own id. A reinstalled machine has a new id and needs a new license file.
* Machines cloned from one disk image share one id, unless the image was prepared for cloning.
* A license names at most 16 machines, or it is written for any machine. Which one you get is set by your license agreement.

### 2. Install the license file

You get back one small text file. Do not edit it: any changed byte, even a space, makes it invalid.

The command looks for the license in this order and reads **only the first place that applies**. It does not fall through to the
next place if that file is bad.

1. `--license <file>` (or `--license=<file>`) on the command line.
2. The file named by the environment variable `VGPU_ENTERPRISE_LICENSE`, when it is set and not empty.
3. `$XDG_CONFIG_HOME/pantheonsim-turbo/license`, when `XDG_CONFIG_HOME` is an absolute path.
4. `~/.config/pantheonsim-turbo/license`, when `HOME` is an absolute path.

In 3 and 4, when the `pantheonsim-turbo` file does not exist but one in the old `pantheonsim-enterprise` directory does
(`$XDG_CONFIG_HOME/pantheonsim-enterprise/license` or `~/.config/pantheonsim-enterprise/license`, from before the product was
renamed), that one is used. A file in the new place always wins.

A `HOME` or `XDG_` value that does not start with `/` is ignored, here and for the state and cache directories below.

For one user on one machine, the last one is the simplest:

```
mkdir -p ~/.config/pantheonsim-turbo
cp license ~/.config/pantheonsim-turbo/license
vgpu-enterprise --license-info
```

`--license-info` prints the file used, the license id, customer, issue and expiry dates, modes, machines, this machine's id, and a
last line: `turbo mode:   allowed`, or `turbo mode:   refused:` with the reason. It exits 0 when allowed and 3 when refused. It
runs nothing and writes nothing.

Like `--mode` and `--license`, `--machine-id` and `--license-info` count only before the first engine word. After `run`, they
belong to your program.

The license is good through the whole of its expiry day, in UTC. It cannot be extended in place: you get a new file.

### 3. Run

```
vgpu-enterprise --mode turbo run --gpu nvidia/h100 ./hello
```

Every turbo run prints two lines on stderr before your program starts. Stdout is never touched.

```
vgpu-enterprise: turbo mode licensed to Acme Corp (license PS-2027-0007, expires 2027-12-31)
vgpu-enterprise: turbo mode: results may differ from simple mode (tensor-core sums, native CPU instructions; no NVIDIA card found, so nothing runs on a GPU)
```

The first is the licensee line. It puts the name and id from your license file in every turbo log. The second says what turbo
changed. On a machine with an NVIDIA card it ends `(tensor-core sums, native CPU instructions, and kernels run on the host GPU)`.
Setting `VGPU_QUIET=1` hides both lines. The `--quiet` option of `run` does not: it only silences the engine.

Without a valid license, turbo runs nothing, prints one line with the reason and exits 3. Simple mode still works: it never
reads the license, even a bad one.

After each allowed turbo run, today's date is written to `~/.local/state/pantheonsim-turbo/license-state` (under
`$XDG_STATE_HOME` when that is set). It guards against a clock that was set back. When that file does not exist yet, the date is
read from `~/.local/state/pantheonsim-enterprise/license-state` (the old name) if there is one; it is always written to the new place. The file is readable by you only. It is not written when its directory is a link
or belongs to another user. If the file cannot be written, turbo runs anyway.

### What turbo may change

Turbo may change the last bits of floating-point results. It is built not to change what kind of value a result is: a zero, an
infinity or a NaN stays one, with the two exceptions listed below.

| What | Changed in turbo | Where the difference shows |
| --- | --- | --- |
| Tensor-core sums (`wmma`, `mma.sync`) | Products are added one at a time, not with the rounding model measured on a real card. | Results of tensor-core code on general data. |
| Half precision (f16) and bf16 arithmetic, f32 division, and the fast math functions (reciprocal, square root, exp, log, sin, cos, tanh) | Computed with the CPU's own instructions. | The last bits. For the math functions, a few units in the last place; `tanh` more. |
| Programs on a machine with an NVIDIA card | Kernels that can run on the real card do, with the card's own arithmetic. | The last bits, also in atomics and reductions. |

Known exceptions and side effects:

* On a CPU with AVX512-BF16, infinity times a bf16 denormal gives NaN where simple mode gives infinity.
* A bf16 product very close to the overflow limit can overflow in one mode and not in the other.
* Instruction counters are lower in turbo for code that divides. Do not compare counters across modes.
* Checks and counters (`--strict`, `--race`, `--counters`, `--trace`) need the simulator. With them turbo does not use a card.
  Use simple mode for checks, counters and debugging.
* Integer results are not changed by the CPU code. `hello` above prints the same in both modes.
* On AMD (ROCm) programs turbo is expected to change nothing. Our tests require the same output in both modes there.

The limits above hold in our tests for single kernels. The error of a whole program is the sum of what its kernels do, and it is
not measured.

About the real card: turbo uses it only when the NVIDIA driver is present (`/dev/nvidiactl`). NVIDIA cards only. A kernel on the
card cannot be cancelled: after 600 seconds (`VGPU_HOST_GPU_TIMEOUT`) the process ends with exit code 124. To keep turbo off the
card, set `VGPU_HOST_GPU=off`. This path is tested by hand on our own cards, not by the weekly tests.

Output may not repeat from run to run. When a program needs more memory than the card has free, because it is larger than the card
or because another program holds a part of it, turbo splits the work between the card and the CPU, partly by measured time. The
split differs a little between runs, and so do the last bits; a language model can then write a different text each time. If you
need runs that repeat, keep turbo off the card (`VGPU_HOST_GPU=off`), which is slower, or use simple mode.

How much faster: in our measurements of kernel loops, not whole programs, turbo on a CPU alone was 48x to 125x faster than simple
on tensor-core loops and 1.4x to 8.1x faster on the other kinds of arithmetic in the table (19 small kernels, two CPUs, one
thread). A real program gains less, in proportion to the time it spends in those instructions. Whole-program speed is not measured.

### Compare a run in both modes

Nothing in the tarball compares results for you. Run the program once in each mode and compare what it writes:

```
vgpu-enterprise --mode simple run --gpu nvidia/h100 ./your-program > simple.out
vgpu-enterprise --mode turbo  run --gpu nvidia/h100 ./your-program > turbo.out
diff simple.out turbo.out
```

* The two turbo lines go to stderr, so they are not in `turbo.out`.
* A difference in the last digits is expected. Decide what tolerance your results need, and compare with that, not with `diff`,
  if the program prints floating-point numbers.
* A different verdict (a test that passes in one mode and fails in the other) is worth a look. First check whether the test asks
  for exact equality.
* A program that prints only `PASS` hides every number behind it. Print or save the numbers you care about.
* Every process started in either mode has `VGPU_ENTERPRISE_MODE=simple` or `turbo` in its environment. Your scripts can read it
  to record which mode made a result.

Use simple mode to confirm any result that matters.

## Using it in CI

The pattern is the same everywhere: keep the three release files in a private place you control, download them in the job, verify,
install into a directory inside the job, run. No root is needed. Commit `allowed_signers` to your repository: it is a public key,
and it must not come from the same place as the download.

Simple mode needs no license, so the simplest CI job has no secret except the download token.

Honest status: the two jobs below are written from the commands in this guide. We run the product on our own self-hosted
runners, in the container images listed under [Requirements](#requirements). The jobs themselves, as written here, were not run on
GitHub's or GitLab's hosted runners.

### GitHub Actions

```yaml
jobs:
  gpu-tests:
    runs-on: ubuntu-24.04
    env:
      PSIM_VERSION: "<version>"
      PSIM_URL: ${{ vars.PSIM_URL }}          # your private file server or package store
    steps:
      - uses: actions/checkout@v4
      - name: Build the tests
        run: make tests                        # your own build, with your CUDA 13 toolkit
      - name: Download, verify and install PantheonSim Turbo
        env:
          PSIM_DOWNLOAD_TOKEN: ${{ secrets.PSIM_DOWNLOAD_TOKEN }}
        run: |
          name=pantheonsim-turbo-$PSIM_VERSION-linux-x86_64
          mkdir -p "$RUNNER_TEMP/psim" && cd "$RUNNER_TEMP/psim"
          for f in "$name.tar.gz" SHA256SUMS SHA256SUMS.sig; do
            curl -fsSL -H "Authorization: Bearer $PSIM_DOWNLOAD_TOKEN" -o "$f" "$PSIM_URL/$f"
          done
          sha256sum -c SHA256SUMS
          ssh-keygen -Y verify -f "$GITHUB_WORKSPACE/ci/allowed_signers" -I pantheongpu-release -n pantheonsim-turbo -s SHA256SUMS.sig < SHA256SUMS
          tar -xzf "$name.tar.gz"
          "./$name/install.sh" --prefix "$RUNNER_TEMP/psim/prefix"
          echo "$RUNNER_TEMP/psim/prefix/bin" >> "$GITHUB_PATH"
      - name: Run the tests on a simulated H100
        run: vgpu-enterprise --mode simple run --gpu nvidia/h100 ./build/your-tests
```

For turbo, add the license from a secret before the run step, and change `simple` to `turbo`:

```yaml
      - name: Install the turbo license
        env:
          PSIM_LICENSE: ${{ secrets.PSIM_LICENSE }}
        run: |
          (umask 077; printf '%s\n' "$PSIM_LICENSE" | tr -d '\r' > "$RUNNER_TEMP/psim-license")
          echo "VGPU_ENTERPRISE_LICENSE=$RUNNER_TEMP/psim-license" >> "$GITHUB_ENV"
          vgpu-enterprise --license-info > /dev/null
```

### GitLab CI

```yaml
gpu-tests:
  image: registry.example.com/your-team/cuda-build:latest   # your build image; it needs curl, tar, sha256sum and ssh-keygen
  variables:
    PSIM_VERSION: "<version>"
  script:
    - make tests
    - |
      name=pantheonsim-turbo-$PSIM_VERSION-linux-x86_64
      mkdir -p "$CI_PROJECT_DIR/.psim" && cd "$CI_PROJECT_DIR/.psim"
      for f in "$name.tar.gz" SHA256SUMS SHA256SUMS.sig; do
        curl -fsSL -H "Authorization: Bearer $PSIM_DOWNLOAD_TOKEN" -o "$f" "$PSIM_URL/$f"
      done
      sha256sum -c SHA256SUMS
      ssh-keygen -Y verify -f "$CI_PROJECT_DIR/ci/allowed_signers" -I pantheongpu-release -n pantheonsim-turbo -s SHA256SUMS.sig < SHA256SUMS
      tar -xzf "$name.tar.gz"
      "./$name/install.sh" --prefix "$CI_PROJECT_DIR/.psim/prefix"
      cd "$CI_PROJECT_DIR"
    - .psim/prefix/bin/vgpu-enterprise --mode simple run --gpu nvidia/h100 ./build/your-tests
```

`PSIM_URL` and `PSIM_DOWNLOAD_TOKEN` are CI/CD variables you define; mask the token. For turbo, add the license as a CI/CD variable
of type **File** named `PSIM_LICENSE`. GitLab then puts the path of a temporary file in that variable. Add one line before the run
and change `simple` to `turbo`:

```yaml
    - export VGPU_ENTERPRISE_LICENSE="$PSIM_LICENSE"
```

### Keeping secrets out of the log

* The jobs above never print the token or the license. Do not add `set -x` to those steps, and do not `cat` the license file.
* The license file is not a password, but it names your company and license id, and a license for any machine works for whoever
  holds it until it expires. Store it as a secret.
* The licensee line and `--license-info` print the customer name, license id and expiry date. That is by design. The job above
  sends `--license-info` to `/dev/null` and uses only its exit code: 3 stops the job early with the reason on stderr.
* Paste the license into the secret exactly as it is. The signature covers every byte above its last line.

### The license and short-lived runners

A license bound to machines names up to 16 machine ids. That does not fit runners that are created for one job and thrown away:

* **Hosted or autoscaled runners.** Each job gets a fresh machine. We have not tested what `--machine-id` prints there. Expect
  it to change from job to job, or to be the same for every machine made from one image, including other people's. Do not bind a
  license to such an id.
* **Self-hosted runners that stay.** Each has a stable id. Run `--machine-id` once on each and have those ids put in the license.
* **A license for any machine** runs on every runner. If the file leaks, anyone can use it until it expires, and it cannot be
  withdrawn before that date. Such licenses are issued with short expiry dates, so plan for renewal: when the license expires,
  turbo exits 3 and the job fails.
* **No license in CI.** Run CI in simple mode, which is bit accurate and needs no license, and keep turbo for the machines named
  in your license.

Which of these your license agreement allows is a question for your PantheonGPU contact.

Two more things that differ on a short-lived runner. The clock guard's state file is gone after each job; nothing needs to be
done about that. And results kept between runs are lost: the result cache is under `~/.cache/pantheonsim-turbo/memo` (or
`$XDG_CACHE_HOME`). You may keep that directory between jobs with your CI system's cache; it is safe to delete at any time.
A cache from before the rename (`~/.cache/pantheonsim-enterprise/memo`) is moved to the new place the first time the new one is needed.

## Containers

The product runs in a container with no extra privileges in our tests (Docker, the images listed under
[Requirements](#requirements), both modes, as root inside the container). Install it in the image, or mount an installed prefix.

The image must be glibc based. Alpine and other musl images are not supported.

**The machine id inside a container is the container's own `/etc/machine-id`.** Many images have no such file, or an empty one.
Then:

* `vgpu-enterprise --machine-id` prints an error and exits 1.
* A license for any machine works.
* A license bound to machines is refused, with a message that says the machine has no id.

To bind a container to its host, mount the host's file read-only, then use the host's id in the license:

```
docker run --rm -v /etc/machine-id:/etc/machine-id:ro <image> vgpu-enterprise --machine-id
```

An image that ships a fixed `/etc/machine-id` gives every container the same id.

Honest status: our container tests use a license for any machine. A machine-bound license inside a container, with or without the
mount above, follows from how the id is read but is not tested.

Other things a container can restrict: an address-space limit (`ulimit -v`) stops the simulator, because it reserves a large
address range at start. A container without `HOME` and without the `XDG_` variables keeps no results between runs and has no
default license path; name the license with `--license` or `VGPU_ENTERPRISE_LICENSE`.

## Exit codes

| Code | Meaning |
| --- | --- |
| your program's | `run` starts your program in place, so its exit code and signals are its own. 0 from `--machine-id` and `--license-info` means success. |
| 1 | The command could not start the engine, or `--machine-id` found no id. The engine also uses 1 for its own failures, with a message. |
| 2 | Usage error: a bad `--mode` or `--license` flag. The engine also uses 2 for its own usage errors. |
| 3 | Turbo was refused: no license, or a license that is not valid here. Also `--license-info` when turbo would be refused. Nothing was run. |
| 124 | Turbo with a real card: a kernel stayed on the card past the time limit. |
| 127 | `run` could not execute your program (not found, or not executable). |

Code 3 from the license check always comes with a line on stderr that starts with `vgpu-enterprise:`. Your own program may also
exit 3, and the engine's `test` and `check` commands use 3 for "results differ". The stderr line tells them apart.

`install.sh` exits 0 on success, 1 when it cannot install here, 2 on a bad argument.

## Environment variables

Variables read by `vgpu-enterprise` itself:

| Variable | Meaning |
| --- | --- |
| `VGPU_ENTERPRISE_LICENSE` | Path of the license file. Used when there is no `--license` flag. |
| `VGPU_QUIET` | Any value except empty or `0` hides the two turbo lines and simple mode's line about ignored settings. The engine reads the same variable: `1` silences its own messages too. License errors are still printed. |
| `XDG_CONFIG_HOME`, `HOME` | Where the default license file is looked for. Absolute paths only. |
| `XDG_STATE_HOME`, `HOME` | Where the clock guard's state file is kept. |
| `XDG_CACHE_HOME`, `HOME` | Where results are kept between runs. |

Set by `vgpu-enterprise` for your program: `VGPU_ENTERPRISE_MODE` (`simple` or `turbo`). Setting it yourself has no effect; it
is always overwritten.

Engine settings you may set. A value you set is never overwritten, with one exception: simple mode is bit accurate whatever
your environment holds, so it ignores the settings that change results. If `VGPU_TC_EXACT`, `VGPU_MUFU_EXACT`,
`VGPU_PTX_CONTRACT` or `VGPU_HOST_GPU` is set, simple mode removes it for the run and says so in one stderr line
(hidden by `VGPU_QUIET`). Turbo mode removes nothing.

| Variable | Meaning |
| --- | --- |
| `VGPU_GPU` | The GPU model when `run` has no `--gpu`. Default `nvidia/h100`. |
| `VGPU_THREADS` | CPU threads the simulator uses. |
| `VGPU_MEMO=0` | Turns the result cache off. By default a kernel launch that was seen before, on identical memory, is not run again; its stored result is applied. Results are the same either way. |
| `VGPU_JIT=0` | Turns off compiling hot GPU code with the host's C++ compiler. Results are the same either way. |
| `VGPU_HOST_GPU=off` | Turbo only: do not use the machine's NVIDIA card. |
| `VGPU_TC_EXACT=1` | Turbo only: keep the measured rounding model for tensor-core sums. |
| `VGPU_HOST_GPU_TIMEOUT` | Turbo with a card: seconds before a kernel stuck on the card ends the process. Default 600. |
| `VGPU_HOST_GPU_NOTICE=0` | Turbo with a card: do not say why the program, or part of it, runs on the CPU (the lines that start with `host_gpu: notice:`). |

The result cache on disk holds at most 4 GiB and removes the least recently used entries first.

The engine reads many more `VGPU_` variables, for diagnostics and tuning. They are listed in the command-line reference of the
open PantheonSim project. Do not set variables you find in the binary that are not documented there or here: some exist only for
our tests and can change without notice.

## Troubleshooting

Every message the command prints itself starts with `vgpu-enterprise:`. Messages that start with `vgpu`, `vgpu run:` or
`host_gpu:` come from the engine. In the messages below, `<...>` stands for a value from your system. Messages about the content of a
license end with the license file's path in square brackets.

### Usage (exit code 2)

* `vgpu-enterprise: --mode needs a value (simple or turbo)`: `--mode` was the last word. Add the mode.
* `vgpu-enterprise: --mode must be simple or turbo, got '<value>'`: there are exactly two modes, and no other names. An empty
  value (`--mode=`) gives the same message. This is only checked before the first engine word; after it, `--mode` goes to
  your program.
* `vgpu-enterprise: --license needs a file name`: `--license` was the last word. Add the path.

### Turbo was asked for, but the run is simple (no error)

* No turbo lines on stderr, and `VGPU_ENTERPRISE_MODE` is `simple`: `--mode turbo` stands after `run` (or another engine word),
  so it was passed on and not used. Move it to the front: `vgpu-enterprise --mode turbo run ...`. See "Order matters" under
  [First run](#first-run-simple-mode).
* `vgpu-enterprise: simple mode is bit accurate: ignoring <names> from the environment`: not an error. Simple mode found
  result-changing settings in your environment and ignored them. See [Environment variables](#environment-variables).

### Starting (exit code 1)

* `vgpu-enterprise: this machine has no id (/etc/machine-id is missing or empty)`: from `--machine-id`. Usual in containers; see
  [Containers](#containers). `/var/lib/dbus/machine-id` is read too when the first file is missing or empty.
* `vgpu-enterprise: cannot run <path>/vgpu: <reason>`: the engine binary must sit beside `vgpu-enterprise` in
  `lib/pantheonsim-turbo`. Someone copied one file without the rest. Install again, and keep the directory whole.
* `vgpu-enterprise: readlink: <reason>`: the command could not read `/proc/self/exe` to find its own location. Usually `/proc`
  is not mounted.

### License file not found or not readable (exit code 3)

* `vgpu-enterprise: turbo mode needs a license, and none was found at <path> (use --license <file> or VGPU_ENTERPRISE_LICENSE)`:
  there is no flag and no variable, and the default file is missing or unreadable. Put the license at the path shown, or name it.
* `vgpu-enterprise: cannot read <file>: <reason>`: the file named by `--license` or `VGPU_ENTERPRISE_LICENSE` cannot be opened.
  Check the path and its permissions. A directory gives this message too. In CI, check that the step that writes the file ran.
* `vgpu-enterprise: no license: set --license, VGPU_ENTERPRISE_LICENSE or HOME`: no flag, no variable, and neither `HOME` nor
  `XDG_CONFIG_HOME` is an absolute path, so there is no default path. Usual in minimal containers. Name the file.
* `vgpu-enterprise: <file> is too large to be a license`: the file is over 64 KiB, or the path names something that never ends
  (a device). It is not a license file.

### License file damaged or of the wrong kind (exit code 3)

* `vgpu-enterprise: the license file is empty`: in CI this usually means the secret is not set, or not available to this job.
* `vgpu-enterprise: the license file does not end in a signature= line`: the file was cut short, or it is not a license file.
  Copy it again from the original.
* `vgpu-enterprise: the license signature is not valid (file edited, or signed by another issuer)`: a byte changed. Common
  causes: an editor or a mail program changed the text, a copy and paste lost a line, or the file was issued for another build.
  Use the original file, unchanged. If it still fails, check that `VERSION` says `license_key=production` and ask for a new file.
* `vgpu-enterprise: the license has version <n>; this build reads version 2`: the file is for another release. A version 1 file
  adds `(version 1 names no machine and no issue date: ask the issuer for a new file)`. Ask for a new file.
* `vgpu-enterprise: the license is malformed: <detail>`: the signature is good but a field is wrong, so the mistake was made when
  the file was issued. Send the whole message to your PantheonGPU contact. The details are: `malformed line '<line>'`,
  `a line has a control character`,
  `field '<name>' appears twice`, `no <name> field`, `<name> is not YYYY-MM-DD` (a date must be written exactly that way), and
  `machines is not 'any' or a list of up to 16 machine ids`.
* `vgpu-enterprise: this build has a bad license public key`: the build is broken, not your license. Report it.

### License valid, but not here or not now (exit code 3)

* `vgpu-enterprise: the license for <customer> (<id>) expired on <date>`: the license was good through that day, in UTC. Ask for
  a renewal. Simple mode still works.
* `vgpu-enterprise: the license for <customer> (<id>) does not cover this machine: its id is <machine id> (send that to the issuer)`:
  the license names other machines. Causes: a new or reinstalled machine, a file copied from a colleague, a CI runner that is not
  in the list. Send the id shown and ask for a new file.
* `vgpu-enterprise: the license for <customer> (<id>) does not cover this machine: it has no machine id (/etc/machine-id is missing or empty; in a container, mount the host's file read-only)`:
  see [Containers](#containers).
* `vgpu-enterprise: the license for <customer> (<id>) does not allow turbo mode (allowed: <modes>)`: the license was issued
  without turbo. Ask your PantheonGPU contact.
* `vgpu-enterprise: the system clock gives no usable date (<date>): correct the clock`: the machine's clock is so far off that
  its date cannot be written as a normal date. Set the clock.
* `vgpu-enterprise: the system clock says <today>, before the license for <customer> (<id>) was issued (<date>): correct the clock`:
  the machine's date is more than a day before the license's issue date. Set the clock (in UTC terms) and run again.
* `vgpu-enterprise: the system clock says <today>, but turbo mode last ran here on <date>: correct the clock (if it is right now, delete <state file>)`:
  the date is more than a day before the last turbo run recorded for this user. Either the clock is wrong now: correct it. Or
  the clock was wrong, in the future, during an earlier run and is right now: delete the file the message names.

### The installer

* `install.sh: this build is for Linux on x86-64, this machine is <system> <cpu>`: not a supported system.
* `install.sh: the binary does not run on this system (it needs glibc 2.28 or newer; this system has: <version>)`: the system is
  too old, or it is not glibc based. The loader's own error follows the message. An older installed version is left in place.
* `install.sh: run it from the unpacked tarball`: the script was copied away from the files it installs.
* `install.sh: --prefix needs a directory`, or a `usage:` line: a bad argument.
* `install.sh: HOME is not set, pass --prefix DIR`: there is no default place to install to. Pass `--prefix`.

### From the engine

* A message from `vgpu run:` that your program needs one CUDA library version while this build has another: the program was
  built with a CUDA 12 toolkit. Rebuild it with CUDA 13.
* `vgpu run: cannot execute '<program>': <reason>`, exit code 127: the program path is wrong or the file is not executable.
* The program runs but reports a real GPU, or no GPU: it did not load the simulator. Build with `-cudart shared`. If `run` says
  the program carries an old-style library path (`DT_RPATH`), add `--preload` after `run`.
* A message that starts with `host_gpu:` and ends `mode off`, in turbo on a machine with an NVIDIA card: the card could not be
  used for the reason given, and the run continued in the simulator. It is not an error.
* A line that starts with `host_gpu: notice:`, in turbo on a machine with an NVIDIA card: the program, or part of it, runs on the
  CPU, and the line says why: another process holds the card, the program's memory does not fit the card, or turbo measured the CPU
  as the faster side for this program. Results stay valid; it is not an error. Each reason is said once in a process, on stderr.
  `VGPU_HOST_GPU_NOTICE=0` hides these lines, and so does `VGPU_QUIET=1`.
* Nothing is printed in turbo where you expect the two lines: `VGPU_QUIET` is set.

When you report a problem, send the output of `vgpu-enterprise --version`, the file `VERSION`, the full message, and for license
problems the output of `vgpu-enterprise --license-info`.

## What is not supported

* **ARM (aarch64) and any CPU other than x86-64.** There is no build. The installer refuses.
* **macOS and Windows.** Linux only. Windows Subsystem for Linux is not tested.
* **musl systems (Alpine).** The binaries need glibc. Not tested, not expected to work.
* **glibc older than 2.28** (RHEL 7, Ubuntu 18.04 and older).
* **Kernels and distributions outside the tested list.** They may work; we have not run them. See [Requirements](#requirements).
* **CUDA 12 programs with this tarball.** Its libraries stand in for CUDA 13.
* **Programs with the CUDA runtime linked statically.**
* **Timing.** The simulator computes results and exact counters. It has no performance model and predicts no run time.
* **AMD cards as the real card in turbo.** Only NVIDIA cards are used. On other machines turbo uses the CPU.
* **Checks and counters on kernels that turbo runs on a real card.** Use simple mode.
* **Withdrawing a license before it expires, and a license server.** The check is offline by design.
* **Bit-identical turbo results** across CPUs, across machines with and without an NVIDIA card, or against simple mode.
* **A machine-bound license on machines with no machine id.** See [Containers](#containers).
