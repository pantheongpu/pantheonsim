# Build-level optimisation of the shipped binary

Question (round 4, 2026-11-19): can the release binary be made faster in both modes by build options alone (link-time optimisation,
profile-guided optimisation, linker and visibility flags), with no result bit changed?

**Answer: not with anything that is safe to ship today.** Nothing was turned on in the release build.

| option | result bits | kernels | whole programs | other programs | build cost | decision |
| --- | --- | --- | --- | --- | --- | --- |
| Link-time optimisation (`VGPU_LTO=ON`) | identical | no change (0.998 to 1.006, inside the noise) | no change | `api` about 1 % faster, the rest unchanged | +7 to 10 % time, no more memory; libraries 13 % smaller | not on: no speed-up. Available as `LTO=ON` for its size |
| Profile-guided optimisation, trained on the 19 kernels (PGO-k) | identical | 9 % (simple) and 19 % (turbo) faster; simple tensor kernels 8 to 70 % slower | two 29 % faster, one 35 % slower in simple; all three 31 to 48 % slower in turbo | untrained engine set 17 to 49 % slower | 2.0x the build time | not kept: overfits |
| Profile-guided optimisation, wider training (PGO-w: kernels + engine set, partial-training, exact SIMD units without profile) | identical | 15 % (simple) and 19 % (turbo) faster; the division and special-function kernels 24 to 33 % | held out: two 1 % faster, `conv_f16` 20 % (simple) and 26 % (turbo) slower | trained engine set 3 to 11 % faster | 2.3x the build time | not kept: one of three held-out programs loses a fifth. The best lead for a follow-up |
| `-fno-semantic-interposition` | identical | no change | 1.0 to 1.3 % slower | `api` 5 % faster | none | not kept |
| `-fno-plt`, hidden visibility, `-Bsymbolic` | not measured | | | | | not tried: see "Flags not kept" |
| `-O3` on the hot files | | | | | | already the case: every engine file is compiled `-O3` (CMake `Release`) |

Two things in the release build did change, for size and not for speed (see "Release packaging"): each shim library ships once, and the
executables are stripped. The tarball went from 66.2 MB to 27.8 MB.

Everything below was measured on the round's AWS rigs with the release toolchain (Rocky Linux 8 container, gcc-toolset-12 = GCC 12.2,
glibc 2.28, CUDA 13.0 `nvcc`), never with the rig's own compiler. Numbers are comparisons on one machine, not absolute speeds.

## Method

* **Builds**: `cmake -B build <options>`, `vgpu-enterprise`, then every shim, as `scripts/portability/build-baseline.sh` does, in a
  `rockylinux:8` container with the packages that script installs.
* **Timing**: `turbo/tools/cpu-bench.sh` (one process per run, the two sides alternating A B A B, one simulator thread, pinned to one
  vCPU whose sibling is idle, process CPU seconds, median of the per-pair ratio). The two sides are two BUILDS under the same mode: each
  side sets `LD_LIBRARY_PATH` to its own `shim/`. Mode settings are those of `scripts/bench-modes.sh`. The counting run that precedes
  the pairs warms each build's caches and gives the warp-instruction counts of both sides.
* **Programs**:
  * *kernels*: the 19 workloads of `bench_turbo.cu`, full size, simple and turbo;
  * *whole programs*: `gemm_f16 1024 1`, `attention_f16 2048 256`, `conv_f16 32 256` (this repository's own programs from branch
    `r3-programs`, which had not landed when this was measured; sources taken from that branch unchanged), simple and turbo;
  * *engine set*: the 16 workloads of the engine's `tools/bench/kernels/bench.cu`, full size, on the SASS engine in simple and in turbo
    mode and on the PTX interpreter in simple mode. They are short (0.02 to 0.3 s) and include the launch, API and start-up paths.
* **Noise**: a control pass (the baseline build against itself) per set and mode. A difference is believed only when it is well outside it.
* **Ratios** are B/A: below 1 is faster. "Baseline" is the release build as it was (`-DVGPU_LTO=OFF`).

Two rigs were used. The first (c7i.8xlarge, Spot, Xeon 8488C) was reclaimed by AWS during the PGO measurement; its tables below were
copied from the session before it went, and its raw run files are lost. The second (c7i.4xlarge, on demand, same CPU model) repeated
the LTO comparison and ran the PGO ones; its raw `cpu-bench` tables are in `docs/release-build-data/`.

## What `VGPU_LTO` does

`VGPU_LTO=ON` (the engine's default; every build of this repository passed `OFF`) sets `CMAKE_INTERPROCEDURAL_OPTIMIZATION` for a Release
build. With GCC that is `-flto=auto -fno-fat-lto-objects` on every target: GCC's partitioned whole-program mode (there is no "thin"
mode in GCC), re-optimising at each link. Details that matter:

* The `vgpu` static archive (the engine core, linked into every shim) is compiled `-flto=auto -ffat-lto-objects`: each object holds
  both machine code and the intermediate form, so unit tests link the machine code in seconds and the shims link with LTO.
* Each of the 45 shim libraries and the `vgpu` executable re-optimises the archive members it pulls in. That is where the link time goes.
* The hot translation units are compiled **outside** LTO on purpose (`-fno-lto -falign-functions=64 -falign-loops=32`): the SASS
  executor, the PTX interpreter, the memory manager, the SIMD kernels and the AMD tier. The engine found that inside the LTO unit any
  unrelated edit moved their speed by 3 to 14 %. So LTO cannot change the code the benchmark kernels spend their time in; it reaches the
  API, launch, loader and library code.
* `-flto=auto` starts one optimiser process per CPU the link can see, and the Makefile build runs several links at once. In a container
  limited to 6 or 8 CPUs the peak was the same as without LTO (below). On a 32-thread shared runner with no CPU limit it would be
  several times more processes: run the release build with a CPU limit (`docker run --cpuset-cpus`), which also bounds the memory.

## First rig: LTO and `-fno-semantic-interposition`

c7i.8xlarge (Xeon Platinum 8488C), pinned to vCPU 1 or 2, 5 pairs (control 3 pairs), commit `51778e4f` plus this branch's build changes.

Builds (`-j6` in a 6-vCPU container unless noted; peak = largest sum of process memory in the container, sampled twice a second):

| build | options | build time | peak memory | `shim/` stripped, each library once | `vgpu` stripped |
| --- | --- | ---: | ---: | ---: | ---: |
| baseline | `-DVGPU_LTO=OFF` | 734 s (`-j8`, 8 vCPU) | 1.85 GB | 73.8 MB (44 libraries: one lost to the link race below) | 8.09 MB |
| LTO | `-DVGPU_LTO=ON` | 804 s | 1.85 GB | 63.9 MB | 7.32 MB |
| nsi | `OFF`, `-fno-semantic-interposition` | 736 s | 1.85 GB | 74.7 MB | 8.10 MB |
| LTO + nsi | `ON`, `-fno-semantic-interposition` | 805 s | 1.85 GB | 64.2 MB | 7.32 MB |
| LTO + PGO | `ON`, profile from the 38 training runs | 1669 s at `-j4` (611 instrumented build, 188 training, 870 optimised build) | 1.85 GB | 67.1 MB | 5.68 MB |

The peak is one large compilation (it is the same in every build); the LTO links never exceeded it.

Kernels, B/A against the baseline (median; min..max over the pairs):

| program | baseline s (simple) | control | LTO, simple | nsi, simple | baseline s (turbo) | control | LTO, turbo | nsi, turbo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wmma_f16 | 6.59 | 1.000 | 1.000 (0.999..1.015) | 0.999 (0.999..1.000) | 0.11 | 0.992 | 1.002 (0.998..1.012) | 1.003 (0.996..1.012) |
| wmma_bf16 | 6.61 | 1.000 | 1.000 (0.999..1.000) | 1.000 (0.999..1.001) | 0.10 | 1.008 | 1.001 (0.994..1.004) | 1.004 (0.999..1.008) |
| wmma_tf32 | 7.32 | 1.000 | 0.999 (0.999..1.001) | 1.000 (0.999..1.000) | 0.15 | 0.984 | 1.000 (0.978..1.015) | 1.004 (1.002..1.029) |
| mma_f16 | 6.59 | 1.002 | 1.000 (0.999..1.002) | 1.000 (0.999..1.000) | 0.12 | 0.998 | 1.002 (0.998..1.005) | 1.005 (0.995..1.010) |
| mma_bf16 | 6.60 | 1.000 | 1.000 (0.999..1.001) | 1.000 (1.000..1.001) | 0.11 | 0.999 | 1.004 (1.001..1.008) | 1.013 (1.011..1.017) |
| mma_tf32 | 5.55 | 1.000 | 1.001 (1.000..1.001) | 1.000 (1.000..1.000) | 0.10 | 1.002 | 0.998 (0.995..1.012) | 0.998 (0.995..1.021) |
| hfma2_f16 | 5.46 | 0.999 | 1.002 (1.000..1.003) | 1.013 (1.009..1.015) | 1.11 | 1.002 | 1.000 (0.991..1.002) | 1.042 (1.034..1.054) |
| hfma2_bf16 | 5.68 | 0.998 | 1.000 (0.998..1.000) | 1.001 (0.999..1.001) | 0.99 | 0.997 | 0.994 (0.989..0.996) | 1.003 (1.002..1.004) |
| cvt | 4.70 | 1.003 | 0.998 (0.983..1.012) | 1.000 (0.991..1.019) | 3.46 | 1.004 | 1.001 (0.997..1.005) | 1.000 (0.993..1.008) |
| rcp | 6.09 | 1.002 | 0.999 (0.997..1.001) | 1.001 (0.999..1.002) | 2.70 | 1.000 | 0.996 (0.995..1.001) | 0.992 (0.985..0.995) |
| rsqrt | 6.48 | 0.995 | 0.996 (0.994..0.997) | 0.990 (0.985..0.993) | 2.72 | 1.000 | 0.998 (0.996..1.010) | 0.994 (0.988..0.998) |
| sqrt | 6.20 | 0.996 | 0.999 (0.986..1.008) | 1.003 (1.000..1.005) | 2.67 | 1.002 | 1.013 (1.004..1.025) | 0.999 (0.994..1.006) |
| ex2 | 6.62 | 0.999 | 0.997 (0.996..0.999) | 0.986 (0.982..0.988) | 2.80 | 0.998 | 0.985 (0.982..0.996) | 0.963 (0.954..0.973) |
| lg2 | 6.93 | 0.996 | 0.997 (0.995..0.998) | 0.997 (0.997..1.004) | 2.83 | 1.000 | 1.001 (0.997..1.003) | 0.992 (0.984..0.997) |
| sin | 5.95 | 0.993 | 0.996 (0.995..1.001) | 0.992 (0.988..1.009) | 2.17 | 1.003 | 0.987 (0.983..0.994) | 0.976 (0.967..0.977) |
| cos | 5.93 | 1.004 | 0.997 (0.995..0.999) | 0.992 (0.989..0.993) | 2.16 | 1.004 | 0.993 (0.988..1.006) | 0.985 (0.983..0.990) |
| tanh | 7.11 | 1.000 | 0.999 (0.998..1.003) | 1.001 (0.993..1.002) | 3.04 | 1.000 | 1.012 (1.006..1.021) | 0.999 (0.989..1.003) |
| fdiv | 5.79 | 0.996 | 0.994 (0.985..0.995) | 1.001 (0.999..1.002) | 1.58 | 0.999 | 0.999 (0.996..1.000) | 0.984 (0.983..0.986) |
| ml_mix | 6.67 | 1.001 | 1.003 (1.002..1.004) | 1.000 (0.998..1.001) | 0.88 | 1.008 | 1.020 (1.002..1.033) | 1.001 (0.989..1.014) |
| **geometric mean** | | 0.999 | **0.999** | **0.999** | | 1.000 | **1.000** | **0.998** |

Whole programs:

| program | baseline s (simple) | control | LTO, simple | nsi, simple | baseline s (turbo) | control | LTO, turbo | nsi, turbo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gemm_f16 | 6.78 | 0.997 | 0.999 (0.996..1.001) | 1.003 (1.003..1.006) | 0.53 | 0.993 | 0.996 (0.991..1.001) | 1.005 (1.001..1.009) |
| attention_f16 | 12.56 | 0.997 | 1.000 (0.999..1.003) | 1.002 (1.000..1.003) | 0.96 | 1.000 | 1.000 (0.998..1.007) | 1.010 (1.001..1.011) |
| conv_f16 | 3.03 | 1.008 | 0.998 (0.996..1.016) | 1.026 (1.025..1.027) | 2.23 | 1.003 | 1.009 (1.000..1.010) | 1.025 (1.023..1.027) |
| **geometric mean** | | 1.001 | **0.999** | **1.010** | | 0.999 | **1.002** | **1.013** |

Engine set (16 short workloads; geometric mean, and the rows that moved by more than the control did):

| set | control | LTO | nsi | rows outside the noise |
| --- | ---: | ---: | ---: | --- |
| SASS, simple | 0.998 | 0.997 | 0.995 | LTO: `launch` 0.985, `api` 0.991. nsi: `api` 0.952, `int_alu` 0.972, `launch` 0.979 |
| SASS, turbo | 1.000 | 0.994 | 0.989 | LTO: `api` 0.991, `warp` 0.989. nsi: `api` 0.950, `int_alu` 0.985 |
| PTX, simple | 0.999 | 0.993 | 0.991 | LTO: `launch` 0.982, `api` 0.991, `texture` 1.021 (slower). nsi: `api` 0.948, `f32_fma` 0.969, `divergent` 0.981 |

`startup` (a few milliseconds of CPU) moved by up to 7 % in the control itself and is not read.

The warp-instruction counts of both sides were identical on every program of every comparison.

Reading:

* **LTO**: no effect on the kernels or the whole programs (every geometric mean within 0.2 % of 1, which is the control's own size). On
  the short API-bound workloads `api` is about 1 % and `launch` 1 to 2 % faster in all three sets, a little outside the noise. It makes
  the binaries 13 % smaller and costs 70 s of build (about 10 %) and no memory.
* **`-fno-semantic-interposition`**: `api` 5 % faster, but `conv_f16` 2.5 % slower in both modes, `hfma2_f16` 1.3 % and 4.2 % slower, the
  whole-program mean 1.0 to 1.3 % slower. Unchanged hot code landing in a different place, which is the layout sensitivity the engine
  documents. Not a gain. It is also unsafe together with LTO: see "Flags not kept".

## Second rig: LTO again, and PGO

c7i.4xlarge (Sapphire Rapids, 8 cores), pinned to vCPU 1 or 2 with the sibling idle, other agents busy on the other cores. The source
is this branch on `origin/round3-b` (`9d29e4b8`). Builds at `-j6` in a 6-vCPU container:

| build | options | build time | peak memory | `shim/` stripped | `vgpu` stripped |
| --- | --- | ---: | ---: | ---: | ---: |
| baseline | `-DVGPU_LTO=OFF` | 832 s | 1.85 GB | 74.1 MB | 8.09 MB |
| LTO | `-DVGPU_LTO=ON` | 890 s | 1.85 GB | 63.9 MB | 7.32 MB |
| PGO-k | LTO, profile from the 19 kernels in both modes (38 runs) | 1739 s (648 instrumented build, 202 training, 889 optimised build) | 1.85 GB | 67.2 MB | 5.68 MB |
| PGO-w | LTO, profile from the kernels and the engine set (86 runs), `-fprofile-partial-training`, `simd.cpp` and `lanes.cpp` without profile | 2058 s at `-j4` (688, 270, 1100) | 1.85 GB | 74.9 MB | 7.83 MB |

Kernels (B/A, median; min..max over the pairs; LTO and the control 3 pairs, PGO-k 5 pairs, PGO-w 3 pairs):

| simple mode | baseline s | control | LTO against baseline | PGO-k against LTO | PGO-w against LTO |
| --- | ---: | ---: | ---: | ---: | ---: |
| wmma_f16 | 7.22 | 1.000 | 1.020 (0.992..1.026) | 1.084 (1.071..1.096) | 0.977 (0.976..0.977) |
| wmma_bf16 | 7.29 | 0.997 | 1.002 (0.969..1.002) | 1.080 (1.050..1.083) | 0.977 (0.977..0.980) |
| wmma_tf32 | 8.00 | 1.000 | 1.014 (0.999..1.017) | 1.706 (1.670..1.757) | 1.030 (1.029..1.032) |
| mma_f16 | 7.44 | 1.000 | 0.977 (0.956..0.987) | 1.082 (1.076..1.098) | 0.977 (0.977..0.978) |
| mma_bf16 | 7.21 | 0.999 | 1.001 (1.000..1.013) | 1.078 (1.069..1.099) | 0.977 (0.976..0.979) |
| mma_tf32 | 6.20 | 0.996 | 0.990 (0.977..0.995) | 1.326 (1.310..1.388) | 0.971 (0.971..0.972) |
| hfma2_f16 | 6.07 | 1.000 | 1.003 (0.990..1.012) | 0.956 (0.942..0.976) | 0.954 (0.951..0.956) |
| hfma2_bf16 | 6.33 | 1.002 | 1.001 (0.972..1.002) | 0.786 (0.762..0.810) | 0.847 (0.846..0.847) |
| cvt | 5.99 | 0.999 | 1.009 (0.976..1.022) | 0.935 (0.919..0.940) | 0.887 (0.870..0.895) |
| rcp | 6.63 | 0.999 | 0.995 (0.964..1.011) | 0.732 (0.716..0.747) | 0.737 (0.724..0.739) |
| rsqrt | 6.97 | 1.000 | 1.047 (0.990..1.048) | 0.739 (0.723..0.756) | 0.735 (0.731..0.741) |
| sqrt | 6.79 | 1.001 | 0.999 (0.993..1.007) | 0.741 (0.729..0.780) | 0.733 (0.732..0.735) |
| ex2 | 7.07 | 0.997 | 1.009 (0.976..1.020) | 0.764 (0.755..0.789) | 0.755 (0.752..0.755) |
| lg2 | 7.70 | 0.998 | 0.989 (0.984..0.996) | 0.716 (0.715..0.726) | 0.711 (0.710..0.711) |
| sin | 6.39 | 0.998 | 1.015 (1.002..1.024) | 0.822 (0.816..0.826) | 0.800 (0.799..0.801) |
| cos | 6.30 | 1.003 | 1.021 (1.013..1.029) | 0.811 (0.808..0.828) | 0.820 (0.816..0.821) |
| tanh | 7.80 | 1.000 | 0.998 (0.983..1.001) | 0.768 (0.760..0.769) | 0.771 (0.770..0.773) |
| fdiv | 6.10 | 1.001 | 1.027 (1.010..1.035) | 0.753 (0.751..0.756) | 0.763 (0.761..0.763) |
| ml_mix | 7.60 | 0.997 | 1.000 (0.998..1.001) | 0.969 (0.967..0.970) | 0.914 (0.913..0.917) |
| **geometric mean** | | 0.999 | **1.006** | **0.913** | **0.853** |

| turbo mode | baseline s | control | LTO against baseline | PGO-k against LTO | PGO-w against LTO |
| --- | ---: | ---: | ---: | ---: | ---: |
| wmma_f16 | 0.13 | 1.006 | 0.997 (0.994..1.005) | 0.934 (0.930..0.936) | 0.952 (0.948..0.952) |
| wmma_bf16 | 0.12 | 1.001 | 1.004 (0.997..1.005) | 0.956 (0.948..0.961) | 0.951 (0.949..0.963) |
| wmma_tf32 | 0.18 | 0.992 | 1.001 (0.981..1.026) | 0.890 (0.879..0.984) | 0.901 (0.889..0.970) |
| mma_f16 | 0.14 | 1.000 | 0.998 (0.998..1.007) | 0.912 (0.910..0.917) | 0.932 (0.928..0.946) |
| mma_bf16 | 0.13 | 0.998 | 1.004 (1.002..1.005) | 0.933 (0.932..0.938) | 0.932 (0.932..0.939) |
| mma_tf32 | 0.12 | 1.008 | 0.989 (0.974..0.995) | 1.005 (0.923..1.010) | 0.924 (0.922..0.935) |
| hfma2_f16 | 1.27 | 0.999 | 1.004 (1.000..1.051) | 0.709 (0.696..0.718) | 0.721 (0.696..0.725) |
| hfma2_bf16 | 1.13 | 1.002 | 1.000 (0.999..1.003) | 0.879 (0.871..0.885) | 0.886 (0.885..0.887) |
| cvt | 4.39 | 1.005 | 0.999 (0.991..1.005) | 0.933 (0.923..0.942) | 0.930 (0.919..0.933) |
| rcp | 2.91 | 0.999 | 1.000 (0.955..1.003) | 0.684 (0.679..0.685) | 0.681 (0.678..0.684) |
| rsqrt | 2.92 | 1.001 | 0.998 (0.995..1.009) | 0.686 (0.681..0.688) | 0.683 (0.682..0.689) |
| sqrt | 2.87 | 1.000 | 1.002 (0.985..1.004) | 0.680 (0.675..0.683) | 0.671 (0.668..0.672) |
| ex2 | 3.00 | 0.984 | 0.991 (0.985..1.008) | 0.696 (0.691..0.707) | 0.687 (0.684..0.705) |
| lg2 | 3.07 | 1.001 | 0.990 (0.977..0.991) | 0.707 (0.696..0.712) | 0.705 (0.704..0.710) |
| sin | 2.30 | 0.998 | 1.000 (0.994..1.011) | 0.760 (0.758..0.765) | 0.763 (0.749..0.764) |
| cos | 2.30 | 0.989 | 0.994 (0.992..0.998) | 0.767 (0.764..0.789) | 0.761 (0.761..0.766) |
| tanh | 3.27 | 0.998 | 0.997 (0.992..1.031) | 0.718 (0.716..0.730) | 0.709 (0.703..0.710) |
| fdiv | 1.70 | 1.002 | 0.992 (0.989..0.995) | 0.723 (0.720..0.727) | 0.729 (0.729..0.733) |
| ml_mix | 1.02 | 1.000 | 0.996 (0.995..0.999) | 0.979 (0.976..0.980) | 0.964 (0.964..0.970) |
| **geometric mean** | | 0.999 | **0.998** | **0.810** | **0.807** |

Whole programs (5 pairs; LTO and the control 3 pairs):

| simple mode | baseline s | control | LTO against baseline | PGO-k against LTO | PGO-w against LTO |
| --- | ---: | ---: | ---: | ---: | ---: |
| gemm_f16 | 7.40 | 1.001 | 1.001 (0.999..1.002) | 0.711 (0.708..0.712) | 0.990 (0.989..0.992) |
| attention_f16 | 13.73 | 1.000 | 1.000 (1.000..1.000) | 0.721 (0.719..0.722) | 0.985 (0.983..0.986) |
| conv_f16 | 3.26 | 1.001 | 1.001 (0.999..1.001) | 1.347 (1.344..1.351) | 1.195 (1.194..1.197) |
| **geometric mean** | | 1.000 | **1.001** | **0.884** | **1.052** |

| turbo mode | baseline s | control | LTO against baseline | PGO-k against LTO | PGO-w against LTO |
| --- | ---: | ---: | ---: | ---: | ---: |
| gemm_f16 | 0.57 | 1.002 | 1.007 (1.005..1.010) | 1.313 (1.311..1.329) | 0.996 (0.995..0.999) |
| attention_f16 | 1.06 | 1.001 | 1.007 (1.000..1.012) | 1.332 (1.330..1.342) | 0.990 (0.988..0.993) |
| conv_f16 | 2.38 | 1.000 | 1.003 (1.001..1.006) | 1.475 (1.467..1.477) | 1.262 (1.260..1.265) |
| **geometric mean** | | 1.001 | **1.006** | **1.371** | **1.076** |

Engine set, 15 workloads (`startup` left out: a few milliseconds). Geometric mean, then the fastest and the slowest row:

| set | control | LTO against baseline | PGO-k against LTO | PGO-w against LTO |
| --- | --- | --- | --- | --- |
| SASS, simple | 1.003 (largest move 2.4 %) | **1.000**; `atomics` 0.987 to `f32_fma` 1.010 | **1.205**; `f32_fma` 0.947 to `shared` 1.606 | **0.971**; `texture` 0.798 to `shared` 1.084 |
| SASS, turbo | 1.002 (largest move 1.1 %) | **1.000**; `wmma` 0.989 to `launch` 1.016 | **1.169**; `f32_fma` 0.943 to `shared` 1.608 | **0.969**; `texture` 0.795 to `shared` 1.092 |
| PTX, simple | 1.000 (largest move 1.1 %) | **0.999**; `f64_fma` 0.965 to `mem` 1.013 | **1.486**; `f64_subnormal` 1.017 to `int_alu` 2.429 | **0.894**; `texture` 0.720 to `f64_fma` 1.012 |

Warp-instruction counts of the two sides: identical on every program of every comparison.

Reading:

* **LTO**: again nothing on the kernels and the whole programs. The 2 to 5 % rows of the simple kernels (`rsqrt`, `fdiv`, `cos`) ran while
  another build was using the rig and did not appear on the first rig (0.994 to 0.997 there). `api` is 1 % faster again; the 1 to 2 %
  on `launch` seen on the first rig is not there.
* **PGO-k** (trained on exactly the 19 kernels that are timed): the division and special-function kernels are 18 to 32 % faster in both
  modes. But the simple-mode tensor kernels, which were in the training set, are 8 to 70 % slower; the whole programs are 31 to 48 %
  slower in turbo; and the engine set, which the profile never saw, is 17 % (SASS) to 49 % (PTX interpreter, `int_alu` 2.4x) slower.
  GCC compiles for size every function the training run did not execute. This is the overfitting the task asked to look for, and it
  is large.
* **Where the tensor loss came from**: rebuilding only `src/simd/simd.cpp` and `src/simd/lanes.cpp` without their profile, in a copy
  of the PGO-k tree, brought `wmma_tf32` back from 4.11 s to 2.47 s (LTO: 2.40 s) and left `rcp` at its PGO time (1.39 s against
  1.95 s). Dropping the profile of `src/exec/tile_mma.cpp` changed nothing. The engine keeps the layout of these units fixed on purpose
  and notes that `-fprofile-use` drops their alignment.
* **PGO-w** repairs both: tensor kernels within 3 % of LTO, the trained engine set 3 to 11 % faster, kernels 15 and 19 % faster. On the
  three whole programs, which it never trained on, `gemm_f16` and `attention_f16` are 1 % faster and `conv_f16` is **20 % slower in
  simple and 26 % slower in turbo**, with a spread of 0.3 %. Why is not known: `perf` is not permitted on the rig and no setting was
  changed to allow it. Inside the trained set `shared` is 8 to 9 % slower and `launch` 1 to 4 %.

### PGO: decision

Not in the release. The held-out check fails: one whole program in three loses a fifth of its speed, and the customer's programs are
all held-out programs. The gain on what was trained is real and large, so this is worth a follow-up, in this order:

1. Find why `conv_f16` loses (a profiler on a host that allows it; then the unit to exclude or the program to add).
2. Train on whole programs as well. The training set must stay this repository's own (redistributable, rerun in CI): the kernels, the
   engine set, and the programs of `scripts/bench-programs/` once that branch lands. Hold out programs that share no source with it
   (the HeCBench list of that branch) and require that none of them is more than the noise slower.
3. Only then switch it on, for the release build only.

How profiles would be produced: **in the release job, every time**, never committed. A GCC profile belongs to one compiler version, one
revision of every source file and one build path; a committed profile goes stale at the next engine pull, and the engine's own strict
mode (`-Werror=coverage-mismatch`) then fails the build. Cost, measured: 2.0x to 2.3x the build (1739 to 2058 s against 890 s at 4 to 6
jobs: one extra instrumented build of the engine and two shims, 3 to 5 minutes of training, then the normal build), no extra memory,
and `nvcc` in the build container, which the release build already has.

The training script used for PGO-w is kept as `docs/release-build-data/pgo-train.sh.txt` (not a build input). The build steps
were: configure the engine with `-DVGPU_PGO=generate`, build `vgpu-enterprise`, `vgpucuda` and `vgpucudart`, run the script, configure
with `-DVGPU_PGO=use -DCMAKE_CXX_FLAGS=-fprofile-partial-training` in the same tree, build everything.

## Flags not kept

* **`-fno-semantic-interposition`** (first rig): no gain, see above. It is also unsafe with LTO. The engine core is a static archive
  linked into every shim, and 2,558 symbols are defined in both `libcudart` and `libcuda`: the loader binds every use to one copy, which
  is how the copies share one state. Without semantic interposition and with LTO, code that exists only in one shim may inline an engine
  function from its own copy and reach that copy's file-local state instead.
* **Hidden visibility, `-Bsymbolic`, `-Bsymbolic-functions`**: not tried, for the same reason. Each would bind a shim to its own copy of
  the engine and split the state. That is a correctness change, not a build flag.
* **`-fno-plt`**, alone and with `-fvisibility-inlines-hidden`: a build was queued on the first rig and lost with it; not measured. Given
  that removing interposition altogether bought nothing on the kernels, little is expected.
* **`-O3` on the hot interpreter files**: already the case. CMake's `Release` compiles every engine file `-O3`, and the hot units add
  `-falign-functions=64 -falign-loops=32`.
* **LTO + `-fno-semantic-interposition`**: built on the first rig (same bits), not timed before the rig was reclaimed.
* Not allowed and not tried: `-ffast-math`, FMA contraction, `-march` above the baseline.

## Same bits

Simple mode must give the same bits whatever the build. Three checks, all on builds made in the Rocky Linux 8 container:

1. **A hash of every program's results.** A small `LD_PRELOAD` library (not in the repository; 30 lines of C around `cudaMemcpy` and
   `cudaMemcpyAsync`) hashes every byte a program copies back from the device (FNV-1a 64) and prints the hash at exit. Run over the 19
   kernels and the 3 whole programs in simple and in turbo mode, and the 16 engine workloads in simple mode on SASS, simple mode on
   the PTX interpreter, and turbo mode: 92 lines. The file is byte-identical (sha256 prefix `6c1c551126ec8890`) for baseline, LTO,
   nsi, LTO + nsi (first rig), and baseline, LTO, PGO-k and PGO-w (second rig), and for two runs of the baseline. It is
   `docs/release-build-data/output-hashes.txt`. Turbo-mode results are identical across builds too, which was not required.
2. **Warp-instruction counts** of the two sides of every timing comparison: identical on every program.
3. **The simple-mode regression of the `turbo` workflow** (`test_tier`, `test_mufu_model`, `test_sass_alu_runs`, `test_exec3`,
   `test_tc_ampere`, `test_tc_ampere_fast`, `test_simd` and their variants, 14 tests), built and run in the LTO, PGO-k and PGO-w build
   trees: 14 of 14 pass in each. Note what this does and does not cover: the unit tests link the machine code of the archive, not the
   link-time-optimised code the shims get, so for LTO the proof is check 1.

The glibc 2.28 check of `build-baseline.sh` passes: the real script was run in a plain `rockylinux:8` container on the rig with
`RELEASE=1`, once with the default options and once with `LTO=ON`, and both tarballs then passed the release check on `rockylinux:8`
and `ubuntu:24.04`. With `LTO=ON` the release tarball is 25,274,928 bytes (71.5 MB unpacked) against 27,806,093 (82.4 MB). No file needs a glibc newer than 2.27 or a libstdc++ newer than `GLIBCXX_3.4.22`
(`docs/release-build-data/rig2-log.txt`).

## Release packaging

Found by the first release dry run, changed in `scripts/portability/build-baseline.sh`, measured on the second rig with the real script
and `scripts/release/pack.sh` (version 0.0.1, test key, no LTO):

| | first dry run | now |
| --- | ---: | ---: |
| release tarball | 66,178,097 bytes | 27,806,093 bytes |
| unpacked | 194.6 MB | 82.4 MB |
| `shim/` | 92 regular files, 183.8 MB | 45 libraries (74.1 MB) and 90 links |
| `vgpu` | 10,546,568 bytes | 8,087,000 bytes |
| `vgpu-enterprise` | 210,720 bytes | 179,696 bytes |

* **Each shim library once.** The build copied `shim/` with `cp -rL`, which turned every version link into a full copy. It now copies
  each library under its real name and makes its other names links to it in the same directory. `pack.sh` already kept links
  (`cp -a`, `tar`); `install.sh` now says `cp -RP`. After `install.sh` the prefix holds the same 90 links (checked).
* **Executables stripped in the release build only** (`RELEASE=1`, set by the `release` workflow). Before stripping, the symbols of
  every shipped file go to `portable-debug.tar.gz` (`objcopy --only-keep-debug`, linked from the stripped file with
  `.gnu_debuglink`); the workflow uploads it as the `debug-symbols` artifact and it is not shipped. Nothing the engine does at run
  time reads its own static symbols: it calls `dladdr` only to find its own path, which uses the dynamic symbols, and those stay.
* **Checked** with `scripts/release/check-in-distro.sh` on `rockylinux:8` and `ubuntu:24.04` against the packed tarball: checksum,
  install to a prefix, every shim loads with every symbol bound, no static TLS, no exported variant tables, `ldd`, and the smoke program
  in simple and in turbo mode. All pass on both.
* **A build race, found on the way.** `cmake --build ... --target <45 shims> -j` with the Makefile generator can build one target twice
  at the same time; the two links fight over the version link ("failed to create symbolic link ... File exists") and the library is
  deleted. It happened in one of the first four builds (`libcublasLt`). The script now runs the same command once more with one job,
  which builds what is missing and is where a real error stops the build.

## How to repeat

The helper scripts were rig-side and are not in the repository; the method needs only what is:

```
# two builds, in the release container (rockylinux:8 with the packages of build-baseline.sh)
cmake -B build-a -DVGPU_LTO=OFF && cmake --build build-a --target vgpu-enterprise     # then the shims, as build-baseline.sh does
cmake -B build-b -DVGPU_LTO=ON  && cmake --build build-b --target vgpu-enterprise
# one mode, two builds: each side names its own shim directory
m=VGPU_ENTERPRISE_MODE=simple,VGPU_JIT=1,VGPU_JIT_LINK=1,VGPU_JIT_FUSE=1
turbo/tools/cpu-bench.sh --build build-a/engine-build --cpu 1 --pairs 5 \
  --a "LD_LIBRARY_PATH=$PWD/build-a/engine-build/shim,$m" --b "LD_LIBRARY_PATH=$PWD/build-b/engine-build/shim,$m"
```

Run the same command with both sides on `build-a` first: that is the control.
