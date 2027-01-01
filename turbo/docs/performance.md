# Performance: bottlenecks and limits

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Everything here describes the **open engine** this product is built on, because
that is where the time goes. Figures come from the open repo's own measurements
(`docs/performance.md` and `docs/perf-design/` there). Treat them as
comparisons on one machine, not absolute speeds. Only the last section, "Host threads", was
measured on `vgpu-enterprise` itself; the CPU-turbo measurements are in
`turbo/docs/turbo-cpu-results.md`.

## What speed means here

Speed is how fast the simulator executes a program on CPU cores. It is not a
prediction of GPU speed: the project has no timing model and will not get one.

## Where the time goes

| Area | Finding |
| --- | --- |
| Steady compute loops | Already at IPC 3.3 to 5 on Zen 4, with branch misses around 0.1 to 0.3 percent. Micro-architecture tuning has little left to give; the remaining lever is **executing fewer host instructions per simulated instruction**. |
| Kernel launch and API paths | Front-end bound (IPC about 1, branch misses up to about 8 percent). Dominant costs seen in profiles: group setup on AMD launch, API-call locks, per-call bookkeeping. |
| Divergent warps | Time concentrates in the per-warp step function (about half of divergent-kernel time in one profile). |
| Memory-heavy kernels | Over 90 percent of time is inside the simulator, in the memory paths. |
| Program start-up | Verifying that a module's SASS is supported is repeated per process. A warm verdict cache removes 12 to 36 percent of instructions in PyTorch workloads (wall time down 10 to 27 percent); it is opt-in or default-on depending on the pinned release. |
| Build options of the shipped binary | Measured on `vgpu-enterprise` itself (`turbo/docs/build-performance.md`): link-time optimisation changes no timing outside the noise (the hot units are compiled outside it on purpose). Profile-guided optimisation makes the trained kernels 15 to 19 percent faster and a held-out program 20 to 26 percent slower, so it is not in the release. All of them leave the result bits as they are. |

## Limits to expect

* **No gain from SMT.** Simulator threads scale 1.9x, 3.5x and about 5.4 to 6.4x
  on 2, 4 and 8 physical cores. Two threads on SMT siblings give only 1.0 to
  1.15x. A cloud vCPU that is a hyperthread is worth about half a core. Size
  hosts by physical cores; instance families without SMT are a better fit.
* **Large device memory spills to disk.** Virtual VRAM is sparse and lazy, and
  past the configured RAM limit it spills to a file. On a network volume (gp3
  at 125 to 312 MB/s) a first fill ran about 2x and a refill about 3.7x slower
  than compute-bound, because pages are read back before being overwritten.
  Provision local NVMe for workloads that fill tens of gigabytes.
* **Single-host-thread launches.** Small launches gain little from extra
  threads; thread scaling needs enough blocks to share.
* **Code layout noise.** The interpreter is one large link-time-optimised unit.
  A change that does not alter the instruction count can still move a different
  hot loop by 2 to 6 percent depending on code placement. Several speedups were
  dropped for this reason. Judge a change on instruction counts first, then on
  time, with an A/A control below 2 percent noise.
* **Bit-exactness is a cost.** The open engine keeps results bit-identical to
  hardware, including SFU approximations and rounding. Turbo mode exists
  precisely to relax this; the relaxations must be enumerated before they are
  built.
* **Not everything is simulated.** SASS-only code needs the SASS tier; features
  the simulator lacks fail loudly instead of running slowly.

## How to measure

Use the open repo's harness, which checks each workload bit for bit so a
"faster" run that is wrong fails:

```
tools/bench/bench.sh --build build                  # time every workload
tools/bench/bench.sh --ab buildA buildB --runs 7    # alternating A/B
tools/bench/bench.sh --check-counters --build build # exact counts, not times
```

Run it on a quiet host. Shared hosts showed load that moved an A/A comparison by
4 to 12 percent, which is larger than most single improvements.

## What the modes use today

Simple mode turns on the open engine's result cache and its SASS JIT with linking
and fusing; turbo adds sequential tensor-core sums and, with a card, host-GPU
offload (`docs/modes.md`). The open project
measured the cache at 2x or more on 24 of 39 workloads, the JIT at 1.10x
geometric mean warm (linking another 1.055x), and the sequential sums at 3.5 to
4.5x on tensor-core instructions. Those are its numbers on its machine; ours
are not measured yet (see `turbo/docs/plan.md`, step 2). The three do not simply
multiply: the cache skips launches the JIT would have sped up.

Host-GPU offload (experimental in the open project, needs the real GPU) is in turbo;
its measurements are in `turbo/files/docs/perf-design/12-host-gpu-turbo.md`. Held after measurement in the open project: profile-guided optimisation (no
release-wide gain on held-out programs) and several layout-sensitive
interpreter changes.

## Host threads

Measured for this product in round 4 (2026-11-19), on `vgpu-enterprise`'s engine. Everything in this
section is a measurement on one machine unless it says "from the code".

Two rigs, both AWS Sapphire Rapids machines shared with other measuring jobs on the other cores (load average 6 to 9, so the cache
and the memory bus were shared; every figure is a median):

* **Rig 2** (c7i.4xlarge, on demand): 3 cores, 6 hardware threads for these runs. N simulator threads pinned to N CPUs, the 3 cores first,
  their second hardware threads only for 6. The tables below are from it. Base is `6d001568`; "patched" is the same plus patch 0014.
* **Rig 1** (c7i.8xlarge, Spot, reclaimed by AWS during the round): 4 cores, 8 threads. Its scaling logs of the base build at 1, 2, 4
  and 8 threads and its `perf` output are in `docs/turbo/host-threads/rig1-*`; the JSON of its before/after runs was lost with it, the
  figures that had been read off are in `rig1-ab-notes.txt`.

Modes as the wrapper sets them (the three JIT switches; turbo adds `VGPU_ENTERPRISE_MODE=turbo` and `VGPU_TC_EXACT=0`), the result
cache off so that every run is a real run, profile `nvidia/h100`, no card. One process per run; the thread counts (and the two builds)
take turns rep by rep; wall seconds. The output hash of a run is the sha256 of its `VGPU_KERNEL_DIGEST` file (a hash of device memory
after every launch).

### What runs on which host thread today (from the code)

| What | How it maps to host threads |
| --- | --- |
| Blocks of one launch, NVIDIA SASS engine (the default) | A pool of parked threads (`engine/src/exec/worker_pool.cpp`). A launch takes `min(VGPU_THREADS, blocks, SMs of the profile)` workers; each takes the next block from one counter. The launching thread only waits. A launch too small to pay for a hand-off stays on fewer threads (`LaunchWidth`, from what the kernel's last launches cost). |
| `VGPU_THREADS` | Unset: one thread per CPU the process may use, from its affinity mask and its cgroup CPU quota (`engine/include/vgpu/host_cpus.hpp`), hardware threads included. The AMD engine counts physical cores instead (`host_cores.hpp`). `1`: the blocks run in order on the calling thread. The wrapper does not set it; `bench-modes` pins it to 1. |
| Warps of one block | One host thread, taking turns in a fixed order (up to 4096 instructions a turn). Never spread: the public project analysed it and did not build it (`engine/docs/perf-design/host-parallelism.md`, H4). |
| What forces one thread for a launch | A cooperative launch; a kernel that can call `malloc`/`free` or launch kernels; a kernel that takes locks by polling memory (`lockstep`); `VGPU_SCHEDULER` other than the default (PTX interpreter); the debugger (`vgpu debug` sets `VGPU_THREADS=1`); one block. In turbo, from patch 0014: a kernel that can see the order of its blocks (below). |
| What does not force one thread | Counters and profiling: each worker sums its own blocks' counters and adds them once (integer sums). The result cache: it refuses to store a launch with atomics that ran on several threads, and with the cache attached `VGPU_EXACT_THREADS` trials are not made. |
| Atomics on device memory | Stripe locks when the process is configured for fewer than 4 threads, the CPU's compare-and-swap from 4 (`host_atomic.hpp`); chosen once a process. |
| `VGPU_EXACT_THREADS=N` (beside `VGPU_THREADS=1`) | The public engine's opt-in: blocks on N threads on trial under a shadow of device memory, kept only when no block touched what another wrote, else run again in order. Same bits as in order. Not used by either mode. |
| Several simulated GPUs, NVIDIA | Every runtime and driver call holds one process-wide lock, a launch included, so one kernel runs at a time whatever the device or stream (`engine/docs/perf-design/streams.md`). The cores are used by that kernel's blocks, not by a second GPU. |
| Several simulated GPUs, AMD | Each HSA queue has a thread, so kernels on different devices or streams do run side by side; a dispatch spreads its work-groups over one thread per physical core. |
| Host-side library math (cuBLAS, cuDNN, cuFFT, ...) | Its own threads per call, a share of the CPUs the process may use, capped by `VGPU_THREADS` (`engine/nvidia/src/host_parallel.hpp`). |
| The JIT | One background compile thread. |

The public project's held branches: `sp4-threads` (per-worker counter sums, an atomic failure flag) was held because its gain could not
be shown on a loaded machine (A/A moved 4 to 12 percent); the same idea later reached the engine as round sp12's pool change, so nothing
of it is missing here. `sp4-divwarp` and `sp15-divwarp` (vector blends for diverged warps) were dropped: +11 percent on divergent
kernels, 2 to 6 percent lost elsewhere to code placement, and the engine's later rounds superseded them. Neither is a thread-safety problem.

### Scaling: whole programs (rig 2, patched build)

Speed-up is the 1-thread time over the N-thread time; efficiency at 3 is that over 3. "base / patched" is the base build's time over
the patched build's at each thread count (above 1: the patch is faster). The three `*_f16` programs are the whole-program set of branch
`r3-programs` (fixed work, own check); the Pantheon workloads run with a duration of 0, which is one pass of fixed work
(`transformer_virus` and `atomic_virus` with `--kernel_loops 40 --grid_size 64`); `order` is `scripts/determinism/order.cu`.

| program | mode | 1 thread s | 2 threads | 3 threads | 6 threads | efficiency at 3 | base / patched at 1, 2, 3, 6 | same output at every thread count | patched output = base |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| gemm_f16 | simple | 7.33 | 1.93x | 2.85x | 3.50x | 95% | 1.01 1.00 1.00 0.99 | yes | yes |
| gemm_f16 | turbo | 0.59 | 1.71x | 2.24x | 2.19x | 75% | 0.98 1.07 1.09 1.04 | yes | yes |
| attention_f16 | simple | 13.69 | 1.95x | 2.88x | 3.51x | 96% | 1.00 1.01 1.00 1.00 | yes | yes |
| attention_f16 | turbo | 1.09 | 1.80x | 2.47x | 2.40x | 82% | 0.99 1.09 1.11 1.03 | yes | yes |
| conv_f16 | simple | 3.02 | 1.95x | 2.87x | 2.86x | 96% | 1.01 1.18 1.19 1.16 | yes | yes |
| conv_f16 | turbo | 2.15 | 1.95x | 2.86x | 2.53x | 95% | 1.01 1.20 1.26 1.26 | yes | yes |
| transformer_virus | simple | 8.18 | 1.88x | 2.72x | 2.82x | 91% | 1.00 1.00 0.99 1.01 | yes | yes |
| transformer_virus | turbo | 0.14 | 1.86x | 2.17x | 2.55x | 72% | 1.00 1.06 1.13 0.99 | yes | yes |
| atomic_virus | simple | 4.86 | 1.65x | 2.34x | 2.05x | 78% | 1.00 1.03 1.02 0.97 | yes | yes |
| atomic_virus | turbo | 4.89 | 1.62x | 2.31x | 2.07x | 77% | 1.00 1.03 0.99 0.99 | yes | yes |
| all_reduce.2gpu | simple | 0.67 | 1.58x | 2.15x | 2.26x | 72% | 1.00 1.07 1.09 0.99 | yes | yes |
| all_reduce.2gpu | turbo | 0.67 | 1.62x | 2.16x | 2.30x | 72% | 1.00 1.02 1.00 0.99 | yes | yes |
| all_reduce.8gpu | simple | 0.67 | 1.19x | 2.08x | 2.29x | 69% | 1.00 0.99 1.16 0.98 | yes | yes |
| all_reduce.8gpu | turbo | 0.67 | 1.17x | 1.98x | 2.27x | 66% | 0.99 0.94 1.07 0.98 | yes | yes |
| p2p_thrasher.2gpu | simple | 1.45 | 1.03x | 1.06x | 1.05x | 35% | 1.00 1.04 1.00 0.99 | yes | yes |
| p2p_thrasher.2gpu | turbo | 1.46 | 1.02x | 1.05x | 1.07x | 35% | 1.00 1.01 0.98 1.00 | yes | yes |
| order | simple | 0.10 | 1.22x | 1.86x | 2.26x | 62% | 1.01 1.10 0.93 0.96 | NO (7 results) | n/a (base differs run to run) |
| order | turbo | 0.10 | 1.45x | 1.65x | 1.75x | 55% | 0.97 1.11 0.87 0.77 | yes | n/a (base differs run to run) |

### Scaling: the 19 kernel programs (rig 2, patched build)

`bench_turbo <name> full`: one launch of 8 blocks, so 3 threads can give at most 8/3 = 2.67x (89 percent). Two timed reps a cell here
(three for the programs). The turbo rows of the tensor programs are 0.1 s runs, mostly process start: read them loosely.

| program | mode | 1 thread s | 2 threads | 3 threads | 6 threads | efficiency at 3 | base / patched at 1, 2, 3, 6 | same output at every thread count | patched output = base |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| wmma_f16 | simple | 7.18 | 1.98x | 2.64x | 2.42x | 88% | 1.00 1.00 1.00 1.06 | yes | yes |
| wmma_f16 | turbo | 0.12 | 1.00x | 2.11x | 1.88x | 70% | 1.00 0.76 1.12 0.99 | yes | yes |
| wmma_bf16 | simple | 7.19 | 1.98x | 2.63x | 2.64x | 88% | 1.00 1.00 1.00 1.01 | yes | yes |
| wmma_bf16 | turbo | 0.12 | 1.31x | 1.88x | 1.95x | 63% | 1.00 1.00 0.88 1.01 | yes | yes |
| wmma_tf32 | simple | 7.96 | 1.97x | 2.59x | 2.26x | 86% | 1.00 1.01 1.17 1.01 | yes | yes |
| wmma_tf32 | turbo | 0.17 | 1.31x | 2.16x | 2.46x | 72% | 1.01 0.68 0.87 1.10 | yes | yes |
| mma_f16 | simple | 7.18 | 1.93x | 2.55x | 2.55x | 85% | 1.01 0.99 1.16 0.99 | yes | yes |
| mma_f16 | turbo | 0.14 | 1.89x | 2.19x | 1.91x | 73% | 1.01 1.00 1.03 0.91 | yes | yes |
| mma_bf16 | simple | 7.19 | 1.99x | 2.62x | 2.61x | 87% | 1.00 1.95 1.02 1.04 | yes | yes |
| mma_bf16 | turbo | 0.13 | 1.31x | 2.46x | 2.19x | 82% | 0.99 0.99 1.00 0.90 | yes | yes |
| mma_tf32 | simple | 6.08 | 1.93x | 2.62x | 2.62x | 87% | 1.00 0.97 1.00 1.15 | yes | yes |
| mma_tf32 | turbo | 0.12 | 1.30x | 2.12x | 1.98x | 71% | 1.00 0.69 0.87 0.90 | yes | yes |
| hfma2_f16 | simple | 5.97 | 1.93x | 2.63x | 2.81x | 88% | 1.00 0.97 1.23 1.00 | yes | yes |
| hfma2_f16 | turbo | 1.25 | 1.64x | 2.45x | 2.60x | 82% | 1.07 0.83 0.98 0.97 | yes | yes |
| hfma2_bf16 | simple | 6.32 | 1.98x | 2.61x | 2.86x | 87% | 1.00 1.01 1.01 1.01 | yes | yes |
| hfma2_bf16 | turbo | 1.02 | 1.94x | 2.49x | 2.61x | 83% | 1.00 1.16 0.96 0.97 | yes | yes |
| cvt | simple | 5.86 | 1.87x | 2.46x | 2.52x | 82% | 1.01 0.97 1.00 1.01 | yes | yes |
| cvt | turbo | 4.22 | 1.89x | 2.49x | 2.33x | 83% | 1.00 1.04 1.04 1.00 | yes | yes |
| rcp | simple | 6.41 | 1.92x | 2.56x | 2.56x | 85% | 1.01 1.01 1.01 1.00 | yes | yes |
| rcp | turbo | 2.90 | 1.94x | 2.19x | 2.58x | 73% | 1.01 1.05 0.86 1.01 | yes | yes |
| rsqrt | simple | 6.82 | 1.32x | 2.53x | 2.61x | 84% | 1.02 0.70 1.03 1.20 | yes | yes |
| rsqrt | turbo | 2.91 | 1.82x | 2.38x | 2.55x | 79% | 1.01 1.03 0.98 1.02 | yes | yes |
| sqrt | simple | 7.12 | 1.95x | 2.53x | 2.57x | 84% | 1.04 1.02 1.05 1.02 | yes | yes |
| sqrt | turbo | 2.88 | 1.79x | 2.50x | 2.55x | 83% | 1.01 0.94 1.01 1.01 | yes | yes |
| ex2 | simple | 7.02 | 1.94x | 2.53x | 2.52x | 84% | 0.97 0.98 0.98 0.96 | yes | yes |
| ex2 | turbo | 2.94 | 1.82x | 2.40x | 2.51x | 80% | 1.01 1.02 1.00 1.02 | yes | yes |
| lg2 | simple | 7.50 | 1.93x | 2.46x | 2.48x | 82% | 1.02 1.02 1.03 1.02 | yes | yes |
| lg2 | turbo | 3.07 | 1.83x | 2.34x | 2.41x | 78% | 1.00 0.98 1.04 1.04 | yes | yes |
| sin | simple | 6.38 | 1.91x | 2.42x | 2.44x | 81% | 1.00 0.99 1.02 1.00 | yes | yes |
| sin | turbo | 2.34 | 1.72x | 2.15x | 2.35x | 72% | 1.01 0.94 0.95 1.01 | yes | yes |
| cos | simple | 6.45 | 1.92x | 2.45x | 2.49x | 82% | 1.00 1.01 1.02 1.02 | yes | yes |
| cos | turbo | 2.35 | 1.72x | 2.29x | 2.33x | 76% | 1.00 0.97 1.00 0.99 | yes | yes |
| tanh | simple | 7.83 | 1.84x | 2.35x | 2.43x | 78% | 1.00 0.99 1.13 1.13 | yes | yes |
| tanh | turbo | 3.28 | 1.79x | 2.19x | 2.27x | 73% | 1.01 1.01 0.99 1.01 | yes | yes |
| fdiv | simple | 6.20 | 1.94x | 2.51x | 2.57x | 84% | 0.99 0.99 1.00 0.99 | yes | yes |
| fdiv | turbo | 1.67 | 1.92x | 2.14x | 2.42x | 71% | 1.02 1.13 1.02 0.99 | yes | yes |
| ml_mix | simple | 7.24 | 1.94x | 2.52x | 2.58x | 84% | 1.00 1.00 1.01 1.00 | yes | yes |
| ml_mix | turbo | 1.00 | 1.87x | 2.33x | 2.33x | 78% | 1.00 1.01 1.01 1.01 | yes | yes |


Noise of these tables. The base-against-patched column at one thread is the cleanest measure of it: 0.97 to 1.04 over the 38 kernel rows,
0.98 to 1.01 over the programs, with no direction. At 2 and 3 threads six of about 600 timed runs took the time of one thread fewer
(for example `mma_bf16`, base build, 2 threads: 7.2 s wall and 7.2 s of CPU, twice); they sit behind the 0.68 to 1.95 entries of that
column and hit both builds. Eight repeats of that case afterwards all took 3.6 to 3.9 s. Cause not found: another job on the shared
machine using one of the CPUs, or a pool worker that did not start in time. Worth a look on a quiet machine.

### Where the time goes when it does not scale

* **Host threads taking one instruction record from each other: found, fixed (patch 0014, both modes).** `conv_f16` ran the same
  47.66e9 host instructions on 1 and on 4 threads but 31 percent more cycles on 4 (10.3e9 to 13.5e9), with 14.2e6 L1 data misses against
  6.2e6. `perf annotate` put 80 percent of `Runner::step_warp` on two loads of the next instruction's pre-decoded record
  (`tier::MOp`, 96 bytes, shared by all threads and only read). The line was being taken away by a store: every global access of a full
  warp that is not a run of consecutive elements stored its "shape" hint into its record, each time, the same value. The patch stores it
  only when it changes. After: 10.4e9 cycles on 4 threads, misses back to 6.5e6, 0.926 s to 0.719 s (rig 1); on rig 2 the 3-thread speed-up
  of `conv_f16` went from 2.44x to 2.87x in simple and from 2.30x to 2.86x in turbo. The programs with global loads in a hot loop gain
  (`conv_f16` 1.19 to 1.26, turbo `gemm_f16` and `attention_f16` 1.09 to 1.11 at 3 threads); the others do not change. One thread:
  0.98 to 1.01 on every program; `conv_f16` executes 0.07 percent more instructions (the compare).
* **The program's own serial part.** Turbo makes kernels 10 to 60 times shorter on the tensor programs, so what is left is mostly what
  no thread count helps: process start, the host's set-up and check, copies. `gemm_f16` in turbo is 0.59 s on one thread; 75 percent efficiency at 3 is mostly Amdahl's law (its CPU time grew 20 percent from
  1 to 4 threads on rig 1, the rest is the serial part). The same holds for the short turbo kernels.
* **Copies under the API lock.** `p2p_thrasher` (1.05x): 78.5 percent of its samples are `MemoryManager::copy_to`, the peer copy, which
  runs on the calling thread while it holds the one lock. `all_reduce` (2.2x at 3) is kernels plus the same copies. Simulated GPUs do not
  add threads: `all_reduce` on 8 GPUs is the 2-GPU run (it uses two of them, one after the other, from one host thread).
* **Atomics.** `atomic_virus` (2.3x at 3, 78 percent): at 3 threads 15 percent of its CPU time is `pthread_mutex_lock` and `unlock`, the
  stripe locks of the device atomics (each thread's atomics are on words of its own, so the locks are taken, not waited for), and it
  spends 12 percent more cycles than on one thread. From 4 configured threads the engine uses the CPU's compare-and-swap instead (from
  the code); on rig 1 the CPU time at 4 threads was 1.56 times the 1-thread time. Not changed: any change here is in the bit-exact path.
* **Hardware threads.** 6 threads on 3 cores against 3 on 3: +22 percent on `gemm_f16` and `attention_f16` in simple, nothing or a small
  loss elsewhere (turbo `conv_f16` -12 percent, `atomic_virus` -12 percent). On rig 1, 8 on 4 against 4 on 4: +25 percent to -5 percent.
  The default (one thread per hardware thread) stays.
* **Few blocks.** A launch uses at most as many threads as it has blocks. The 19 kernel programs have 8 blocks; the Pantheon workloads
  at `--grid_size 4` have 4. Spreading the warps of one block is not built (it would make the interleave of warps depend on timing).

No other lock showed in a profile: the per-block counters are summed per worker and the hand-out is one atomic add.

### The same output on every thread count?

* **Simple, kernels whose blocks cannot see each other's order: yes.** All 19 kernel programs and the 8 whole programs gave one output
  hash at 1, 2, 3 and 6 threads (and at 1, 2, 4, 8 on rig 1, base build), in both modes, and the hash of the patched build is the base
  build's in both modes. That is the proof that patch 0014 changes no simple-mode bit on these programs.
* **Simple, kernels that can see the order of their blocks: no, on several threads the result changes from run to run.** `order.cu`'s
  third kernel adds floats into one word with `atomicAdd` and takes slot numbers from a shared counter. It has no data race. On one
  thread it gives one result; on 2, 3 and 6 threads `scripts/determinism.sh` saw 16 different results in 20 runs
  (`docs/turbo/host-threads/rig2-determinism-*.md`). This is the public engine's documented behaviour ("a kernel that races no longer
  has one blessed answer ... set `VGPU_THREADS=1`"), and a card does the same; but it means simple mode at its default thread count is
  one fixed answer only for kernels of the first kind. Reproducer: `nvcc -arch=sm_90 -cudart shared scripts/determinism/order.cu`, then
  run it twice with `VGPU_THREADS=4` and compare the `ordered` line. `docs/modes.md` says so. The wrapper is NOT changed: pinning
  `VGPU_THREADS=1` in simple would give up the whole thread speed-up for every program. The cheaper fix, if simple must be one answer
  at every thread count, is to turn the turbo rule below on in simple too: one line (`turbo_orders_blocks` in
  `turbo/files/include/vgpu/sass/block_order.hpp`), and only kernels that can see the order lose their threads. That is a decision
  for simple mode's contract and was not taken here.
* **Turbo, before the patch: the same as simple. After: one result on every run and at every thread count** for the SASS engine without
  a card (the script: 1 result per kernel over 20 runs; the base build fails it with 16).

### What patch 0014 does

1. Both modes, no result changes: the shape hint (above). A hint is "only ever a place to start" in the engine's own words; a wrong one
   costs a second test. Proof beyond the argument: the simple-mode hashes above, base against patched, and the `turbo` workflow's
   simple-mode regression, which now also builds `test_sched` and `test_exact_threads` from the patched copy.
2. Turbo only: under `--mode turbo` a launch of a kernel that can see the order of its blocks runs them in order on one host thread.
   Such a kernel is one that, itself or in a function it calls, has an atomic on global memory that hands back a value or is not an
   integer sum, minimum, maximum, and, or, xor; reads its SM number; or calls `printf`. The scan is made once a kernel. Every other
   kernel keeps its threads. Cost: those kernels lose their thread speed-up in turbo (`order`: 0.77 at 6 threads). `atomic_virus` and
   the `verify` kernels of the workloads use integer sums and keep their threads. A first version ordered every kernel of a module that
   imports `vprintf`; that made turbo `atomic_virus` 3.4 times slower on 4 threads and was narrowed to kernels that can reach the call.

Tests: `scripts/determinism.sh` (the `determinism` job of the `workloads` workflow) and `test_turbo_block_order` (the `turbo` workflow).

### Tried and not kept, not done

* The lookup-way hint (`MOp::way`) kept per thread: three forms built and measured; no gain beyond the shape hint, and 2 to 4 percent
  lost on `conv_f16` at one thread in two of the builds (code placement: the instruction count moved by under 0.3 percent). Not kept.
* A different default thread count for turbo: the engine's default already follows the affinity mask and the cgroup quota, and the
  second hardware threads help as often as they hurt. No change.
* Kernels of different simulated GPUs at the same time: needs the one API lock to be given up during a launch, which the public project
  scoped and did not build (`engine/docs/perf-design/streams.md`). Not attempted.
* `VGPU_EXACT_THREADS` for the kernels the turbo rule orders (blocks on trial, kept when they did not meet): not used, because with the
  result cache attached, which both modes do without a card, the engine makes no trials.
* ThreadSanitizer (rig 2, the patched source built as the public CI builds it, `-fsanitize=thread -g -O1`): `test_worker_pool` (17 tests),
  `test_sched` (8), `test_exact_threads` (24), `test_jit_threads` (4), `test_ptx_lockstep_threads` (4) and `test_turbo_block_order` (3) pass
  with no report. These are the engine's own thread tests on hand-written kernels; whether one of them goes through the global access
  that stores the shape hint was not checked, and no whole program was run under it. Not added to CI: an instrumented build of the engine
  is a second full build (it needed more than 8 GB at six jobs), too much for the shared runners on every pull request; the public
  repository's CI runs its TSan job on the engine at each pull.

## The memory-load path (turbo patch 0016, both modes)

Measured on `vgpu-enterprise`'s own engine build, 2026-11-19. This is not a turbo approximation: the patch gives the same bits, the same
counters and the same errors in simple and in turbo, and it is on in both.

### Why

Profiles of whole programs (turbo, fixed work, Sapphire Rapids) put the load path first: `conv_f16` spent 20% of its samples in
`MemoryManager::load_batch` and 20% in the SASS tier's `h_global`; `gemm_f16` and `attention_f16` 17 to 18% in `load_batch`; `laplace3d`
on the PTX interpreter 21% in `exec_ld` and 11% in `exec_st`. The first diagnosis was "a warp on a constant stride goes lane by lane
through `load_batch`". That was checked before anything was built, and it is right for one of the three programs.

### What a warp's loads and stores look like

A counter build (never committed: it classifies the addresses at every entry of the memory manager) ran each program once.
A warp access is one load or store instruction executed by one warp. Raw counts: `docs/data/strided-load/count/`.

| program.profile | | warp accesses | (a) contiguous | one address | (b) fixed stride | (c) irregular | (b) crossing a 64 KiB line | (c) crossing | one-lane accesses | strides |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| attention.a10 | loads | 33,619,968 | 25.0% | 50.0% | 25.0% | 0.0% | 0.0% | - | 32,768 | 4 B every 1024 (100.0%) |
| attention.a10 | stores | 65,568 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 32,768 | - |
| attention.h100 | loads | 33,619,968 | 25.0% | 50.0% | 25.0% | 0.0% | 0.0% | - | 0 | 4 B every 1024 (100.0%) |
| attention.h100 | stores | 65,568 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| attention_f16.h100 | loads | 4,587,520 | 0.0% | 0.0% | 8.6% | 91.4% | 100.0% | 0.0% | 0 | 4 B every 8192 (100.0%) |
| attention_f16.h100 | stores | 335,872 | 0.0% | 0.0% | 78.0% | 22.0% | 100.0% | 0.0% | 0 | 4 B every 8192 (50.0%), 2 B every 4096 (50.0%) |
| bitonic-sort.a10 | loads | 9,830,400 | 50.7% | 0.0% | 13.3% | 36.0% | 0.0% | 0.0% | 0 | 4 B every 8 (100.0%) |
| bitonic-sort.a10 | stores | 5,858,990 | 51.3% | 0.0% | 1.9% | 46.8% | 0.0% | 0.0% | 345,372 | 4 B every 32 (11.4%), 4 B every 64 (9.4%), 4 B every 48 (8.5%), 4 B ev |
| bitonic-sort.h100 | loads | 9,830,400 | 50.7% | 0.0% | 13.3% | 36.0% | 0.0% | 0.0% | 0 | 4 B every 8 (100.0%) |
| bitonic-sort.h100 | stores | 5,858,990 | 51.3% | 0.0% | 1.9% | 46.8% | 0.0% | 0.0% | 345,372 | 4 B every 32 (11.4%), 4 B every 64 (9.4%), 4 B every 48 (8.5%), 4 B ev |
| chacha20.a10 | loads | 1,600,000 | 2.5% | 2.5% | 50.0% | 45.0% | 0.0% | 0.0% | 11,840,000 | 1 B every 2 (100.0%) |
| chacha20.a10 | stores | 400,000 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 10,240,000 | - |
| chacha20.h100 | loads | 1,600,000 | 2.5% | 2.5% | 50.0% | 45.0% | 0.0% | 0.0% | 11,840,000 | 1 B every 2 (100.0%) |
| chacha20.h100 | stores | 400,000 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 10,240,000 | - |
| conv_f16.h100 | loads | 49,594,368 | 0.0% | 42.9% | 57.1% | 0.0% | 0.2% | - | 0 | 2 B every 4 (100.0%) |
| conv_f16.h100 | stores | 98,304 | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | - | 0 | 2 B every 4 (100.0%) |
| gelu.a10 | loads | 3,932,160 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| gelu.a10 | stores | 1,966,080 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| gelu.h100 | loads | 3,932,160 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| gelu.h100 | stores | 1,966,080 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| gemm_f16.h100 | loads | 2,097,152 | 0.0% | 0.0% | 0.0% | 100.0% | - | 0.0% | 0 | - |
| gemm_f16.h100 | stores | 16,384 | 0.0% | 0.0% | 0.0% | 100.0% | - | 0.0% | 0 | - |
| haccmk.a10 | loads | 30,003,000 | 0.0% | 100.0% | 0.0% | 0.0% | - | - | 0 | - |
| haccmk.a10 | stores | 1,500 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| haccmk.h100 | loads | 30,003,000 | 0.0% | 100.0% | 0.0% | 0.0% | - | - | 0 | - |
| haccmk.h100 | stores | 1,500 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| heat2d.a10 | loads | 16,384,000 | 98.8% | 0.0% | 0.0% | 1.2% | - | 0.0% | 0 | - |
| heat2d.a10 | stores | 3,276,800 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| heat2d.h100 | loads | 16,384,000 | 98.8% | 0.0% | 0.0% | 1.2% | - | 0.0% | 0 | - |
| heat2d.h100 | stores | 3,276,800 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| iso2dfd.a10 | loads | 22,937,600 | 0.4% | 0.0% | 0.0% | 99.6% | - | 3.5% | 0 | - |
| iso2dfd.a10 | stores | 3,276,800 | 0.4% | 0.0% | 0.0% | 99.6% | - | 0.0% | 0 | - |
| iso2dfd.h100 | loads | 22,937,600 | 0.4% | 0.0% | 0.0% | 99.6% | - | 3.5% | 0 | - |
| iso2dfd.h100 | stores | 3,276,800 | 0.4% | 0.0% | 0.0% | 99.6% | - | 0.0% | 0 | - |
| jenkins-hash.a10 | loads | 13,571,188 | 7.7% | 0.0% | 1.8% | 90.5% | 0.0% | 0.0% | 13,806,004 | 4 B every 64 (7.4%), 4 B every 128 (7.1%), 4 B every 192 (6.6%), 4 B e |
| jenkins-hash.a10 | stores | 524,288 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| jenkins-hash.h100 | loads | 13,571,188 | 7.7% | 0.0% | 1.8% | 90.5% | 0.0% | 0.0% | 53,892 | 4 B every 64 (7.4%), 4 B every 128 (7.1%), 4 B every 192 (6.6%), 4 B e |
| jenkins-hash.h100 | stores | 524,288 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| k_cvt.h100 | loads | 2 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| k_cvt.h100 | stores | 98 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| k_fdiv.h100 | loads | 2 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| k_fdiv.h100 | stores | 65 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| k_hfma2_f16.h100 | loads | 3 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| k_hfma2_f16.h100 | stores | 33 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| k_ml_mix.h100 | loads | 256 | 0.0% | 0.0% | 0.0% | 100.0% | - | 0.0% | 0 | - |
| k_ml_mix.h100 | stores | 128 | 0.0% | 0.0% | 0.0% | 100.0% | - | 0.0% | 0 | - |
| k_mma_f16.h100 | loads | 192 | 0.0% | 0.0% | 0.0% | 100.0% | - | 0.0% | 0 | - |
| k_mma_f16.h100 | stores | 128 | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | - | 0 | 4 B every 8 (100.0%) |
| k_rsqrt.h100 | loads | 1 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| k_rsqrt.h100 | stores | 65 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| k_wmma_f16.h100 | loads | 256 | 0.0% | 0.0% | 0.0% | 100.0% | - | 0.0% | 0 | - |
| k_wmma_f16.h100 | stores | 128 | 0.0% | 0.0% | 0.0% | 100.0% | - | 0.0% | 0 | - |
| kalman.a10 | loads | 680,960 | 0.1% | 0.0% | 99.9% | 0.0% | 5.3% | - | 1,086,976 | 8 B every 512 (91.3%), 8 B every 800 (7.5%), 8 B every 64 (1.1%) |
| kalman.a10 | stores | 105,984 | 0.5% | 0.0% | 99.5% | 0.0% | 38.0% | - | 0 | 8 B every 800 (97.1%), 8 B every 24 (2.9%) |
| kalman.h100 | loads | 157,696 | 0.3% | 0.0% | 99.7% | 0.0% | 22.7% | - | 0 | 8 B every 512 (62.5%), 8 B every 800 (32.6%), 8 B every 64 (4.9%) |
| kalman.h100 | stores | 105,984 | 0.5% | 0.0% | 99.5% | 0.0% | 38.0% | - | 0 | 8 B every 800 (97.1%), 8 B every 24 (2.9%) |
| laplace3d.a10 | loads | 8,997,888 | 90.8% | 0.0% | 4.6% | 4.6% | 0.0% | 0.0% | 0 | 4 B every 512 (100.0%) |
| laplace3d.a10 | stores | 6,619,136 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| laplace3d.h100 | loads | 8,997,888 | 90.8% | 0.0% | 4.6% | 4.6% | 0.0% | 0.0% | 0 | 4 B every 512 (100.0%) |
| laplace3d.h100 | stores | 6,619,136 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| lombscargle.a10 | loads | 6,253,125 | 0.0% | 100.0% | 0.0% | 0.0% | - | - | 0 | - |
| lombscargle.a10 | stores | 3,125 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| lombscargle.h100 | loads | 6,253,125 | 0.0% | 100.0% | 0.0% | 0.0% | - | - | 0 | - |
| lombscargle.h100 | stores | 3,125 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| matern.a10 | loads | 5,952,576 | 24.3% | 0.0% | 75.7% | 0.0% | 0.0% | - | 0 | 4 B every 12 (100.0%) |
| matern.a10 | stores | 57,792 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |
| matern.h100 | loads | 5,952,576 | 24.3% | 0.0% | 75.7% | 0.0% | 0.0% | - | 0 | 4 B every 12 (100.0%) |
| matern.h100 | stores | 57,792 | 100.0% | 0.0% | 0.0% | 0.0% | - | - | 0 | - |

"Crossing" is judged on 64 KiB lines of the address, which is where chunk boundaries fall for an allocation whose base is a multiple of
64 KiB; for other allocations it is an estimate.

What it says:

* **(b) is the whole of `conv_f16`'s gather loads** (57% of its warp loads: 2-byte loads 4 bytes apart; 0.2% cross a chunk), and it is
  common in `attention` (25%), `matern` (76%), `kalman` (100%) and `chacha20` (50%).
* **(b) is absent from `gemm_f16` and rare in `attention_f16`** (0% and 9%). Their loads are tensor fragments: eight runs of four words,
  all in one chunk. The diagnosis was wrong for these two. `perf annotate` shows where their `load_batch` time goes: 34% of it sits on
  the instruction after the data load. It is waiting for the data (cache misses on matrices far larger than the cache), not doing
  bounds tests.
* The stencils (`laplace3d`, `heat2d`) are 91 to 99% contiguous runs, which never reached `load_batch`. Their time in `exec_ld` and
  `exec_st` had another cause (below).
* **Stores on a stride already had a fast path** in the engine (`store_strided`, SASS and PTX). Nothing was added for stores.

### What the profiles showed, and what was built for each

| finding (baseline) | change in patch 0016 |
| --- | --- |
| `conv_f16`: `load_batch` does a bounds test and a chunk lookup for each of 32 lanes that are 4 bytes apart in one chunk | `MemoryManager::load_strided`, the twin of the engine's `store_strided`: the first and last lane are tested against the allocation, the chunk is looked up once for the lanes in it, each lane is still one relaxed load of its width. `h_global` calls it for a full warp whose addresses are a progression |
| `conv_f16`: 45% of `h_global` was the loop that widens a warp's 1- and 2-byte loads into the register row. It reloaded the kind of widening from the instruction and branched on it for every lane | `tier_loaded_rows`: the kind is read once, each case is a loop the compiler vectorises |
| `gemm_f16`, `attention_f16`, and the PTX interpreter's gathers: irregular addresses, nearly always in one chunk | a pass at the head of `load_batch`: one loop over the addresses finds "all in one chunk that lies wholly inside the allocation, all aligned"; then one chunk lookup and a plain load per lane. Any other warp takes the old pass |
| `laplace3d` on PTX: 25% of `exec_ld` and 28% of `exec_st` was one `rep movsq`, the copy of a run of lanes between a register row and a buffer, whose length the compiler did not know | `copy_run_rows`: a whole warp (32 lanes, the usual run) is a copy of a fixed size |

Tried and dropped: calling `load_strided` from the PTX interpreter's `exec_ld`. It gained nothing over the one-chunk pass there (same
times with it on and off), and the extra scan for a stride made `attention` 6% slower. `exec_ld` is unchanged apart from the copies.

### What stays exactly as it was

Each fast path takes only the plain case and otherwise returns having done nothing, so the code that ran before runs again:

* `load_strided` declines, and the caller goes on to `load_batch`, when: a trial of exact threads is in progress (`load_batch` notes every
  read); a load fault is armed or cells are stuck (`vgpu fault arm`); the first address is in no ordinary allocation of this device (freed,
  a peer device's, host-mapped or managed memory, an allocation with a card copy); a host buffer has been mapped inside a device window;
  the last lane is outside the allocation; the base or the stride is not a multiple of the width; the stride is zero or more than half a
  chunk; fewer than 2 or more than 32 lanes. `h_global` asks it only for a full warp with no lane in the constant window.
* `load_batch`'s one-chunk pass is skipped when a lane is in another chunk, outside the allocation or misaligned, or the chunk is the
  allocation's last, partial one. The old pass then gives its answer, including "declined".
* A warp that is declined by both is done lane by lane as before, so the error is raised at the same lane, with the same text, and with
  the same bytes in memory. A load changes no memory and no chunk state: an untouched chunk still reads zero and stays untouched.
* Counters are computed by the callers from the addresses, before or after the access, in code the patch does not touch.
* The shared-memory race detector (`VGPU_RACE`) and the shared-memory fault are tested by conditions the patch does not change.
* Disk-backed device memory needs nothing: a chunk is a mapping, and a chunk pointer is held for one instruction, as `load_run` already
  does.

### Tests

* `tests/unit/test_warp_stride_load.cpp` (in the patch; `turbo` workflow, step "Memory-load paths"): `load_strided` and the one-chunk
  pass against `load_scalar` over random strides in both directions, widths, lane counts, bases at chunk edges and at both ends of the
  allocation, misaligned bases and strides, every kind of chunk, and every decline; then a SASS kernel and a PTX kernel that load on a
  stride, run with the fast paths and with `VGPU_FASTPATH=0`: same bytes, same counters, same error when the last lanes run off the
  allocation. A deliberate one-bit error in either new path fails this test (tried on the rig); one in the one-chunk pass also fails the engine's `test_gather_sp10`.
* The engine's own memory tests run in the same step.
* The engine's whole test suite (1,044 registered tests, built and run on the rig from the patched tree, two at a time). 1,017 passed first time. Of
  the 27 that failed, 16 passed when run alone (the AMD gather and matrix shards, `test_jit_resid`, `e2e_graph_capture_driver`: they failed
  under the load of the parallel run). The other 11 fail the same way on the unpatched baseline build, run the same way: `config_cli`
  (the docs omit `VGPU_HOST_GPU`), `lint_curl_retries`, `lint_doc_links`, four `e2e_host_gpu_*stub` tests and four `e2e_cutlass_*` tests. These
  are not caused by the patch and were not looked into. Their logs: `docs/data/strided-load/tests/`.

* Output hashes: every byte the programs copy back from the device, hashed, baseline against patched, both modes.
  92 runs (the 16 whole programs and 19 kernels, on the H100 and A10 profiles where they apply, simple and turbo, each with `VGPU_COUNTERS`): the
  hash of every byte copied back from the device, the counter report and the PASS verdict are identical before and after for every run
  (`docs/data/strided-load/hash/`).

### Before and after

AWS c7i.4xlarge (Sapphire Rapids), one simulator thread pinned to one vCPU with its sibling idle, process CPU seconds, baseline and
patched alternating, median of 3 pairs, result cache off (`turbo/tools/cpu-bench.py`; the two sides differ only in the `shim/`
directory). Negative is faster. The control column is baseline against baseline: the noise. Raw runs: `docs/data/strided-load/ab/`.

Whole programs (H100 profile: HeCBench programs run on the PTX interpreter, the three f16 programs on the SASS executor):

| program | simple, baseline s | simple, patched | turbo, baseline s | turbo, patched | control |
| --- | ---: | ---: | ---: | ---: | ---: |
| gemm_f16 | 7.42 | -0.4% (-0.6%..+0.2%) | 0.57 | -2.3% (-2.5%..-1.6%) | +0.0% |
| attention_f16 | 13.66 | -0.1% (-0.1%..-0.0%) | 1.04 | -1.7% (-1.9%..+2.3%) | -0.2% |
| conv_f16 | 6.83 | -21.0% (-21.1%..-20.7%) | 4.76 | -27.6% (-29.3%..-27.6%) | +0.3% |
| attention | 7.18 | -0.0% (-1.9%..+1.1%) | 7.03 | -0.5% (-1.0%..-0.2%) | -0.3% |
| gelu | 9.61 | -0.7% (-1.0%..-0.2%) | 9.53 | -1.7% (-1.8%..-1.4%) | +0.1% |
| heat2d | 7.13 | +1.9% (+1.4%..+2.2%) | 6.94 | +2.0% (+1.7%..+2.4%) | +0.3% |
| laplace3d | 17.71 | -8.5% (-8.8%..-8.4%) | 17.29 | -8.8% (-8.9%..-8.4%) | +0.0% |
| iso2dfd | 9.85 | -0.3% (-0.6%..-0.3%) | 9.64 | -0.3% (-0.4%..-0.3%) | +0.1% |
| kalman | 7.18 | -1.0% (-1.2%..-0.9%) | 6.93 | -1.4% (-1.7%..-1.1%) | -0.0% |
| lombscargle | 6.13 | +1.3% (-0.4%..+1.5%) | 5.98 | +1.4% (+1.2%..+4.6%) | +0.4% |
| matern | 10.97 | +0.2% (+0.0%..+1.0%) | 10.73 | +0.0% (-0.0%..+0.4%) | +0.2% |
| haccmk | 9.72 | +1.8% (-0.4%..+2.0%) | 9.49 | +1.9% (+1.6%..+2.2%) | -0.1% |
| chacha20 | 8.72 | +1.0% (+0.9%..+1.4%) | 8.52 | +1.2% (+1.0%..+1.9%) | +0.0% |
| jenkins-hash | 10.21 | +0.0% (-0.8%..+0.3%) | 9.94 | +0.2% (-0.0%..+0.4%) | -0.0% |
| bitonic-sort | 9.90 | -0.5% (-0.5%..-0.4%) | 9.81 | +0.3% (-0.4%..+1.0%) | +0.2% |
| **geometric mean** | | **-1.9%** | | **-2.8%** | +0.1% |

Noise of this pass (control, baseline against baseline): largest difference 0.4%.

The twelve HeCBench programs again on the A10 profile, where they run on the SASS executor:

| program | simple, baseline s | simple, patched | turbo, baseline s | turbo, patched | control |
| --- | ---: | ---: | ---: | ---: | ---: |
| attention | 5.19 | -3.0% (-3.1%..-2.9%) | 5.14 | -2.9% (-3.7%..-2.9%) | -0.1% |
| gelu | 4.18 | -0.8% (-1.0%..-0.8%) | 2.45 | -2.0% (-2.1%..-1.7%) | +0.0% |
| heat2d | 7.95 | +1.2% (+0.9%..+1.2%) | 5.89 | -0.4% (-0.5%..+0.0%) | +0.0% |
| laplace3d | 8.56 | -0.9% (-1.0%..-0.8%) | 8.53 | -0.5% (-0.7%..-0.3%) | -0.1% |
| iso2dfd | 6.38 | -3.3% (-3.5%..-3.2%) | 6.38 | -3.2% (-3.5%..-2.9%) | -0.0% |
| kalman | 3.17 | -0.6% (-1.5%..-0.5%) | 3.18 | -1.4% (-2.3%..+0.7%) | -0.6% |
| lombscargle | 2.44 | -0.4% (-0.5%..+0.2%) | 2.43 | -0.2% (-0.6%..+0.1%) | -0.1% |
| matern | 11.08 | +0.6% (+0.5%..+0.6%) | 5.00 | +1.0% (+0.5%..+1.4%) | -0.1% |
| haccmk | 12.62 | +0.5% (+0.3%..+0.6%) | 7.74 | +0.3% (+0.1%..+0.4%) | +0.1% |
| chacha20 | 6.92 | +1.2% (+1.0%..+1.4%) | 6.91 | +1.1% (+1.0%..+1.3%) | -0.0% |
| jenkins-hash | 6.07 | +0.1% (-0.1%..+1.0%) | 6.05 | +0.1% (-0.1%..+0.5%) | -0.4% |
| bitonic-sort | 11.18 | -0.3% (-0.4%..-0.3%) | 8.04 | -0.4% (-0.4%..+1.0%) | -0.1% |
| **geometric mean** | | **-0.5%** | | **-0.7%** | -0.1% |

Noise of this pass (control, baseline against baseline): largest difference 0.6%.

The 19 kernel programs of `bench_turbo` (one instruction family in a loop; they barely load):

| program | simple, baseline s | simple, patched | turbo, baseline s | turbo, patched | control |
| --- | ---: | ---: | ---: | ---: | ---: |
| wmma_f16 | 7.03 | -0.1% (-0.1%..-0.0%) | 0.12 | +0.7% (+0.6%..+1.3%) | +0.3% |
| wmma_bf16 | 7.05 | -0.1% (-0.2%..+0.1%) | 0.11 | -0.7% (-0.9%..-0.7%) | -0.2% |
| wmma_tf32 | 7.77 | -0.2% (-0.3%..+0.1%) | 0.17 | +0.3% (-0.2%..+0.5%) | -0.1% |
| mma_f16 | 7.03 | +0.0% (-0.3%..+0.2%) | 0.13 | +0.2% (-0.3%..+0.6%) | -0.2% |
| mma_bf16 | 7.05 | -0.1% (-0.2%..-0.0%) | 0.12 | +0.1% (-0.1%..+0.3%) | -0.1% |
| mma_tf32 | 5.95 | -0.2% (-0.4%..-0.1%) | 0.12 | +0.5% (-1.7%..+1.9%) | +0.1% |
| hfma2_f16 | 5.85 | +0.0% (-0.2%..+0.2%) | 1.20 | +0.8% (-0.9%..+6.7%) | -0.1% |
| hfma2_bf16 | 6.20 | -0.1% (-0.7%..-0.0%) | 1.00 | +0.2% (+0.1%..+0.3%) | -0.0% |
| cvt | 5.65 | -1.1% (-2.0%..-1.0%) | 4.12 | -0.9% (-1.2%..+0.1%) | -0.3% |
| rcp | 6.25 | +0.1% (+0.1%..+0.7%) | 2.78 | +0.7% (-0.2%..+1.9%) | -0.1% |
| rsqrt | 6.69 | +0.1% (-0.1%..+0.2%) | 2.79 | +0.8% (+0.4%..+1.6%) | +0.1% |
| sqrt | 7.11 | +0.5% (+0.4%..+1.1%) | 2.77 | -0.6% (-1.7%..+1.6%) | +0.1% |
| ex2 | 6.72 | +0.1% (+0.0%..+0.3%) | 2.80 | +0.3% (+0.3%..+1.2%) | +0.2% |
| lg2 | 7.40 | +0.0% (-0.4%..+0.6%) | 2.97 | +0.0% (-3.3%..+0.2%) | +0.0% |
| sin | 6.27 | +0.5% (+0.2%..+3.3%) | 2.23 | +0.2% (+0.2%..+0.6%) | -0.0% |
| cos | 6.28 | +0.5% (+0.2%..+0.6%) | 2.22 | +1.3% (-0.9%..+4.9%) | -0.4% |
| tanh | 7.51 | +0.2% (+0.1%..+0.4%) | 3.16 | +0.1% (-0.8%..+0.6%) | -0.1% |
| fdiv | 5.94 | +1.0% (+1.0%..+1.4%) | 1.65 | +2.9% (+2.5%..+3.4%) | -0.1% |
| ml_mix | 7.07 | +0.1% (-0.0%..+0.2%) | 0.97 | -0.7% (-5.1%..+0.3%) | +0.1% |
| **geometric mean** | | **+0.1%** | | **+0.3%** | -0.0% |

Noise of this pass (control, baseline against baseline): largest difference 0.4%.

perf samples per function (fixed work, so counts compare between builds):

| program, mode | function | baseline | patched |
| --- | --- | ---: | ---: |
| conv_f16, turbo | `h_global` | 4215 | 2498 |
| conv_f16, turbo | `load_batch` / `load_strided` | 4080 | 2043 |
| conv_f16, turbo | all samples | 20726 | 15074 |
| attention_f16, turbo | `load_batch` | 755 | 520 (+69 in `load_strided`) |
| gemm_f16, turbo | `load_batch` | 458 | 282 |
| laplace3d on PTX, simple | `exec_ld` | 15651 | 12129 |
| laplace3d on PTX, simple | `exec_st` | 8199 | 5709 |
| laplace3d on PTX, simple | `count_addresses` | 5855 | 5961 |

Raw reports: `docs/data/strided-load/perf/`. The sample counts of a first try on a vCPU whose sibling was busy were discarded; these are from a quiet one.

**What got slower** (beyond the control's noise of 0.4 to 0.6%): `heat2d` +1.9% (H100 profile, PTX) and +1.2% (A10, simple); `haccmk` +1.8% (H100 profile); `chacha20` +1.0 to +1.2%;
`lombscargle` +1.3%; `matern` +0.6 to +1.0% (A10); and, of the kernel programs, `fdiv` +1.0% simple and +2.9% turbo. `haccmk` and `lombscargle` only make
broadcast loads, which this patch does not touch, and the kernel programs hardly load, so these are most likely code layout (the notes above on
layout noise) and not the patch; that was not shown. Nothing was slower by more than 3%.

### Not done

* Stores: nothing was added (they already had `store_strided`). The PTX interpreter's loads on a stride use `load_batch`'s one-chunk pass, not
  `load_strided`.
* Loads on a stride that cross a chunk are handled by `load_strided` (a lookup per chunk) but only 0.2% of `conv_f16`'s and 23% of `kalman`'s
  warps do; the test covers them, and no program here is dominated by them.
* Irregular loads whose lanes span several chunks keep the old pass. In these programs they are under 4% of the irregular loads.
* Peer memory, managed or host-mapped memory, and allocations with a card copy were not run by any program here; the patch declines all three
  (tests: a host mapping inside the allocation; the rest by the condition on the first lookup) and the old code runs. Disk-backed
  memory was not run either; the patch reads chunks the way `load_run` does.
* The AMD tier's gathers (`gcn_exec.cpp`) call `load_batch`, so they get the one-chunk pass; the engine's AMD memory tests were part of the
  suite run above, but no AMD program was timed.
* `VGPU_RACE`: it covers shared memory only and is decided outside the code changed; no race test was run with global loads on a stride.

## The tensor-core path (turbo patch 0017, both modes)

Measured on the round 6 rig (c7i.4xlarge, Xeon Platinum 8488C, Sapphire Rapids, `perf` allowed, one pinned vCPU with its sibling idle), 2026-11-23, on
`vgpu-enterprise`'s own engine build. Not a turbo approximation: simple and turbo give the same bits, counters and errors as before. The change is on in both
modes; the tensor kernels themselves (`frag512` and the others) are untouched.

### Where the time was

After patch 0016, `gemm_f16` and `attention_f16` (turbo) were not limited by the tensor kernel: `frag512` was 7.0% of `gemm_f16`. `perf record` of one run
(raw: `docs/data/r6-tensor-path/perf/`), with the tier's own counts (`VGPU_TIER_STATS=1`):

| item | `gemm_f16`, before | what it is |
| --- | ---: | --- |
| `Runner::exec_mma` | 16.2% | the interpreter running **`MOVM.16.MT88`** (1,048,576 of them: two per k step, `movmatrix`, which `wmma::load_matrix_sync` of a row-major B operand uses to transpose each 8 x 8 tile of halves). The tier had no form for it, so each one left the tier chain, went through `step_warp` and `execute`, and moved 32 lanes one scalar at a time. |
| `step_warp` + `execute` | 7.2% + 6.1% | most of it the same `MOVM`s (each ends a run of the tier chain) |
| `MemoryManager::load_batch` | 14.6% | the 2,097,152 warp loads. All are the same shape: eight rows of four consecutive words (`LDG.E`, lane 4g+t at base + g x pitch + 4t) |
| `sector_up_k` + `sectors_fast` + `count_access` | 6.2% + 5.4% + 1.7% | counting the 32-byte sectors of those loads |
| `warp_rows_k` | 6.2% | building the 32 addresses |
| `frag512` (the tensor kernel) | 7.0% | the arithmetic |
| host `main` | 6.7% | the program's own check against a double-precision product |

So the "gather and scatter around the kernel" of the round 4 table was the `MOVM` in the interpreter, not `exec_mma`'s HMMA path (the `HMMA`s already ran as the tier's
`h_hmma`, one kernel call each, 524,288 of them). The brief's candidates were checked against this: the kernel does not copy fragments (it reads the registers),
there is no accumulator conversion to avoid, and the only transposes are the `MOVM`s above. Instruction dispatch (`step_warp`) is not the main cost: after both
changes it is 9.6% of `gemm_f16`.

### What was changed

1. **`MOVM.16.MT88` in the tier** (`Form::Movm`, `tier::movm_mt88`): the 8 x 8 transpose of halves for a whole warp as 8 loads, 24 SSE2 unpacks and 8 stores. The 4-bit
   `M832` form and a uniform-guarded one stay the interpreter's. `exec_mma`'s lane loop is untouched and defines the result; `test_tier` checks the new function against that definition lane by lane.
2. **Fragment-tile loads** (`MemoryManager::load_tile_rows`, `tier::tile_rows`, `tier::tile_sectors`, used in `h_global`): a full warp's 4-byte load whose lanes are
   eight rows of 16 bytes on one pitch (64 bytes to 1 MiB, 4-aligned), all in one real chunk wholly inside the allocation, is read straight into the
   register's rows (32 relaxed 32-bit loads, as `load_batch` makes them) and counted by its closed form (each row is one sector or two, no two rows share one). Anything else, and every case
   `load_batch` declines (a trial, an armed fault, a host mapping, an untouched or uniform chunk), takes the old code, which has not been started.

### Result (fixed work, turbo, one pinned vCPU, alternating pairs, medians of process CPU seconds)

Direct before/after: the engine built from `origin/main` `0ebb449d` and the same plus patch 0017, the same program binaries, alternating runs on one
pinned vCPU (sibling idle), 5 pairs, median of process CPU seconds, both modes (`docs/data/r6-tensor-path/ab-before-after.md`; the alternation makes it independent of drift
in the machine's load, which a table of two separate runs is not).

| program | simple before | simple after | change | turbo before | turbo after | change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gemm_f16 | 6.779 | 6.552 | -3.3% | 0.525 | 0.337 | **-35.8%** |
| attention_f16 | 12.503 | 12.241 | -2.1% | 0.968 | 0.706 | **-27.1%** |

`perf record` of `gemm_f16` in turbo after the change (`docs/data/r6-tensor-path/perf/`): `load_tile_rows` 17.9% (the 32 loads of the data itself), `h_global` 11.3%,
`frag512` 11.2% (the tensor arithmetic, now), host `main` 11.0% (the program's check), `warp_rows_k` 9.8% (the 32 addresses), `step_warp` 9.6%,
`iadd3x_k` 5.3%, `movm_mt88` 2.0%. No item is above 18%. Instruction dispatch and decode (`step_warp`, `execute`) went from 13.2% to 9.6% and is not
the next thing to remove; what is left of the load path is `warp_rows_k` plus `h_global`'s own work (21%), which a loop that keeps its fragment
addresses in the register file instead of rebuilding them from 64-bit pairs for every load would shave, and that is a larger change to the tier that was not started.

**Same bits, same counters.** Every device-to-host byte of the 15 whole programs and of the 19 kernel workloads (`bench_turbo`, quick size), in simple AND in turbo, hashed
(64-bit FNV, `scripts/r6prove/d2h_hash.c`), and every line of the `VGPU_COUNTERS=1` report (instructions, sectors, requests, bank conflicts, mixes), for the old and the
new engine: identical in all 68 runs of each (`docs/data/r6-tensor-path/same-bits/`; method: `scripts/r6prove/prove.sh`). Unit tests: `test_tier` (the transpose against
`exec_mma`'s definition over 20,000 random warps; the tile's closed-form sector count against the memory counters' own over 200,000 pitches and bases),
`test_warp_stride_load` (`load_tile_rows` against `load_batch` and `load_scalar` over 200,000 cases of every chunk state, edge and decline), both in `turbo.yml`.

**What got slower.** Nothing outside the noise. Direct A/B over the 13 other programs, both modes: the largest increases are `haccmk` turbo +1.3%, `jenkins-hash` simple +1.2%,
`matern` simple +0.8%, `conv_f16` +0.7% simple and +0.4% turbo (the same runs show `chacha20` -1.8%, `lombscargle` -1.4%, `heat2d` turbo -1.9%); the control of the
`bench-modes` run on the same rig moved by 1.2% (run before) and 1.6% (run after). A comparison of the two `bench-modes` tables (separate runs, load 2.8 against 3.1) shows `attention` +17%: that
is machine drift, not the patch (the direct A/B of the same program gives 1.000 and 0.999), which is why the direct A/B above is the number to read.

### What was not done

* `HMMA` still writes its answer through a 128-word temporary and a row copy (`h_hmma`); 1.5% of `gemm_f16`.
* Stores of a fragment (`STG` of the accumulator, 16,384 per `gemm_f16`, 335,872 per `attention_f16`): not a tile shape, left as they were.
* The tile load only takes one chunk, a real one: a tile across a chunk, an untouched or uniform chunk, or a host mapping takes the old path (all tested to).
* `LDSM`-based programs: measured in round 7, see "Tile addresses and VIADD" below.
* Other architectures: no A10 or Ampere-rule run of the whole programs.

## Tile addresses and VIADD (turbo patch 0018, both modes)

Round 7, 2026-11-27 to 11-29, c7i.4xlarge (Xeon Platinum 8488C, Sapphire Rapids), `perf` allowed, one pinned vCPU with its sibling idle, the engine built from `origin/main`
`4be49586` (A) and the same plus patch 0018 (B). Not a turbo approximation: simple and turbo give the same bits, counters and errors.

### The new program

`scripts/bench-programs/gemm_ldsm_f16.cu` (original, in `programs.txt`): the half-precision matrix multiply the way CUTLASS-style kernels do it. A block of four warps stages
a 32 x 16 tile of A and a 16 x 32 tile of B in shared memory (16-byte global loads, `STS`, `BAR`), each warp reads its fragments back with `ldmatrix` (`LDSM`, `.x4` and `.x4.trans`)
and runs two `mma.sync.m16n8k16` (`HMMA.16816`). It has its own check against a double-precision product (as `gemm_f16`) and prints PASS. Its SASS holds 10 `LDSM`.

### Where the time was (turbo, `perf record`, raw: `docs/data/r7-tensor-loads/perf/`)

* `gemm_ldsm_f16` before: `VIADD` was not in the tier. 2,088,960 warp instructions of 47,013,888 ran in the interpreter (`Runner::exec_int` 12.6%, `read32_slow` 2.2%, and the
  `step_warp` that dispatches them). The `LDSM` itself is a tier handler already (`h_ldsm` 2.4%) and was not the problem. The 16-byte staging loads are `load_batch16` 7.5% and
  `h_global` 5.3%; `frag512` 7.8%; `h_ldc` 4.1%.
* `gemm_f16` before: `warp_rows_k` (the 32 addresses of each fragment load, built from the 64-bit register pairs for every load) was 5.3% of the run, with `tile_rows`' check of them inside `h_global`.

### What was changed

1. **`VIADD` as a tier form.** The plain 32-bit add (U32, or S32 not saturating, no packed form, no `~`) takes the tier's `Iadd3` handler with a zero third addend; every other `VIADD`
   stays the interpreter's (`src/sass/tier.cpp`). After the change `gemm_ldsm_f16` has no straight-line instruction left in the interpreter (`VGPU_TIER_STATS`: 46,989,312 of 47,013,888 in the tier; the rest are the
   24,576 `S2UR`).
2. **A fragment tile recognised from the registers** (`simd::warp_tile_kernel`, `MOp::kShapeTile`, `tier::tile_ok`, `tier::tile_sectors_at`). An op whose last warp was a tile asks one AVX2 pass over the
   address registers (4 loads of 8 lanes, nothing stored) whether lane 4g + t is at lane 0's pair + g x pitch + 4t (the pitch is lane 4 less lane 0); if so, and the tile is 4-aligned, 64 bytes to 1 MiB apart and clear of
   the constant window, it is read into the register rows by `load_tile_rows` and counted by its closed form, with no address made. Anything else, and every decline of `load_tile_rows`,
   takes the old code from its start (nothing has been written; the registers are as they were), which also re-notes the shape.

### Result (fixed work, one pinned vCPU, alternating pairs, 5 pairs, medians of process CPU seconds; `docs/data/r7-tensor-loads/ab.md`)

| program | simple A | simple B | change | turbo A | turbo B | change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gemm_f16 | 6.846 | 6.832 | -0.2% | 0.354 | 0.326 | **-7.9%** |
| gemm_ldsm_f16 | 6.847 | 6.784 | -0.9% | 0.395 | 0.325 | **-17.7%** |
| attention_f16 | 12.722 | 12.594 | -1.0% | 0.709 | 0.634 | **-10.5%** |
| conv_f16 | 5.003 | 4.583 | -8.4% | 3.291 | 2.806 | **-14.7%** |

Noise: the same comparison with both sides the B engine (`ab-control.md`, 5 pairs, run after the A/B on the same machine) moved by at most 0.4% (`gemm_f16` turbo 1.004). The runs inside a
column agree to under 1% except the simple `attention_f16` columns (12.2 to 12.8 s within one side: the machine's own drift, so its simple row is not a result). `conv_f16` is the unexpected one: it
uses `VIADD` too, and gains in both modes. The control was not run for `conv_f16`; its per-column spread is under 1.5%.
The `perf` of `gemm_f16` after the change: `warp_rows_k` is gone from the profile and `warp_tile_k` is 2%.
The other whole programs (HeCBench) were not timed A/B in round 7; they are covered by the same-bits proof below only.

### Same bits, same counters

`scripts/r6prove/prove.sh` for both engines, as round 6 (`docs/data/r6-tensor-path/same-bits/`): for each of the 16 whole programs (the 15 and `gemm_ldsm_f16`) and the 19 kernel workloads, in simple AND in turbo,
the hash of every device-to-host byte (`scripts/r6prove/d2h_hash.c`) and every counter line of `VGPU_COUNTERS=1`. 140 runs (70 per engine), all exit 0; the 70 hash files and the 70 counter files of A and B are
identical (`cmp`; the hashes: `docs/data/r7-tensor-loads/hash-before.txt` and `hash-after.txt`, which `diff` reports as identical).
Unit tests (run on the rig with the CI image, the `turbo.yml` lists of `test_tier` and the memory tests: 32 of 32 pass): `warp_tile_kernel_is_the_definition` (400,000 rows: carries at every lane and at none, high
word all ones, no high row, pitches under 64 and over 2^20, one lane off by a bit, by 4 bytes or by the carry alone, swapped lanes) and, in `test_tier`, `tile_sectors_at` and `tile_ok` against the counters' own count and the window cases.

### What was not done, and what is untested

* No unit test for `VIADD` on its own: `test_sass_alu_runs` builds sm_86 cubins (no `VIADD` there) and an sm_90 harness was not written. `VIADD` is covered by the whole programs (`gemm_ldsm_f16`,
  `conv_f16`, the HeCBench set) in the same-bits proof; the declined forms (packed, saturating, `~`, a non-plain source) are by reading the code only. Negated sources are not emitted by nvcc in these programs.
* `step_warp` is 32 to 40% of `gemm_ldsm_f16`: the cost of dispatching 47 million warp instructions (most of it the sample after the handler's indirect call); the JIT does not take this loop. Not touched.
* The 16-byte staging loads (`load_batch16`, `tier_global16`: rows of 32 or 64 bytes on one pitch, 12% together) have no tile form; `LDGSTS` (`cp.async`) programs were not written.
* One CPU (Sapphire Rapids), the `nvidia/h100` profile only. No AMD program.

