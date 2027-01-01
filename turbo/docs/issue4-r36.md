# Issue #4, round 36: the three measurements

Rig: c7i.4xlarge, Xeon Platinum 8488C, 8 cores / 16 vCPU, no card; engine and wrapper built from main 5b92e55dc, LTO off; simulated RTX 3060.
Scripts: `scripts/r36-issue4/`. Data: `docs/issue4-r36-data/` (every run in `jit-runs.tsv`). Ratios are time without / time with: above 1 the JIT is faster.

## 1. The wrapper's JIT default: kept

`src/mode.cpp` sets `VGPU_JIT`, `_LINK` and `_FUSE` to 1 in both modes. No code was changed.

Whole programs, result cache off, 3 to 7 runs a side, geometric means. *First* is an empty JIT cache, *second* the run right after it, *warm* a cache filled by
one untimed run that waited for its compiles (`VGPU_JIT_SYNC=1`), which a user's runs do not do.

| pass | programs | off / off | first | second | warm | sum of medians, s: off, first, second, warm |
|---|---:|---:|---:|---:|---:|---|
| simple, 1 thread | 111 | 1.003 | 0.998 | 1.018 | 1.017 | 502.6, 472.1, 449.6, 449.3 |
| turbo, 1 thread | 111 | 1.001 | 0.994 | 1.015 | 1.021 | 418.0, 395.0, 375.4, 371.7 |
| simple, default threads | 114 | 1.001 | 0.970 | 0.992 | 1.010 | 215.9, 214.7, 206.6, 199.0 |
| of those, under 1 s | 85 | 1.002 | 0.962 | 0.983 | 0.983 | |
| of those, 10 s and over | 6 | 0.996 | 1.075 | 1.139 | 1.143 | |

Turbo with default threads was not run in full (stopped before its first program finished, about 2.5 hours); the 26 programs below stand in for it.

The wrapper as it ships, result cache on, default threads, 3 runs a side, 16 programs that compile something and 10 that do not.
*Changed* empties the result cache and keeps the JIT cache, as a run on new data would find them. The 26 were picked by name after the default-thread pass; they are not a random sample.

| mode, 16 programs that compile | off / off | geomean | without simpleHyperQ | more than 3 % slower | sum of medians off, on, s |
|---|---:|---:|---:|---:|---|
| simple, first | 1.013 | 0.995 | 0.967 | 7 | 68.0, 64.5 |
| simple, again | 1.005 | 0.993 | 0.993 | 9 | 52.3, 52.4 |
| simple, changed | 0.989 | 1.035 | 0.995 | 8 | 67.6, 60.0 |
| turbo, first | 0.985 | 0.997 | 0.967 | 6 | 113.1, 107.1 |
| turbo, again | 0.988 | 0.971 | 0.970 | 8 | 97.7, 95.0 |
| turbo, changed | 1.007 | 1.058 | 1.016 | 5 | 113.7, 101.1 |

Why it stays: the gain is on long programs (LU 1.24, simpleHyperQ 1.9 on a changed run), where the time is, and the loss is small in seconds. It is a trade, not a
clear win: at default threads the typical short program loses 1 to 5 %, and total time is saved by a few long programs.

**What is wrong with it.** Programs of 1 to 6 s lose 5 to 10 % on *every* run at default threads (histogram 0.92, radixSortThrust 0.92, segmentationTreeThrust 0.90),
though with a finished object histogram and radixSortThrust were 1.12 and 1.11 times faster (`warm`). `jit.cpp` cancels a compile that is still running when the program ends; the
selection is on record, so the next run starts the same compile at once and cancels it again. Seen in the compile log of four runs in a row on one cache
(`cancelled-compiles.txt`): every compile cancelled at exit (histogram after about 2 s, radixSortThrust after about 6.5 s), no object in the cache after the fourth run.
Letting that compile finish after exit, or not starting it again once it was cancelled, is open (an overlay patch to `jit.cpp`; not started).

Bits: no output difference was traced to the JIT. The tables mark a few programs "differ": all but one also differ between two runs without the JIT. The one, `tf32TensorCoreGemm` (simple, default threads), was
run again and its text compared: only its own `Time` and `TFLOPS` lines differ. Outputs were compared, not counters or memory.

## 2. The 512-bit binary64 kernel on Intel: a gain, already the default

The programs of round sp54, simple mode, one simulator thread on one vCPU with its sibling idle, JIT off, 5 runs a side. `VGPU_SIMD=avx2` against the default,
which picks the 512-bit form on this CPU by itself. Table: `b64.md`.

| program | AVX2 / 512-bit | | program | AVX2 / 512-bit |
|---|---:|---|---|---:|
| lavaMD (Rodinia) | 1.231 | | burger | 1.120 |
| kalman | 1.189 | | zmddft | 1.077 |
| vanGenuchten | 1.176 | | romberg | 1.068 |
| rsbench | 1.135 | | aop | 1.035 |
| lulesh | 1.104 | | xsbench | 1.030 |

* 8 of the 10 are at least 5 % faster, none slower; geometric mean 1.115. The default against itself is within 0.6 %.
* The other four (SYRK, gaussian, radixsort2 and HeCBench's lavaMD) stay at 0.999 to 1.001: no cost where the kernel is not used.
* Kernel digests, counters and exit status are the same at both widths in all 14.
* Nothing to change: Sapphire Rapids keeps the 512-bit default. Other Intel CPUs, more than one thread and Zen 5 were not measured here.
* Whether JIT code keeps the gain is not answered: of the 10, only romberg compiled anything (1.082 with the JIT against 1.068 without).

## 3. ROCm PyTorch on a simulated MI300X: where the time goes

torch 2.10.0+rocm7.0, unmodified; `check.py` (20 checks) and `models.py` (12) of `engine/amd/tests/pytorch`, GPU side only, default threads, no turbo switch set. Every check runs
twice in a process. Seconds are sums over a script's checks; a *cold* process has an empty home, so no MIOpen or comgr cache. One process a cell, except where a range is given.

| script | cold process, first use | next process, first use | repeat in the same process |
|---|---:|---:|---:|
| models.py | 722 (710 in another cold process) | 16.7 | 2.2 |
| check.py | 176 to 180 | 13.4 | 0.2 |

**A machine's first run with convolutions is MIOpen trying its kernels.** ResNet training takes 430 s, then 3.9 s in the next process; the U-Net 265 s, then 0.6 s. With probes on, 90 % and
99 % of those two checks are kernel launches made by MIOpen. `MIOPEN_FIND_MODE=FAST` skips the trials (`amd-findmode.tsv`, order default, FAST, FAST, default, cold each time):

| check.py | default | FAST |
|---|---:|---:|
| all checks, first use | 176.5, 179.6 | 19.3, 19.0 |
| CNN training, first use | 158, 161 | 6.9, 6.8 |
| CNN training, repeated | 0.07, 0.07 | 3.8, 3.6 |

The printed result sums are the same (6 digits). FAST uses fallback kernels, prints warnings, and is much slower once a program repeats its convolutions: good for a one-off run, not as a default. Not tried on `models.py`.

**First use in later processes** (`amd-*-warm.md`, sampled without probes): the first product of each data type costs 0.6 to 1.3 s in `check.py`; about a quarter of the main thread's samples are hipBLASLt's
own code, reading its tables (msgpack, hash tables), and most of the rest is libc and page faults, whose callers were not recorded. FFTs are run-time compiles: 85 % of the worker samples are comgr.

**Repeats** are kernels: in the model checks 77 to 93 % of the worker threads' samples are the simulator's own code. No library stands out; a gain there is a gain in the AMD engine.

**Process start and exit.** Outside the checks, 37 to 39 % of the main thread's samples (about 1.3 s a process, estimated from the sample count) are `std::_Rb_tree_increment`. No call stacks were recorded; the likely
caller is `__hipUnregisterFatBinary` (`engine/amd/src/hip_api.cpp`), which walks every registered host function once for each binary at exit. An index by binary would remove it. Public engine; not changed here.

**Limits.** Small models, one CPU, one simulated GPU. The user probes slow first uses by up to 28 times in `models.py` and far more for FFTs, so of the traced first-use rows (`amd-*-probes.md`) only ResNet and U-Net,
within 11 % of their untraced times, are used; the traced repeats are about 2.5 times slower than untraced and are not used either.

## Open after this round

* JIT compiles cancelled at exit (section 1): overlay patch to `jit.cpp`.
* AMD process exit (section 3): public engine.
* 512-bit kernel on Zen 5, and JIT code at 512 bits (section 2): not measured.
