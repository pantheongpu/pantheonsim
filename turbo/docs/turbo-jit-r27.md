# A faster JIT for turbo, measured; and turbo without memory counters (round 27, part I, patch 0066)

Branch `r27-turbojit` (from `r25-fold` fc40461f). Rig: c7i.4xlarge (Intel Xeon Platinum 8488C, 8 cores / 16 vCPUs, no GPU), us-east-2, g++ 13.3,
Release builds with `-DVGPU_LTO=OFF`. `engine/` is untouched; the change is `turbo/patches/0066-turbo-counters.patch` and new or edited files under
`turbo/files`.

Summary.
- **The turbo-only JIT (section 4 of `turbo/docs/turbo-enterprise-features.md`) was not built.** Its deciding measurement failed: with the memory counters
  compiled out of the load, store, shared and atomic handlers, today's JIT gets **1.104x** faster in geometric mean over the 22 round-15 programs
  (0.968x to 1.640x), against a bar of about 1.3x. The A/A control is 1.0001x (0.992x to 1.015x). Section 1.
- **Most of that 1.10x is not the JIT's.** It comes from the counting itself (bank passes of every shared access, sectors of every global access),
  which the tier's own loop pays too: `samples/convolutionSeparable` has no JIT region and gains 1.22x. Moving loads and stores into generated code
  would add only the call around each one.
- **The card-less turbo workloads spend almost nothing in SASS.** mini-Ergo h2048 decode 1.5% of its samples in the SASS executor and 0% in generated
  code; the two `moe_ergo` cuBLAS proxies 0%; Ollama smollm2:135m 0% (it is PTX). A JIT change cannot move them. Section 2.
- **What was built instead (coordinator's call): patch 0066, turbo skips the SASS executor's memory counters when nothing reads them.**
  On by default in turbo; `VGPU_TURBO_COUNTERS=1` keeps them; every reader keeps them automatically (list in section 3.2). Simple mode is untouched.
- **0066 in turbo, 22 programs: 1.099x geometric mean, 0.939x to 1.637x** (A/A 1.0004x, 0.980x to 1.013x). Output hashes the same on every side of every program. One program, alignedTypes, is slower at 0.94x; it is real, and the cause was not found (section 3.7). Section 3.3.
- **0066 on the card-less turbo workloads: no gain**, as the profile said (section 3.4). It ships for the programs.
- **Same bits.** The 140-file proof is identical: every output hash and every counter file, simple and turbo, with a counter reader on. The 70 output hashes with no reader are also identical. Section 3.5.
- **Test:** `tests/unit/test_turbo_counters.cpp`, eight ctest registrations, in the `turbo` workflow's target list and `-R` regex. All 89 turbo and
  host-GPU unit tests pass on the rig.

## 1. The deciding measurement: the JIT's ceiling without exact counters

### 1.1 Method

* **Base:** this branch's tree (`r25-fold`), JIT on as the wrapper sets it (`VGPU_JIT=1 VGPU_JIT_LINK=1 VGPU_JIT_FUSE=1`), warm cache
  (`VGPU_JIT_THRESHOLD=100000 VGPU_JIT_SYNC=1`, a private cache per side filled by an untimed first run), `VGPU_THREADS=1`, `VGPU_GPU=nvidia/rtx3060`,
  simple mode (no `VGPU_ENTERPRISE_MODE`): round 15's protocol.
* **No-counter:** a scratch build of the same tree in which the seven memory counter functions of `src/sass/exec_ops.inc` (`count_shared`,
  `count_global`, `count_access`, `count_shared_access`, `count_shared_offsets`, `count_run`, `count_global_progression`) return at once
  (`scripts/r27-jit/nocount.py`). Not a feature; it only measures what the counters cost.
* **A/A:** base again, in the same interleaving.
* Round 15's driver (`sp33.py`, its lock file made a variable so that four streams could run), 5 interleaved rounds per program (A, B, A' then reversed),
  medians of whole-process wall time; four streams pinned to vCPUs 1, 3, 5, 7 (their hyperthread siblings idle). The 22 prebuilt programs are the
  corpora of `engine/tools/bench/real` (sm_86, `-cudart shared`), the same binaries round 15 used.
* Where the time goes: one `perf record -F 2000` per program of the base JIT side (warm cache, vCPU 2), self time by symbol, put in classes by
  `scripts/r27-jit/classify.py`: *counters* (the functions above and the bank-pass and sector helpers), *memory* (the load, store, shared and atomic
  handlers and the memory manager they call), *generated* (the JIT's objects), *program* (the program's own binary and libc), *other* (the tier loop,
  the interpreter, the rest of the simulator). The classes go by symbol name only; `memory` also takes the memory manager's copies made for
  `cudaMemcpy` (reduction's 75% `run_out` is most likely that), so it is an upper bound of the handlers' share.

### 1.2 Result

| program | base JIT s (spread) | no-counter JIT s (spread) | base again s | **base/no-counter** | base/base again | region warp insts M | escapes M (region minus generated) | counters % | memory handlers % | generated % | program host % | other sim % | ceiling if memory+counters free |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hecbench/atomicAggregate-cuda | 6.45 (2%) | 6.47 (1%) | 6.46 | **0.996** | 0.998 | 135 | 35 | 0.0 | 7.3 | 7.4 | 1.6 | 83.7 | 1.08 |
| hecbench/black-scholes-cuda | 40.15 (1%) | 39.21 (1%) | 40.00 | **1.024** | 1.004 | 1120 | 242 | 0.6 | 2.0 | 25.2 | 8.5 | 63.5 | 1.03 |
| hecbench/fpdc-cuda | 8.23 (7%) | 7.52 (3%) | 8.30 | **1.095** | 0.992 | 189 | 53 | 4.1 | 34.7 | 10.6 | 11.4 | 39.4 | 1.64 |
| hecbench/shmembench-cuda | 6.62 (0%) | 6.44 (4%) | 6.64 | **1.028** | 0.998 | 0 | 0 | 0.0 | 83.0 | 0.0 | 1.0 | 16.1 | 5.87 |
| polybench/FDTD-2D | 100.41 (1%) | 95.47 (2%) | 100.35 | **1.052** | 1.001 | 4978 | 981 | 2.5 | 28.6 | 18.7 | 9.2 | 40.8 | 1.45 |
| polybench/LU | 33.44 (1%) | 32.63 (2%) | 33.48 | **1.025** | 0.999 | 1639 | 183 | 1.4 | 17.6 | 18.7 | 8.1 | 54.0 | 1.23 |
| polybench/SYR2K | 9.24 (1%) | 8.75 (1%) | 9.22 | **1.056** | 1.002 | 399 | 172 | 2.1 | 72.9 | 10.3 | 14.1 | 0.8 | 4.00 |
| polybench/SYRK | 5.12 (1%) | 4.80 (2%) | 5.11 | **1.066** | 1.001 | 194 | 103 | 2.9 | 74.8 | 8.4 | 12.8 | 1.1 | 4.48 |
| rodinia/gaussian | 4.82 (0%) | 4.09 (1%) | 4.83 | **1.177** | 0.997 | 153 | 16 | 12.0 | 17.3 | 13.2 | 6.2 | 51.3 | 1.42 |
| samples/alignedTypes | 34.68 (1%) | 35.84 (2%) | 34.48 | **0.968** | 1.006 | 695 | 254 | 2.5 | 82.0 | 6.3 | 2.3 | 6.6 | 6.48 |
| samples/convolutionSeparable | 15.37 (0%) | 12.57 (1%) | 15.43 | **1.223** | 0.996 | 0 | 0 | 15.2 | 44.2 | 0.0 | 4.3 | 36.2 | 2.46 |
| samples/cudaTensorCoreGemm | 17.63 (1%) | 17.38 (1%) | 17.62 | **1.015** | 1.001 | 0 | 0 | 1.0 | 9.2 | 0.0 | 5.3 | 84.5 | 1.11 |
| samples/histogram | 15.69 (2%) | 11.85 (45%) | 15.75 | **1.324** | 0.996 | 359 | 86 | 19.8 | 46.2 | 3.9 | 7.7 | 22.3 | 2.94 |
| samples/interval | 17.47 (1%) | 17.02 (1%) | 17.43 | **1.026** | 1.002 | 594 | 238 | 1.9 | 8.1 | 8.1 | 7.1 | 74.8 | 1.11 |
| samples/jacobiCudaGraphs | 25.29 (0%) | 24.41 (1%) | 25.30 | **1.036** | 1.000 | 0 | 0 | 1.6 | 11.1 | 0.0 | 2.4 | 84.6 | 1.15 |
| samples/mergeSort | 9.30 (1%) | 7.26 (2%) | 9.34 | **1.281** | 0.997 | 290 | 89 | 12.7 | 24.9 | 16.8 | 2.9 | 42.8 | 1.60 |
| samples/radixSortThrust | 49.45 (1%) | 44.94 (2%) | 49.46 | **1.100** | 1.000 | 318 | 61 | 7.1 | 29.4 | 3.7 | 1.5 | 58.0 | 1.57 |
| samples/reduction | 8.25 (8%) | 8.11 (9%) | 8.12 | **1.017** | 1.015 | 347 | 80 | 1.7 | 86.0 | 5.9 | 3.8 | 2.9 | 8.13 |
| samples/segmentationTreeThrust | 20.10 (1%) | 12.26 (1%) | 20.22 | **1.640** | 0.994 | 487 | 103 | 34.6 | 18.0 | 15.3 | 3.2 | 28.1 | 2.11 |
| samples/simpleHyperQ | 8.90 (2%) | 8.85 (2%) | 8.86 | **1.006** | 1.005 | 1175 | 705 | 0.0 | 0.0 | 42.1 | 0.1 | 57.9 | 1.00 |
| samples/sortingNetworks | 16.62 (1%) | 13.05 (2%) | 16.63 | **1.273** | 0.999 | 189 | 47 | 18.0 | 37.3 | 4.5 | 8.5 | 31.6 | 2.24 |
| samples/transpose | 10.29 (2%) | 9.65 (1%) | 10.29 | **1.066** | 1.000 | 345 | 51 | 3.2 | 29.5 | 11.9 | 6.9 | 48.1 | 1.49 |

programs 22; geomean base/no-counter **1.104** (min 0.968, max 1.640); A/A geomean 1.0001 (range 0.992 to 1.015); ceiling if all memory-op and counter time were free (perf self time): geomean 2.009

"region warp insts" and "escapes" are the JIT's own statistics (`VGPU_JIT_STATS_FILE` of the perf run): the warp instructions that ran inside generated
regions, and those of them that were calls of a tier handler (loads, stores, shared ops, atomics and the other ops the generator does not compute).
"ceiling if memory+counters free" is 1 / (1 - (counters + memory) / 100): the speed if every sample in those two classes vanished. It is not a reachable
number: the loads and stores themselves (the memory manager's lookups and copies) stay, whoever calls them.

### 1.3 Reading

* The bar was about 1.3x over today's JIT. Counters out gives 1.104x. **Stop**, as the brief says.
* The gain is where the counters are expensive: shared memory (bank passes) and many small global accesses. segmentationTreeThrust 1.64x (34.6% of
  its samples in counters), histogram 1.32x (19.8%), mergeSort 1.28x, sortingNetworks 1.27x (18.0%), convolutionSeparable 1.22x (15.2%), gaussian 1.18x
  (12.0%). Programs whose time is the loads themselves (SYRK, SYR2K, alignedTypes, reduction: 73% to 86% in the memory class) gain 0.97x to 1.07x: their
  counting is cheap closed-form arithmetic (`count_run`, `count_global_progression`), and the copies are what costs.
* convolutionSeparable, jacobiCudaGraphs, shmembench and cudaTensorCoreGemm run no JIT region at all, and convolutionSeparable still gains 1.22x: the
  counters are the handlers' cost wherever they are called from. A JIT that inlines loads and stores but keeps calling the memory manager removes the
  indirect call and the handler's field decoding per op, and round 15 measured those at a few ns each; the counting is the part that is worth
  something, and it does not need the JIT.
* The upper bound with every memory and counter sample gone is 2.0x in geometric mean; reaching any of it past the 1.10x needs a cheaper memory
  model (raw host pointers instead of the memory manager's checked lookups), which is a different project and changes the fault behaviour.

## 2. The card-less turbo workloads

Same comparison (base against the no-counter build, base again), in turbo with no card (`VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent`), through
`scripts/r18/ab.py` and `scripts/r15/r15_ollama.py` unchanged, 5 rounds, vCPUs 0-15, `VGPU_MEMO=0` for Ollama (`scripts/r27-jit/tw_ab.sh`):
mini-Ergo h2048 decode (`mini_ergo.py`, the h2048 config, prompt 32, 16 new tokens, simulated L40S), the two Qwen4 proxies of round 26
(`bin/moe_ergo hidden=4096 ff=4096 layers=4 impl=cublas`, plain and `grouped=1`, simulated H100), Ollama smollm2:135m.

| workload | metric | base | nc | base again | **nc/base** | base again/base | outputs |
|---|---|---:|---:|---:|---:|---:|---|
| mini-h2048-decode | decode_tps | 21.53 (21.33 to 21.82) | 21.88 (21.4 to 21.95) | 21.39 (21.32 to 21.66) | **1.016x** | 0.994x | 1 distinct |
| mini-h2048-decode | prefill_tps | 46.75 (46.62 to 46.86) | 46.53 (46.32 to 47.84) | 46.44 (46 to 46.98) | **0.995x** | 0.993x | 1 distinct |
| moe-cublas | kernel_loop_s (lower is better; ratio = base/nc) | 0.0687 (0.0684 to 0.0696) | 0.0687 (0.0679 to 0.07) | 0.0688 (0.0684 to 0.0698) | **1.000x** | 0.999x | 1 distinct |
| moe-cublas-grouped | kernel_loop_s (lower is better; ratio = base/nc) | 0.0676 (0.0672 to 0.0687) | 0.0673 (0.0671 to 0.068) | 0.0674 (0.0669 to 0.0679) | **1.004x** | 1.003x | 1 distinct |
| ollama-smollm2 | decode2_tps | 3.325 (3.267 to 3.361) | 3.304 (3.294 to 3.351) | 3.329 (3.302 to 3.436) | **0.994x** | 1.001x | 1 distinct |
| ollama-smollm2 | prefill2_tps | 187.8 (186.6 to 191.7) | 186.6 (185.8 to 190.9) | 188.6 (186 to 190.7) | **0.993x** | 1.004x | 1 distinct |

Where their time is (one `perf record -F 499` of each under base, all processes of the run):

| workload | SASS executor (`vgpu::sass::`) % | generated code % | memory counters % | what the time is |
|---|---:|---:|---:|---|
| mini-h2048-decode | 1.46 | 0 | 0.01 | 57% libgomp barrier wait and 11% OpenBLAS thread server (torch's host threads spinning), turbo's host GEMV (`axpy_avx512`), torch's own CPU work |
| moe-cublas | 0 | 0 | 0.02 | turbo's host GEMV (`rows_bf16_dp`, 24%), the program's own host reference (27%), page faults |
| moe-cublas-grouped | 0 | 0 | 0 | the same (23% `rows_bf16_dp`) |
| ollama-smollm2 (135m) | 0 | 0 | 0.31 | the PTX interpreter (`run_warp_until_yield`, `dispatch`, `exec_micro`, f16 conversions; 67%+), turbo's host matrix products |

The JIT works on SASS only, and these workloads run their kernels on turbo's host paths (rounds 12-25) or in the PTX interpreter. That is the answer to
"how much of their time is in JIT-eligible SASS": under 1.5%.

## 3. Patch 0066: turbo without memory counters

### 3.1 What it does

The memory counters of the SASS executor are the `LaunchStats` fields its `count_*` functions keep: global, shared and local loads and stores and their
bytes, the 32-byte sectors and requests, shared-memory bank conflicts. In turbo, when nothing reads them, every one of those functions returns at
once. The instruction counters (`inst_executed`, `thread_inst_executed`, the class mix, divergent branches), atomics and barriers are kept: they are
cheap and the simulator's own rules use them (the step budget, the JIT's share rule).

* `turbo/files/include/vgpu/exec/turbo_counters.hpp` (new): the rule, `skip_rule(turbo, VGPU_TURBO_COUNTERS, VGPU_COUNTERS, VGPU_COUNTERS_FILE)`, and
  the process's answer `skip_memory_counts()`, latched at the first launch (the runtime latches `VGPU_COUNTERS` and `VGPU_COUNTERS_FILE` the same way).
  Turbo is `vgpu::simd::turbo::cpu_turbo_enabled()`, the one gate.
* `include/vgpu/exec/launch.hpp`: `LaunchStats::skip_memory_counts`, a `bool` after `inst_by_opcode`, outside the counter block that `add()` walks and
  that the result cache stores (`kCounterWords` is unchanged).
* `src/sass/exec_ops.inc`: one early return in each of the seven counter functions (`count_global_progression` says "counted", so its caller does not
  count again).
* `src/sass/exec.cpp`: `Runner::memskip_` (the process's answer), `keep_memory_counts()`, the flag copied into each block's stats in `init_block`, and
  in `sass::launch` the question to the three direct paths.
* `turbo/files/include/vgpu/sass/fp4_direct.hpp`, `small_direct.hpp`, `fp4_gemm_direct.hpp`: `reads_stats()`, true when the launch's simulator run is
  the trust check of a host result (`check()` then compares the written bytes, local stores and atomics).
* `src/runtime/memo.cpp`: the result cache's key holds "no-memory-counts" when the process skips them.
* `CMakeLists.txt`: the test's registrations. `.github/workflows/turbo.yml`: the test in the target list and the `-R` regex. `turbo/README.md`: the
  patch's row.

### 3.2 Who reads the memory counters, and what each does

| reader | where | under 0066 |
|---|---|---|
| `VGPU_COUNTERS=1` (the per-launch report) | `src/runtime/runtime.cpp` `report_counters` | keeps them (the rule) |
| `VGPU_COUNTERS_FILE` (`vgpu ncu` sets it) | `record_counters`, `src/cli/ncu.cpp` | keeps them (the rule) |
| `VGPU_TURBO_COUNTERS=1` | the switch itself | keeps them |
| the fp4 decode, small-kernel and fp4 prefill direct paths' trust checks | `vgpu/sass/fp4_direct.hpp`, `small_direct.hpp`, `fp4_gemm_direct.hpp` `check()` | keeps them for that launch (`reads_stats()`, `Runner::keep_memory_counts`) |
| the result cache (stores a launch's counters, gives them back on a hit) | `src/runtime/memo.cpp` | the key holds the skip: an entry stored without counters is never handed to a run that reads them |
| the CUPTI shim | `nvidia/src/cupti_api.cpp` | not a reader: it reports no event domains and no metrics |
| `VGPU_KERNEL_DIGEST` | `digest_launch` | not a reader: a hash of memory |
| the tier's and the JIT's statistics, the step budget, the JIT's share rule | `tier*.cpp`, `jit.cpp` | not readers of memory counters (instruction counts, kept) |
| the PTX interpreter's own counters | `src/exec/interpreter.cpp` | untouched (0066 is the SASS executor's counters only) |
| tests that read `LaunchStats` directly | `tests/unit/*` | those that run in turbo still pass (89 of 89 on the rig: they compare two runs of the same mode, or read instruction counts) |

The traces (`VGPU_SASS_TRACE`, `VGPU_TRACE`) print instructions and timelines, not these counters. A program that reads counters through any other
route than the ones above does not exist in the tree today; a new one has to keep them with `VGPU_TURBO_COUNTERS=1` or be added to the rule.

### 3.3 The 22 programs, turbo, base against 0066

`scripts/r27-jit/ab66.sh`: the protocol of section 1.1 with `VGPU_ENTERPRISE_MODE=turbo VGPU_TC_EXACT=0` on every side (what the wrapper sets in turbo),
base = `r25-fold` built, 0066 = this branch, base again = the A/A.

| program | base s (spread) | 0066 s (spread) | base again s (spread) | **base/0066** | base/base again | output hashes |
|---|---:|---:|---:|---:|---:|---|
| hecbench/atomicAggregate-cuda | 4.24 (1%) | 4.25 (1%) | 4.21 (1%) | **0.997** | 1.006 | same |
| hecbench/black-scholes-cuda | 18.10 (1%) | 17.55 (1%) | 18.09 (1%) | **1.031** | 1.001 | same |
| hecbench/fpdc-cuda | 8.36 (3%) | 7.74 (3%) | 8.43 (5%) | **1.079** | 0.992 | same |
| hecbench/shmembench-cuda | 6.62 (0%) | 6.48 (1%) | 6.62 (1%) | **1.021** | 0.999 | same |
| polybench/FDTD-2D | 100.69 (7%) | 98.58 (1%) | 100.57 (1%) | **1.021** | 1.001 | same |
| polybench/LU | 33.50 (1%) | 32.96 (2%) | 33.55 (2%) | **1.016** | 0.999 | same |
| polybench/SYR2K | 8.91 (1%) | 8.57 (4%) | 8.84 (2%) | **1.040** | 1.008 | same |
| polybench/SYRK | 5.16 (3%) | 4.93 (1%) | 5.17 (0%) | **1.047** | 0.998 | same |
| rodinia/gaussian | 4.83 (1%) | 4.03 (1%) | 4.81 (1%) | **1.198** | 1.003 | same |
| samples/alignedTypes | 34.32 (2%) | 36.56 (2%) | 34.05 (1%) | **0.939** | 1.008 | same |
| samples/convolutionSeparable | 15.29 (2%) | 12.46 (3%) | 15.09 (3%) | **1.227** | 1.013 | same |
| samples/cudaTensorCoreGemm | 6.19 (1%) | 5.89 (1%) | 6.19 (1%) | **1.052** | 1.002 | same |
| samples/histogram | 15.41 (3%) | 11.79 (15%) | 15.72 (5%) | **1.307** | 0.980 | same |
| samples/interval | 17.50 (1%) | 16.92 (1%) | 17.46 (0%) | **1.035** | 1.002 | same |
| samples/jacobiCudaGraphs | 25.20 (0%) | 24.60 (1%) | 25.20 (1%) | **1.025** | 1.000 | same |
| samples/mergeSort | 9.35 (1%) | 7.32 (1%) | 9.38 (1%) | **1.277** | 0.997 | same |
| samples/radixSortThrust | 49.71 (2%) | 45.40 (4%) | 49.52 (3%) | **1.095** | 1.004 | same |
| samples/reduction | 7.88 (6%) | 7.61 (11%) | 7.88 (5%) | **1.036** | 1.000 | same |
| samples/segmentationTreeThrust | 20.22 (1%) | 12.35 (1%) | 20.26 (0%) | **1.637** | 0.998 | same |
| samples/simpleHyperQ | 8.85 (1%) | 8.91 (1%) | 8.83 (1%) | **0.992** | 1.001 | same |
| samples/sortingNetworks | 16.66 (1%) | 13.20 (1%) | 16.65 (1%) | **1.262** | 1.001 | same |
| samples/transpose | 9.72 (1%) | 9.34 (2%) | 9.75 (1%) | **1.041** | 0.998 | same |

programs 22; geomean base/0066 **1.099** (min 0.939, max 1.637); A/A geomean 1.0004 (range 0.980 to 1.013)

The numbers follow the scratch build of section 1 (1.104x in simple mode): the patch's flag test costs nothing measurable. One program is slower: alignedTypes, 0.939x (0.968x with the scratch build). Section 3.7 covers it.

### 3.4 The card-less turbo workloads, base against 0066

`scripts/r27-jit/tw_ab66.sh` (section 2's runs with 0066 in place of the scratch build):

| workload | metric | base | 0066 | base again | **0066/base** | base again/base | outputs |
|---|---|---:|---:|---:|---:|---:|---|
| mini-h2048-decode | decode_tps | 22.17 (21.63 to 23.26) | 22.54 (22.1 to 23.27) | 22.83 (22.24 to 22.89) | **1.017x** | 1.030x | 1 distinct |
| mini-h2048-decode | prefill_tps | 48.25 (46.91 to 49.2) | 48.24 (46.52 to 49.2) | 48.55 (48.24 to 49.15) | **1.000x** | 1.006x | 1 distinct |
| moe-cublas | kernel_loop_s (lower is better; ratio = base/0066) | 0.0683 (0.0665 to 0.0696) | 0.0681 (0.0673 to 0.0692) | 0.0683 (0.0675 to 0.0694) | **1.003x** | 1.000x | 1 distinct |
| moe-cublas-grouped | kernel_loop_s (lower is better; ratio = base/0066) | 0.0668 (0.0662 to 0.0676) | 0.067 (0.0665 to 0.0689) | 0.0668 (0.0664 to 0.068) | **0.997x** | 1.000x | 1 distinct |
| ollama-smollm2 | decode2_tps | 3.417 (3.367 to 3.455) | 3.413 (3.307 to 3.423) | 3.444 (3.348 to 3.512) | **0.999x** | 1.008x | 1 distinct |
| ollama-smollm2 | prefill2_tps | 191.8 (190.5 to 193.7) | 193.7 (188.3 to 195.6) | 193.3 (188.3 to 195.2) | **1.010x** | 1.008x | 1 distinct |

No gain, as section 2's profile said: their kernels are not in the SASS executor. 0066 ships for the SASS programs.

### 3.5 Same bits

`scripts/r27-jit/prove66.sh` runs round 6's `scripts/r6prove/prove.sh` unchanged: 35 programs and kernels, each in simple and turbo (70 runs). Every device-to-host copy is hashed (`d2h_hash.so`), and the counter lines are kept. Turbo uses `VGPU_TC_EXACT=0` and the JIT with LINK and FUSE, on one thread. It runs once per build: `r25-fold` (base) and 0066.

* **(1) With a reader** (`VGPU_COUNTERS=1`, as prove.sh sets it): **140 of 140 files identical** (70 `.d2h` and 70 `.counters`, simple and turbo). There are no empty hash files and no non-zero exit codes. Simple mode keeps its bits and counters. In turbo the reader keeps the counters, so the counters match too.
* **(2) No reader** (the same programs with `VGPU_COUNTERS=0`, so turbo skips the memory counters): **70 of 70 `.d2h` files identical** between base and 0066. There are no empty files and no non-zero exit codes. Skipping the counters changes no result.
* The 22 programs of section 3.3 ran without a reader in turbo, and their output hashes are the same on every side.

Files: `turbo-jit-r27-data/prove66/RESULT`, `diff-counters.txt` and `diff-nocounters.txt` (both empty).

### 3.6 Tests

* `tests/unit/test_turbo_counters.cpp`: one sm_86 kernel of two warps (a shared store, a barrier, the neighbour's word loaded from shared memory, a
  global load, nine global stores), launched three times. Every run checks the results word by word, the instruction counters, and the memory counters:
  exact values (64 global loads, 576 global stores, their bytes, 20 global requests, 64 shared loads and stores, 4 shared requests, no bank conflict)
  or all zero, as the registration says; and `skip_rule()` case by case. Registrations: as is and `_simple` (kept), `_turbo`, `_turbo_tier0`
  (the interpreter's `exec_mem`), `_turbo_jit` (every region compiled at once) (skipped), `_turbo_counters`, `_turbo_counters_file`, `_turbo_keep`
  (kept). A wrong expectation fails it (checked on the rig: simple asked to skip, turbo asked to keep, turbo with `VGPU_COUNTERS=1` asked to skip: each
  exits 1).
* `ctest` on the rig, 0066 build: the 89 tests matching `test_turbo_|test_host_gpu_|test_card_gate|test_hostmap_cache|test_enterprise_turbo_gate|test_warp_stride_load`
  pass (`turbo-jit-r27-data/ctest_turbo.txt`).
* The three direct-path CI scripts were run on the 0066 build (`scripts/r27-jit/direct66.sh`): `scripts/r17/fp4_check.sh`, `scripts/r19/small_check.sh` and `scripts/r19/fp4pre_check.sh`. Each ran unchanged, with `VGPU_COUNTERS=1` and the counters kept: all pass, with the same bits and the same counters with the path on and off. Each ran again with `VGPU_COUNTERS=0`, which means no reader, so the counters are skipped except for the launches a trust check reads; only the counter comparisons were taken out for this run. **All three pass with the same checksums as the CI runs.** The host path still runs (fp4: direct 46 / 62 / 2), and the checks still run (checked 16 / 2 / 1). **The swapped kernels are still caught at their first launch:** fp4 shapes and small relu2 both show mismatched=1, as in CI. Nothing else mismatches, and the NaN launch still falls back. A trust check therefore sees the same counters it saw before 0066. Logs: `turbo-jit-r27-data/direct66/`.

### 3.7 alignedTypes: 0.94x, real, cause not found

`samples/alignedTypes` is the one program that 0066 makes slower. The investigation was time-boxed to an hour. Scripts: `scripts/r27-jit/aligned66.sh`, `alias66.sh`, `stores66.sh`, `clears66.sh`. Data: `turbo-jit-r27-data/aligned66/`. All runs used turbo, a warm JIT cache, one thread, and vCPU 4.

* **It is real.** In section 3.3 (5 interleaved rounds with the A/A control) base took 34.32 s, 0066 36.56 s and base again 34.05 s, with spreads of 1-2%. The scratch no-counter build of section 1 shows the same in simple mode (0.968x). Single `perf stat` runs repeat it: 33.4 s against 35.7 s, 34.3 s against 36.4 s, and 34.3 s against 36.3 s. The program's output hash is unchanged.
* **0066 runs 4% fewer instructions but takes 6% more cycles.** Base: 485.6 G instructions and 112.7 G cycles. 0066: 465.7 G instructions and 119.7 G cycles.
* **The extra time is all in one function.** perf puts it in `MemoryManager::load_run`'s copy loop `run_out` (`src/core/memory.cpp`). That is 20.6% of 33.4 s in base and 27.5% of 35.7 s in 0066, about +2.9 s. Every other function, the counters included, takes less time. The samples sit on the loop's 8-byte store, skidded from the relaxed load before it. The program spends its time on loads and stores of whole runs (`h_global`, `load_strided`, `store_strided`, `run_out`).
* **Not code layout.** `run_out` sits at the same offset modulo 4096 in both libraries (`...340`, hot loop at `...3dc`). The generated JIT objects are the same files (same hashes), and the loop's code is the same instructions.
* **Not the heap layout, and not 4K aliasing.**
  * The slowdown stays the same size with the heap moved (`GLIBC_TUNABLES=glibc.malloc.top_pad=1048576`: 34.0 s against 36.2 s; `glibc.malloc.mmap_threshold=33554432`: 33.8 s against 36.4 s).
  * `ld_blocks.address_alias` does not follow the time. It goes 294 M to 347 M with the default heap and 272 M to 441 M with top_pad, but 446 M down to 327 M with mmap_threshold, where 0066 is still 2.6 s slower.
* **Not stores, TLB or machine clears.** For base against 0066:
  * The store buffer stalls less in 0066 (`resource_stalls.sb` 2.40 G against 1.79 G; `exe_activity.bound_on_stores` 1.21 G against 1.03 G).
  * RFO misses are equal (`l2_rqsts.rfo_miss` 295.6 M against 295.7 M), and so are L1D load misses (289 M against 291 M).
  * TLB walks are equal (dTLB load walk cycles 7.4 M against 7.2 M, store 36.7 M against 37.8 M), and so are machine clears (8.56 M against 8.66 M).
  * Two counters do move: `int_misc.clear_resteer_cycles` 0.41 G to 0.59 G, and `ld_blocks.store_forward` 1.39 G to 1.43 G. Neither is near the 7.5 G extra cycles.
* **No cheap fix was found.** The skipped branch is one predictable flag test per counter call. The code that remains is the same code at the same alignment. My best guess, not measured: without the counter work between copies, `run_out`'s loads of simulated memory come back to back and lose overlap with the copy before them. This is a memory-system timing effect, not a change in what is executed. A fix would be a better copy loop (`ld_blocks.store_forward` is 1.4 G in both builds, which points to an element-wise copy that stalls on store forwarding). That is a change to `run_out` in both modes and outside this patch, so I did not try it. 0066 ships with this one program at 0.94x. The other 21 keep their gains: 1.099x geometric mean over all 22, and 1.107x over the 21 without it.

## 4. What was not tested

* The turbo-only JIT itself: not built (section 1).
* The JIT ceiling was measured in simple mode (round 15's protocol); 0066 was measured in turbo. Both on one machine type (c7i.4xlarge), one rig.
* No card: 0066 does not touch the host-GPU paths, but a turbo run with a card was not timed or proved here.
* The PTX interpreter keeps its counters; whether skipping them would help Ollama was not measured (its memory counters were 0.31% of its samples).
* AMD: the AMD executor has its own counters, untouched and not measured.
* CI itself was not run (no pull request); everything ran on the rig.
* The four card-less workload rows are one run setting each (16 threads); the 22 programs are one thread only.

## 5. Data

`docs/turbo-jit-r27-data/`: `decide/` (the 22-program JSON and logs of section 1), `perf/` (perf reports and JIT statistics per program),
`decide_table.md`, `tw-ab/` (section 2: JSON lines, logs, perf reports), `ab66/` (section 3.3), `tw-ab66/` (section 3.4), `prove66/` (section 3.5:
the result lines and difference lists), `direct66/`, `ctest_turbo.txt`, `ctest_counters.txt`. Scripts: `scripts/r27-jit/`.
