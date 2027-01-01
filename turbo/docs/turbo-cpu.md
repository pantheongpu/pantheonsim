# CPU turbo: native instructions instead of exact GPU arithmetic

Status (2026-11-19): **built and integrated by pull request #8; this file started as the plan and now also records what exists.**
`vgpu-enterprise --mode turbo` is the one setting (it sets `VGPU_ENTERPRISE_MODE=turbo`, which host-GPU offload also checks). The engine reads only
that variable (`turbo::cpu_turbo_enabled()`, once, when the kernel table is chosen); `VGPU_TURBO_CPU=0` is an undocumented debug opt-out and
`VGPU_TURBO_CPU_LEVEL=avx2|avx512|bf16` can only lower the instruction set used (tests). `simple` mode never changes.
A `VGPU_TC_EXACT=1` or `VGPU_MUFU_EXACT=1` set by the user keeps the card's tensor-core sums, or its `MUFU` unit and the always-slow `FCHK`, in turbo (`docs/modes.md`, "Setting one yourself wins").

* **Built** (table below): CPU detection and the kernel-table choice, turbo kernels for the tensor sums, packed f16, packed bf16 and the conversions,
  `MUFU` and `FCHK`, the error harness (`tools/turbo-error`), the benchmark programs (`bench_turbo.cu`, `turbo/tools/cpu-bench.sh`).
* **Verified**: on Zen 5 and Sapphire Rapids by hand (speed and error, `turbo/docs/turbo-cpu-results.md`); in CI the `turbo` workflow holds every kernel to its
  documented error bound at every level the runner's CPU has and prints the worst errors, and `workloads` compares the verdicts of the Pantheon workloads in both modes.
* **Measured and not built**: AMX (section "AMX: measured, not built" below). There is no `amx` level any more and turbo never asks Linux for the tile permission.
* **Left**: item 8 (FP8, FTZ/SAT, directed rounding, NaN canonicalisation);
  the 256-bit tile kernels, the 64H and half-precision `MUFU` forms and the PTX interpreter paths stay exact; the AMD (gfx) paths have their own inventory and one built item (`turbo/docs/turbo-amd.md`);
  the speed of whole programs in turbo is measured for 15 programs only (`bench-modes`, weekly: 0.99x to 13x, `turbo/docs/turbo-cpu-results.md`, "Whole programs").

From "Goal" down, the text is the plan as written before the work, from a code inventory of `engine/` and a survey of x86 instruction sets; its
"estimated" counts are counts read from the code.

| # | Item | State | Patch / files |
| --- | --- | --- | --- |
| infra | CPU detection (cpuid, xgetbv; no system call), four `install_*` hooks, `make_turbo`, table choice, wrapper notice | done; tested on Zen 5 and on Sapphire Rapids (three levels: `avx2`, `avx512`, `bf16`) | `0003`, `turbo.hpp`, `lanes_turbo.cpp`, `src/mode.cpp` |
| harness | `tools/turbo-error`: case registry, special-value generators, ulp / relative / class metrics, a bound per case, `--force-level` | done; run on Zen 5 | `tools/turbo-error/` |
| 1, 2 | Tensor sums: the sequential sum on `vfmadd231ps` (AVX-512 without repacking, AVX2 variant), `vdpbf16ps` for bf16, `tile_f32`/`tile_f32c` at AVX-512; the 256-bit tile kernels are not replaced (the fused form measured 0.73x to 1.0x of the exact one on Zen 5) | done; measured on Zen 5 and Sapphire Rapids (on Zen 5 the 256-bit tile blocks stay exact) | `0004`, `lanes_turbo_tensor.cpp` |
| 3 | Packed f16 `HADD2/HMUL2/HFMA2` on F16C + FMA | done. An AVX512-FP16 form (`vfmadd231ph`) was measured in round 4 and not kept: 1.6x to 2.0x as a kernel, under 1% in the engine (`turbo/docs/turbo-cpu-results.md`) | `lanes_turbo_half.cpp` |
| 4 | bf16 `HFMA2.BF16`: AVX2, AVX-512 and AVX512-BF16 targets | done | `0005`, `lanes_turbo_bf16.cpp` |
| 7 | Conversions: `F2FP.PACK_AB` to f16/bf16 (`vcvtps2ph`; `vcvtne2ps2bf16` on AVX512-BF16), `F2F` f32 to f16/bf16 in all four rounding modes (`vcvtps2ph` with the mode as its immediate; integer rounding for bf16), `F2F` f16 to f32 (`vcvtph2ps`) | done (round 2 added the rounding modes and the widening); `F2F` is bit for bit the exact engine. Left exact: `F2F` between f64 and f16/bf16, `F2FP` with a rounding mode or `MERGE_C` (rare forms, no kernel) | `0005`, `0007`, `lanes_turbo_bf16.cpp`, `turbo_bf16.hpp` |
| 5 | `FCHK` answered from the operand exponents, and "slow" for a denominator whose significand is all ones (the slow division path is skipped where the fast sequence is correctly rounded), in the interpreter's fast path, its general path and the tier | done; changes instruction counters (known difference i); in `turbo-error` as `sfu.fdiv` | `0006`, `fchk_turbo.hpp` |
| 6 | `MUFU` rcp, rsq, sqrt, ex2, lg2, sin, cos, tanh as host vector kernels (AVX2 and AVX-512), a few ulp from the unit model | done; the 64H forms and half-precision MUFU stay exact | `0006`, `lanes_turbo_sfu.cpp` |
| 8 | FP8 decode, FTZ/SAT variants, directed rounding, NaN canonicalisation | directed rounding of `F2F` to f16/bf16: done with #7. The rest is not built, on purpose: no workload in the benchmark set or in the 130-program survey spends measurable time there (FP8 forms exist only from sm_89 and take the general path; FTZ, SAT and NaN rules are a few integer operations per vector in kernels that are already native), so there is no ceiling to measure a gain against | |
| AMX | tensor sums on `tdpbf16ps` / `tdpbssd` | **measured on Sapphire Rapids, not built** (round 4): slower than the AVX-512 kernels in every form the engine can call, and the permission it needs breaks small alternate signal stacks. The detection, the permission request and the `amx` level were removed. Section "AMX: measured, not built" | `turbo/tools/amx-proto/` (the prototype) |
| phase 0 | `bench_turbo.cu` workloads (tensor, packed f16/bf16, conversions, MUFU, division, ML mix) and `turbo/tools/cpu-bench.sh` (exact against turbo, paired runs, A/A control) | done; baselines and the exact-vs-turbo runs in `turbo/docs/turbo-cpu-results.md` | `tools/bench/`, `cpu-bench.py` |

## Known turbo differences (decided by the owner, 2026-11-19; list corrected by the review of the same day)

Turbo may differ in the last bits. It keeps the class of a result (a zero stays a zero, an infinity an infinity, a NaN a NaN, a number a number)
except in the cases of this list. The list is as complete as the review of 2026-11-19 could make it, and every class exception has a test that pins it
on a smallest input (named in brackets; the tests are in `turbo/files/tests/unit/`).

Where the class can change:

* (a) **Tensor sums, a sum that overflows on the way.** Turbo adds the products one at a time in f32, in k order. The card's model (simple mode) adds a
  chunk exactly. So a bf16 or tf32 sum whose partial sum passes 2^128 is an infinity in turbo where simple has a number: 2^127 + 2^127 - 2^127 is
  +inf in turbo and finite in simple. An infinity that meets the opposite one later becomes a NaN. f16 operands cannot do this (a product is at most
  2^32). [`test_turbo_tensor.cpp`, `hmma_documented_class_exceptions`, case 1]
* (b) **bf16 tensor sums on `vdpbf16ps` (hosts with AVX512-BF16).** The instruction reads a subnormal bf16 operand as zero and flushes a subnormal
  product or result. So a term with such an operand is dropped (2^-133 x 2^20 is 0, not 2^-113), and `subnormal x inf` is a NaN where every other
  kernel has the infinity. The other targets keep subnormals. [same test, case 3]
* (c) **Packed f16 `HFMA2`, `HADD2`, `HMUL2`, next to the overflow threshold.** Turbo rounds to f32 and then to f16. A true value just under 65520
  (the tie between 65504 and the infinity), closer to it than half an f32 ulp (2^-9), rounds to 65520 and then to the infinity; simple gives 65504.
  Example: 63 x 1040 - 2^-24. [`test_turbo_half.cpp`, `hfma2_m_documented_overflow_edge`]
* (d) **Packed bf16 `HFMA2`, the same edge.** A true value within 2^-24 relative under 2^128 - 2^119 becomes the infinity; simple gives the largest
  bf16. Example: (7 x 2^60) x (73 x 2^59) - 1. [`test_turbo_bf16.cpp`, `turbo_bf16_hfma2_documented_overflow_edge`]
* (e) **`MUFU` at the flush threshold.** The unit gives a zero for a result under the smallest normal number (2^-126), and it cuts where turbo rounds.
  A true result within a few ulp of 2^-126 can be a zero on one side and 2^-126 on the other (`RCP` of a value next to 2^126, `EX2` next to -126).
  [`test_turbo_sfu.cpp`, `turbo_sfu_accuracy_and_classes`, the `edge` allowance; `tools/turbo-error`, "zero for a subnormal result allowed"]
* (f) **`MUFU.SIN` and `MUFU.COS` next to a zero of the function.** The unit's phase has 25 fraction bits, so within 2^-25 of a turn of a zero it
  gives a zero on one side; turbo can give a number of at most 2^-22 there, and the reverse. The sign of a zero `SIN` result follows the quadrant.
  [`test_turbo_sfu.cpp`, the same test; `tools/turbo-error/cases_sfu.cpp`]

Where the class does not change, but the difference is more than the last bits or is of another kind:

* (g) **A fused product is not rounded before it is added.** 2^64 x 2^64 - 2^127 is 2^127 in turbo, and finite in the card's model too; only the old
  sequential sum (`VGPU_TC_EXACT=0` without CPU turbo) rounds the product to an infinity first. A subnormal bf16 or tf32 operand can make a product
  inexact in f32, which moves the sum by one f32 ulp. [`hmma_documented_class_exceptions`, case 2]
* (h) **A NaN's sign and payload.** Packed f16 `HFMA2` writes the host's quiet NaN, not 0x7fff; `F2FP.PACK_AB` to bf16 on AVX512-BF16 hosts keeps the payload.
* (i) **Counters.** Turbo `FCHK` skips the division slow path where it is not needed, so the executed-instruction counters are lower than in simple mode.
* (j) **The host's rounding mode.** A kernel runs in the launching program's rounding mode (the engine leaves it). The turbo kernels then round their
  last bit that way; simple mode's integer models do not notice.

What turbo does not touch: `F2F` between f32 and f16/bf16 is bit for bit simple mode's, in every rounding mode. Half-precision `MUFU`, the 64H forms,
the 256-bit tile kernels and everything without a kernel in the table stay exact. The PTX interpreter is NOT exempt: its `mma.sync`, its tile forms on
AVX-512 hosts and its `fma.rn.f16`/`f16x2` go through the same kernel table and get the turbo kernels. A `VGPU_TC_EXACT=1` or `VGPU_MUFU_EXACT=1`
set by the user takes the tensor sums, or `MUFU` and `FCHK`, back to simple mode's.

Each kernel's bound is in the comment at the top of its file and held by its test (`tests/unit/test_turbo_*.cpp`) and by `tools/turbo-error`.

## Results and verification (2026-11-18)

Speed (`turbo/docs/turbo-cpu-results.md`: method, machines, noise; A/A control at most 0.7% on server2 and 0.4% on the rig; every workload PASS inside its tolerance).
Turbo against exact, 19 kernel workloads, one thread, H100 profile:

| Group | Zen 5 (server2) | Sapphire Rapids (rig) |
| --- | ---: | ---: |
| Tensor sums (6 workloads), against the exact Hopper rule | 59x to 125x | 48x to 63x |
| Tensor sums, against `VGPU_TC_EXACT=0` (the old turbo) | 1.9x to 3.2x | 1.5x to 1.9x |
| Packed f16 / packed bf16 / conversions | 3.9x / 7.8x / 1.5x | 4.9x / 6.2x / 1.4x |
| MUFU rcp, rsq, sqrt, ex2, lg2, sin, cos, tanh | 2.3x to 2.6x | 2.3x to 2.9x |
| Division (`fdiv`, FCHK) | 3.5x (instructions 5.67 G to 1.91 G) | 3.7x |
| Mixed (`ml_mix`) | 8.1x | 7.2x |

Accuracy: `turbo_error --force-level all` (75 case runs on Zen 5 at three levels; 100 on Sapphire Rapids at the four levels of that date, the fourth, `amx`, ran the AVX512-BF16 kernels and no longer exists): all within bounds. The engine's tests
that cover the layer, and the regression set in simple mode, ran on server2 (counts in the pull request). Not measured: the speed or the error of a whole real program in turbo (the numbers above are
kernels in a loop, so a program gains in proportion to its share of these instructions; the `workloads` workflow runs whole programs in turbo but compares only their verdicts), and the full engine `ctest`. (AMX and AVX512-FP16 were measured later, in round 4: see below and `turbo/docs/turbo-cpu-results.md`.)
Kept current in CI: the error bounds (`turbo` workflow, table in `turbo/docs/turbo-cpu-results.md`, "Error bounds") and the speed table (`bench-modes` workflow, on shared runners, with its own noise figure).

## AMX: measured, not built (round 4, 2026-11-19)

Measured on the round 4 rig (c7i.8xlarge, Xeon Platinum 8488C, Sapphire Rapids: `amx_tile amx_bf16 amx_int8`, AVX512-FP16), one pinned core. Tables,
method and the prototype (`turbo/tools/amx-proto/`): `turbo/docs/turbo-cpu-results.md`, "AMX and AVX512-FP16". The reasons, each a measurement:

1. **Only one operand type fits.** `tdpbf16ps` does bf16. f16 operands would need AMX-FP16, which this CPU does not have (Granite Rapids does), and tf32 has no
   AMX form at all. The three whole programs measured (`gemm_f16`, `attention_f16`, `conv_f16`) use f16, so AMX cannot touch them.
2. **The engine calls one warp's instruction at a time** (`h_hmma`, `exec_mma`, `exec_mma_simd`: one m16n8k16 or m16n8k8 per call), and a call must leave no tile
   state behind (the engine runs warps on several host threads, and a thread with live tiles pays for them at every context switch and signal). With `ldtilecfg` and `tilerelease` in the call, the best AMX form takes 100 ns against 56 ns for the AVX512-BF16 kernel (m16n8k16)
   and 98 ns against 31 ns (m16n8k8): **1.8x and 3.2x slower**. The two instructions cost about 51 ns together.
3. **Leaving the tiles configured is the only way to win, and the win is small**: 49 ns against 56 ns (13%) for m16n8k16, a loss for m16n8k8 (46 ns against 31 ns).
   A thread with live tile state then pays for it at every context switch (about 0.3 us more per switch round, measured) and at every signal.
4. **A batch of two warps in one full tile** (block diagonal, 16x16 with K 32) takes 37 ns a warp with the tiles configured (1.5x faster than 56 ns) and 68 ns with
   the setup in the call (slower). The executor cannot present such a batch: it steps one warp through its instruction stream at a time, and changing that is a
   redesign of the executor in `engine/`, not a kernel.
5. **An idle penalty.** After about 0.3 us of ordinary code since the last tile instruction, the next AMX call takes about 250 ns longer (measured with 30 to
   10,000 scalar steps between calls; the AVX-512 kernel shows no such cost). In a whole program a tensor instruction comes about once a microsecond
   (the kernel is 6% to 8% of `gemm_f16` and `attention_f16`), so every call would pay it: about 300 ns against 56 ns. The cause was not established (it is what a
   unit that is powered down when idle would look like); the number is what was measured on this CPU model under KVM.
6. **int8** (`IMMA`, already bit exact on `vpdpbusd` in both modes): `tdpbssd` is slower in every single-warp form (46 to 51 ns against 39 ns for K 32, 42 ns against 23 ns for K 16).
7. **The permission is not free for the customer.** Once a process holds the tile permission, Linux refuses a later `sigaltstack` smaller than about 12 KB with
   ENOMEM, and refuses the permission (ENOSPC) to a process that already has such a stack (kernel 7.0, measured). A customer program with an 8 KB alternate stack,
   which older glibc versions give as `SIGSTKSZ`, would lose it in turbo. Turbo asked for the permission in every turbo run on an AMX host although no kernel used it;
   that request is removed, and `test_turbo_core` holds that it stays out.
8. **Share of a program.** In the kernel-in-a-loop workloads the tensor kernel is 58% to 66% of the time; in the whole programs it is 6% to 8% (`gemm_f16`,
   `attention_f16`) or nothing (`conv_f16`). Even the 13% of point 3 would be about 1% of such a program, before the costs of points 3, 5 and 7.

Round 30 part J (patch 0109, `turbo/docs/cpuamx-r30.md`) measured AMX again at the other end, for the whole 16-bit cuBLAS products of card-less turbo
(`VGPU_TURBO_AMX=1`, off by default, the permission asked only on its first product): within turbo_gemm16's bound and 39% fewer CPU cycles on
smollm2 prefill, but no wall-time gain on mini-B, smollm2, granite or the Ergo FP4 layer (the products were off the critical path); kept off.

What would change the answer: an executor that runs many warps through the same tensor instruction together (point 4), on a CPU with AMX-FP16, with the
idle penalty understood. None of these is a kernel-table change.

AVX512-FP16 was measured in the same round for packed f16 `HFMA2` (one `vfmadd231ph`, which gives the exact kernel's bits): 1.6x to 2.0x faster as a kernel, 0.7% to 0.8%
faster in the engine, which is inside the noise. Not kept either (`turbo/docs/turbo-cpu-results.md`).

## Goal

`vgpu-enterprise --mode turbo` should also be faster on a machine with **no matching GPU**, by running GPU arithmetic on the
CPU's own instructions where the simulator now spends many host instructions making it bit-exact. Results may differ in the
last bits (that is what turbo already means), never in class: zeros, infinities and NaN stay what they are. (That was the plan. What was built
keeps the class except in the cases listed under "Known turbo differences" above.)

Not a goal: touching `simple` mode. It keeps the exact paths and the same bits as the public engine.

## Where the time goes (ranked by impact x ease)

| # | Place | What it costs now | Native replacement | Evidence |
| --- | --- | --- | --- | --- |
| 1 | Tensor sums on the default (H100/Hopper) profile: `tc_ampere.hpp` `mma_wide`, called from `hmma_k` | Scalar 64-bit aligned truncating sum per element, no vector form | The sequential path (`VGPU_TC_EXACT=0`, already set by turbo) first; then a fused kernel (#2) | Sim-only times in `performance.md`: tf32 GEMM 209 s, bf16 157 s. The Hopper rule itself is **not measured**. |
| 2 | The sequential tensor kernel (`hmma_k`, `tile_f32*`) | Unfused mul then add (`-ffp-contract=off`); operands converted to f32, transposed and shuffled (about 20 steps) | `vfmadd231ps`; `vdpbf16ps` for bf16; `vcvtph2ps` for f16 | `wmma`, `mma_ptx` benchmarks exist. The docs' 3.5 to 4.5x for `VGPU_TC_EXACT=0` is stale (measured before a 1.4 to 1.5x speed-up of the exact path). |
| 3 | Packed f16 `HADD2/HMUL2/HFMA2` | f16 to f32 to f64 FMA, then a hand-written f64-to-f16 rounding (about 30 AVX2 ops per 4 values) | F16C: `vcvtph2ps`, `vfmadd231ps`, `vcvtps2ph` (F16C is already required) | In the `ert` benchmark, 115,664 of 120,000 sampled instructions are `HFMA2`. About 10x fewer instructions (estimated). |
| 4 | bf16 `HFMA2.BF16` | Scalar per element: TwoSum, round-to-odd, 128-bit shifts (about 60 to 100 instructions) | shift, `vfmadd231ps`, then `vcvtneps2bf16` where there is AVX512-BF16, else integer round-to-nearest-even | Same benchmarks as #3. |
| 5 | Division idiom `FCHK` | Always true, so every f32 divide also runs the cubin's slow-path subroutine | Evaluate FCHK for real, or collapse to `vdivps` | **Not measured.** May change instruction counters. |
| 6 | `MUFU` (rcp, rsqrt, sqrt, ex2, lg2, sin, cos, tanh): `mufu_model.hpp` | About 100+ scalar instructions per lane (estimated) | rcp/rsqrt: `vrcp14ps`/`vrsqrt14ps` plus one Newton step; the rest: a short FMA polynomial | **Measured ceiling is small:** the model costs 2 to 3% on programs that do little but call math functions (44.3 s against 43.2 s). |
| 7 | f16/bf16 conversions (`F2FP`, `F2F` with rounding) | Per-lane scalar; 128-bit shifts when a rounding mode is set | `vcvtneps2bf16`, `vcvtps2ph` | Under 0.04% of mean time over 130 HeCBench programs. Low priority. |
| 8 | FP8 decode, FTZ/SAT variants, directed rounding, NaN canonicalisation | Small per-op overheads | MXCSR flags, table-free decode | Rare or cheap. Later, if at all. |

Already native, nothing to do: `ffma_k`, the F16C conversions, the int8/int16 `vpdpwssd` tile kernels, the f64 tile FMA.
Float atomics have no native alternative on x86.

## Order of work

1. **Measure first (phase 0).** There are no benchmark programs for MUFU, f16 arithmetic or division, and the Hopper rule and
   the current `VGPU_TC_EXACT=0` ratio are unmeasured. Add those workloads to the benchmark set and record exact against
   turbo on a quiet host. Without it, every number above is a guess.
2. **Phase 1: tensor and f16.** #2 and #3. New kernels, small hooks, large expected gain.
3. **Phase 2: bf16 and conversions.** #4 and #7, with AVX512-BF16 where present.
4. **Phase 3: special functions and division.** #6 and #5, once phase 0 shows they matter on real programs.
5. **Later, only with measurements:** AMX for batched matrix work. GPU matrix shapes (16x8x16) underfill an AMX tile (K is
   32 for bf16), and tile load and configuration cost is not free, so AVX512-BF16 should win for single tiles.

## How it plugs in

New code is new files under `turbo/files/` plus the patches `turbo/patches/0003-cpu-turbo-core.patch` to `0007-cpu-turbo-cvt.patch` (rule: `turbo/README.md`).
Nothing in `engine/` is edited. The hooks the inventory found:

1. **Kernel table.** `include/vgpu/simd/simd.hpp` has `struct Kernels`, a table of function pointers, and
   `src/simd/simd.cpp` builds the AVX-512 table by copying and overriding (`make_avx512`). Add `make_turbo(base)` the same way,
   with the kernels in a new translation unit (`lanes_turbo.cpp`, with target pragmas) because `tests/lint/check_hot_unit_layout.py`
   pins the layout of the hot files. Slots to override: `mufu`, `hfma2_m`, `hfma2_bf_m`, `tile_f32`, `tile_f32c`, `hmma`, `f32_to_f16`.
2. **Tensor mode.** `tc_ampere.hpp` `parse_mode` and `sum_model`: a turbo value returning the sequential sum, and one more
   kernel-kind bit tested in `hmma_k`. `VGPU_TC_EXACT=0` already needs no patch.
3. **MUFU gate.** `vgpu::mufu::enabled()` is the single gate; make it three-valued and extend the kernel kinds.
4. **Environment.** One new field in `launch_env.hpp` / `launch_env.cpp`. The result-cache key already includes every `VGPU_*`
   variable not on its ignore list, so turbo entries cannot be mixed with exact ones.
5. **Tier handlers** (`tier_ops.inc`) for `Mufu`, `Fchk`, `F2fp`, `Hop2`: swapped in a separate file; `test_tier.cpp` scans
   `tier_ops.inc` for forbidden content.
6. **Wrapper.** `src/mode.cpp` switches the new variable on in turbo mode, as it does for `VGPU_TC_EXACT=0` today.

## One binary, many CPUs

The build stays baseline x86-64 with per-function target attributes. The path is chosen **once at startup** from CPU
detection into the kernel table, never per instruction. Families by reach:

| Family | Where it exists | Use |
| --- | --- | --- |
| FMA3, F16C, AVX2 | every machine we have | the default turbo path |
| AVX-512 F/BW/VL, `vrcp14`/`vrsqrt14` | Zen 4, Zen 5, Sapphire Rapids (not Alder Lake) | MUFU rcp/rsqrt |
| AVX512-BF16, AVX512-VNNI | Zen 4 and later, Sapphire Rapids | bf16 dot products, bf16 conversion |
| AVX-VNNI (256-bit) | Alder Lake, Zen 5 | int8 only |
| AVX512-FP16 | Sapphire Rapids and later; none found for Zen | not used: measured for packed f16 `HFMA2` and not kept (under 1% in the engine); it does not fit the tensor sums, whose accumulator is f32 |
| AMX | Sapphire Rapids (Intel only) | not used (measured, not built: see above); it needs the kernel's permission request (`arch_prctl`), which turbo does not make |

Every path needs a fallback: virtual machines and WSL can mask AVX-512 and AMX. AVX-512 can lower clocks on older Intel
server parts, so each wide path is benchmarked against its 256-bit version before it becomes the default there.

## Verification: how wrong is turbo

A comparison tool runs each turbo kernel against the exact one on generated inputs and reports the worst error, so the loss is
a number in the docs, not a hope.

- Error metric: relative error and ulp, with a stated bound per function. rcp and rsqrt after one Newton step: a few ulp. exp2,
  log2, sin, cos: about 2^-22 relative (the GPU unit's own accuracy), with an absolute bound for sin and cos near zero crossings.
  Matrix sums: relative error against an f64 reference, allowing for summation order.
- Special-value classes: +0 and -0, denormals, infinities, NaN (class must match, payload and sign need not), values near
  powers of two, extreme exponents, large arguments to sin and cos, round-to-nearest-even ties and overflow for f16/bf16.
- Every dispatch target is forced and tested, not only the one the test machine picks (`VGPU_SIMD` levels already exist).
- Reference for the special functions: the public `mufu_model.hpp` (exact mode) and the bit-accurate MUFU models of the
  `sass-math` project.

## Open questions (as listed in the plan)

Answered since (`turbo/docs/turbo-cpu-results.md`): the cost of the Hopper rule (26x to 43x) and the `VGPU_TC_EXACT=0` ratio, the `FCHK` counters (they change:
known difference i), `vdpbf16ps` against the emulated sums (measured), and the AMD paths (`turbo/docs/turbo-amd.md`). Still open: what a customer's CPU offers.

- The cost of the Hopper rule, and the current `VGPU_TC_EXACT=0` speed-up. Phase 0.
- How long the `FCHK` slow path is, and whether collapsing it changes instruction counters. Counters differ from exact mode
  whenever a sequence is collapsed; turbo may need to say so.
- Whether AVX512-BF16 and AVX512-FP16 are available on a customer's CPU. Unknown; the fallbacks cover it.
- The AMD (gfx) paths were not analysed: division and matrix emulation exist in `amd/src/`.
- Throughput ratios of `vdpbf16ps` against the emulated sums are estimates until measured.
