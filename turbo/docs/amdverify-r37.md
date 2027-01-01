# Round 37 part U: rounds 36 and 37 on a real AMD card

Pod `cr4v60dt1cibu0` (RunPod, SECURE), 1x AMD Instinct **MI350X** (`gfx950:sramecc+:xnack-`), 27 CPUs of an EPYC 9755, ROCm 7.2.4, amdgpu 7.1.3,
PyTorch 2.10.0+rocm7.0, 2026-12-26 05:40:51Z to 06:21:33Z, 41 minutes at $5.49/h: about **$3.72** of the $9 cap. Destroyed.
RunPod had no MI300X from 05:07Z to 05:40Z, so **every number here is gfx950; nothing here was checked on an MI300X (gfx942).**

"base" is origin/main 9b78cfb09 (old engine 4321d945), "new" is r37-pr 6a6c79524 (engine 8eb0f6e4) with the two fixes below.
"No card" is turbo without a card, "on the card" sends every launch to it. Data: `docs/amdverify-r37-data/`; scripts: `scripts/r37-amdverify/`.

## Answers

1. The card path **was broken** on main and on r37-pr: it crashed every program that started the card. Fixed (defect 1). With the fix, all 16 programs run on the
   card and pass, and the hand-written and rocBLAS products equal the card bit for bit.
2. The new engine's matrix sums **are the card's**: 24 of engineproof's 27 PyTorch cases are byte-equal to native ROCm, against 6 of 27 for the old engine. In the
   other 3, native ROCm ran a different library kernel from ours; the kernel we ran gives the same bytes on the card.
3. Exit time (issue #42): the new engine takes 0.24 to 0.49 s, the old one 0.86 to 1.06 s, native ROCm 0.30 to 0.51 s.
4. Patch 0207 holds with real ROCm: 0 crashes in 90 runs, against 30 of 60 for base without a card and 6 of 30 for ROCm alone.
5. The router settles on the card in all 5 series for the programs where it pays, and keeps the small ones off it.
6. The time limit works on a real hang, and the card stayed usable.

Cost found on the way: **the new sums make simulated rocBLAS products up to 6.5 times slower** (see "Speed").

## Two defects, both fixed (ae3a917d7, folded into r37-pr as 07780593a)

Both are in `turbo/files`, so number 0215 is not used.

1. **SIGSEGV when the card starts.** Round 36 moved ROCm's calls to a helper thread. The program's C library starts that thread, so in ROCm's own link namespace
   it had no character tables, and `hipInit` read through a null pointer. The stand-in driver never read them. `amdcard_r30.inc` now calls that
   namespace's `__ctype_init` on each thread before its first ROCm call. Test: the stand-in's `hipInit` reads the tables, and suite `amd-stub` fails on base.
2. **PyTorch's matrix products never reached the card.** None of the 219 gfx950 hipBLASLt code objects in ROCm 7.2.4 has an `amdhsa.target` note, so they were
   refused as `arch`: 18 of 30 launches in libbits, 28 of 35 in rbtypes. The processor now comes from the ELF header when the note is missing; an unknown value is
   still refused. Tests: a unit case, and suite row `notarget`, which fails with fix 1 alone. After it: 30 of 30 and 35 of 35 launches on the card.

After the fixes, on the pod: `run_stub.sh` PASS; amdcard_r30 11/11, amdcard_r33 11/11, amdroute_r34 5/5, amdwatch_r36 8/8, setenv_r37 4/4.
Not run here: the full unit set, the other stand-in suites, the 140-file proof (it needs CUDA).

## 1. The card path

16 programs of rounds 32 to 34, up to 7 rounds of timing: all 660 runs of the new tree end with status 0 and PASS. In base every run that started the card died (153 runs).

Verify mode at zero tolerance (words that differ between the simulator and the card):

| programs | words that differ |
|---|---|
| vadd, vadd64m, stencil, delta_test, tiled SGEMM 512 to 4096*, rocBLAS sgemm 512 to 4096 | 0 |
| kernel_sums | 924 of 83,403 (max relative 2.9e-7) |
| gelu_tanh | 19,880 of 8,668,588 (6.5e-4) |
| softmax | 582,118 of 8,528,886 (3.6e-7) |
| rope_fast | 3,441,408 of 17,057,132 (0.029) |

\* SGEMM 4096 was timed, not verified. In round 32 every output word of rocBLAS sgemm 2048 differed (`turbo/docs/amdcard-r32.md`); now none does.

## 2. Matrix sums against the card

`libbits.py` of `turbo/docs/engineproof-r37.md`, output bytes compared with native ROCm. The card repeats itself on all 27.

| engine and mode | equal, 27 PyTorch cases | equal, 35 type and shape cases (`rbtypes`) |
|---|---|---|
| base, simple | 6 | 2 |
| base, turbo, no card | 6 | 2 |
| new, simple | **24** | **34** |
| new, turbo, no card | 20 | 34 |
| new, turbo, on the card | 24 | 34 |
| new, simple, `VGPU_MFMA_MODEL=double` | 9 | 2 |

Per case (words that differ from the card, largest distance in ulp):

| case | words | base simple | new simple | new turbo, no card |
|---|---|---|---|---|
| gemm.f32 64x64x64 | 4096 | 3327 (11351) | equal | equal |
| gemm.f32 128x512x64 | 8192 | 7629 (18475) | equal | equal |
| gemm.f32 33x700x65 | 2145 | 2009 (2193) | equal | equal |
| gemm.f32 64x2048x64 | 4096 | 3903 (19259) | **3961 (24909)** | 3961 (24909) |
| gemm.f32 256x1024x256 | 65536 | 59038 (73728) | equal | equal |
| gemm.f16 64x64x64 | 4096 | 3 (1) | equal | equal |
| gemm.f16 128x512x64 | 8192 | 3 (1) | equal | equal |
| gemm.f16 33x700x65 | 2145 | 3 (1) | equal | equal |
| gemm.f16 64x2048x64 | 4096 | 7 (16) | equal | equal |
| gemm.f16 256x1024x256 | 65536 | 86 (12) | **97 (7)** | 97 (7) |
| gemm.bf16 64x64x64, 64x2048x64 | 4096 each | equal | equal | equal |
| gemm.bf16 128x512x64 | 8192 | 1 (1) | equal | equal |
| gemm.bf16 33x700x65 | 2145 | 1 (1) | equal | equal |
| gemm.bf16 256x1024x256 | 65536 | 12 (2) | **8 (2)** | 8 (2) |
| bmm.f32 | 16384 | 15274 (18232) | equal | equal |
| bmm.f16 | 16384 | 12 (1) | equal | equal |
| bmm.bf16 | 16384 | equal | equal | equal |
| sdpa.f32 | 8192 | 6670 (60554) | equal | **889 (20512)** |
| sdpa.f16 | 8192 | 2 (1) | equal | equal |
| sdpa.bf16 | 8192 | 5 (19) | equal | equal |
| exp | 4096 | 163 (1) | equal | **363 (1)** |
| log | 4096 | 1096 (2) | equal | **1558 (3)** |
| tanh | 4096 | 79 (1) | equal | **40 (1)** |
| sin, cos, sqrt | 4096 each | equal | equal | equal |

* **The three products that still differ.** With every launch on the card, the simulator-hosted run gives exactly the simulator's bytes, and verify finds 0 different
  words in every matrix-product kernel. ROCm's log names other kernels in some launches: tile 64x16x128 natively, 16x64x128 under us. So the library chooses
  another kernel. The cause is not known. A lead: the simulated MI350X answers several device properties differently (bus width 0 instead of 8192, large BAR 0 instead
  of 1, 2.1 instead of 2.2 GHz, others in `props-card.txt` and `props-sim.txt`). Outputs are in `three/`; `save3.py` makes the inputs again.
* **exp, log, tanh, sdpa.f32 in turbo.** The new simple engine has the card's bits and turbo's own kernels do not. Turbo is not promised to be bit-exact, but this
  gap is new: the instruction results it could copy are now in the engine.
* **Single instructions** (4,194,304 inputs each): v_exp, v_log, v_rcp, v_rsq and v_sqrt f32 went from 147,893 to 1,087,392 wrong words to 0. v_sin and v_cos still
  differ in 2,006,025 and 1,917,185 words, by up to 10 ulp.
* **Checked-in gfx950 programs**, output against the card: 5 of 11 the same in new, 4 in base. Not the same in new: fp8 (stochastic rounding), gfx950
  (16x16x128 formats 0/0), gfx9_added (v_sqrt_f64), gfx9_decode (v_cvt_scalef32_pk32_f32_fp6 and _bf6), gfx9_semantics (ttmp, src_scc, src_vccz as sources) and
  mfma_modes (EXEC upper half off, denormal inputs). `progs.tsv` has the lines. These are engine questions; not looked into.

## 3. Exit time with ROCm PyTorch (issue #42)

Seconds from the end of the program's work to the end of the process, median [least, most] of 5 rounds (the first two of 7 dropped).

| row | product | train |
|---|---|---|
| native ROCm | 0.298 [0.265, 0.300] | 0.509 [0.496, 0.514] |
| base, simple | 0.859 [0.846, 0.878] | 1.053 [0.984, 1.075] |
| base, turbo, no card | 0.875 [0.857, 0.895] | 1.063 [1.060, 1.082] |
| base, turbo, on the card | crashes | crashes |
| new, simple | 0.244 [0.226, 0.281] | 0.408 [0.378, 0.411] |
| new, turbo, no card | 0.256 [0.246, 0.281] | 0.406 [0.403, 0.492] |
| new, turbo, on the card | 0.330 [0.286, 0.332] | 0.488 [0.479, 0.568] |
| the same again | 0.322 [0.267, 0.333] | 0.452 [0.412, 0.547] |

**A process that returns from main while another thread launches kernels** dies with SIGSEGV on the card in 12 of 30 runs (30 of 30 with the time limit off). ROCm alone
does it in 30 of 30, and the simulator without a card in 0 of 30. The crash is inside ROCm's teardown. We do not cause it, but such a program ends well only without the card.

## 4. Patch 0207 with real ROCm

A second thread sets variables all the time; 30 runs a row.

| row | crashed |
|---|---|
| native ROCm | 6 |
| base, simple / turbo, no card | 14 / 16 |
| base, on the card | 30 (defect 1 alone kills it, so this row says nothing about 0207) |
| new, simple / turbo, no card / on the card | **0 / 0 / 0** |

ROCm still sees its variables. `AMD_LOG_LEVEL=3`, exported or set by the program before its first launch, gives the same 143 ROCm log lines. `ROCR_VISIBLE_DEVICES=0` and
`HIP_VISIBLE_DEVICES=0` keep the card. The value 7 (no such card), set by the program, makes ROCm report no device, and the launch runs in the simulator with the right answer.
These rows are in `before-fix/env.tsv` (last block), taken with fix 1 and before fix 2.

## 5. The router

Default gate, a new record directory per series, 5 series of 6 runs. Every series behaved the same.

| program | first run, median s | launches on the card | later runs, median s | launches on the card |
|---|---|---|---|---|
| stencil | 0.019 | 0 of 20 | 0.018 | 0 of 20 |
| gemm512 | 0.097 | 0 of 3 | 0.095 | 0 of 3 |
| delta_test | 0.120 | 0 of 15 | 0.121 | 0 of 15 |
| gemm1024 | 0.333 | 0 of 3 | 0.268 | 3 of 3 |
| rbgemm2048 | 1.279 | 2 of 3 | 0.380 | 3 of 3 |
| gemm2048 | 0.301 | 3 of 3 | 0.287 | 3 of 3 |

Patch 0198 (`kept_history`, `settled`) is **in the NVIDIA router only**; the AMD path has its own record (`amdcard_r34_route.hpp`) and no such fields. Its nearest case was run
instead: 3 runs without a card, 2 with a card that cannot start, then 4 with the card. gemm1024 and rbgemm2048 used the card at once, gemm512 stayed off.
The old runs did not mislead it.

## 6. A kernel that does not return

| case | what happened |
|---|---|
| limit 10 s, delta copies and write-through | given up at 10.2 s, rerun in the simulator, right answer, process ends normally |
| derived limit (120 s here) | given up at 120.2 s, the same |
| next program on the card, native and through turbo | works, 0.26 s |
| native ROCm, no limit | still hung when killed at 30 s; the card works afterwards |

The card recovered each time once the process ended. The limit costs about 14 us a launch here (median 140 us with it, 126 us without).
The next run of the hung program with a record used the card for 2 launches and kept 1 in the simulator by the gate.

## Speed

Whole process, seconds, median of 5 rounds.

| program | native | base, no card | new, no card | new, default gate |
|---|---|---|---|---|
| rbgemm1024 | 0.303 | 0.151 | 0.405 | 0.355 |
| rbgemm2048 | 0.304 | 0.748 | 2.654 | 0.375 |
| rbgemm4096 | 0.355 | 2.799 | **18.240** | 0.457 |
| gemm2048 | 0.255 | 2.186 | 2.256 | 0.302 |
| rope_fast | 0.249 | 0.028 | **0.124** | 0.124 |
| gemm512 | 0.237 | 0.096 | 0.094 | 0.096 |

* rbgemm4096 is 6.5 times slower without a card, rbgemm2048 3.5 times, rope_fast 4.4 times. `rbtypes` takes 8.0 s against 2.1 s, and 2.1 s again with
  `VGPU_MFMA_MODEL=double`, so for products the new sums are the cost (one run each). rope_fast's cause was not looked for.
* rbgemm1024 now goes to the card by default, and is slower there than base was without a card (0.355 against 0.151 s).

## Not reached

* MI300X (gfx942): no stock. Whether #834's sums are the MI300X's is still open.
* No base row on the card: base crashes there. The per-launch check of the old engine is missing for the same reason.
* Why the library picks other kernels, why rope_fast is slower, and the 6 programs above.
