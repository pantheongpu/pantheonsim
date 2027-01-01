# Round 37 part H: the engine pull (4321d945 to 8eb0f6e4) on a rig

Part E carried the pull as text work (`turbo/docs/engine-r37.md`); this is what a machine says about it. Rig: AWS g5.2xlarge, A10G, 8 vCPU, driver 620.70.10, CUDA 13.0.
"Old" is `origin/main` 9b78cfb09, "new" is `origin/r37-pr` 40a79acae, both built the same way (`scripts/r37-engineproof/build.sh`: Release, LTO off, from an empty directory).

## Result

**The pull is good at 40a79acae.** One thing was broken and is fixed there (section 1). Every difference found in results has a public change behind it (section 3).

| check | old | new |
|---|---|---|
| build, all shims | ok | ok |
| layer unit tests | 207 of 207 | 207 of 207 |
| stand-in suites (multi-card, AMD and the rest) | 21 of 21 | 21 of 21 |
| `ci_profile.py check-ctest --subset`, and the full form | not run | rc 0, rc 0 (1356 tests, 1356 rows) |
| `lint_ci_profile` | not run | passed |
| 140 files, old against new, switches unset | | 0 differ |
| 140 files, old against new, `VGPU_HOST_GPU_DEFAULTS=0` | | 0 differ |

## 1. What was broken

At the first head (1b9c93bb9) `test_turbo_amd_on` and `test_turbo_amd_on_avx2` failed (205 of 207). Turbo's exp/log adapter for AMD (`src/simd/lanes_turbo_amd.cpp`) had room for two
exact kernels; the new gfx950 case took the second, and the next kernel found none. Patch 0010 now gives it three slots. The fix is in `r37-pr` (17a0d8703).

## 2. Process exit on a simulated MI300X (issue #42)

`amdexit.sh`: ROCm PyTorch 2.10.0+rocm7.0, no card visible, the time from the program's last line to the end of the process. 2 warm and 5 kept runs, order swapped every round; median
[min, max] in seconds. The number includes the few hundredths of a second the timing script itself needs, on both sides.

| program, mode | old | new |
|---|---|---|
| one product, turbo | 1.229 [1.213, 1.241] | 0.465 [0.464, 0.469] |
| small training loop, turbo | 1.604 [1.591, 1.628] | 0.844 [0.841, 0.848] |
| one product, simple | 1.234 [1.230, 1.240] | 0.464 [0.462, 0.473] |

About 0.76 s less at every exit, in both modes: whole process 4.25 s to 3.51 s and 8.58 s to 7.81 s. Exit is not free yet (0.46 s and 0.84 s); what is left was not profiled.
There was no separate A/A variant: the spread of the five kept runs is the noise.

## 3. Which results changed

**The 140 files do not reach the changes.** They are 35 programs of hand-written kernels on an H100 profile, in two modes, a hash of what comes back and the counters. None calls cuBLAS or cuDNN and
none is an AMD program, so "0 differ" shows that the kernels, their counters and the CPU tiers kept their bits, and nothing about the results public changed on purpose.

So `libbits.py` compares those directly: products by type and size, batched products, attention and six functions through PyTorch, on six simulated cards in simple and turbo mode, with no card visible
(`libbits.tsv`). On the AMD cards three repeats of each tree in simple mode were identical, so a difference there is the tree's.

| simulated card | cases | differ, simple | differ, turbo | why |
|---|---|---|---|---|
| H100, A10G | 30 | 0 | 0 | |
| L4, L40S | 30 | 1 | 1 | TF32 64x64x64: the profiles' new threshold for the TF32 kernel is m n k = 2^18, which is this product (#826, #827) |
| MI300X | 27 | 17 | 17 | matrix instructions now sum as the card was measured to, by default (#834) |
| MI350X | 27 | 21 | 19 | the same (#834), and the gfx950 functions (#844) |

Checked, not only read: with `VGPU_MFMA_MODEL=double`, which gives the new engine its old matrix sums back, MI300X has **no** difference left in either mode. On MI350X attention in f32, exp, log and
tanh are left in simple mode and tanh alone in turbo, which are function results and not products. Turbo keeps exp and log on its own kernels there (part E's decision), so those two do not move in turbo.
Which gfx950 instruction moves tanh was not traced.

No difference is unexplained. One is wider than `turbo/docs/engine-r37.md` says: its table gives the AMD changes as MI350X ones, but **#834 changes most f16, bf16 and f32 products on a simulated MI300X
too**. A user who compares MI300X output with a run before this pull will see it.

Not reached by any of this: FP8 attention on an H100 profile (#835), the new cuBLASLt refusals, the recorded cuBLAS orders of #840, NVLink traffic counts with a real card.

## 4. Coverage gap: no test runs a card under another architecture's simulation

Part D found that on main an A10G simulating another architecture can return wrong `torch.sort` results without a word. Nothing here could have caught it:

* The 140 files run with no card visible.
* Of the stand-in suites only `stub` pairs a profile with a card of another architecture (an H100 profile on an sm_86 stand-in, for one). The others,
  `multi` too, give the stand-in the profile's own architecture.
* The stand-in driver runs no kernel, so where the pairing is made it checks the choice of route and image, not a result.

What is missing is a run on a real card with the profile of another architecture that compares results with the CPU's. It needs a rig; CI has no card.

## 5. Files

`docs/engineproof-r37-data/`: `amdexit.tsv` (all 42 runs, the warm ones too), `libbits.tsv` (tree, mode, card, case, hash; `eng2` is the new tree, `eng2double` the new tree with the old matrix sums).
Scripts: `scripts/r37-engineproof/`.
