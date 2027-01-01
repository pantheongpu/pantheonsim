# PyTorch's own kernels on the card (round 28 part X, patch 0080)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r28-torchk` (off `r28-settle` b4dcd702, which holds 0073 and 0079 on `r28-base` ad88f02f), patch `turbo/patches/0080-torchk.patch` plus new
files under `turbo/files/`. Switch `VGPU_HOST_GPU_TORCHK` (default **off**). It acts only together with `VGPU_HOST_GPU_LIBS2=1` and
`VGPU_HOST_GPU_SETTLE2=1` (patches 0073 and 0079, both off by default).

Everything below is measured on one rig: g6.2xlarge, L4 24 GB (sm_89), 8 vCPUs (AVX2 only), PyTorch 2.14 cu130, simulated profile `nvidia/a10g`
(sm_86) unless a line says `nvidia/l4`. The numbers compare only among themselves. Every simulator run had `VGPU_HOST_GPU_ROUTE_DIR=off` (no route
table kept between runs) and `VGPU_MEMO=0`, and was pinned to vCPUs 0-7, one process at a time.

## 1. The result

Median call in ms, median of 5 alternating rounds (range). "off" is `LIBS2=1 SETTLE2=1`; "offb" is the same again (the A/A control); "torchk" adds
`VGPU_HOST_GPU_TORCHK=1`; "native" is the program on the card with no simulator.

| case | off | offb (A/A) | torchk | native | torchk / off | torchk / native |
|---|---|---|---|---|---|---|
| resnet50 forward | 131 (130-133) | 130 (129-131) | 18.4 (18.0-18.6) | 10.8 (10.7-10.9) | 0.140 | 1.70 |
| unet step (f32) | 298 (295-303) | 296 (295-301) | 29.6 (29.1-29.9) | 16.4 (16.3-16.6) | 0.099 | 1.81 |
| unet step (f16) | 270 (268-273) | 272 (269-276) | 28.2 (28.0-28.5) | 16.5 (16.0-16.6) | 0.104 | 1.71 |

With neither library switch (today's default) the same build gives resnet50 547 ms, unet 636 ms, unet_f16 560 ms (one timed run each, section 6).

## 2. The "decides" measurement: which kernels, and why they were not on the card

Tree `r28-settle` b4dcd702 before any change, `LIBS2=1 SETTLE2=1`, one logged run per case (`scripts/r28-torchk/decide.sh`; full tables in
`docs/torchk-r28-data/decide-a10g/decide.md` and `decide-l4/decide.md`).

**No kernel is refused.** `refused_image=0 refused_fit=0`, every refusal counter is 0, in the three models and both profiles: PyTorch's sm_86 kernel
images load on the sm_89 card as they are. Every launch that stayed in the simulator was kept by a speed rule:

| model | kernel | launches per forward | ms per forward | share | reason logged |
|---|---|---:|---:|---:|---|
| unet | `RowwiseMomentsCUDAKernel` (GroupNorm's mean and variance) | 46 | 103 | 34% | policy: the bytes to move cost more than the simulator's time |
| unet | elementwise add | 89 | 52 | 17% | the same; 32 of them: under MIN_THREADS / MIN_WORK |
| unet | `fmha_cutlassF` (attention) | 11 | 48 | 16% | the same two |
| unet | `GroupNormKernelImplInternal` (elementwise) | 46 | 31 | 10% | the same two |
| unet | `silu_kernel` | 36 | 14 | 5% | the same two, and rent |
| resnet50 | `max_pool_forward_nchw` | 1 | 13.5 | 10% | policy: the bytes to move |
| resnet50 | clamp (ReLU) | 49 | 17.2 | 13% | bytes to move; under MIN_THREADS / MIN_WORK; rent |
| resnet50 | elementwise add | 16 | 9.3 | 7% | the same |

The rest of each forward is the library calls themselves and the bytes they move: with the launches in the simulator, each cuDNN call pushes its
operands to the card and pulls its result (resnet50: 541 MiB pushed and 463 MiB pulled in six forwards).

The rules are right one launch at a time and wrong for the program: each launch is priced as if its operands had to be pushed and its result
pulled, because the neighbouring launches are in the simulator. With `VGPU_HOST_GPU_ALL=1` every launch goes to the card (403 of 403, 1999 of 1999,
2147 of 2147) and costs almost nothing there (unet: all launches together 21 ms of a forward), but the forward gets slower, 460 / 410 / 348 ms,
because under card-first admission the library calls step aside to the host (patch 0067's `r27_libs_step_aside`): cuDNN's convolutions then run in
the simulator (unet: Conv2d 359 ms of 410).

The `nvidia/l4` (matched) profile gives the same kernels, images, reasons and times (unet 300.8 / 411.3 ms, unet_f16 267.2 / 347.5 ms): the
mismatch costs nothing here, so there is nothing for 0069 (the program's own image on a card of its own generation) to add.

**Route chosen:** none of the four in the brief was needed. No image has to be admitted (0069), re-targeted, lifted from SASS or rewritten: the
kernels already run on the card when asked. What was missing is the two halves at once: launches card-first *and* library calls on the card's
libraries, with the memory staying on the card between them. Patch 0079 (settle) made the second half possible; this patch joins them.
`origin/r28-bigcard` (0069) was **not** merged.

## 3. What the switch changes

With `VGPU_HOST_GPU_TORCHK=1`, and only when `VGPU_HOST_GPU_SETTLE2=1` and no verify switch is set:

1. **Launches follow the library calls.** The first library call of patch 0073 (cuDNN, cuFFT, cuSOLVER, cuSPARSE) that the card computes turns on
   card-first admission for the rest of the run (patch 0060's rule, the one `VGPU_HOST_GPU_ALL=1` sets): every kernel the card can run goes there.
   The round 27 router stops at that point. Not when the user set `VGPU_HOST_GPU_ALL` or a fixed `VGPU_HOST_GPU_ROUTE` (their choice stands).
   `VGPU_HOST_GPU_TORCHK_ENGAGE=0` turns this part off.
2. **Library calls stay on the card under card-first admission.** `r27_libs_step_aside` answers "stay": the call runs on the card's library and
   0079 uses its operands where they are and leaves its result on the card.
3. **Small calls go too.** While admission is card-first and the card alone holds memory, a library call under the rule's `min_work` is offered and
   taken by the card (before: computed on the host, which pulled its operands, and the next launch pushed its result back). ResNet-50 has 16 such
   batch normalizations per forward. `VGPU_HOST_GPU_TORCHK_SMALL=0` turns this part off.
4. **The measured rule is not asked** in the same state: it would probe the call on the host or give it to the host, and the host would have to
   pull the operands. `VGPU_HOST_GPU_TORCHK_NO_RULE=0` turns this part off.

A program that makes no 0073 library call on the card is not touched (cuBLAS calls alone do not start it). With the switch off the code paths are
the ones before the patch.

Where the launches ran with the switch (one logged run of 6 forwards): resnet50 403 of 403 on the card; unet 1989 of 1999 (10 before the first
convolution); unet_f16 1862 of 2147 (285 before the first convolution: the conversion of the weights to half precision). No launch failed.

The summary line (with the switch on, or with `VGPU_HOST_GPU_LOG=1`):

    host_gpu_torchk: on=1 settle2=1 engage=1 small=1 engaged=1 engaged_at=10 libs_stayed=543 small_to_card=0 all=1 no_rule=1 rule_skipped=543

### Files

| file | what |
|---|---|
| `turbo/files/include/vgpu/host_gpu_r28_torchk.hpp` | the switches and the rules (no driver needed) |
| `turbo/files/src/runtime/host_gpu_r28_torchk_members.inc` | the runtime's side: the places that ask the rules, the summary line |
| `turbo/patches/0080-torchk.patch` | the hunks: `host_gpu.cpp` (3 lines: two includes, the summary), `host_gpu_r27_route_members.inc` (1 line), `host_gpu_r26_libs.inc` (1), `host_gpu_r28_libs2.inc` (2), `host_gpu_r26_libs_members.inc` (1), `host_gpu_r28_libs2_members.inc` (1), `nvidia/src/r28_libs2_try.inc` (the shim offers small calls when the switch is on) |
| `turbo/files/tests/unit/test_turbo_r28_torchk.cpp` | unit test of the rules (in `turbo.yml`'s target list and regex) |
| `turbo/files/nvidia/tests/e2e/run_host_gpu_r28_torchk_stub.sh` | stand-in-driver step (in `turbo.yml`) |
| `scripts/r28-torchk/` | `decide.sh`, `decide_table.py`, `ab.sh`, `table.py`, `post.sh`, `proofs.sh`, `mkpatch.sh`, `sync.sh` |

## 4. The A/B

`scripts/r28-torchk/ab.sh`: 4 variants (off, offb, torchk, native), 5 recorded rounds after a warm-up round, the order rotating and reversing each
round. A case's number is the median call of 5 after a first call. Full table with ranges, process wall time and first call:
`docs/torchk-r28-data/ab1/table.md`; raw lines `ab1/ab.txt`.

| case | off | offb | torchk | native | torchk / off | offb / off |
|---|---|---|---|---|---|---|
| resnet50 | 131 (130-133) | 130 (129-131) | 18.4 (18-18.6) | 10.8 (10.7-10.9) | 0.140 | 0.991 |
| unet | 298 (295-303) | 296 (295-301) | 29.6 (29.1-29.9) | 16.4 (16.3-16.6) | 0.099 | 0.993 |
| unet_f16 | 270 (268-273) | 272 (269-276) | 28.2 (28-28.5) | 16.5 (16-16.6) | 0.104 | 1.008 |
| conv3x3 | 0.177 (0.17-0.177) | 0.176 (0.167-0.187) | 0.167 (0.165-0.176) | 0.0657 | 0.947 | 0.994 |
| conv1x1 | 0.313 (0.299-0.319) | 0.311 (0.301-0.312) | 0.314 (0.306-0.316) | 0.0406 | 1.003 | 0.992 |
| bn_eval | 1.02 (0.976-1.08) | 0.988 (0.966-1.09) | 1.07 (1-1.13) | 0.0436 | 1.053 | 0.971 |
| maxpool | 0.0842 (0.0829-0.0847) | 0.0847 (0.083-0.0909) | 0.0845 (0.0834-0.0853) | 0.0715 | 1.004 | 1.006 |
| cholesky | 7.43 (7.4-7.49) | 7.43 (7.31-7.49) | 0.381 (0.372-0.389) | 0.259 | 0.051 | 1.001 |
| solve | 9.26 (8.8-9.43) | 8.9 (8.87-9.61) | 3.37 (3.35-3.38) | 1.24 | 0.364 | 0.961 |
| lu | 6.58 (6.45-6.67) | 6.59 (6.46-6.64) | 1.11 (1.11-1.12) | 1.01 | 0.169 | 1.001 |
| svd | 7.87 (7.86-7.88) | 7.88 (7.86-7.88) | 7.7 (7.68-7.7) | 7.56 | 0.979 | 1.001 |
| eigh | 2.12 (2.1-2.14) | 2.12 (2.09-2.13) | 1.93 (1.92-1.94) | 1.8 | 0.909 | 0.997 |
| qr | 3.67 (3.59-3.77) | 3.65 (3.59-3.76) | 3.65 (3.6-3.71) | 0.843 | 0.993 | 0.994 |
| fft1d | 2.23 (2.16-2.24) | 2.21 (2.21-2.22) | 2.22 (2.2-2.25) | 0.0632 | 0.998 | 0.993 |
| rfft2 | 1.09 (1.03-1.16) | 1.1 (1.03-1.17) | 1.16 (1.09-1.19) | 0.038 | 1.070 | 1.010 |
| spmv | 0.0932 (0.0925-0.102) | 0.0956 (0.0925-0.0991) | 0.0941 (0.0928-0.0982) | 0.056 | 1.010 | 1.026 |
| spmm_csr | 2.49 (2.43-2.51) | 2.61 (2.52-3.08) | 0.249 (0.245-0.256) | 0.202 | 0.100 | 1.051 |

**No steady-call row is slower than off by more than 2%** (one-time first-call cost: below). Two rows read over 2% in that table, bn_eval (1.053) and rfft2 (1.070). Both are noise of a 5-call
median on a 1 ms call: the A/A column moves as much (0.971, 1.051), each variant's rounds fall in two groups (0.97 and 1.08 ms), and the logged runs
of the two variants are the same call for call (same bytes pushed and pulled, nothing held on the card: in these two cases the switch changes
nothing but the admission of one launch). Re-measured with 200 calls a run, 5 alternating rounds (`ab2/table.md`):

| case | off | offb | torchk | torchk / off | offb / off |
|---|---|---|---|---|---|
| bn_eval | 0.963 (0.957-0.966) | 0.969 (0.967-0.978) | 0.964 (0.959-0.975) | 1.000 | 1.006 |
| rfft2 | 1.03 (1.03-1.05) | 1.03 (1.02-1.05) | 1.03 (1.03-1.04) | 0.997 | 0.994 |
| conv1x1 | 0.298 (0.296-0.299) | 0.297 (0.295-0.3) | 0.3 (0.298-0.302) | 1.006 | 0.999 |
| spmv | 0.0883 (0.0867-0.0891) | 0.087 (0.0867-0.0884) | 0.0875 (0.0866-0.0884) | 0.991 | 0.985 |
| maxpool | 0.0786 (0.0777-0.0795) | 0.0793 (0.0788-0.0801) | 0.0789 (0.0779-0.0797) | 1.004 | 1.009 |

**The one cost: the first call of three solver cases.** First call, median of the 5 rounds (`ab1/table.md`): svd 44.0 to 71.2 ms, eigh 57.5 to
85.8 ms, solve 111 to 138 ms, about 27 ms each, once: the program's kernels around the solver call now run on the card, and their module's image is
loaded there on first use. Their steady calls are faster (table above), so a run of more than a few calls gains; these runs make 6 calls, and the
process wall time, 1.7 s of which is start-up, reads svd 1.76 to 1.79 s (1.020) and eigh 1.74 to 1.78 s (1.025). Every other row's first call and
wall time is within 1% of off or better (models: wall time 0.62 to 0.77 of off, first call 0.68 to 0.90).

The micro cases that gain (cholesky, solve, lu, spmm_csr, eigh) gain for the same reason as the models: PyTorch's own small kernels around the
library call no longer pull the matrix back.

### The models by leaf module (ms per forward, median of the rounds; each leaf synchronised before and after)

| case | module | off | torchk | native |
|---|---|---:|---:|---:|
| resnet50 | Conv2d (53 calls) | 24.80 | 8.94 | 3.68 |
| resnet50 | BatchNorm2d (53) | 25.32 | 4.02 | 2.87 |
| resnet50 | ReLU (49) | 53.99 | 2.33 | 1.50 |
| resnet50 | MaxPool2d | 11.04 | 0.06 | 0.04 |
| unet | GroupNorm (46) | 140.15 | 5.02 | 3.04 |
| unet | Conv2d (50) | 47.80 | 11.64 | 4.41 |
| unet | Linear (41) | 18.47 | 4.09 | 2.38 |
| unet | SiLU (36) | 15.40 | 1.85 | 1.12 |

GroupNorm, the brief's 107 of 265 ms, is 5.0 ms against 3.0 native.

### Matched profile (`nvidia/l4` on the L4), 5 alternating rounds (`ab-l4/table.md`)

| case | off | offb | torchk | native | torchk / off |
|---|---|---|---|---|---|
| resnet50 | 139 (137-139) | 139 (137-146) | 18.5 (18.3-18.6) | 10.7 (10.6-10.7) | 0.133 |
| unet | 299 (297-303) | 298 (294-301) | 29.7 (29.5-30.2) | 16.3 (16.1-16.4) | 0.099 |
| unet_f16 | 271 (269-273) | 269 (269-272) | 28.1 (27.7-28.4) | 16.3 (16.2-16.5) | 0.103 |

## 5. Error

The check pass of `ab.sh` (`ab1/check.txt`), one run each.

Output against native PyTorch on the same card (`cmp.py`: `norm_rel` is the norm of the difference over the norm of the reference; `wrong` counts
elements that are NaN or infinite on one side only):

| case | native vs off | native vs torchk | off vs torchk |
|---|---|---|---|
| resnet50 | norm_rel 3.196e-05, worst_abs 1.7e-06, wrong 0 | 3.198e-05, 1.8e-06, wrong 0 | 9.0e-06 |
| unet | 6.166e-04, worst_abs 8.9e-04, wrong 0 | 6.207e-04, 8.9e-04, wrong 0 | 5.2e-04 |
| unet_f16 | 1.199e-03, worst_abs 1.7e-03, wrong 0 | **0 of 4096 elements differ** | 1.2e-03 |
| the 14 micro cases | the same in both columns, each case (0 elements differing in 9; cholesky 2.0e-07, solve 4.9e-06, eigh 1.1e-07, qr 4.0e-07, conv3x3 2.2e-04) | | 0 elements differ in all 14 |

So the switch moves no model further from native, and the half-precision UNet becomes bit-identical to native. The f32 models' distance from
native is there with the switch off too (it is 0073's: the convolution algorithm cuDNN is asked for differs from the one PyTorch picks).

Launch by launch (`VGPU_HOST_GPU_VERIFY=1`: every launch runs on both sides and is compared; the switch's first part is off under verify by design,
so this checks the kernels, not the hand-over): resnet50 403 launches, 0 words different. unet 1999 launches, 4,711,908 of 70,128,311,579 words
different, max_abs 1.19e-06, max_rel 0.0253, 1 kernel outside the bound. unet_f16 2147 launches, 24,114 words different, max_abs 7.6e-06, max_rel
0.0075, 2 kernels outside. All 14 micro cases: 0 words different. The UNet differences are the card's own arithmetic against the simulator's for
the same kernel (turbo with a card is not bit-exact; the output-level table above is the end-to-end measure).

Library calls compared call by call (`VGPU_HOST_GPU_LIBS2_VERIFY=1`): `wrong=0` in every family and case; the conv family's worst_rel (0.31 in
resnet50, on elements near zero; mean relative difference 1.5e-04) is 0073's host-against-cuDNN difference, unchanged by this patch.

## 6. The parts of the switch, and other combinations

One timed run each (median call of 5, ms), a10g profile, `scripts/r28-torchk/post.sh` (`combos/decide.txt`). Single runs: read differences under
about 3% as nothing.

| variant | resnet50 | unet | unet_f16 |
|---|---:|---:|---:|
| off (`LIBS2=1 SETTLE2=1`) | 142.0 | 297.0 | 270.0 |
| torchk | 18.4 | 30.0 | 28.4 |
| torchk, `TORCHK_ENGAGE=0` | 138.9 | 296.9 | 270.8 |
| torchk, `TORCHK_SMALL=0` | 26.6 | 29.1 | 28.4 |
| torchk, `TORCHK_NO_RULE=0` | 19.5 | 29.3 | 28.5 |
| torchk with `SETTLE2=0` (the switch does nothing) | 138.4 | 300.2 | 272.9 |
| `VGPU_HOST_GPU_ALL=1` (no torchk) | 479.3 | 429.7 | 357.3 |
| `VGPU_HOST_GPU_ALL=1` with torchk | 18.4 | 29.9 | 28.1 |
| today's default (`LIBS2=0 SETTLE2=0`) | 547.4 | 636.1 | 559.6 |
| today's default with torchk (the switch does nothing) | 540.0 | 631.0 | 558.6 |

Part 1 (the admission) is nearly all of it; part 3 (small calls) is 8 ms of ResNet-50; part 4 (no rule) is about 1 ms of ResNet-50 (its one
Linear: 2.9 ms on the host by the rule's probe, 0.13 ms on the card).

## 7. Proofs

On the rig, build `xfin` = this branch (`scripts/r28-torchk/proofs.sh`; output `docs/torchk-r28-data/proofs/proofs.out`):

* Unit tests, `turbo.yml`'s list: 83 of 83 pass (82 before, plus `test_turbo_r28_torchk`).
* Stand-in-driver suites, all rc=0 and PASS: multi, stub, alt, vmm, warm_exit, r28_libs2, r28_settle, and this part's `run_host_gpu_r28_torchk_stub`.
* 140-file proof (simple mode and CPU-only turbo, no card seen) against W's base `wbase`: `files=140 different=0 empty_hash_files=0`, no non-zero
  exit. The same with `VGPU_HOST_GPU_TORCHK=1 VGPU_HOST_GPU_LIBS2=1 VGPU_HOST_GPU_SETTLE2=1` set for both builds: `files=140 different=0`.
* `turbo/tools/check.sh`: the layer reproduces the public tree (615 files checked), rc=0.
* Step 0, the branch point itself (`r28-settle` b4dcd702, build `torchk`) before any change: 82 of 82 unit tests, the seven suites rc=0, 140 files
  0 different against `wbase` (`proofs/x-step0-*.out`).

## 8. What is left, and what was not tested

**The remaining gap** (18.4 against 10.8, 29.6 against 16.4 ms) is cost per call, not a kernel in the wrong place: all launches and library calls
are on the card. A ResNet-50 convolution leaf is 0.17 ms a call against 0.07 native, a UNet convolution 0.23 against 0.09, and a launch on the card
0.115 ms total for 0.005 ms of kernel (66 launches: 7.6 ms total, 0.36 ms kernel, one logged forward). A profile of the torchk run
(`perf`, 200 forwards) shows no single hot spot in the runtime: Python and the shim / driver call path. That is the per-launch and per-call stack
cost other parts of this round work on (O, U); this patch does not touch it.

**Recommended default: off for now**, and on wherever `LIBS2` and `SETTLE2` are on (it needs both, and they are off by default; turning the three on
together is the setting to ship for PyTorch convolutional models). Reasons to wait before making the trio a default: see the untested list.

Not tested:

* Any program outside `decide.py`'s cases: no training step (backward convolutions, batch-norm training), no batch above 8, no model with weights
  near the card's memory, no multi-GPU run, no ergo / LLM row. An LLM row that uses only cuBLAS never starts the switch's first part, so it should
  be unchanged, but that was not measured.
* The one-time image load (about 27 ms, section 4) was measured in three micro cases only; a program with many kernel modules and few calls of
  each pays it per module.
* A program for which card-first admission loses after a library call started it (turbo/docs/card-all-r26.md lists the shapes: a host loop that reads
  results back between launches). The switch has no way back once engaged. The micro cases here that read results (`qr(...)[1].abs()`, fft) did not
  lose, but they are small.
* Only an L4 simulating an A10G or an L4. No older card (sm_75) under a newer profile, where images would need re-targeting and the launch side of
  this would not hold.
* The UNet's launch-level differences in section 5 were not broken down by kernel.
* Real model weights (random weights only, as parts Q and W used).
* cuDNN calls 0073 does not hand over (fused batch norm with activation, vectorized layouts) stay on the host and would pull their operands under
  card-first; the three models have none.
