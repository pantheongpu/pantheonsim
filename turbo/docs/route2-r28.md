# Round 28 part V: the router's measured shortfalls (patch 0078, `VGPU_HOST_GPU_ROUTE2`)

Turbo with a host GPU only. Patch 0067 (round 27 part J, `turbo/docs/route-r27.md`) chooses between today's rules (`default`), card-first (`card`,
what `VGPU_HOST_GPU_ALL=1` does) and the host alone (`cpu`) per program, by exploring inside a run and by whole-run trials in runs 2 and 3. Rounds
27 and 28 measured where that loses. This part fixes those cases behind one switch, `VGPU_HOST_GPU_ROUTE2=1` (off by default; with it off 0067
is unchanged, byte for byte in its table and in its choices).

Recommended default: **on, after the fold's own A/B** (section 14). Everything below was measured on one card (NVIDIA L4, g6.4xlarge, 16 vCPUs,
driver 580, CUDA 13.0, Ollama 0.21); the rows that came from other cards (RTX PRO 6000 sm_120, A10G) could not be run here and are listed in
section 13.

## 1. What was wrong, in one table

L4, medians of 5 alternating rounds (lowest to highest), pinned to vCPUs 0-15, one process at a time, every variant its own
`VGPU_HOST_GPU_ROUTE_DIR`. "0067" is the trained router with the switch off, "ROUTE2" the trained router with it on (same build, section 6 for
how each is trained). Whole-run wall seconds unless said.

| case | 0067 trained | ROUTE2 trained | best fixed setting | note |
|---|---|---|---|---|
| Ollama granite3.1-moe:1b, the dearest training run | 49.45 | 8.95 (the first run; later runs 8.33 to 8.37) | - | 0067's third run is a whole run on the host alone; ROUTE2 predicts it and never starts it |
| Ollama smollm2:latest, the dearest training run | 76.93 | 9.23 (the first run; later 8.51 to 8.55) | - | the same |
| Ollama smollm2:latest, trained | 9.948 (9.862-9.971) | 8.561 (8.526-8.585) | 8.546 all | 0067 settles on the dearer policy (idle time in its price); -13.9% |
| mini-B, one kernel refused (part M's case: `VGPU_HOST_GPU_TURBO_OFF=mufu`) | over 400 (timeout, its card trial) | 5.7 to 6.3 (five runs, the card never tried) | 5.5 default | single runs, not medians |
| mini-B-long (64 new tokens) | 11.29 (10.62-11.38), 5 shas | 9.647 (9.613-9.716), 1 sha | 9.488 all | switch in the middle of the decode; -14.6% |
| mini-h4096-long | 16.92 (16.87-17.01), 5 shas | 15.83 (15.66-15.85), 1 sha | 15.46 default | -6.4%; +2.4% over default explained in section 7 |
| mini-h2048-p256 (P2048) | 5.131 (5.101-5.153) | 5.006 (4.99-5.051) | 4.962 default | the card's start is in the price now; -2.4% |
| mini-h4096-p256 | 11.36 (11.35-11.43) | 10.9 (10.87-10.93) | 10.87 default | -4.1% |
| mini-h8192-p256 | 47.83 (47.62-47.92) | 45.25 (45.13-45.51) | 45.13 default | -5.4% |
| moe-cublas | 1.602 (1.595-1.652) | 1.429 (1.419-1.435) | 1.493 all | under 128 launches, never priced by 0067; -10.8% |
| swa-4096 | 0.334 (0.285-0.34) | 0.286 (0.285-0.288) | 0.283 default | -14.4% |
| lib-gemm_bf16_small (library calls only) | 0.476 (0.468-0.48) | 0.258 (0.257-0.259) | 0.478 default | ROUTE2 chooses the host; -45.8% |
| lib-gemm_bf16_32, median call (ms) | 0.205 (0.124-0.880) | 0.130 (0.128-0.134) | - | the warm race, now a recorded count |
| moe-cublas-32 (17.4 s of start, 0.14 to 0.26 s of launches), commit ca55cc6c | 17.88 (17.87-17.89) | 17.37 (17.35-17.39) | 17.39 all | the second choice rule (section 2); before it ROUTE2 was 17.89 |
| distinct output hashes in 5 trained runs: mini-A / h1024-decode / h4096-decode / the four long rows | 5 / 3 / 3 / 5, 4, 3, 5 | 1 / 1 / 1 / 1, 1, 1, 1 | - | every other row with a hash: 1 and 1 |
| worst rows of the 44, ROUTE2 against 0067 | - | +1.5% (lib-sgemm_512), +1.2% (mini-h2048-long), +1.1% (mini-B) | - | no row over 2% |

## 2. The design

One policy per run. With a record of the program in the route table, a run of ROUTE2 is on one policy from its first launch to its exit; which
one is planned before the first launch from the record (`r28route2::plan`, `turbo/files/include/vgpu/host_gpu_r28_route2.hpp`):

| plan | when | what the run does |
|---|---|---|
| `cold` | no record | today's default, then 0067's exploring after its gate (2000 units and 2 s), with the two limits of section 3 |
| `steady` | the first run explored and settled on a policy not yet priced | that policy from launch one (item 4: no switch in the middle of a long decode) |
| `trial` | a policy has no price yet (default first, then card, then cpu), or its one priced run lost | that policy, held to the best priced policy's profile (section 3) |
| `choice` | every policy is priced or ruled out | the cheapest by price, held to the default's profile if it is not the default |

The price of a policy is the whole run, not a mean per unit (item 3):

* A program that exits: the wall time from the process's start (`/proc/self/stat` field 22 against `CLOCK_BOOTTIME`) to the runtime's exit
  hook. The card's start (driver, context, module loads, first pushes) and what the hook can see of the exit are in it, so P2048 (the card
  cheaper per unit, 0.35 s dearer to set up) is priced as it runs. A program of library calls and no launches (the library proxies, under 128
  launches and never priced by 0067) is priced the same way. The smaller of a policy's first two runs is kept, then a running mean (weight
  0.5): one run on a cold compile cache does not decide.
* A program that never exits (a server: Ollama's runner is killed): the busy time at the last unit count both policies reached. Busy time is
  wall time less idle time, and idle is wall time during which the process used no CPU and was not waiting for the card (a sample of
  `CLOCK_PROCESS_CPUTIME_ID` at most every 10 ms). Unit counts are compared at checkpoints (64 units, then every factor of sqrt 2), and the
  record is written at each checkpoint, since the exit hook never runs. A server's idle time between requests no longer dilutes the price
  (smollm2:latest: 693 against 695 us per unit under 0067, a tie that kept the dearer policy).
* A policy replaces the last choice only when cheaper by 3% (`VGPU_HOST_GPU_ROUTE2_MARGIN`).
* A second rule for a program that is mostly its own start (section 7.4): a policy also replaces the choice when both are priced twice, its
  whole run is cheaper by more than the noise floor (0.5%), its units' busy time is lower by the margin, and the saving is over the margin
  times the choice's busy time.

* A run planned on the host alone (a chosen, steady or trial run of `cpu`) does not start the driver at load (section 12): the price of `cpu`
  is then what a chosen `cpu` costs. A run that leaves `cpu` (a trial that ends, a choice that falls behind the default) starts the driver at
  the first launch that needs it.

The record is a file of its own beside 0067's, `<dir>/<hex>.route2` (first line `pantheonsim-route2 1`; lines `R` the program, `P` a policy's
price and profile, `C` a library cell, `W` a library shape; numbers and hashes only, no path, no command line; a file with anything unexpected in
it is ignored whole and the run is a first run). 0067's `<hex>.route` is neither read nor written while the switch is on.

## 3. Exploration that cannot pay (item 1)

* **A trial is bounded by its running cost.** A trial run carries the reference policy's recorded profile (its busy time at each checkpoint).
  At a checkpoint the trial ends when it is behind the reference by more than 5% of the reference's whole run plus 20 ms
  (`VGPU_HOST_GPU_ROUTE2_TRIAL_SHARE`, `_TRIAL_FLOOR_S`) and its last interval ran more than 1.5 times slower (`_TRIAL_PACE`); between
  checkpoints, and before the first one, it ends when it is behind by 25% (`_TRIAL_HARD`), checked at every unit and at every library call, so
  a trial whose every launch moves the whole memory ends after a handful of launches. One-time loads on the card (driver start, module loads)
  are not counted as "behind". The run then finishes on the reference policy, and the policy is marked (`ended`): cpu is out after one ended
  trial, the card after two (its first may have paid a cold compile cache).
* **A cpu trial that is predicted to lose is never started.** A default run sums the CPU side's static prediction of each unit it runs
  (instruction count over the interpreter's rate, as the launch policy already computes); when the sum is over 3 times the run
  (`_TRIAL_RATIO`), the cpu trial is skipped. In a first run the same prediction skips 0067's cpu window, and ends one before a unit predicted
  to cost over 3 times the incumbent's price and more than the budget has left (part N: 31 units of a cpu window cost qwen3.5:4b half its
  decode rate).
* **A refused kernel rules the card out** (part M's case, added during the round). When turbo refuses a kernel for its code (class never, a
  class switched off, atomics), every launch of it under the card policy pulls the card's memory back for the simulator and the next launch
  pushes it again. The first such refusal, under any policy, marks the card out for the program in the record (`out=2`), ends a card trial or
  a card choice at that launch, and removes the card from a first run's windows. `VGPU_HOST_GPU_ROUTE2_RETRY=1` clears the marks for one run
  (once the kernel is admitted, e.g. by part M's 0069).
* **A learned choice is held to the default** (part N's rows, added during the round). A chosen policy other than the default runs under the
  same bound against the default's recorded profile: a run that falls behind goes back to the default and counts against the choice (cpu out
  after one such run, the card after two). A trained table can cost a bounded share of one run more than a first run, not a multiple.
* Whole-run trials obey the same bound: there is no unbounded run 2 or run 3 any more.
* **The card's one-time loads have a bound of their own** (part M's RTX PRO 6000 rows, added at the end of the round, section 11). Module
  loads and the driver's start are not "behind" (they are paid once and the driver's compile cache keeps them), but a trial whose one-time
  loads alone pass the reference's whole run, and 1 s, ends there (`VGPU_HOST_GPU_ROUTE2_TRIAL_ONETIME`, a share of the reference's run,
  default 1; 0 switches the bound off). It counts as an ended trial: the card has one more, which starts from what the driver cached.
* **The default's second run is never ended** (found with part P's MEMTRACK, section 10). When the default's one priced run lost, it is run
  once more; that run used to be a trial like any other. It is not bounded now: a whole run of the default has been paid before, and ending
  it left the default priced by a first run on cold caches alone.

## 4. Stable output (item 2)

0061's library paths decide three things by timing, and each decision changes which code computes a product (the card's cuBLAS, 0029's own
kernel, or the host), so the low bits differ from run to run:

1. the measured rule (`lib_choose` on the RateBook): which side a cell (path, rows class, log2 of the work) goes to, re-explored every so many
   calls;
2. the warm race: a new shape takes "the old way" (0029) while a thread loads the library's kernel for it, for as many calls as that takes;
3. the driver still starting: calls that arrive before the driver is up go to the host or the old way.

With the switch on each is decided once per program and kept in the record:

1. a cell is fixed after 16 calls the rule decided (`VGPU_HOST_GPU_ROUTE2_LIB_CALLS`): on the card when the card has a sample and is the faster
   by the rule's margin (or the host was never worth a probe); on the host only by calls the rule itself kept there. Calls made while the
   driver starts, and calls sent to the card that took the old way, count for nothing. Later runs start with the cells fixed (`C` lines);
2. the number of calls of each shape that took the old way in the run that first saw it is recorded (`W` lines), and later runs send exactly
   that many the old way whatever the warm thread's state (a call past the number goes to the library, which loads the kernel itself if the
   warm has not). The warm still runs beside the program: a fixed count of 1 was measured first and cost the prefill 11 to 19%
   (`VGPU_HOST_GPU_ROUTE2_WARM_CALLS=<n>` still selects a fixed count);
3. the number of calls that went around the starting driver is recorded (the `R` line's last field), and later runs send that many around it
   whatever the driver's state; a call past the number waits for the driver.

Part M's warm fix (one worker with a queue, `lib_warm_stop` at exit; r28-base f2484b44) is underneath and untouched: ROUTE2 adds no thread, no
wait on a warm and no spawn point.

The bimodal library rows of round 27 are the warm race, and they are bimodal with the router off too: `lib-gemm_bf16_32` makes 400 calls, 166
to 236 of them take the old way while the warm runs (0.87 ms against 0.12 ms on the library), and when they pass 200 the median call is an
old-way call. The whole run moves 8% (0.58 to 0.63 s). On the L4 `lib-gemm_bf16_256` is not bimodal (0.46 ms in 40 of 40 runs); the 0.55 / 11.4 ms
of round 27 was measured on another rig's timing and has the same mechanism (an old-way call of that shape costs 11 ms there).

Cold runs (no record) are as before the switch: timing decides, and the run records what it did. So a first run can still differ in its low
bits from the runs after it; from the second run on the library paths are the record's.

## 5. Long decodes (item 4)

With a record, the run is on its planned policy from launch one and does not switch (`host_gpu_route: ... windows=0 switches=0`). A first run
that explores records the policy it settled on (`steady`), and the next run starts on it.

## 6. How it was measured

* Rig: g6.4xlarge, NVIDIA L4 (sm_89), 16 vCPUs, driver 580, CUDA 13.0 toolkit, Ollama 0.21.0 (`OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`;
  the device line of every Ollama run is in its jsonl record). One process at a time, pinned to vCPUs 0-15.
* Build: a clean Release build of commit 8204027c for the final A/B (section 7), and of ca55cc6c for the delta of section 7.4 (the only change
  between them is the second choice rule and its unit test).
* Variants (`scripts/r28-route2/vars-final.sh`): `off` is 0067 as it is on its own trained table; `r2` is `VGPU_HOST_GPU_ROUTE2=1` on its own
  trained table; `r2_again` the same again (the A/A control); `r2_cold` ROUTE2 with no table (`VGPU_HOST_GPU_ROUTE_DIR=off`, every run a first
  run); `default` is `VGPU_HOST_GPU_ROUTE=0`; `all` is `VGPU_HOST_GPU_ALL=1`; `host` is turbo with no card.
* Training: before the timed pass every row is run six times with `off` and with `r2`, from empty tables (ROUTE2 needs up to six runs: a
  first run, a trial of each other policy, each loser once more; 0067 needs three). The training runs are kept
  (`docs/route2-r28-data/final/train/`), and their cost is part of the result (section 1's first rows).
* Timed pass: 5 alternating rounds, whole-run wall seconds, median (lowest to highest). `scripts/r28-route2/final.sh` runs it,
  `scripts/r28-route2/summ.py` makes the tables (`docs/route2-r28-data/final/tables.md`, `delta/tables.md`).
* "Best fixed (card present)" is the better of `default` and `all`: what a user who knew the answer would have set by hand.

## 7. The final table

44 rows: round 27's table (19), the long rows (4), the library proxies (18), Ollama (3). The full tables with every variant are in
`docs/route2-r28-data/final/tables.md`; below, the columns that decide "done".

### 7.1 Round 27's table

| row | 0067 trained | ROUTE2 trained | default | all | ROUTE2 / 0067 | ROUTE2 / best fixed | A/A | hashes 0067 / ROUTE2 |
|---|---|---|---|---|---|---|---|---|
| bench_fp4-gemm | 0.166 (0.166-0.17) | 0.166 (0.165-0.166) | 0.165 | 0.165 | +0.0% | +0.6% | +0.0% | - |
| bench_fp4-gemv | 0.473 (0.473-0.474) | 0.473 (0.472-0.474) | 0.551 | 0.551 | +0.0% | -14.2% | +0.0% | - |
| fp4x-16 | 0.56 (0.554-0.562) | 0.559 (0.554-0.609) | 0.56 | 0.557 | -0.2% | +0.4% | +0.0% | - |
| fp4x-4 | 0.452 (0.445-0.458) | 0.454 (0.444-0.464) | 0.446 | 0.45 | +0.4% | +1.8% | -0.2% | - |
| mini-A | 3.427 (3.425-3.464) | 3.368 (3.348-3.486) | 3.432 | 3.649 | -1.7% | -1.9% | -0.0% | 5 / 1 |
| mini-B | 4.848 (4.832-4.872) | 4.9 (4.872-4.954) | 5.519 | 4.854 | +1.1% | +0.9% | -0.3% | 1 / 1 |
| mini-h1024-decode | 3.158 (3.05-3.205) | 3.093 (3.063-3.107) | 3.168 | 3.801 | -2.1% | -2.4% | -0.1% | 3 / 1 |
| mini-h1024-p256 | 3.207 (3.194-3.222) | 3.233 (3.224-3.287) | 3.202 | 3.588 | +0.8% | +1.0% | -0.2% | 1 / 1 |
| mini-h2048-decode | 4.733 (4.723-4.74) | 4.776 (4.77-4.789) | 4.738 | 5.141 | +0.9% | +0.8% | +0.3% | 1 / 1 |
| mini-h2048-p256 | 5.131 (5.101-5.153) | 5.006 (4.99-5.051) | 4.962 | 5.133 | -2.4% | +0.9% | -0.5% | 1 / 1 |
| mini-h4096-decode | 10.48 (10.3-10.61) | 10.36 (10.33-10.38) | 10.28 | 10.48 | -1.2% | +0.7% | -0.0% | 3 / 1 |
| mini-h4096-p256 | 11.36 (11.35-11.43) | 10.9 (10.87-10.93) | 10.87 | 11.37 | -4.1% | +0.2% | +0.1% | 1 / 1 |
| mini-h8192-decode | 43.53 (43.33-43.8) | 43.87 (43.75-44.08) | 43.77 | 43.62 | +0.8% | +0.6% | -0.0% | 1 / 1 |
| mini-h8192-p256 | 47.83 (47.62-47.92) | 45.25 (45.13-45.51) | 45.13 | 47.83 | -5.4% | +0.3% | -0.2% | 1 / 1 |
| mini-larger | 9.808 (9.76-10.19) | 9.74 (9.709-9.746) | 9.678 | 9.799 | -0.7% | +0.6% | -0.1% | 1 / 1 |
| moe-cublas-grouped | 1.601 (1.598-1.609) | 1.51 (1.49-1.515) | 1.597 | 1.496 | -5.7% | +0.9% | +0.0% | - |
| moe-cublas | 1.602 (1.595-1.652) | 1.429 (1.419-1.435) | 1.509 | 1.493 | -10.8% | -4.3% | +0.1% | - |
| swa-32768 | 0.88 (0.877-0.884) | 0.882 (0.876-0.934) | 0.879 | 0.879 | +0.2% | +0.3% | -0.2% | - |
| swa-4096 | 0.334 (0.285-0.34) | 0.286 (0.285-0.288) | 0.283 | 0.285 | -14.4% | +1.1% | -0.3% | - |

(`mini-h2048-p256` is round 27's P2048 row.) Every row is within 2% of the best fixed setting and none is slower than 0067 by more
than 1.1%. One run of the 665 failed: `bench_fp4-gemm`, the `all` variant, round 0, exit status 1 (not a ROUTE2 run; six repeats of the same
command passed; not explained).

### 7.2 Long decodes

| row | 0067 trained | ROUTE2 trained | ROUTE2 cold | default | all | ROUTE2 / 0067 | ROUTE2 / best fixed | A/A | hashes 0067 / ROUTE2 |
|---|---|---|---|---|---|---|---|---|---|
| mini-B-long | 11.29 (10.62-11.38) | 9.647 (9.613-9.716) | 11.48 | 10.93 | 9.488 | -14.6% | +1.7% | +0.2% | 5 / 1 |
| mini-h1024-long | 6.691 (6.619-6.843) | 6.386 (6.318-6.508) | 6.714 | 6.376 | 9.039 | -4.6% | +0.2% | +1.5% | 4 / 1 |
| mini-h2048-long | 8.984 (8.932-9.002) | 9.089 (8.983-9.187) | 9.143 | 8.878 | 10.9 | +1.2% | +2.4% | -0.4% | 3 / 1 |
| mini-h4096-long | 16.92 (16.87-17.01) | 15.83 (15.66-15.85) | 15.73 | 15.46 | 16.71 | -6.4% | +2.4% | -0.4% | 5 / 1 |

The 2.4% over `default` on the two larger rows is the price of the stable output and is the one known cost of this patch: with its cells fixed
on the card, ROUTE2 no longer takes the measured rule's call-by-call host choices (h4096-long: 14,495 library calls on the card and 4 on the
host, against 13,848 and 836 under `default`, whose hashes then differ from run to run). A follow-up could freeze the rule's estimates and keep
its per-call push term (the choice would then depend on where the operands are, which is the same in every run, not on timing); not done here.
A cold run of mini-B-long (11.48) is slower than `default` (10.93): a first run explores, as 0067's first run does (11.29 trained, since 0067
explores in every run).

### 7.3 Library proxies and Ollama

Whole-run wall seconds; the full table is in `final/tables.md`.

| row | 0067 trained | ROUTE2 trained | default | all | host | ROUTE2 / 0067 | ROUTE2 / best fixed |
|---|---|---|---|---|---|---|---|
| lib-batched_bf16 | 0.647 | 0.644 | 0.644 | 0.645 | 1.382 | -0.5% | +0.0% |
| lib-gemm_bf16_256 | 0.789 | 0.77 | 0.778 | 0.794 | 14.83 | -2.4% | -1.0% |
| lib-gemm_bf16_32 | 0.606 (0.575-0.655) | 0.582 (0.581-0.586) | 0.605 | 0.616 | 2.169 | -4.0% | -3.8% |
| lib-gemm_bf16_small | 0.476 | 0.258 | 0.478 | 0.475 | 0.182 | -45.8% | -45.7% |
| lib-gemm_f16_32 | 0.778 (0.718-0.781) | 0.726 (0.719-0.727) | 0.733 | 0.736 | 2.397 | -6.7% | -1.0% |
| lib-gemv_bf16 | 0.291 | 0.293 | 0.292 | 0.291 | 0.151 | +0.7% | +0.7% |
| lib-grouped_bf16 | 0.598 | 0.6 | 0.608 | 0.616 | 1.715 | +0.3% | -1.3% |
| lib-lt_bias_bf16 | 0.605 | 0.601 | 0.604 | 0.6 | 2.434 | -0.7% | +0.2% |
| lib-lt_gelu_f16 | 0.746 | 0.748 | 0.749 | 0.75 | 4.475 | +0.3% | -0.1% |
| lib-sbatched_bf16 | 0.527 | 0.523 | 0.522 | 0.524 | 1.381 | -0.8% | +0.2% |
| lib-sgemm_512 | 0.462 | 0.469 | 0.461 | 0.46 | 0.582 | +1.5% | +2.0% |
| moe-cublas-32 (before 7.4) | 17.88 | 17.89 | 17.89 | 17.38 | 17.48 | +0.0% | +2.9% |
| torch-bmm_bf16 | 1.977 | 1.976 | 1.973 | 1.886 | 2.084 | -0.1% | +4.8% |
| torch-linear_bf16_1 | 1.651 | 1.649 | 1.654 | 1.788 | 1.635 | -0.1% | -0.3% |
| torch-linear_bf16_32 | 2.081 | 2.082 | 2.086 | 1.989 | 2.66 | +0.0% | +4.7% |
| torch-linear_bias_bf16_32 | 2.119 | 2.117 | 2.113 | 2.012 | 2.798 | -0.1% | +5.2% |
| torch-mm_f32 | 1.882 | 1.864 | 1.873 | 1.77 | 1.769 | -1.0% | +5.3% |
| torch-mm_tf32 | 1.872 | 1.861 | 1.87 | 1.765 | 1.773 | -0.6% | +5.4% |
| Ollama granite3.1-moe:1b | 8.334 (8.322-8.363) | 8.342 (8.326-8.381) | 10.08 | 8.325 | 49.26 | +0.1% | +0.2% |
| Ollama smollm2:135m | 6.286 (6.264-6.313) | 6.298 (6.279-6.311) | 7.553 | 6.26 | 8.488 | +0.2% | +0.6% |
| Ollama smollm2:latest | 9.948 (9.862-9.971) | 8.561 (8.526-8.585) | 9.871 | 8.546 | 76.83 | -13.9% | +0.2% |

Rows over 2% from the best fixed setting, explained:

* The five `torch-*` rows where `all` is 4.7 to 5.4% faster. These rows have two levels that are not a policy's: in a run where the first
  three library calls arrive while the driver is still starting they go the old way (`start_old=3`, first call 10 ms, 374 ms in the calls,
  2.08 s), and in a run where the driver is up first none does (`start_old=0`, first call 69 ms, 228 ms in the calls, 1.99 s). `all` is always
  on the second level (its one launch goes to the card and the driver is up before the calls). Without ROUTE2 timing decides in every run.
  ROUTE2 records the count of the run that first saw the program and repeats it under every policy (section 4, point 3), so its trials tie
  and it stays on the level its first run happened to have: 3 in the final pass (2.082 s), 0 in the delta pass of 7.4 from fresh tables
  (1.985 s, level with `all` at 2.002 and 4.5% under `default` at 2.079; 0067 trained was on the same level in that pass by its own timing).
  Not fixed: the count is replayed, not priced (limits, section 13).
* `moe-cublas-32`: fixed in 7.4.
* The two long rows of 7.2.

Ollama's three models are each within 0.6% of the best fixed setting. smollm2:135m is run with `GGML_CUDA_DISABLE_FUSION=1` as in round 27.

### 7.4 moe-cublas-32 and the second choice rule (commit ca55cc6c)

`moe_ergo hidden=4096 tokens=32 impl=cublas` is 17.4 s of its own start and 0.14 to 0.26 s of launches. Its record after training priced
default 17.487 s, card 17.238 s, cpu 17.428 s: the card saves 1.4% of the whole run, inside the 3% margin, so the choice stayed `default`
although the card halves the part the policies can change. The rule added: when both policies are priced twice, the wall saving is over the
noise floor (0.5%), the units' busy time is lower by the margin, and the saving is over the margin times the choice's busy time, the cheaper
policy replaces the choice. Re-measured on a build of ca55cc6c from empty tables, with five rows it must not move:

| row | 0067 trained | ROUTE2 trained | ROUTE2 again | default | all | ROUTE2 / 0067 | ROUTE2 / best fixed |
|---|---|---|---|---|---|---|---|
| moe-cublas-32 | 17.88 (17.87-17.89) | 17.37 (17.35-17.39) | 17.36 (17.35-17.37) | 17.91 (17.88-17.92) | 17.39 (17.36-17.42) | -2.9% | -0.1% |
| moe-cublas-32, kernel loop (s) | 0.2564 (0.2559-0.2589) | 0.1432 (0.1428-0.1438) | 0.1434 (0.1431-0.1442) | 0.2568 | 0.1433 | -44.1% | -0.1% |
| lib-gemm_bf16_small | 0.474 (0.468-0.48) | 0.258 (0.257-0.258) | 0.257 (0.257-0.26) | 0.473 | 0.474 | -45.6% | -45.5% |
| mini-B | 4.844 (4.817-4.855) | 4.869 (4.857-4.892) | 4.872 (4.856-4.928) | 5.513 | 4.846 | +0.5% | +0.5% |
| mini-h2048-decode | 4.735 (4.728-4.751) | 4.751 (4.733-4.754) | 4.75 (4.746-4.769) | 4.722 | 5.162 | +0.3% | +0.6% |
| mini-h2048-p256 | 5.136 (5.131-5.184) | 4.985 (4.963-5.266) | 4.978 (4.973-5) | 4.959 | 5.132 | -2.9% | +0.5% |
| torch-linear_bf16_32 | 1.985 (1.975-1.993) | 1.985 (1.971-2.034) | 1.98 (1.974-1.996) | 2.079 | 2.002 | +0.0% | -0.8% |

Part M's request (a) for this row, "a learned default for a program with no card launches and no card library calls must not start the card":
not implemented as a separate rule. On the L4 the row does launch on the card under every policy that has it, and the choice is now the card
policy; a record whose default run used the card for nothing would price `cpu` cheaper by the card's start and choose it through the ordinary
price. That path is covered by the unit tests on synthetic records, not by a measured row.

### 7.5 Stable output: 5 of 5

Trained ROUTE2, five runs each, separate from the table above (`final/sha/`): mini-B one hash in 5 (4.873 s; 0067 trained 4.848, +0.5%),
mini-h2048-decode one hash in 5 (4.755 s; default 4.712, +0.9%). In the table every ROUTE2 row that prints a hash has one hash in its five
runs; 0067 has 3 to 5 on mini-A, h1024-decode, h4096-decode and the four long rows. In step 0, before any change, `default` gave 4 hashes in 5
on mini-B and 2 on h2048-decode, and the warm path 3 on h2048-decode. Cold runs are not stable and are not meant to be (section 4).

### 7.6 The final head (acf8fb17): the six control rows again

The last A/B of this part. The six rows of 7.4 on a build of the branch head acf8fb17 (its `turbo/` checked identical to the commit's, file by
file), each variant on its own table trained from empty, 5 alternating rounds, whole-run wall seconds, median (range); `off` is 0067 trained
(`VGPU_HOST_GPU_ROUTE2` unset), `r2` ROUTE2 trained, `r2_again` the same variant a second time (the A/A control). Data `delta2/`
(`tables.md`, `rows/`, `train/`), `scripts/r28-route2/delta.sh`. L4, g6.4xlarge.

| row | 0067 trained | ROUTE2 trained | ROUTE2 again | default | all | ROUTE2 / 0067 | ROUTE2 / best fixed | A/A | hashes 0067 / ROUTE2 |
|---|---|---|---|---|---|---|---|---|---|
| moe-cublas-32 | 17.9 (17.89-17.91) | 17.38 (17.36-17.41) | 17.38 (17.36-17.41) | 17.91 | 17.37 | -2.9% | +0.0% | +0.0% | - |
| moe-cublas-32, kernel loop (s) | 0.2581 (0.2563-0.259) | 0.1438 (0.1434-0.1442) | 0.1438 (0.1435-0.1443) | 0.2578 | 0.1438 | -44.3% | +0.0% | +0.0% | - |
| lib-gemm_bf16_small | 0.477 (0.471-0.48) | 0.183 (0.182-0.184) | 0.182 (0.182-0.183) | 0.471 | 0.475 | -61.6% | -61.1% | -0.5% | - |
| mini-B | 4.855 (4.816-4.918) | 4.876 (4.854-4.896) | 4.887 (4.855-4.943) | 5.525 | 4.854 | +0.4% | +0.5% | +0.2% | 1 / 1 |
| mini-h2048-decode | 4.729 (4.707-4.744) | 4.735 (4.731-4.812) | 4.743 (4.733-4.75) | 4.723 | 5.155 | +0.1% | +0.3% | +0.2% | 1 / 1 |
| mini-h2048-p256 | 5.155 (5.123-5.161) | 4.992 (4.976-5.008) | 4.996 (4.982-5.002) | 4.967 | 5.117 | -3.2% | +0.5% | +0.1% | 1 / 1 |
| torch-linear_bf16_32 | 1.983 (1.972-1.987) | 1.988 (1.97-1.994) | 1.982 (1.963-1.986) | 2.083 | 1.995 | +0.3% | -0.4% | -0.3% | - |

No failed run. Against ca55cc6c's pass (7.4) every row is within 0.5% or faster, and one row moved: `lib-gemm_bf16_small` went from 0.258 s
to 0.183 s, 0.075 s or 29% of the row. ROUTE2 chose `cpu` in both passes and both print `started=0`; the change between the two builds
that touches such a run is acf8fb17's: a run planned on `cpu` no longer opens the driver from the prestart thread at load (section 12). It is now 61% under the best fixed setting with a card present.
No row is slower than 0067 by more than 0.4%, none further than 0.5%
from the best fixed setting, and the A/A spread is 0.5% or less.

## 8. Verify error on the timed workloads

Logits of the last step against the host alone (turbo with no card), `scripts/r28-route2/verify.sh`, data `final/verify/error.txt`. "route" is
a first ROUTE2 run, "warm" a trained one (its policy in brackets), "all" is `VGPU_HOST_GPU_ALL=1`.

| workload | route: words different, worst error / scale | warm | all | token ids |
|---|---|---|---|---|
| mini-A | 1,699 of 2,048, 1.2e-3 | (cpu) bit-identical | 1,566, 1.1e-3 | same |
| mini-B | 1,718 of 2,048, 1.3e-3 | (card) 1,723, 1.3e-3 | 1,723, 1.3e-3 | same |
| h1024 | 2,722 of 4,096, 6.5e-3 | 2,697, 6.5e-3 | 2,768, 6.5e-3 | same |
| h2048 | 3,013 of 4,096, 6.9e-3 | 3,003, 5.8e-3 | 3,133, 6.9e-3 | same |
| h4096 | 3,326 of 4,096, 9.4e-3 | 3,344, 9.4e-3 | 3,443, 1.0e-2 | same |
| h8192 | other ids from step 9 | other ids from step 12 | other ids from step 7 | differ |

No NaN anywhere. The file's "off" lines (bit-identical to the host) compare 0067's third run, which is its cpu trial and is the host by
construction; they say nothing about 0067's settled state.

h8192 is a tie flip, not a wrong product, and it is not ROUTE2's: `VGPU_HOST_GPU_ALL=1` and `VGPU_HOST_GPU_ROUTE=0` show it with the switch
off. The model has random weights; at the step where the ids part, the host's three largest logits are 6.2812, 6.2188, 6.2188 (a gap of 1.0%
of the scale) and the card's worst error up to that step is 5.6% of the scale under `all` (1.8e-2 under `default` one step later, ids still
the same). After the first other id the two runs decode different texts and the last step's logits are unrelated (the 1.4 in the table). Part
P's report of other ids on h2048 (A10G) was not reproduced on the L4: 20 `default` and cold runs and `all` gave the host's ids, error 6.9e-3.
The library rows and Ollama have no logits to compare. Ollama's text: for each model the five ROUTE2 runs, and `r2_again`, `r2_cold`, 0067 trained
and `all`, printed one text; the host alone printed another on granite3.1-moe:1b (two of them) and smollm2:latest, and `default` a second one
in one run of granite3.1-moe:1b.

## 9. Proofs

On the clean build of 8204027c, and again on ca55cc6c (`final/checks/`, `delta/checks/`):

* Simple and exact mode keep their bits: the 140-file proof, this build against the round's base and against the pre-round build:
  `files=140 different=0 empty_hash_files=0 rc_nonzero_fin=0` both times.
* Unit tests: 11 of 11 and 81 of 81 pass. `test_turbo_route2_r28` (22 tests, in `.github/workflows/turbo.yml`) has one or more tests per fix
  on synthetic streams: the plan from a record, the trial bound at and between checkpoints, the skipped cpu trial, the refused kernel, the
  learned choice held to the default, the price of a program that never exits with idle time removed, the price of a program of library calls
  only, both choice rules, the fixed cells (host only by the rule's own calls), the recorded old-way and start counts, the table's format and a
  corrupt table.
* Stand-in driver: `run_host_gpu_stub.sh` passes with step 78 (a first run leaves a `.route2` record and no `.route`; run 2 is the card's
  trial and loads a module; run 3 is cpu's and loads none; a trial against a record edited to cost nothing ends and is recorded; a corrupt file
  is ignored; without the switch nothing is printed; the output is the mode-off output every time). `run_host_gpu_multi_stub.sh` passes. Part
  M's `run_host_gpu_warm_exit_stub.sh` passes with the switch off and with `VGPU_HOST_GPU_ROUTE2=1` (25 exits with warms running or queued,
  status 0).
* `turbo/tools/check.sh`: "turbo layer reproduces public resolved (615 files checked)".

On the branch head acf8fb17 (incremental build of the same tree, its `turbo/` identical to the commit's; `delta2/checks/`), all of it again:

* 140-file proof against the round's base and against the pre-round build: `files=140 different=0 empty_hash_files=0 rc_nonzero_fin=0`
  both times.
* Unit tests: 11 of 11 and 81 of 81 pass; `test_turbo_route2_r28` now has 24 tests, two of them for acf8fb17
  (`a_card_trial_whose_module_loads_alone_pass_the_reference_run_ends_there`, and the no-prestart rule for runs planned on `cpu` inside the
  plan test: a chosen, steady or trial `cpu` skips the prestart, a first run and every other policy do not).
* Stand-in driver: `run_host_gpu_stub.sh` (with step 78), `run_host_gpu_multi_stub.sh`, and `run_host_gpu_warm_exit_stub.sh` with the switch
  off and with `VGPU_HOST_GPU_ROUTE2=1` all pass (status 0).
* `turbo/tools/check.sh`: "turbo layer reproduces public resolved (615 files checked)".

Are acf8fb17's two changes proven? Neither changes a bit of simple or exact mode (the 140 files) and neither breaks a stand-in step. The
no-prestart rule is shown on real runs: the strace of section 12 (no `/dev/nvidia*`, no driver library) and the measured 0.075 s on
`lib-gemm_bf16_small` (7.6); it has no stand-in driver step of its own. The one-time-load bound is proven only by its unit test: no row on the
L4 comes near it (section 11), so it has not ended a real trial; that needs the big card.

## 10. Together with part P's MEMTRACK (patch 0072)

Asked by main: a scratch build of this branch merged with origin/r28-memtrack (0078's include line moved below 0072's, nothing else), the h2048,
h4096 and mini-B rows, each variant on its own table trained from empty (5 runs), 5 alternating rounds, whole-run wall seconds
(`scripts/r28-route2/memtrack.sh`, `summ-memtrack.py`; data `memtrack/` and `memtrack2/`). `r2` is ROUTE2 alone, `r2mt` adds
`VGPU_HOST_GPU_MEMTRACK=1` (exact reads only: this rig has `vm.unprivileged_userfaultfd=0`), `r2mtu` adds `VGPU_HOST_GPU_MEMTRACK_USER=1`
(the lazy part).

First pass (commit ca55cc6c's code): four rows within 0.5% or faster, and one over the 2% asked about:

| row | r2 | r2mt | r2mtu | r2mt / r2 | r2mtu / r2 | A/A |
|---|---|---|---|---|---|---|
| mini-B | 4.879 (4.861-4.971) | 4.737 (4.712-4.791) | 4.727 (4.706-4.76) | -2.9% | -3.1% | +0.2% |
| mini-h2048-decode | 4.748 (4.739-4.772) | 4.773 (4.757-4.783) | 4.761 (4.738-4.776) | +0.5% | +0.3% | +0.1% |
| mini-h2048-p256 | 4.983 (4.98-5.003) | 5.088 (5.081-5.103) | 5.031 (5.03-5.081) | **+2.1%** | +1.0% | +0.3% |
| mini-h4096-decode | 10.32 (10.31-10.37) | 10.35 (10.31-10.37) | 10.33 (10.31-10.34) | +0.2% | +0.0% | -0.1% |
| mini-h4096-p256 | 10.89 (10.87-10.9) | 10.89 (10.88-10.91) | 10.59 (10.58-10.7) | +0.0% | -2.8% | -0.1% |

The +2.1% was ROUTE2's, not MEMTRACK's: with fixed settings MEMTRACK costs nothing on that row (`default` 4.961 against 4.967 with it, `all`
5.137 against 5.092). With MEMTRACK the first run was priced at 5.00 s, the card's trial at 4.59 s; the default's second run was then a trial
against the card's profile, was 0.25 s behind it at unit 1448 and was ended there, although the default finishes ahead (4.50 s by the same
clock). The default stayed "lost" and the program stayed on the card. Fix: the default's second run is not ended (section 3; unit test
`a_second_run_of_the_default_is_not_ended_by_the_bound`). Second pass, with the fix:

| row | r2 | r2mt | r2mtu | r2mt / r2 | r2mtu / r2 | A/A | hashes r2 / r2_again / r2mt / r2mtu |
|---|---|---|---|---|---|---|---|
| mini-B | 4.872 (4.858-4.902) | 4.729 (4.679-4.74) | 4.734 (4.707-4.742) | -2.9% | -2.8% | +0.5% | 1 / 1 / 1 / 1 |
| mini-h2048-decode | 4.732 (4.729-4.75) | 4.741 (4.724-4.755) | 4.562 (4.557-5.08) | +0.2% | -3.6% | +0.1% | 1 / 1 / 1 / 2 |
| mini-h2048-p256 | 4.993 (4.978-5.002) | 4.992 (4.966-5.012) | 5.049 (5.007-5.075) | -0.0% | +1.1% | -0.1% | 1 / 1 / 1 / 1 |
| mini-h4096-decode | 10.34 (10.31-10.38) | 10.33 (10.3-10.33) | 10.34 (10.3-10.35) | -0.1% | +0.0% | -0.3% | 1 / 1 / 1 / 1 |
| mini-h4096-p256 | 10.87 (10.85-10.98) | 10.88 (10.85-10.89) | 10.61 (10.57-10.7) | +0.2% | -2.3% | +0.2% | 1 / 2 / 2 / 1 |

Whole-run stays within 2% of ROUTE2 alone on every row, with exact reads and with the lazy part (-3.6% to +1.1%). MEMTRACK changes which
policy is cheapest (mini-B and, with the lazy part, the p256 rows go to the card), and ROUTE2 follows it. Two things seen in this pass that are
not MEMTRACK's: on h2048-decode with the lazy part the choice moved from `default` to `cpu` between the second and third timed round (a second
hash, 4.73 to 4.56 s); and on h4096-p256 two of the fifteen runs without the lazy part (one of ROUTE2 alone) had a second hash with the policy
and the table unchanged (the library calls split 692 card / 6 host by the rule against 680 / 22): a cell that gets fewer than 16 rule-decided
calls in a run is still decided by timing (limits, section 13).

## 11. The big card (part M's rows, RTX PRO 6000, sm_120) and the one-time loads

Part M ran this branch (ca55cc6c) on an RTX PRO 6000; the numbers in this section are part M's, not measured here (data: origin/r28-bigcard,
`docs/bigcard-r28-data/route2/`).

| row (sm_120 profile, empty route dir, runs in a row) | run 1 | run 2 | runs 3-4 | 0067's trial on the same row |
|---|---|---|---|---|
| bw-h1024 decode | default 3.00 s | card trial 17.8 s (ended at unit 85 after 84 card launches; 14.16 s of module loads; record: card ended=1, out=2) | cpu 2.92 / 2.87 s (47.6 / 48.7 tok/s; default 43.8) | 188 s |
| bw-h2048 decode | 4.34 s | 19.2 s (ended at unit 85, 14.18 s of module loads) | 4.21 / 4.11 s | 652 s |

| row (h100 profile, kernel loop s, medians of 5) | default | all | 0067 warm | ROUTE2 cold | ROUTE2 warm |
|---|---|---|---|---|---|
| moe-cublas | 0.112 | 0.0486 | 0.0676 | 0.0688 | 0.0668 (chose cpu; card not started, library not loaded) |
| moe-cublas-32 | 0.154 | 0.0662 | 0.155 | 0.155 | 0.0662 (chose card: the second choice rule) |

| row (sm_120 profile, decode tok/s and wall s) | default | host with no card | 0067 warm | ROUTE2 warm |
|---|---|---|---|---|
| mini-A | 29.1 / 3.17 | 33.7 / 2.87 | 28.8 / 3.13 | 28.6 / 3.12 (chose cpu) |
| bw-h1024 decode | 46.7 / 2.96 | 50.8 / 2.74 | 47.8 / 2.88 | 47.9 / 2.88 (chose cpu) |

| Ollama llama3.1:8b (h100 profile, 5 rounds after 3 training runs) | load s | prefill tok/s | decode tok/s |
|---|---|---|---|
| default | 10.5 | 50.7 (50.3-50.8) | 36.8 |
| all | 4.88 | 88.1 (87.0-88.9) | 36.9 |
| 0067 warm | 10.5 | 50.6 (50.4-50.9) | 37.0 |
| ROUTE2 warm | 4.90 | 89.4 (87.6-89.6) | 37.0 |

Part M's summary of these rows (its doc, section 8):

* The refused-kernel storm on an empty table is cut from 188 s and 652 s to 17.8 s and 19.2 s; 14.2 s of each trial is the card's one-time
  module loads (`onetime_s`); the card is then ruled out (`out=2`) and runs 3-4 are on `cpu`.
* `moe-cublas-32` picks the card and equals `all` (0.0662 s kernel loop, 22 of 22 launches on the card), where 0067 stayed at 0.155.
* Plain `moe-cublas` picks `cpu` (card not started, cuBLAS not loaded, 0.0668 s); the record prices the card dearer by whole run (1.429
  against 1.292 s), so it does not take `all`'s 0.0486.
* llama3.1:8b: ROUTE2 warm equals `all` in 5 of 5 timed rounds (load 4.89-4.90 s, prefill 87.6-89.6 tok/s) against `default`'s 10.5 s and
  50.7 tok/s; 0067 had missed it. The server prints no route summary, so the policy is inferred from the numbers.
* The small rows (mini-A, bw-h1024 decode) choose `cpu` with `started=0` but trail turbo with no card by 0.15-0.25 s; part M did not measure
  the cause (on the L4, section 12 finds 0.10 s of it, fixed in acf8fb17, and leaves 0.06 s unlocated).
* Training: with only 3 training runs the first one or two timed rounds were still trials (moe-cublas 0.230 s, mini-A 24.7 tok/s), and the
  medians include them.

What they show. The refused-kernel storm is gone (188 and 652 s to 17.8 and 19.2 s), but the card's trial still cost five times the program,
all of it module loads on a cold compile cache, which the bound did not count. Added for it: the bound on one-time loads of section 3. By M's
numbers the trial of bw-h1024 would end once its loads pass 3.0 s (an estimate, not a measurement: about 6 to 7 s for that run instead of
17.8 s); the unit test `a_card_trial_whose_module_loads_alone_pass_the_reference_run_ends_there` is these numbers on a synthetic stream. It
could not be measured on the L4: there a card trial on an empty driver cache (`CUDA_CACHE_PATH` to a new directory) has 0.23 to 0.29 s of
one-time loads against 0.15 s on a warm one (h1024 decode, `coldtrial/result.txt`), far under the bound, with and without part S's
`VGPU_HOST_GPU_COLD=1` (scratch merge with origin/r28-cold: 0.283 s either way, the trial's whole run 4.16 against 4.16 s). So whether a trial
with COLD=1 is inside the bound on the big card is not answered here; with the bound it no longer has to be, the trial ends at the
reference's run either way. Not done: not starting a trial that the record or the modules' sizes predict to be over the bound (nothing in the
record predicts a cold compile cache).

## 12. A chosen `cpu` against a host with no card

Part M's last table: where ROUTE2 chooses `cpu` it is 0.15 to 0.25 s behind turbo with no card at all. On the L4 the same row (mini-A) shows
the same gap in the final table (3.368 against 3.133 s) and where part of it is. 5 alternating rounds, whole-run wall seconds, decode tok/s
(`perfA/ab2.jsonl`):

| mini-A on the L4 | wall s | decode tok/s |
|---|---|---|
| default (`VGPU_HOST_GPU_ROUTE=0`) | 3.438 (3.422-3.451) | 20.8 |
| cpu policy by hand (`VGPU_HOST_GPU_ROUTE=cpu`) | 3.304 (3.294-3.325) | 22.3 |
| the same with `VGPU_HOST_GPU_PRESTART=0` | 3.206 (3.192-3.231) | 22.2 |
| ROUTE2 trained (chose cpu), commit acf8fb17 | 3.244 (3.223-3.257) | 21.9 |
| turbo with no card | 3.148 (3.122-3.159) | 23.8 |

* 0.10 s of the gap was the driver's start thread. Under the cpu policy `host_gpu_start` prints `started=0` and `host_gpu_fit` `card_sm=0`, but
  the thread that `Runtime::prestart` starts at load had still opened the driver's library and run `cuInit` (an strace of the run: the real
  `libcuda.so.1` opened from `begin_start`, `/dev/nvidiactl` and `/dev/nvidia0` a dozen times each, `/dev/nvidia-uvm`, about 320 ioctls), on
  CPUs the program was using, and the process then closed a driver it never used. Fixed in this patch for runs planned on `cpu` (one line in
  `Runtime::prestart` beside the history's own "not needed yet" rule; with it an strace of a trained run opens no `/dev/nvidia*` and no driver
  library). This is not part O's no-prestart: it applies only when the record plans the run on the host alone.
* 0.04 s is between ROUTE2's chosen cpu and the cpu policy by hand without the prestart: the record's read and its saves at checkpoints, and
  the meter (not separated further).
* 0.06 s (and 1.6 tok/s of decode) remains between the cpu policy and no card at all, with nothing of the driver loaded. Not located: the
  layer's own work per launch (20,929 launches: 3 us each would be all of it) is the candidate; no profile was taken that shows it. Open.

## 13. Limits and what was not tested

* One card. The L4 is sm_89. Not run: the sm_120 rows (part N's gemma4:e4b and qwen3.5:4b, part M's RTX PRO 6000 rows), the A10G rows (part
  U's first-run rows, smollm2:135m's cold-router decode, part P's h2048 ids), part M's "a cold run never starts the card" timing. The rules
  that answer them (trial bound, predicted cpu trial, refused kernel, learned choice held to the default) are measured here only on the L4's
  own cases and on synthetic streams.
* Part O's no-prestart (0071) and part M's 0069 were not built together with this patch. ROUTE2 does not start or stop the driver itself.
* The count of calls that go around the starting driver is replayed from the first run, not priced: a program whose first run had the dearer
  count keeps it (the torch rows of 7.3, 4.7 to 5.4%). Waiting for the driver instead was measured during the round and cost mini-B's and
  h2048's prefill 11 to 19%, so "always 0" is not the answer; pricing the two counts as the policies are priced would be.
* The price ends at the runtime's exit hook; what the process does after it is not in it.
* Fixed card cells cost 2.4% on the two larger long rows (7.2).
* Cold runs are timing-dependent as before; the 5-of-5 result is for runs with a record.
* The output is not stable in every run with a record. In the final table every row had one hash in five runs; in the later MEMTRACK passes
  (section 10) 2 of 30 ROUTE2 runs of h4096-p256 without the lazy part had a second hash: a library cell with fewer than 16 rule-decided calls
  in a run is not fixed and its calls are still split by timing. And a choice can move between runs while prices are still being averaged
  (h2048-decode in section 10), which changes the hash once.
* The bound on one-time loads (section 11) has only its unit test: the L4 has no case over it. The no-prestart rule for runs planned on `cpu`
  (section 12) has a unit test of the rule and the strace of a real run, but no stand-in driver step.
* The commits after the final A/B (ca55cc6c, ccd9c0dc, acf8fb17) were measured on the rows of sections 7.4, 7.6, 10 and 12 and by the checks
  of section 9, on incremental builds of the same tree; the 44-row table was not run again on them. What they change in a run: the choice of a
  program that is mostly its own start, a second run of the default, a trial with over 1 s of one-time loads, and the driver's start in runs
  planned on `cpu` (those rows of the 44 where ROUTE2 chose cpu: mini-A, lib-gemm_bf16_small, the cpu trials of every row).
* One crash is not explained: a SIGSEGV in one of about 925 ROUTE2 runs during development (torch-linear_bf16_32, a cpu trial run, an
  earlier commit). 75 repeats before, and 180 runs after, the commit that moved the library check under the runtime's lock did not show it
  again; the unlocked check is a plausible cause, not a proven one.
* The whole-process price needs `/proc/self/stat`; without it the run is priced from the runtime's start.
* Fold note: 0078's include line in `src/runtime/host_gpu.cpp` sits on the line 0072 (part P) also adds after; one of the two hunks has to be
  moved by one line when both are folded (done once in the scratch build of section 10). The other hunks apply with an offset.

Open items at the end of the round:

1. The SIGSEGV in about 1 of 925 ROUTE2 runs (torch-linear_bf16_32, a cpu trial run): the library check was moved under the runtime's lock
   and the crash was not seen again in 180 runs, but its cause is not confirmed.
2. The one `bench_fp4-gemm` run with `VGPU_HOST_GPU_ALL=1` that exited with status 1 (round 0 of the final table; six repeats passed; not a
   ROUTE2 run): not explained.
3. h8192 under `VGPU_HOST_GPU_ALL=1`: the card's error reaches 5.6% of the logit scale before the tie flip of section 8 (switch off too); the
   ids part from the host's. Not ROUTE2's, but not explained beyond the near tie.
4. The one-time-load bound has not ended a real trial (needs the big card), and the no-prestart rule has no stand-in step (section 9).
5. 0.06 s between a chosen `cpu` and turbo with no card on mini-A (section 12): not located.

## 14. Recommended default

On, after the fold's own A/B on the fold's cards. On the L4 it is never slower than 0067 by more than 1.5% in 44 rows, faster by 4 to 46% in
twelve, removes the 49 and 77 s training runs and the 400 s refused-kernel trial, and gives one output per program from the second run on. The
reasons to wait for the fold's A/B: only one card was measured here, three small rules were added after the 44-row table (section 13), and the patch has not run together with
0069, 0071 and (beyond sections 10 and 11) 0072 and 0075.

Switches (all read once at start): `VGPU_HOST_GPU_ROUTE2=1`; `_ROUTE2_MARGIN` (0.03); `_ROUTE2_TRIAL_SHARE` (0.05), `_TRIAL_FLOOR_S` (0.02),
`_TRIAL_PACE` (1.5), `_TRIAL_HARD` (0.25), `_TRIAL_ONETIME` (1), `_TRIAL_RATIO` (3); `_ROUTE2_IDLE_S`; `_ROUTE2_LIB_CALLS` (16); `_ROUTE2_WARM_CALLS` (recorded
counts); `_ROUTE2_RETRY=1` (clear the "out" marks for one run). `VGPU_HOST_GPU_ROUTE_DIR` and `VGPU_HOST_GPU_ROUTE=0` mean what they do for 0067.
