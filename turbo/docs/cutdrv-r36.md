# Round 36 wave 4 part B4: the sm_120 cut on six drivers, and mini-h2048's slow third run

Machine: AWS g7e, RTX PRO 6000 Blackwell 96 GB (sm_120), eu-west-2, torch 2.14.1+cu130, nothing else on it. Scripts `scripts/r36-w4-cutdrv/` and
`scripts/r36-cut120/`, numbers `docs/cutdrv-r36-data/`. Background: `turbo/docs/cut120-r36.md` (part N, patch 0163, `VGPU_HOST_GPU_FIRSTFWD_MERC`).

**Results**

1. **All 22,667 cuts of torch's sm_120 kernels load on all six drivers tried (580 to 620): 0 refused, 0 crashed.** The timed runs had 0 refusals, 0 fallbacks and
   0 failed loads, and their outputs pass against native.
2. The gain is large on the 615 and 620 branches (mini-B 65 -> 51-54 s over 7 runs) and small on 580, 595 and 610, which load whole modules quickly.
3. **mini-h2048's slow run 3 is the router's, not the cut's.** The router ended a CPU trial that was 0.25 s behind and paid 1.1 s to start the card. New switch
   **`VGPU_HOST_GPU_ROUTE_ENDCOST=1`, off by default**: run 3 goes from 4.77 to 3.73 s.
4. Recommendation: the cut on by default for sm_100+ on drivers up to CUDA 13.5 (section 4). That version check is not written.

## 1. Every kernel, on every driver

`loadertest.sh` runs part N's `cutall.cpp`: 476 cubins, 320 can be cut, 22,667 kernels, each cut loaded with the driver's error log on and no compute cache.

| driver | CUDA | loaded, log empty | refused | crashed | whole modules, load s | cuts, load s |
|---|---|---|---|---|---|---|
| 580.196.11 | 13.0 | 22,667 | 0 | 0 | 8.6 | 30.6 |
| 595.112.13 | 13.2 | 22,667 | 0 | 0 | 6.7 | 31.9 |
| 610.57.04 | 13.3 | 22,667 | 0 | 0 | 8.2 | 34.4 |
| 615.78.08 | 13.4 | 22,667 | 0 | 0 | 166.9 | 290.0 |
| 620.70.10 | 13.5 | 22,667 | 0 | 0 | 242.4 (a build ran beside it) | 393.4 |
| 620.85.02 | 13.5 | 22,667 | 0 | 0 | 167.9 | 345.3 |

Load seconds are summed over 12 processes at a time. 620.85.02 was the newest version on NVIDIA's download page. 580 and both 620 ran on the AMI's kernel 7.0; 595, 610 and 615 do not
build there and ran on kernel 6.17.

**What wrong forms do** (`loader-forms.txt`, 4 cubins, one kernel each, part N's forms):

| form | 580, 595, 610 | 615 | 620 |
|---|---|---|---|
| the cut of patch 0163 | loads | loads | loads |
| Mercury sections removed from the image | loads | **crash** | **crash** |
| dropped kernels' Mercury sections emptied, tables as they were | error 200, or loads (by form) | **crash** | returns success with an error in the log; the next load fails |

- 580, 595 and 610 accept an image with no Mercury code at all, and load whole modules about 20 times faster. Inferred: they use the SASS half and do not finalize, so their
  rows say little about the finalizer. The evidence that matters is 615 and 620.
- **On 615 a wrong cut crashes where 620 reports an error.** Part N's fallback reads that error, so on 615 it would not have caught these forms.

## 2. Seven-run series on every driver

`tour.sh series`: 3 rounds, each series from an empty cache directory; off/off2 is an A/A pair. Wall seconds of the whole series, median [min, max]. The 620.70.10 rows are from
section 3's session, which ran native once per program only. More columns: `table.py`.

| driver | program | native | off | off2 | on |
|---|---|---|---|---|---|
| 580.196.11 | mini-B | 25.9 [25.9, 26.2] | 38.6 [36.5, 38.6] | 38.4 [37.6, 38.5] | **33.8 [33.6, 34.2]** |
| 595.112.13 | mini-B | 25.4 [25.4, 25.8] | 36.4 [36.2, 38.0] | 38.3 [36.0, 38.4] | **33.1 [32.8, 33.3]** |
| 610.57.04 | mini-B | 25.9 [25.8, 26.0] | 38.0 [36.7, 38.2] | 38.2 [36.1, 38.3] | **32.9 [32.9, 33.1]** |
| 615.78.08 | mini-B | 70.6 [70.5, 70.7] | 65.1 [64.8, 66.0] | 65.1 [64.1, 65.8] | **50.8 [46.8, 50.9]** |
| 620.70.10 | mini-B | - | 65.5 [64.7, 66.5] | 65.1 [65.0, 65.1] | **53.5 [53.4, 53.7]** |
| 620.85.02 | mini-B | 79.1 [79.0, 79.6] | 66.0 [64.8, 66.1] | 66.0 [64.8, 66.0] | **53.5 [49.4, 53.5]** |
| 580.196.11 | resnet50 | 12.5 [12.5, 12.6] | 15.8 [15.8, 15.9] | 15.8 [15.8, 15.9] | **15.5 [15.5, 15.5]** |
| 595.112.13 | resnet50 | 12.3 [12.3, 12.4] | 15.8 [15.7, 15.8] | 15.8 [15.7, 15.8] | **15.4 [15.4, 15.4]** |
| 610.57.04 | resnet50 | 12.7 [12.6, 12.8] | 15.9 [15.8, 15.9] | 15.8 [15.8, 15.9] | **15.5 [15.5, 15.5]** |
| 615.78.08 | resnet50 | 22.2 [22.1, 22.2] | 26.3 [26.3, 26.4] | 26.4 [26.3, 26.4] | **22.3 [22.2, 22.3]** |
| 620.70.10 | resnet50 | - | 28.5 [28.3, 28.5] | 28.4 [28.3, 28.4] | **23.6 [23.6, 23.6]** |
| 620.85.02 | resnet50 | 23.7 [23.7, 23.8] | 28.3 [28.2, 28.3] | 28.3 [28.2, 28.3] | **23.6 [23.5, 23.6]** |

- Over the 1,015 turbo runs of `series.jsonl` and `endcost.jsonl`, 364 of them with cuts: **0 refused, 0 fallbacks, 0 failed loads, 0 non-zero exits**; 51 modules cut per mini-B run,
  5 per resnet50 run.
- mini-B against native of the same driver, tie-aware: 0 BAD on every driver. resnet50 gives the same bytes on and off, run for run, 1.0-1.1e-4 relative from native.
- On 580, 595 and 610 mini-B gains 3-5 s although modules load in under 0.4 s a run. Where that comes from was not traced.

**The first 580.196.11 series was discarded** (`series-580-card-failed.jsonl`). At 16:05:51Z the card's firmware timed out while starting (`RmInitAdapter failed`), and every run after
that failed or stayed in the simulator, native included. It began in a series with the cut **off**, after about 100 card starts: persistence mode was off, so each process started the card
anew. After a PCI reset and with persistence mode on, the whole series ran without a failure. That persistence avoids it is inferred from that one clean series.

## 3. mini-h2048's run 3

**Reproduced** on 620.70.10, 5 series of 7 runs (`h2048-reproduce.jsonl`): run 3 takes 4.77 s [4.74, 5.14] with the cut and 3.77 s [3.76, 3.79] without, slower in 5 of 5.

**Where the second goes** (router log of one such run):

- Run 2 priced the card. Run 3 is the CPU side's trial, held to that price.
- At unit 5,793 of 19,898 the trial is 0.248 s behind; the bound is 5% of the card's run plus 0.02 s, 0.24 s here. The router ends it and goes back to the card.
- The driver was never started in this run. Starting it then costs 0.77 s and loading modules 0.26 s: 1.12 s of one-time costs, to save a program that takes 3.7-3.8 s on either side.
- Without the cut the card's own trial (run 2) spends 5.1 s loading modules and ends unpriced, so run 3 is held to the default's slow first run and is never ended.
- Check: with the trial bound widened by hand (`ROUTE2_TRIAL_SHARE` and `_HARD` 0.6) run 3 takes 3.73 s [3.71, 3.78].

**Fix: `VGPU_HOST_GPU_ROUTE_ENDCOST=1`.** The program's record keeps what the driver's start took (an `S` line in the route3 table, written only with the switch on). A run planned on the
CPU side, which has not started the driver, may fall behind by that much more before it is ended. A CPU trial that is far dearer still ends, later by about one driver start, once.
The change is in the overlay files, so there is no patch 0165.

`endcost.sh`, 620.70.10, wall seconds of the series (5 rounds of mini-h2048, 3 of the others):

| program | off | off2 | cut on | ENDCOST alone | cut and ENDCOST |
|---|---|---|---|---|---|
| mini-h2048 | 46.1 [45.9, 46.5] | 45.8 [45.7, 45.9] | 42.6 [42.5, 42.7] | 45.9 [45.9, 46.2] | **41.4 [41.3, 41.5]** |
| mini-h2048, run 3 | 3.78 [3.75, 3.79] | 3.80 [3.77, 3.82] | 4.77 [4.76, 4.78] | 3.79 [3.75, 3.79] | **3.73 [3.71, 3.75]** |
| mini-B | 65.5 [64.7, 66.5] | 65.1 [65.0, 65.1] | 53.5 [53.4, 53.7] | 65.2 [65.0, 65.2] | 49.6 [49.6, 53.2] |
| resnet50 | 28.5 [28.3, 28.5] | 28.4 [28.3, 28.4] | 23.6 [23.6, 23.6] | 28.3 [28.3, 28.3] | 23.5 [23.5, 23.6] |

- **mini-B's 49.6 s is not credited to ENDCOST.** Those series differ from run 1 on, where there is no record for the switch to read, and series of 47-50 s also occur without it (section 2,
  and part N's 49.5 s).
- With ENDCOST mini-h2048 settles on the CPU side from run 3, without it on the card. Runs 4-7 take the same time (3.71-3.74 against 3.75-3.76 s).
- Outputs: mini-B and mini-h2048 280 runs, 0 BAD; resnet50 the same bytes in every variant.

## 4. The default

**No self-test was written.** The condition was a driver that crashes on or refuses the real cut, and none did. A self-test would also protect less than it seems: it loads one known
kernel, so it finds a driver that rejects the form as such, not one that crashes on one cubin among many.

What stands between a default and a crash:

- The cut is the same form on every driver, and all torch 2.14.1 kernels load on 580 to 620.
- A cut the driver refuses is caught and the whole module loaded (part N, measured on 620.70.10 only).
- **A crash is not caught**, and on 615 a wrong form crashes. The open cases are cubins nobody has loaded (other libraries, other torch versions) and drivers after 620.

**Recommended: on by default for sm_100+ when `cuDriverGetVersion` is at most 13.5, off on a newer driver until `loadertest.sh` has passed on it** (about 4 minutes on this card).
The reason is that the finalizer's behaviour on a malformed image changed between 615 and 620, so it can change again. On 580-610 the gain is smaller but no row is slower.

`ROUTE_ENDCOST`: recommended on together with the cut. Without the cut it changed nothing here. It was measured on this one card, so confirm it on a slower card first.

## 5. Proofs

On the rig, driver 620.70.10. "Both on" is `FIRSTFWD_MERC=1` with `ROUTE_ENDCOST=1`. r36-pr2 moved while this part was being finished, so each merge was proved again, against that r36-pr2:

| tree | base | unit | stand-in, unset | stand-in, both on | 140 files: unset, `DEFAULTS=0`, both on |
|---|---|---|---|---|---|
| before merging | 5eaf45945 | 173 of 173 | 17 ok | 17 ok | 0, 0, 0 different |
| merge 1 | 367320517 | 174 of 174 | 17 ok, **1 failed** | 17 ok, **1 failed** | 0, 0, 0 different |
| 62b80bfe7 | 4dcd61eb5 | 175 of 175 | 18 ok | 18 ok | 0, 0, 0 different |
| 561f2aa6d | 9f02594eb | 175 of 175 | 18 ok | 18 ok | 0, 0, 0 different |
| 8a89019aa | a76183185 | 176 of 176 | 18 ok | 18 ok | 0, 0, 0 different |
| 72143f3ca (final code) | 9f32b9f8f | 177 of 177 | not run | 18 ok | not run, not run, 0 different (against a76183185's build) |

- Merge 1's failure is the `eventtime` suite, which assumed its switch off after r36-pr2 made it a default; r36-pr2 fixed it in 4dcd61eb5.
- The final tree adds only part H4 (patch 0171, off by default) to 8a89019aa, so it got the shorter proof.
- `apply.sh`, `check.sh` (615 files) and `turbo-lint.sh` pass on the final tree.

Timings of the merged trees, one series each (`merged-tree.jsonl`, `merged-tree-later.jsonl`). mini-h2048, cut on -> cut and ENDCOST:

| tree | run 3, s | series, s |
|---|---|---|
| merge 1 | - | 42.7 -> 41.6 |
| 62b80bfe7 | 4.78 -> 3.73 | 42.6 -> 41.5 |
| 561f2aa6d | 4.77 -> 3.75 | 42.5 -> 41.5 |
| 8a89019aa | 4.79 -> 3.71 | 42.6 -> 42.1 |

In 8a89019aa's ENDCOST series runs 6 and 7 took 4.1 s instead of 3.7; that was not looked into. Merge 1 also gave mini-B 65.7 -> 53.5 and resnet50 28.5 -> 23.7 s (off -> both on), verify 0 BAD.
No timings were taken on the final tree.

## 6. Not tested

Other sm_100+ cards; other torch versions; cubins of other libraries or of user programs; mini-h2048 on drivers other than 620.70.10; the refusal fallback on other drivers;
ENDCOST on other cards or large models; several cards; the proprietary kernel modules (all six drivers ran with the open ones).
