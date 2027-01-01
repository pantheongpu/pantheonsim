# The CPU trial that cost a settled run (round 38 part U, patches 0232 and 0236)

> Fold note: patch 0232 (TRIALBOUND) is in this tree and on by default. Patch 0236 (HISTROUTE), described below, is NOT in this tree; it is proven on its own branch, off by default, and waits for the next round.

`VGPU_HOST_GPU_TRIALBOUND`, `VGPU_HOST_GPU_HISTROUTE`. Branch `r38-trial` on 53f9e0177. Rig: AWS g5.2xlarge, A10G 24 GB, 8 vCPUs, 30 GiB of host memory, driver 620.70.10, PyTorch 2.14.1 with CUDA 13.0, 2026-12-28.

## What was seen

After two warm runs of one command, one later run in about five decoded at a fifth of the speed, with thousands of launches in the simulator and other text: h8192 on an A10G at 8 tok/s instead of 39 (8,191 of
38,037 launches simulated), h8192x6 at 2.30 instead of 4.13 (two of five runs), h8192 on a T4 at 4.4 instead of 22.5 (16,383 simulated).

## The cause

**The program had not settled.** Nothing sends a settled program back to a trial. `r3::plan3` plans a PyTorch program's runs so: the card (first), the card again, **the CPU side (trial)**, then the choice. The third run is the
trial, and it is the first one after two warm runs. In 12 runs of h8192 and of h4096, run 3 was the only trial; every later run was `plan=choice policy=card` with no launch in the simulator.

**The trial could lose far more than there was to win.** `Meter::behind` ended it once it was behind the card by 5 % of the card's whole run while still losing ground, or by 10 % in any case. h8192's whole run is 50.6 s. Of
that, 46.3 s pass before launch 64, while the program makes its weights on the host. All other launches together take 0.8 s. So the trial had 2.5 to 5 s to lose on 0.8 s of work. The 5 % is asked at launch counts of
64 x 2^(j/2), which is why the counts seen are one short of 8,192 and 16,384. The unit test repeats the h8192 case with these numbers: the old rule ends at launch 8,192.

How far the trial ran depended on how long the host happened to take before launch 64. The same run of h4096, replayed from the same record, ended four times at launch 2,896 and once at 24,117 (8.1 tok/s).

**h8192x6 under the rtx-pro-6000-server profile is a second form.** The run logs of the small-card agent (`x6.jsonl`) show that both slow runs were whole CPU trials against the *default* policy. The first lost by 4 s of 187 s.
That is inside `retry_ratio` (1.10), so the CPU side was tried once more, whole.

**A third form, in the choice.** Whole runs were compared. With 150 to 190 s of host work before the launches and 4 to 7 s between the policies, the host's part decided.

It is not only PyTorch: a plain CUDA program of 20,000 tiny launches has the same trial in its third run. One of 20,000 launches over 4 M floats never had it (the CPU side was predicted out).

## The change

A trial of the CPU side, or of the default against the card, is held by its launches after the first checkpoint (launch 64). It ends when

- it is behind the reference at the same launch by 5 % of what it could win at all (the reference's launches and its fixed costs: driver start, copies, teardown) and 0.02 s,
- at this rate it ends the run dearer, those fixed costs counted for the CPU side (not for a PyTorch program: its driver starts beside the import of torch),
- and it still takes over 1.5 times the reference's time since the last but one checkpoint.

A kernel's first two launches are left out of the trial's pace, because the CPU side compiles then. With them it may fall behind by the old hard bound or the card's fixed costs, whichever is more. The old rule counted them: in
the unit test of a short program that is cheaper on the CPU side, it ended the trial at launch 72 for them.

Runs are compared (the choice, and whether a lost policy is tried again) without the time before launch 64, for a program where that is a quarter of its busy time or more and that has 640 launches or more. For such a
program the whole run kept with a price is its last run's, as the profile kept beside it is. The record's key and file format are unchanged, and no field is new.

**What stays.** Every program still has one CPU trial, and one that the CPU side wins ends there. The trial still runs a few hundred launches in the simulator, **so that one run can still print another text**: in the rows below
every run wholly on the card printed the real card's text (h4096 27 of 27, h8192 12 of 12), and the trial run printed another one, with 0232 as without (only base's h4096 trial, ended at launch 13, printed the card's).

## Rows

2 warm and 10 kept runs of one command line (h8192: 2 and 5), route record kept, a kernel history of its own for every variant, order rotated. Profile **nvidia/a10g** in every row, at 98,304 MiB; h8192 at the profile's own
24 GB, with the small-card agent's command line. Kept runs' median [worst, best]; "simulated" is the most launches any kept run had in the simulator. base = 53f9e0177, A/A = base again. All columns: `trial-r38-data/rows.md`.

| program | native | base | A/A | 0232 | simulated: base / A/A / 0232 |
|---|---|---|---|---|---|
| mini h8192, decode tok/s | 45.6 [45.3, 46.4] | 37.6 [**4.9**, 39.2] | 37.5 [**4.9**, 38.3] | 37.4 [**37.1**, 38.7] | 8,191 / 8,191 / 315 |
| mini h4096, decode tok/s | 50.5 [49.8, 52.8] | 41.7 [40.7, 43.2] | 41.5 [**15.8**, 42.1] | 41.6 [**40.9**, 43.7] | 12 / 2,827 / 469 |
| training, steps/s | 145.9 [139.5, 147.1] | 119.6 [116.5, 121.3] | 119.6 [116.8, 121.0] | 120.2 [118.2, 121.1] | 0 / 0 / 0 |
| granite3.1-moe:1b (Ollama), decode tok/s | 415.9 [414.2, 417.5] | 359.4 [348.3, 361.8] | 358.2 [355.4, 360.5] | 358.7 [348.3, 361.5] | 0 / 0 / 0 |
| short PyTorch program, 4,502 launches, loops/s | 22,799 [22,292, 23,123] | 23,561 [5,799, 23,923] | 23,731 [5,846, 24,188] | 23,245 [5,805, 23,760] | 1,118 / 1,154 / 1,196 |
| plain CUDA, 20,000 tiny launches, launches/s | 365,382 | 90,360 [44,365, 90,806] | 90,437 [45,103, 91,131] | 89,452 [45,144, 90,896] | 1,513 / 1,528 / 1,508 |
| plain CUDA, 300 launches, launches/s | 285,424 | 6,230 [6,139, 6,380] | 6,229 [6,121, 6,267] | 6,316 [6,063, 6,407] | 300 of 300 in all three |

The last program is the one that belongs on the CPU side: 0.06 s a run there against 0.26 s native, and it stays there. 0232's medians are within 1.4 % of base's. In h8192 and h4096 the worst run was always run 3, the trial.
h4096 with `VGPU_HOST_GPU_DEFAULTS=0`: 8.2 [8.1, 8.3].

Replays of h4096's run 3 from one record, 5 a tree (made with an earlier build of 0232, before the PyTorch rule above was added): decode 14.9, 8.1, 15.9, 16.3, 16.1 tok/s without, 37.9, 38.0, 38.7, 37.5, 37.6 with.

**A loss that was found and mended.** The first version credited the card's fixed costs to the trial of a PyTorch program too. Those are mostly the program's own exit. The short PyTorch program then ran its trial whole and ended up in
the simulator for good, at 9,156 loops/s against 23,511.

**The trial run's prefill.** The time the trial saves in decode is not all gone from the run. The trial now ends inside the prefill, so the driver's start (0.15 s) and the copy of the model to the card (6.3 GB, 0.42 s) fall there.
In the replays the prefill of that one run is 16.5 to 17.8 tok/s with the change and 23.3 to 23.7 without, about 0.4 s. In the h8192 row it is 12.9 against 13.8.

## Patch 0236: a card run held in the simulator by the kernel history

`VGPU_HOST_GPU_HISTROUTE`, **off by default**. The kernel history (`~/.cache/pantheonsim/host-gpu-history`, `VGPU_HOST_GPU_HISTORY`) may call a program "tiny". Its launches then stay in the simulator and the driver is not started, **whatever the
router planned**. A run planned as the card's was priced on launches of the simulator, and the held run confirmed the verdict. The program could not get back to the card.

**Who writes it: base does, by itself.** Any run the router plans on the CPU side that ends there without the driver, after 0 to 0.125 s in the simulator, marks the program "candidate"; the next run is held and makes it "tiny". A PyTorch program
has such a run third. With 302 and with 902 launches, from an empty record and history, base ran launches on the card in runs 1 and 2 and never again: runs 5 to 12 say `plan=choice policy=card` with every launch in the simulator. With
2,402 and with 4,502 launches the trial ends early and the verdict is not written.

**The change.** A held run gives the hold up when the router has it on the card: by its plan, when a CPU trial goes back to the card, or for a PyTorch program with no route record. The driver starts and the verdict is dropped; what
that run shows may give a new one. Runs on the default or the CPU policy are held as before. No file format changes.

Profile nvidia/a10g, 98,304 MiB, 2 warm and 10 kept runs, median [worst, best]:

| program | | native | base | 0232 | 0232 + 0236 |
|---|---|---|---|---|---|
| 4,502 launches, "tiny" given by hand | loops/s | 22,554 | 9,062 [8,770, 9,440] | 9,235 [9,056, 9,606] | **23,404** [5,827, 23,836] |
| | launches on the card, runs 1 to 12 | | 0 of 4,502 in every run | 0 in every run | all, but for run 3's trial |
| 902 launches, left alone | loops/s | 9,435 | 6,282 [6,094, 6,404] | 6,203 [5,997, 6,519] | **11,554** [6,077, 11,661] |
| | whole run, s | 2.02 | 1.85 | 1.87 | **1.92** |
| 302 launches, left alone | loops/s | 3,849 | 3,558 [3,449, 3,626] | 3,575 [3,503, 3,622] | **5,205** [3,541, 5,296] |
| | whole run, s | 2.02 | 1.82 | 1.85 | **1.92** |

The programs of 2,402 launches, 4,502 launches (left alone) and 20,000 tiny launches and the training row: medians within 2 % of base (`trial-r38-data/rows.md`). The whole-run times of this table move in steps of 0.05 s (the timer looked
that often); the next table's are exact.

**It is off by default, because very short PyTorch programs lose by it.** The hold is there on purpose. Round 37's patch 0198 (turbo/docs/settle-r37.md, sections 2, 3 and 5) already named "the card's trial was held in the simulator and
priced so for good" as a defect. It first dropped the mark for every run planned on the CPU side, and found that this cost short programs the start of a driver they do not need, up to 0.06 s of a 0.15 to 0.6 s run. So it kept the mark for programs whose
kernels take the simulator less than 0.125 s. Step 198 of `run_host_gpu_stub.sh` holds that, and is unchanged. Whole-run time with exact timing, 20 runs a variant from an empty record and history of its own, median of the last 10
(all, and run by run: `trial-r38-data/short236.md`):

| program | native, s | base | A/A | 0232 + 0236 on | |
|---|---|---|---|---|---|
| silu (0198's) | 0.270 | 0.255 | 0.255 | 0.252 | |
| bilateral (0198's) | 0.563 | 0.551 | 0.547 | 0.550 | |
| pathfinder (0198's) | 0.409 | 0.268 | 0.267 | 0.267 | |
| GEMM (0198's) | 0.685 | 0.522 | 0.521 | 0.520 | |
| ATAX (0198's) | 0.341 | 0.301 | 0.302 | 0.306 | |
| sc_gpu (0198's) | 0.530 | 0.500 | 0.495 | 0.494 | |
| plain CUDA, 300 launches | 0.251 | 0.061 | 0.060 | 0.060 | runs 2 and 4 (the card's trials) 0.26 and 0.24 |
| PyTorch, 302 launches | 1.984 | 1.792 | 1.794 | **1.911** | +6.6 %, for good |
| PyTorch, 902 launches | 2.000 | 1.825 | 1.815 | **1.925** | +5.5 %, for good |

0198's own programs lose nothing: none of them was held on this rig. (Its seventh short program is not named in its scripts and was not run.) The 300-launch program settles after two dearer runs. The two PyTorch programs settle on the card and stay
0.1 s slower, although their loops are faster: what the driver costs them comes after the router's clock has stopped (1.69 s either way), so it cannot see it. No row is shorter as a whole run with 0236.

**When the hold is given up:** only when the router's policy is the card: by its plan, when a CPU trial goes back to the card, or for a PyTorch program with no route record. A run on the CPU or the default policy is held as before. New step 236 of
`run_host_gpu_stub.sh` checks the first, `test_turbo_histroute_r38` all of them.

**The choice.** On: a program the router sends to the card does run there. Off: the shortest PyTorch programs end 0.1 s sooner, but show their loops at 0.55 to 0.7 of the card's rate while the plan says "card". Counting the time after the router's
clock would settle both; not tried.

A program whose route record already says default or CPU from such prices is not tried again by this patch. A new build starts a new record.

## Two cases seen by other parts (read from the code, not run here)

- **h8192 on the A10G with SPLIT=1, before part B's fix: the CPU side chosen for good** (54.5 s against 57.5 s whole, decode 4.2 instead of 39 tok/s). A driver start counted as one-time cost but not as busy time took that much off the CPU
  trial's time. 0232 would have prevented the choice, twice over. (1) The trial would have ended early: its launches are compared from launch 64 on, so a start counted before that cancels out, and one counted later only delays the end
  until the launches have lost that much more. A trial that ended is not priced, and only priced policies are chosen. (2) Had it been priced, h8192 is a program that is mostly start (46 s of about 47 s busy, 38,000 launches), so the
  policies are compared without the start. That leaves the CPU side several seconds dearer in its launches, against about 1.4 s of driver start, copies and teardown on the card. Both hold while the miscounted start is
  smaller than what the launches lose; a part of a second against seconds here. Part B's fix is right all the same: the wrong time also went into the record.
- **h8192x6 on a T4 under rtx-pro-6000-server: 2.24 and 2.34 tok/s, then 1.49 and 1.50.** Part B found that the last two were CPU trials with no product on the card. This is the second form above: the first whole CPU trial loses by less than
  `retry_ratio`, so the program gets **two** CPU trials. With 0232 the first is held by its launches against the default, and one that ends early is not repeated.

## Limits

- Before launch 64 the older bound compares host time still. Some trials end there in both trees, at launch 13 and 5 to 11 s behind (h4096's base row above; h8192 with 98,304 MiB and 32 new tokens), so whether base shows the slow run varies from series to series. The meter cannot tell the host's time
  from the first launches' own, and part of that gap is the CPU side's real cost (12 conversions of the weights in the simulator), so the bound was left alone. A host start that is 25 % longer than the reference's could
  also end a card plan held to the default. That was not seen.
- A program whose launches take a fraction of a second gains nothing: the trial's cost is then the driver's start in the middle of the run (tiny launches: 0.56 s instead of 0.31 s, once; the short PyTorch program: 5,800 loops/s instead of
  23,000, once; both with and without the change).
- h8192x6 was not run on a card here: the model does not fit this rig's host memory (runs killed). Its two forms are covered by unit tests only.
- Not tried on a T4 or on an sm_120 card.
- A one-time load inside one of a kernel's first two launches, after launch 64, is taken off a trial's time twice in `Meter::tail()`: with the launch and as one-time cost. By the code (not measured) it only makes the
  trial look less behind, so 0232 ends it later, never earlier; the second bound, which counts first uses, still holds it; and no price or choice reads `tail()`. The more loads are booked as one-time (0234, 0237), the
  larger it gets. For a next round, not compiled or tested: in `Meter::unit()`, before `onetime_` is set,
  `if (fresh_now_) fresh_ += std::max(0.0, gap - idle - std::max(0.0, onetime + held_out_ - onetime_));`
- The comparison without the start takes `prof[0]` off, which is less one-time costs. A load before launch 64 that is newly booked as one-time therefore stays in its policy's price.

## With the other parts of round 38

- Part J's notice: a trial should not print the router's line at once. After this change a trial that loses is over in a fraction of a second, but J's rule looks at the age of the process, and a program that builds a model is past 2 s at its first
  launch. It should be said only when the trial itself has lasted `kAfterS`.
- Folding, tried on the other branches as they were at 14:45 UTC. 0232 and 0236 apply on parts A/B (0217, 0218) and 0212 as they are. On the fold branch (0219 to 0229) two hunks of 0232 need a hand fit: the
  line added to the default list, and `trial_tail` beside part S's `server` in `Config2`. On 0234 and 0235 only the default list does. (0236 no longer adds to that list, so it needs no fit there.) On part T's 0230 and 0231 it is the default list, three hunks in
  host_gpu_r28_route2.hpp, one in host_gpu_r29_router3.hpp and one in host_gpu_r27_route_members.inc.
- All of those are neighbouring lines but one. Part T compares whole runs only between runs of about the same length (`lengths`). 0232's comparison without the start needs the same condition where it comes first, in `r3::ratio`; in
  `choose` it is only reached when whole runs may be compared.

## Proofs

**0232**, on its final code (3efdb71e3), on the rig with the switch on by default:

| check | result |
|---|---|
| patches apply, check.sh, turbo-lint | ok (615 files) |
| all unit tests | 219 of 219 |
| stand-in suites | 29 of 29 |
| 140-file proof against 53f9e0177, nothing set | 140 files, 0 different, no run failed |
| the same with `VGPU_HOST_GPU_DEFAULTS=0` | 140 files, 0 different, no run failed |

**0232 + 0236** (0236 off by default), on the final program code, same rig:

| check | result |
|---|---|
| patches apply, check.sh, turbo-lint | ok (615 files) |
| all unit tests | 220 of 220 |
| stand-in suites | 29 of 29 |
| 140-file proof against 53f9e0177, nothing set | 140 files, 0 different, no run failed |
| the same with `VGPU_HOST_GPU_DEFAULTS=0` | 140 files, 0 different, no run failed |
| the same with `VGPU_HOST_GPU_HISTROUTE=1` | 140 files, 0 different, no run failed |

The first stand-in run was 28 of 29: the new step 236 failed, because the plan of its fourth run hung on a few milliseconds. The step now gives that run the route record of run 1. It then passed 12 of 12 times on its own under load, and the
suites were run again. Only that test script changed after the unit tests and the 140 files.
