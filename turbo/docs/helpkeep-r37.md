# Round 37 part K: HELPKEEP, LAUNCHREP, and the defect under them (patch 0205)

**Result.** `VGPU_HOST_GPU_HELPKEEP` and `VGPU_HOST_GPU_LAUNCHREP` (patch 0177) stay off. What HELPKEEP gained came from a plain defect it worked
around; patch 0205 fixes that defect with no switch, and nothing is left for HELPKEEP to add. LAUNCHREP is slower than LAUNCHPATH (patch 0184) and does
nothing beside it.

## What was wrong

When the router's record says "card", the card policy is in force before the first launch. Two steps of the start then follow each other:

1. `r27_init` applies the policy, and CARDHELP (patch 0135) turns BIGCARD, MEMTRACK and MEMTRACK_USER on;
2. `r28memtrack_init` reads MEMTRACK and MEMTRACK_USER from the environment, and so turns them off again.

The log line still says `host_gpu_cardhelp: ... memtrack=1`, but there is no `host_gpu_memtrack:` line at the exit. Every run planned on the card from its
start was affected, the settled ones too. A card window that begins later in a run was not.

Two costs:

- **All launches on the card:** the run marks its launches one by one (mini-h2048: `marked=12799`, 0 with MEMTRACK) and is 3 to 6% slower as a whole.
- **Some kernels refused:** every change of side copies the memory back. This is the case parts D and B reported.

## Patch 0205

- `r28memtrack_init` keeps what CARDHELP has already turned on. A variable the user set is still the user's. In such a run the two then follow the router's
  policy (HELPKEEP's rule, without the switch): when the run leaves the card policy they go back to what the environment said (next section).
- **A bound for a card run that nothing else ends.** A trial is held to a reference; a steady card run with nothing else priced was held to nothing. It now
  leaves the card once its copies back alone took longer than the program's whole work under its cheapest other policy (else its cold run), without one-time
  loads, scaled up when this run is longer than the recorded one, and at least 2 s. The rest of the run follows the default rules, and the record counts
  an ended card run. `VGPU_HOST_GPU_ROUTE3_CARDBACK` (the ratio, 1; 0: no bound) and `VGPU_HOST_GPU_ROUTE3_CARDBACK_FLOOR_S` (2) are for tests.
- With `VGPU_HOST_GPU_DEFAULTS=0` neither acts: CARDHELP is off and there is no route3 record. Part B's `DEFAULTS=0` case is therefore not covered.

Tests: `test_turbo_torchdec_r36` and `test_turbo_router3_r29` (one new case each) and stand-in step 205 of `run_host_gpu_stub.sh`: MEMTRACK is on in a run
planned on the card, the bound ends a steady card run, and a trial ended at its first unit makes at most 1 flip (8 before the fix, 0 now).

## A card trial that ends early

The first version of 0205 (cfdf76df3 and before) kept MEMTRACK for the whole run. Part B found what that costs when a trial leaves the card: the run goes on
by turns in the simulator and on the card, and every simulator launch leaves the card's chunks there and takes them back (a flip). mini-B with a10g simulated on
the RTX PRO 6000, run 4 of an empty cache directory, a card trial ended at launch 44; 4 series, medians [min, max]:

| | whole run, s | decode, s | flips |
|---|---|---|---|
| native | 5.46 [5.41, 5.52] | 1.26 [1.24, 1.28] |  |
| r37-pr 63ba63434 (LAUNCHPATH on by default) | 17.01 [16.42, 17.03] | 4.37 [4.34, 4.43] | 0 |
| 0205 without the fix (4565b92ae) | 21.91 [21.84, 22.00] | 8.71 [8.59, 8.78] | 25,502 to 25,658 |
| **0205 (ddadba575)** | 17.07 [16.33, 17.37] | 4.38 [4.34, 4.45] | 0 |

All other runs of the series are alike in the three trees (`endedtrial-a10g-on-120.tsv`). With the driver's cache filled by a run
fixed on the card first, as in part B's rows, it is the same (`-warmcache.tsv`): run 4 of 2 series takes 22.1 and 21.9 s without the fix and 17.4 and 17.1 s with it.
Part B's own trials ended later, at units 8,192 and 16,384, with 93,584 and 88,573 flips; those lengths were not reproduced here.

A card window or trial that begins after MEMTRACK's setup (a first run's windows, a record found late) still leaves the helpers on afterwards, as before 0205.
HELPKEEP covers those too; no program measured here needs it.

## Why HELPKEEP seemed to settle in the simulator more often

mini-h2048 on the RTX PRO 6000 (sm_120), 20 series a variant, 8 runs a series. The cache directory (route table, history, driver cache) is emptied before
every series for every variant, and the order is rotated. Series that settled on the card:

| | main 9b78cfb09 | with part C's history fix (bc6a35fe4) |
|---|---|---|
| nothing set | 4 (A/A 4) | 3 |
| HELPKEEP | 3 | 17 (1 more undecided) |
| LAUNCHREP | 5 | 4 |
| both | 1 | 18 (1 more undecided) |

The router runs the card a second time only if its first run was within 1.10 of the default's price. From the router's record:

| | card's first run / default's price, median | what followed on main |
|---|---|---|
| nothing set | 1.14 | mostly over the limit: the card is not run again |
| HELPKEEP | 1.08 | under the limit: the card is run again |

On main that second run came right after a complete simulator run, and the program's history then held it in the simulator for its first quarter of a second
(17 to 19 of 20 series a variant have such a held run; 0 with the fix). So HELPKEEP earned the card a second chance and the history spoiled it. That is
part C's defect (patch 0198), not HELPKEEP's.

Round 36's committed series agree: all 6 HELPKEEP series that settled in the simulator have a run 5 with 23,346 to 23,940 launches in the simulator right after
a complete simulator run. (Read from its launch counts; it did not record the held launches.)

An earlier explanation of mine was wrong for sm_120: that HELPKEEP changes how the first run prices the default policy. That happens on the A10G only; on sm_120
mini-h2048's first run gives the card no window.

On the **A10G** the problem does not occur: 22 of 22 series settle on the card for every variant.

## Does anything still need HELPKEEP?

The same program and card, 20 series a variant, trees as named:

| | settled on the card | settled run, s | ratio above |
|---|---|---|---|
| r37-pr 7bb03ca8b, nothing set | 4 | 4.55 (4.93 in the simulator) | 1.140 |
| r37-pr, HELPKEEP | 20 | 4.28 | 1.083 |
| r37-pr, LAUNCHPATH | 19 | 4.11 | 1.049 |
| r37-pr, LAUNCHPATH + HELPKEEP | 19 | 4.11 | 1.048 |
| **0205, nothing set** | **20** | **4.29** | 1.085 |
| 0205, A/A | 18 (1 undecided) | 4.28 | 1.084 |
| 0205, LAUNCHPATH | 20 | 4.10 | 1.050 |
| bc6a35fe4, ROUTE_FIRSTUSE=1 | 20 | 4.54 | 1.146 |
| bc6a35fe4, ROUTE_FIRSTUSE=1 + HELPKEEP | 20 | 4.28 | 1.087 |

- With 0205 or LAUNCHPATH a series can still lose when the card's first run is unlucky: 3 of the 100 series of those five variants settled in the simulator.
  All three had a ratio over 1.10. ROUTE_FIRSTUSE lost none of its 60 (1 undecided), so it remains useful as a safety net. That is part C's decision.
- With LAUNCHPATH on, 0205 adds nothing measurable on this program. Its case then is the refused kernels.

The same series again with the final 0205 (ddadba575's engine), and with LAUNCHPATH now a default of r37-pr:

| | settled on the card | settled run, s | ratio above |
|---|---|---|---|
| r37-pr 63ba63434 (LAUNCHPATH on, no 0205) | 20 | 4.12 | 1.054 |
| 0205, LAUNCHPATH off | 16 (3 in the simulator, 1 undecided) | 4.29 | 1.084 |
| 0205, LAUNCHPATH=1 | 19 (1 in the simulator) | 4.11 | 1.053 |

The four series that settled in the simulator again all have a ratio over 1.10. **On today's r37-pr, LAUNCHPATH decides where mini-h2048 settles; HELPKEEP and
LAUNCHREP have nothing to add, and 0205 is there for the refused kernels and for programs LAUNCHPATH does not help.**

## Refused kernels on a steady card plan

mini-B as t4 on the A10G, with the cub admission of patch 0199 disabled in rig-only builds. My rig never settled on the card by itself in this set-up, so the first
run's record was edited to say "settled on the card, nothing priced" (`settle.py --steadycard 1`). Run 2 of each of 2 series:

| tree | run 2, s | changes of side | moved, GiB | copies back, s |
|---|---|---|---|---|
| r37-pr 7bb03ca8b | 1733.8, 1730.8 | 22,880 | 7,312 | 1585, 1582 |
| 0205 | 24.7, 24.8 | 22,880 | 3.5 | 0.06 |
| 0205, bound off | 25.6, 24.9 | 22,880 | 3.5 | 0.06 |
| 0205, `MEMTRACK=0` (only the bound acts) | 30.2, 30.5 | 207, 211 | 66, 68 | 14.4, 14.6 |

All eight print the same tokens. The program on the cpu policy takes 15.6 to 16.1 s, so 24.8 s is still a wrong choice, but a bounded one. The bound did not fire
where MEMTRACK worked.

Run again on the final 0205 (ddadba575, the same edit, 2 series): 25.7 and 24.7 s; with `MEMTRACK=0` 30.3 and 30.7 s.

## Timed rows

5 kept runs a variant after the program had settled, order rotated, medians. ms a token for the decoders and Ollama, ms a step for gpt and mlp (gpt: the
6-layer GPT; mlp: the training program). [min, max], walls and launch counts are in the data files.

A10G (sm_86), **main 9b78cfb09**, the two switches as asked (LP: LAUNCHPATH):

| | native | nothing set | A/A | HELPKEEP | LAUNCHREP | both | DEFAULTS=0 | LP | LP + HELPKEEP |
|---|---|---|---|---|---|---|---|---|---|
| mini-h2048 | 18.42 | 34.61 | 34.77 | 29.23 | 33.98 | 27.56 | 62.80 | 22.84 | 22.70 |
| mini-B | 36.03 | 61.67 | 61.38 | 56.14 | 59.20 | 53.00 | 139.39 | 43.14 | 43.14 |
| gpt | 59.26 | 63.00 | 62.96 | 62.96 | 62.83 | 62.85 | 7035 | 62.62 | 62.56 |
| mlp | 3.66 | 4.12 | 4.14 | 4.11 | 4.11 | 4.10 | 263 | 4.03 | 4.02 |
| granite3.1-moe:1b | 2.426 | 2.919 | 2.921 | 2.915 | 2.919 | 2.912 | 4.110 | | |

A10G, **r37-pr bdd9a2f7d against the same with 0205 (0bae4b4cb)**:

| | native | r37-pr | A/A | 0205 | 0205 A/A | r37-pr + LP | 0205 + LP | 0205, DEFAULTS=0 |
|---|---|---|---|---|---|---|---|---|
| mini-h2048 | 18.70 | 34.41 | 34.59 | **28.72** | 29.06 | 23.12 | 22.86 | 62.47 |
| mini-B | 35.95 | 61.06 | 61.77 | **56.53** | 55.91 | 44.08 | 43.98 | 137.45 |
| gpt | 59.27 | 62.91 | 62.94 | 62.90 | 62.97 | 62.66 | 62.57 | |
| mlp | 3.67 | 4.14 | 4.12 | 4.12 | 4.12 | 4.05 | 4.03 | |
| granite3.1-moe:1b | 2.428 | 2.924 | 2.909 | 2.916 | | | | 4.095 |

RTX PRO 6000 (sm_120), **r37-pr 7bb03ca8b against 0205 (dce3d1584)**:

| | native | r37-pr | A/A | 0205 | 0205 + LP | 0205, DEFAULTS=0 |
|---|---|---|---|---|---|---|
| mini-h2048, ms a token | 10.34 | 24.86 | 24.95 | **15.66** | 12.83 | 41.14 |
| mini-h2048, whole run, s | 5.09 | 4.92 | 4.93 | 4.28 | 4.09 | 6.41 |
| mini-B, ms a token | 19.38 | 33.78 | 33.69 | **29.08** | 23.36 | 101.23 |
| mini-B, whole run, s | 5.43 | 5.32 | 5.33 | 5.04 | 4.65 | 10.97 |

- r37-pr's mini-h2048 row on sm_120 is a series that settled in the simulator, so its gain is the choice of side and the marks together.
- mini-B on sm_120, 12 series x 8 runs a variant: all settle on the card in every variant; settled run r37-pr 5.36, 0205 5.03, HELPKEEP 5.04, native 5.45 s.
- 0205 without a switch gives HELPKEEP's figure. gpt, mlp and granite do not move.

**Output.** Kept (settled) runs on the card print native's output in every row. Runs that take the simulator's path can differ: DEFAULTS=0 (mini-h2048, gpt and mlp, 0 of 5
equal), r37-pr's mini-h2048 on sm_120, and one trial round each of gpt and mlp on main (4 of 5). On sm_120 `tieverify.py` was run on mini-h2048 and mini-B:
the simulator's runs part from native at step 41 of mini-h2048 where native's own two best logits are 1 ulp apart (a tie); everything else is equal. gpt, mlp and
the A10G's DEFAULTS=0 rows were not put through it.

mini-B with a10g simulated on the RTX PRO 6000 (the ended-trial rows) printed a second token sequence in 4 of the runs, in every tree. In a separate set of 14
runs a tree (`tie-a10g-on-120.tsv`; r37-pr 63ba63434, which has no 0205, and 0205) it is a tie: it parts at step 12, where native's two best logits are 1 ulp
apart. In the same set 6 of 14 runs of **each** tree have a logit 15 to 17 ulp from native's with native's tokens, over the tool's limit of 8. As r37-pr has it
as often, it is not 0205's; its cause was not looked for (native there is the RTX PRO 6000, not an A10G).

## With part B's CARDMEM

MEMTRACK's lazy pulls, once started, switch off THIN's and CARDMEM's copies and fills on the card for the rest of the run (`r29thin::wanted`). With 0205 the
card policy really has MEMTRACK, so that now happens. Part B's branch adds a CARDMEM part `lazy` for it; on this branch alone the cardmem suite sets `MEMTRACK=0`.

Joint tree 3159a3fee (part B's branch with this one, before the fix for ended trials), A10G: the cardmem suite 10 of 10, the whole main stand-in suite with step
205 3 of 3. An earlier joint tree (e7ce0b75d) failed the cardmem suite's step 7; that was the suite's own check, which part B corrected.

## Proofs

The A10G, `scripts/r37-helpkeep/proofs.sh`, 140 files against r37-pr 07780593a; for 8cd1eb7a1 the 140 files ran on the RTX PRO 6000 against 49c911344.

| | 0205 final, ddadba575 | r37-pr 49c911344 (0205 folded) | r37-pr 8cd1eb7a1 (with 0202, 0203, 0211) |
|---|---|---|---|
| "does not apply" lines, `check.sh`, lint | 0, ok, ok | 0, ok, ok | 0, ok, ok |
| unit tests | 210 of 210 | 211 of 211 | 214 of 214 |
| stand-in suites (step 205 included) | 23 of 23 | 23 of 23 | 25 of 25 |
| 140 files, nothing set | 0 different | 0 different | 0 different |
| 140 files, `DEFAULTS=0` | 0 different | 0 different | 0 different |

ddadba575 already has r37-pr 07780593a merged in. The first version (cfdf76df3 on b142d471e) passed the same set. Step 205 fails on r37-pr without 0205, as it should
(no MEMTRACK; the bound does not end the run). This branch was merged with 8cd1eb7a1 after these runs; its `turbo/` is identical to 8cd1eb7a1's.
The timed rows above ran on earlier trees, named with each table: they were not repeated on 49c911344.

Rows on 8cd1eb7a1, A10G, one series of 5 runs (a sanity check, not timed rows; `sanity-8cd1eb7a1-a10g.tsv`): settled runs of mini-B 7.49 and 7.51 s (native 7.03, 7.10),
of mini-h2048 6.47 and 6.41 s (native 6.31, 6.35), all launches on the card, none failed. mini-B prints native's tokens in 5 of 5 runs. mini-h2048 does in its
settled runs and not in runs 1 to 3; run 2, all on the card, has differed in every tree measured in this part, main's too. Put through `tieverify.py` on this
tree (2 series of 4), runs 1 to 3 are ties (native's two best logits 0 to 3 ulp apart where they part) and run 4 is native's.

## Not tested

- ROUTE_FIRSTUSE together with 0205 (measured without 0205 only).
- The refused-kernels case with `DEFAULTS=0`, and on sm_120; the steady record in that case was edited by hand.
- What part B's lazy part gains beside 0205 (part B's document).
- Timed rows (2 warm, 5 kept, A/A) on 49c911344 or 8cd1eb7a1.
- 0205 on a real model of Qwen4's size, AMD cards, several cards.
- mlp, gpt and Ollama on sm_120.

Seen, not looked into: the 6-layer GPT's first run from an empty cache takes 213 to 216 s on the A10G in every variant, main's too; native takes 5.4 s.

## Data and scripts

`docs/helpkeep-r37-data/`: `settle-*` (settling series), `rows-*` and `ollama-*` (timed rows), `steadycard-t4-a10g.tsv` and `t4-natural-a10g.tsv` (refused
kernels). `scripts/r37-helpkeep/`: `settle.py` runs, `tab.py`, `rowtab.py` and `ratio.py` make the tables, `slim.py` the data files, `proofs.sh` the proofs.

