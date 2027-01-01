# TORCHFIRST knows the card's architecture (round 36, part T7)

`VGPU_HOST_GPU_TORCHFIRST=1`, patch `turbo/patches/0183-torchfirst2.patch` on top of 0176 (`turbo/docs/torchfirst-r36.md`). Same switch, still off unless set.
Rig: one RTX PRO 6000 (sm_120), 16 vCPU, driver 620.70.10, torch with CUDA 13.0, 2026-12-24. CUTVER is on by default there. All numbers are measured on it unless marked inferred.

Whole-run seconds of runs 1 to 4 added up, from empty route, driver and Triton caches. Median of 3 series; "0176" is the switch before this patch, 2 series.

| simulated card | program | unset | 0176 on | **0183 on** | run 1, unset -> 0183 |
|---|---|---|---|---|---|
| a10g | mini-B | 46.17 | 59.59 | **38.92** | 20.98 -> 20.41 |
| a10g | mini-h2048 | 32.84 | 46.33 | **27.96** | 16.77 -> 17.29 |
| a10g | encoder inference | 18.89 | 14.82 | **16.53** | 11.96 -> 10.79 |
| a10g | MLP training | 41.72 | 40.99 | 41.81 | 12.34 -> 12.52 |
| a10g | 6-layer GPT training | 330.88 | not run | 335.29 | 123.50 -> 123.53 |
| a10g | resnet18 | 19.39 | 19.25 | 19.30 | 10.79 -> 10.71 |
| t4 | mini-B | 48.84 | 61.56 | **41.25** | 21.62 -> 20.94 |
| t4 | mini-h2048 | 33.85 | 47.25 | **29.17** | 16.93 -> 17.66 |
| t4 | encoder inference | 32.27 | 32.89 | 32.32 | 13.18 -> 13.17 |
| t4 | MLP training | 45.16 | 43.99 | 45.58 | 16.77 -> 16.96 |
| t4 | 6-layer GPT training | 775.22 | not run | 776.80 | 193.54 -> 194.04 |
| t4 | resnet18 | 19.48 | 19.46 | 19.43 | 10.81 -> 10.82 |
| rtx-pro-6000-server | mini-B | 37.97 | 0176's rule | **33.57** | 20.67 -> 19.07 |
| rtx-pro-6000-server | mini-h2048 | 28.93 | 0176's rule | 29.64 | 16.75 -> 17.88 |
| rtx-pro-6000-server | encoder inference | 16.30 | 0176's rule | **13.16** | 10.71 -> 7.64 |
| rtx-pro-6000-server | MLP training | 21.55 | 0176's rule | **17.86** | 12.45 -> 8.96 |
| rtx-pro-6000-server | 6-layer GPT training | 116.92 | 0176's rule | **21.62** | 104.52 -> 9.32 |
| rtx-pro-6000-server | resnet18 | 16.22 | 0176's rule | 16.17 | 7.93 -> 7.94 |

Every run, with ranges, A/A and native: `torchfirst2-r36-data/tables.md`. The A/A pairs (a10g, 2 series) differ by at most 0.3 s in the sum.

Where it still costs something:

- **mini-h2048 on the card's own profile loses 0.7 s over four runs** (28.93 -> 29.64; run 1 +1.1 s, run 4 +0.8 s for a trial of the default). That is 0176's rule, not changed here.
- **mini-h2048 with an older card simulated pays 0.5 to 0.7 s in run 1** for reading 280 MiB of card images to judge its kernels, and gets 5.4 s back in run 2.
- The encoder on a10g is 1.7 s behind 0176 over four runs, because the run first watches for 0.5 s of simulator time. The MLP is 0.8 s (a10g) and 1.6 s (t4) behind 0176, which reached
  a good plan sooner at the price of a first run 6 to 7 s slower than unset.
- GPT on a10g: 330.88 [329.97, 335.94] against 335.29 [330.73, 335.66]. The plans are the same; run 3 takes about 80 or 85 s in both variants.

## 1. Why 0176 lost with an older card simulated

- The card then runs its own sm_120 build of torch's kernels, and turbo refuses two forms there: ENDCOLLECTIVE (gatherTopK, cub's select sweep, LogSoftMax, the layer norm's backward)
  and a `CALL.ABS` through a register that needs patch 0085 (`reduce_kernel` sum). Patches 0069 and 0085 admit them only in the simulator's own image.
- The run was on the card from launch 0, so by mini-B's first refused launch, the 109th at 21.4 s, it had loaded 338 MiB of whole modules in 13.5 s. CUTVER cuts only when the simulated card
  is sm_100 or newer.
- Going back waited for 64 changes of side. In mini-B those took about 3.7 s and moved 20.9 GiB. The loads were the larger cost.

**Run 2 was slow because run 1's cuBLAS warm-up was cut short.** Main asked for a proof. Run 1 with 0176 on and run 1 unset each left a cache directory. Run 2 (switch unset) then ran from every pair
of route record and driver compute cache (`warm2x2.jsonl`, 2 rounds, tree before this patch):

| record from | driver cache from | mini-B run 2, s | warm-up in run 2, s | h2048 run 2, s | warm-up in run 2, s |
|---|---|---|---|---|---|
| 0176 on | 0176 on | 14.31, 13.64 | 10.16, 9.50 | 10.33, 10.23 | 8.40, 8.32 |
| 0176 on | unset | 5.78, 5.75 | 0.55, 0.55 | 4.05, 3.62 | 0.91, 0.52 |
| unset | 0176 on | 6.41, 6.33 | 0.00, 0.00 | 14.30, 14.46 | 8.00, 8.26 |
| unset | unset | 6.35, 6.30 | 0.00, 0.00 | 8.98, 8.94 | 0.52, 0.52 |

With 0176's record, the full driver cache alone takes 6 to 8.5 s away. So the new rule leaves a run it does not move completely alone, and its warm-up finishes.

## 2. The rule

At the first launch the driver is up, so the card's architecture is known.

- **Same as simulated:** 0176's rule, the card from the first launch.
- **Another:** the run is the cold run it is without the switch, and is watched. After 0.5 s of simulator time or 1,900 launches (the router's own gate is at 2,000), every kernel seen so far is judged
  against the card's image, and each new one from there on. This reads images; it loads no module and moves no memory. Then, at each launch until the router's gate:
  - **Go:** the simulator's seconds in admitted kernels cover the estimated load of their modules plus twice what the refused launches would move. The rest of the run is the card's and the next
    run is planned as the card's.
  - **Out:** the refused launches alone would cost three times the run so far. The card is not explored in this run, and not tried in later ones.
  - **Wait:** neither.
- Constants: 0.06 s per MiB of image for sm_100 and newer cards (measured 0.04 to 0.13 here), 0.005 for older ones (inferred); 6 GB/s for memory coming back, the router's own prior.
- On the card, in both cases, each refused launch is charged the memory it brings back. The run goes back when that passes 0.5 s plus what the simulator is predicted to have taken since. 0119's
  64-change rule stays, counted from the move. (Counted from the start it sent the encoder back at once: its cold phase already had hundreds of changes from cuBLAS.)

What it decided here: encoder on a10g Go at launch 291; mini-B and h2048 Out; MLP and GPT, and the encoder on t4, Wait. The gain in mini-B and h2048 is the card trial that later runs no longer make.

**Why GPT on a10g waits.** Run 2's card trial shows the card policy at 5.9 s a step against 9.1 s, but moving 585 GiB. 402 refused launches with up to 1.8 GiB live put cost and gain close together, and the
unset sequence reaches 42 s by run 4. A margin low enough to move GPT is too close to call for the others.

## 3. Correctness

- 216 switch-on and 216 unset runs over the three profiles: 0 failed launches, 0 refused module loads, 0 non-zero exits.
- Token ids of all 144 mini runs pass the tie-aware check against native; 7 of them go through a tie, 3 unset and 4 with the switch.
- Losses and final tensors are as far from native with the switch as without, worst 7.7e-4 and 2.8e-3 (both the MLP, both variants; `verify-*.tsv`).

## 4. Proofs

| | unset | TORCHFIRST=1 | DEFAULTS=0 |
|---|---|---|---|
| **merged tree 671b134fd** (r36-pr2 11d26ef0a): unit tests | 201 of 201 | 201 of 201 | |
| stand-in suites | 20 ok, 0 failed | 20 ok, 0 failed | |
| 140 files against r36-pr2 7ab73b8bc | 0 different | 0 different | 0 different |
| before the merge, 47422728f: unit tests | 193 of 193 | 193 of 193 | |
| stand-in suites | 19 ok, 0 failed | 19 ok, 0 failed | |
| 140 files against r36-pr2 7ab73b8bc | 0 different | 0 different | 0 different |

apply.sh: no "does not apply". check.sh: 615 files. turbo-lint: ok.

The rows above ran on 7c5ccec5a, before the merge. On the merged tree one series was repeated (`merged-*.jsonl`), runs 1-4 added up, unset -> on: a10g mini-B 45.9 -> 39.1, mini-h2048
32.6 -> 28.0, encoder 17.6 -> 15.2, MLP 41.3 -> 41.5; own profile encoder 15.0 -> 11.5, mini-h2048 29.0 -> 29.7. The decisions are the same.

## 5. Recommended default

On, for the cards measured here. No row loses more than 0.7 s over four runs outside the GPT rows' own spread, and the rows that gain do so by 2.4 to 95 s over those runs.
Before it is a default everywhere, the A10G rows of 0176 should be repeated with this patch (section 6).

## 6. Not tested

- **An A10G or any other card than this one.** On its own profile an A10G takes the same path as this card on its own; the switch now acts at the first launch instead of at start.
- **An older card simulating a newer one** (an H100 on an A10G), and an older card simulated on an A10G (0176's simulated T4). The load constant for cards before sm_100 is inferred.
- Several cards, Ollama and other programs without libtorch (the switch does not act), CUTVER off, runs after the fourth.
- A program that moves to the card and then meets refused launches: the going-back rule is covered by the unit test only; no row here reached it.

## 7. Admitting the two refused forms in the card's own build: measured, NOT in this branch

A draft switch, `VGPU_HOST_GPU_CARDBUILD=1`, admits ENDCOLLECTIVE and the bounded `CALL.ABS` to `__assertfail` when the card runs its own build of the module. It has unit tests, verify runs and
rows, but no stand-in or 140-file proof, and it is on no branch.

**The first draft was wrong, and the reason concerns more than this switch.** With cub's select sweep admitted, `torch.nonzero` returned wrong values and the operator check then hung until its time
limit. Under verify all 2,208 launches of it (1,104 on each simulated card) differed; most wrote a count 2,112 too low, the others were off by a few more. cub picks its tile sizes by architecture: the host side dispatches for the simulated one,
and the kernel of another build has its own architecture's. The second draft refuses every kernel of cub and thrust.

- Today those tile-sized kernels (select sweep, radix onesweep, reduce-by-key) stay off an sm_120 card that simulates an older one only because they contain ENDCOLLECTIVE. No rule names them.
- The cub kernels that do run there today (reduce, radix histogram and single-tile sort, compact init) gave exact results: 48 of 48 operator checks on a10g (`scripts/r36-w7-torchfirst2/cubops.py`).
- Builds before sm_100 may hold the same kernels without ENDCOLLECTIVE, so an A10G that simulates another architecture may run them. That was not tested.

Second draft, on a10g and t4:

- cubops.py: 48 of 48 exact on each card, under ALL=1 and under TORCHFIRST=1.
- Verify, 344 launches of the admitted kernels: gatherTopK, the layer norm's backward and `reduce_kernel` sum have the simulator's bits; LogSoftMax differs by at most 1.3e-7. None is outside
  tolerance (`cardbuild-verify.tsv`).

a10g, seconds, median of 3 series, 0 failed launches, tokens and tensors as in section 3 (`cardbuild-tokens-a10g.tsv`):

| program | unset, run 1 | CARDBUILD | + TORCHFIRST | unset, runs 1-4 | CARDBUILD | + TORCHFIRST |
|---|---|---|---|---|---|---|
| 6-layer GPT training | 123.50 | 123.14 | **20.96** | 330.88 | 150.82 | **43.83** |
| MLP training | 12.32 | 12.40 | 20.63 | 41.66 | 42.53 | **34.64** |
| encoder inference | 11.94 | 11.89 | 10.73 | 18.81 | 18.81 | 16.38 |
| mini-B | 20.61 | 20.95 | 20.45 | 45.66 | 45.83 | 38.81 |
| mini-h2048 | 17.04 | 16.63 | 17.67 | 33.14 | 32.67 | 28.26 |

- The unset GPT row is the one of the first table. MLP's first run gets 8.3 s slower with both switches: the estimate of its module loads is too low.
- On t4, GPT gains less (775 s unset, 685 to 704 s with either). The other t4 rows are incomplete, the runs were stopped after 1 or 2 series (`cardbuild-t4.jsonl`).
