# Round 35 part A: router runs and COLDSTART's finalization (patch 0145)

Switch: `VGPU_HOST_GPU_COLDROUTE` (read through `r28_env`, **on in 0090's list**). `VGPU_HOST_GPU_COLDSTART` (patch 0139) **stays off by default**.

## The problem

With COLDSTART on, the sm_120 driver's finalization of new cuBLAS kernels (about 8.7 s for a process's first product with an empty cache, 0.33 s cached)
moved out of run 1 into later runs. There it landed in route3's trials: in SAFEWARM's start-thread hold (counted in the run's one-time seconds, so the
one-time-alone bound ended card trials), in warm-thread enqueues, or in the cold run's window scores, which then predicted the default policy out.
r34 saw mini-B settle on cpu (+9% from run 5).

## What 0145 does

1. With COLDSTART on, SAFEWARM's hold skips a recorded shape that no helper has finalized yet (no `<history>/secondrun/done/L<hash>` mark). The warm thread
   and its helper finalize it outside the process instead.
2. Each warm's enqueue is timed. An enqueue of 0.25 s or more (`_FINAL_S`) is a driver finalization. Those seconds are kept out of route3's
   one-time-alone bound and out of the run's whole-run price (`Meter::set_held`).
3. A cold run that held at least 1% of its wall (and at least 0.05 s) on finalization or helpers drops its card-side window scores
   (`Session::untrust_card_scores`). Route3 then tries the default instead of predicting it out.
4. A card that the cold run never scored, and whose one trial ended close (end ratio 1.5 or less, `_CARD_RATIO`), gets a second, loose trial
   (`r3::card_loose_again` in `plan3`). This guards part C's A10G mini-B flake: there the card trial ended at 1.159 > 1.10, so cpu (9.89 s) was kept over
   card (6.31 s). `choose_steady` is not touched.
5. Opt-in `VGPU_HOST_GPU_COLDROUTE_RETRY=1`: a run that waited on COLDSTART's helpers is not priced, and its policy is tried again (at most twice, route
   table `H` line). It is off because in the pilot it made h2048 run three card trials.
6. COLDSTART set by the user runs on every card. If it is ever added to 0090's list, its default runs only on sm_100 and later (`coldstart_card_ok`),
   because on the A10G it cost run 1 about 1.5-2.5 s.

## Measurements

Rig: RTX PRO 6000 (g7e.4xlarge), simulated nvidia/rtx-pro-6000-server, 0090 defaults. Each series is 7 runs from an empty history, 5 series per variant,
rotated. Values are medians [min, max] of the per-series sums. Full tables: `coldroute-r35-data/ab1-table.md` (round 1) and `ab2-table.md` (round 2). Per-run
plans: `plans-rtx.txt`.

- base = r34-pr f46778bad.
- cs0 = this branch with COLDSTART off (= the new default).
- cs1 = this branch with COLDSTART on.
- d0 = DEFAULTS=0 (round 1).
- bcs1 = base with COLDSTART=1 (round 1).

Metric: wall_s for mini-B and h2048, first-request seconds for granite and llama (wall also given).

Round 2 (branch at fin4, ea4d3f971):

| row | variant | runs 1-3 | runs 4-7 | runs 1-7 |
|---|---|---|---|---|
| mini-B | base | 41.65 [34.52, 44.70] | 33.08 [30.90, 36.98] | 75.34 [65.43, 78.63] |
| mini-B | cs0 | 34.47 [34.37, 34.63] -17.2% | 29.86 [29.63, 29.92] -9.7% | 64.33 [64.10, 64.51] -14.6% |
| mini-B | cs1 | 21.93 [21.65, 22.53] -47.3% | 34.38 [33.88, 34.44] +3.9% | 56.19 [55.64, 56.97] -25.4% |
| h2048 | base | 41.10 [41.08, 41.35] | 15.41 [15.35, 15.47] | 56.51 [56.43, 56.72] |
| h2048 | cs0 | 30.40 [30.34, 30.71] -26.0% | 15.38 [15.30, 15.39] -0.2% | 45.78 [45.70, 46.09] -19.0% |
| h2048 | cs1 | 17.77 [17.72, 17.81] -56.8% | 15.37 [15.35, 15.39] -0.3% | 33.13 [33.10, 33.18] -41.4% |
| granite first | base | 12.50 [12.50, 12.79] | 5.56 [5.51, 6.10] | 18.28 [18.01, 18.60] |
| granite first | cs0 | 12.48 -0.2% | 5.53 -0.4% | 18.02 -1.4% |
| granite first | cs1 | 6.28 -49.8% | 5.53 -0.4% | 11.82 -35.3% |
| granite wall | base | 25.19 | 18.08 | 43.47 |
| granite wall | cs0 | 25.19 +0.0% | 18.09 +0.0% | 43.28 -0.5% |
| granite wall | cs1 | 19.60 -22.2% | 18.40 **+1.7%** | 37.99 -12.6% |
| llama first | base | 13.71 | 12.55 | 26.25 |
| llama first | cs0 | 13.68 -0.2% | 12.56 +0.0% | 26.24 -0.0% |
| llama first | cs1 | 13.71 -0.0% | 12.56 +0.0% | 26.28 +0.1% |

Control, DEFAULTS=0 (round 1; the new code is off there): mini-B 1-7 = 127.25 s, h2048 678.81 s, granite first 82.58 s, llama first 174.60 s.
Round 1's base and cs0/cs1 (fin2) are in `ab1-table.md`. On base, COLDSTART=1 made h2048 runs 4-7 +38.4% (an extra card trial); this branch removes that
(+1.2% in round 1 with fin2, -0.3% in round 2).

Where mini-B settles (round 2, 5 series each):

- base: cpu in 4/5 (6.43-6.52 s). Default in 1/5 (5.82-5.89 s), the only series where route3 tried the default.
- cs0: default in 5/5 (5.83-5.92 s). The cold run's untrusted scores let route3 try the default.
- cs1: cpu in 5/5 (6.43-6.51 s). The default's trial (run 3, 6.91-7.04 s; run 5, 6.97-7.47 s) still runs while the helper finalizes the shapes the
  warm thread meets (helper 4.0-4.4 s in those runs, outside the process). The default is measured slower than cpu.
- With `COLDSTART_EXIT=leave` (3 pilot series): 1 of 3 settled on default.

So COLDSTART still misses the goal ("no row >1% worse after run 3") on mini-B (cpu instead of default, runs 4-7 +15% against cs0) and on granite wall
(+1.7%). It stays off by default. COLDROUTE alone is a win on its own (mini-B -14.6%, h2048 -19.0% over 7 runs) and is on in 0090.

Verify (tie-aware, `scripts/r34-keepfix/tieverify.py`): every timed mini-B and h2048 row of both rounds is ok or tie. The one exception is round 1 d0 h2048
run 2 (632 s, BAD=1), which is a DEFAULTS=0 control row. Ollama rows have no verifier; their text hashes match base in every run.

### A10G (g5.2xlarge, simulated nvidia/a10g, CPUs 0-7)

Per-series plans and walls are in `coldroute-r35-data/a10g-fin4.txt`.

- mini-B, 8 series each:
  - base settles on card 8/8 (run 1 10.5-11.3 s, then about 6.8 s).
  - fin4 (COLDSTART on) also settles on card, but after extra default and cpu trials. Run 1 is 12.1-13.7 s and settled runs about 7.05 s (+3-4%).
- granite, 3 series each: fin4 run 1 is 13.1-13.5 s against 12.8-12.9 s.

Hence the sm_100 gate on COLDSTART's default.

Final head (fin5, 010ca96d4: COLDROUTE on, COLDSTART off), A10G, base and fin5 rotated. Data in `coldroute-r35-data/a10g-fin5.txt`.

mini-B, 8 series each:

- base: 7/8 settle on card (run 1 10.2-10.7 s, then about 6.8 s). base-1 is part C's flake: the cold run went to cpu, the card trial (11.9 s) ended
  above the retry ratio, and cpu was kept at 9.7-10.1 s a run.
- fin5: 8/8 settle on card at about 6.8 s.
  - The flake started in 2 series (fin5-4, fin5-7: cold run on cpu, 12.0 s). The loose second card trial settled them on card from run 4 and run 3.
  - The other 6 series are the same as base run for run.
  - No cold run held finalization on the A10G (`cold_untrusted=0`, `final_warm_s=0` in all 8), so 0145's untrust rule does not fire there.

granite, 3 series each: fin5 run 1 is 12.7-12.9 s against 12.9-13.1 s; runs 2-7 are equal (5.79-6.44 s).

## Defaults

- `VGPU_HOST_GPU_COLDROUTE`: on (in 0090's list).
- `VGPU_HOST_GPU_COLDSTART`: off. It meets the goal only on h2048, granite first-request and llama. On mini-B the default policy's trial still pays
  the helper's finalization, and the series settles on cpu.

## Not tested

- L4, T4 and other cards.
- `COLDROUTE_RETRY=1` beyond the pilot.
- `COLDSTART_EXIT=leave` beyond 3 mini-B pilot series.
- COLDSTART on the A10G with fin5 (fin4 measured it).
- Rows other than mini-B, mini-h2048, granite and llama3.1:8b.
