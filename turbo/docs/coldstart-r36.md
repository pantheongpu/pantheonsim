# Round 36 part Q (patch 0152): COLDSTART, SECONDRUN and AFTERRUN on sm_100 and later

On cards from sm_100 on, the driver finishes ("finalizes") each new cuBLAS kernel on its first use; the first one takes about 8.7 s, later runs find
it cached. Two older switches move that work into a helper process. This part asked whether they can be on by default, and added a third.

**Decision: all three stay off unless set.** They are opt-in options for one case: repeated runs of the same program on your own sm_100+ card.
With the switches unset, patch 0152 changes neither the times nor the output bytes that were checked.

Rig: RTX PRO 6000 Blackwell Server Edition (sm_120), driver 620.70.10, 16 vCPUs, 2026-12-23. Data: `docs/coldstart-r36-data/`. Scripts: `scripts/r36-coldstart/`.

## The options

| switch | what it does | after the program exits | measured |
|---|---|---|---|
| `VGPU_HOST_GPU_COLDSTART=1` (0139) | a helper finalizes cuBLAS kernels while the program already runs; it is stopped at exit | nothing | first run much shorter, a later run longer; 10 runs in all: -4.8% to +2.4% |
| `VGPU_HOST_GPU_SECONDRUN=1` (0132, 0150) | at exit, an idle-priority helper finalizes what the run left over | a helper for up to 31 s, up to 692 MiB of card memory | with `VGPU_HOST_GPU_ALL=1`: about 12 s saved, once per program |
| `VGPU_HOST_GPU_AFTERRUN=1` (0152) | COLDSTART's helper may finish after exit; with ALL on it also turns SECONDRUN on | as SECONDRUN; mini-B 6.5 s | with COLDSTART: -18.6% on one row over 10 runs, nothing reliable on another |

When to turn them on:
- **ALL on, the same program run several times, with pauses between runs:** SECONDRUN. The second run drops from 19.6 s to 4.9 s.
- **The first run's waiting time matters:** COLDSTART. Expect one of the next runs to pay for it, unless AFTERRUN is on too.
- **Leave them off** when others use the card (the helper holds card memory), when runs follow each other at once (a run started while the helper works
  gains nothing), and below sm_100, where there is nothing to finalize.

AFTERRUN and SECONDRUN do nothing after an Ollama run: Ollama kills its runner, so no exit step runs.

## Times

Whole-run seconds, median [min, max] of 3 series, each from an empty cache, runs back to back. `base` is r36-pr2 ab5afe530 without 0152; `off` is this branch
with nothing set, and its A/A repeat is beside it. Tree: 0877be1b8. No image was refused and no run failed (459 runs).

| row | base | off | off, A/A | COLDSTART | COLDSTART + AFTERRUN |
|---|---|---|---|---|---|
| mini-B, runs 1-10 | 80.32 [79.89, 81.09] | 80.88 [80.49, 81.63] | 81.14 [80.07, 81.19] | 82.83 [81.60, 85.84] | 80.49 [75.55, 80.71] |
| mini-B, run 1 | 21.26 | 20.96 | 21.30 | 8.09 | 8.31 |
| mini-h2048, runs 1-10 | 55.27 [55.17, 55.71] | 55.39 [55.38, 55.69] | 55.74 [55.41, 55.83] | 52.73 [52.65, 52.73] | 45.10 [45.05, 45.32] |
| mini-h2048, run 1 | 17.09 | 17.11 | 17.14 | 4.43 | 4.43 |
| granite3.1-moe:1b, runs 1-7 | 35.90 [35.86, 36.41] | 36.14 [36.13, 36.32] | 36.14 [36.10, 36.17] | 32.12 [31.91, 32.12] | 31.08 [30.87, 31.11] |
| granite3.1-moe:1b, run 1 | 14.87 | 14.92 | 14.95 | 8.80 | 8.80 |

Switches off, the branch is within 0.7% of base on every row, about what the A/A repeats differ by.

**COLDSTART moves the cost, it does not remove it.** Its helper is stopped at every exit, so the finalizing comes back in a later run: run 3 on mini-B (15.2 s
instead of 6.7 s), run 2 on mini-h2048 (18.9 s instead of 8.9 s). On mini-B it also adds a second trial of the card by the router (about 12 s). That is why it is not a default.

**mini-B with AFTERRUN is not a gain to count on.** Before the last merge the same series took 74.13 s [73.68, 75.37] against base's 78.87 s. On the merged tree it is level with base.
The router's plans are the same in both; the second card trial had about 4.3 s more one-time driver time in 3 of the 6 series with COLDSTART, against
none of 6 before. The cause was not found. It could be chance or the merge; no series without a switch shows it.

mini-h2048 with ALL, the helper waited for before the next run:

| variant | run 1 | run 2 | run 3 |
|---|---|---|---|
| off | 20.49 [20.46, 20.53] | 19.65 [19.57, 19.70] | 17.73 [17.65, 17.83] |
| off, A/A | 20.50 [20.50, 20.54] | 19.63 [19.56, 19.67] | 17.66 [17.63, 17.84] |
| COLDSTART | 20.02 [19.97, 20.06] | 19.39 [19.34, 19.42] | 11.47 [11.46, 11.50] |
| SECONDRUN | 20.67 [20.63, 20.69] | 4.85 [4.84, 4.86] | 4.83 [4.82, 4.83] |
| AFTERRUN (brings SECONDRUN) | 20.62 [20.60, 20.67] | 4.86 [4.86, 5.19] | 4.85 [4.83, 4.86] |
| AFTERRUN + COLDSTART | 20.05 [19.95, 20.08] | 4.91 [4.91, 4.98] | 4.94 [4.92, 4.95] |

### Longer series (tree before the last merge)

ALL back to back, so the helper still works when run 2 starts:

| variant | run 1 | run 2 | run 3 | run 4 | all |
|---|---|---|---|---|---|
| off | 20.50 | 19.66 | 17.66 | 4.79 | 62.61 [62.59, 62.67] |
| SECONDRUN | 20.60 | 19.50 | 5.85 | 4.84 | 50.78 [50.76, 51.33] |
| AFTERRUN | 20.62 | 19.78 | 5.94 | 4.89 | 51.20 [51.10, 51.48] |

Run 2 gains nothing, and without a switch the program reaches the same 4.8 s at run 4. The saving is about 12 s once, not per run.

granite, 14 runs: off 58.92 [58.91, 58.93], COLDSTART 55.59 [55.50, 55.76], with AFTERRUN 56.63 [56.50, 56.70]. Both variants have two or three slower runs
(4.1 s) in the middle and settle by run 11. From there they are about 2% slower per run than off (3.35-3.39 s against 3.29-3.31 s); cause not found.

### DEFAULTS=0 and llama3.1:8b (first tree of this part, not repeated)

| row | off | `VGPU_HOST_GPU_DEFAULTS=0` |
|---|---|---|
| mini-B, runs 1-7 | 62.83 | 125.11 |
| mini-h2048, runs 1-7 | 44.21 | 664.06 |
| mini-h2048 with ALL, run 1 / 2 / 3 | 20.44 / 19.55 / 17.57 | 622.99 / 613.59 / 615.73 |
| granite, run 1 / 2 / 3 | 14.75 / 3.76 / 3.28 | 56.97 / 5.13 / 121.06 |
| llama3.1:8b, run 1 / 2 / 3 | 12.99 / 7.17 / 5.78 | 66.17 / 7.78 / 56.90 |

None of the switches changes llama3.1:8b's times (all within 0.4% of off).

## What the helper costs after exit

| row | after run 1 | after run 2 | after run 3 |
|---|---|---|---|
| mini-h2048 with ALL, SECONDRUN or AFTERRUN | 30.6-30.8 s, 690-692 MiB | 0.4 s, 594 MiB | 0.4 s, 594 MiB |
| the same, AFTERRUN + COLDSTART | 23.7-23.9 s, 690-692 MiB | 0.4-0.5 s, 594 MiB | 0.4 s, 594 MiB |
| mini-B, AFTERRUN + COLDSTART (first tree) | 6.5 s, 598 MiB | none | 3.4-4.2 s, 594 MiB |

## What patch 0152 changes

- **AFTERRUN.** Shapes that COLDSTART's helper did not finish are queued at exit for SECONDRUN's helper. SECONDRUN, when not set itself, is on while AFTERRUN and ALL are.
- **No second helper.** A run whose shapes an earlier helper is still finishing waits for that helper instead of starting its own.
- **The router waits for helpers.** While a helper works, a trial of the card is put off (at most 3 runs a policy), and a trial that waited on a helper is
  not priced when the wait can explain its loss (once a policy, twice with AFTERRUN).
- **Programs too short for COLDSTART.** Without AFTERRUN, a run that ends before its helper finished one shape leaves the file `secondrun/cs/short` in the
  history directory. The next run that warms finalizes in the process, then removes the file. Without this, mini-B's helper was stopped at every exit
  and the router settled on the slower CPU plan (6.2 s a run instead of 5.7 s).

Summary line `host_gpu_afterrun:`; `deferred=` on `host_gpu_coldroute:`. Unit test `test_turbo_afterrun_r36`.

## Output checks and proofs

On the merged tree, on the rig (`proofs.txt`, `verify.txt`):
- `apply.sh` 0 "does not apply"; `check.sh` 615 files; lint clean; unit tests 172 of 172; stand-in suites 17 of 17.
- 140-file comparison against base: 0 different with the switches unset, with DEFAULTS=0, and with COLDSTART and AFTERRUN on.
- Tie-aware comparison with native: mini-B 143 ok and 9 ties, mini-h2048 152 ok, mini-h2048 with ALL 56 ok, none wrong. granite's text equals native's in all 105 runs.
- DEFAULTS=0 (first tree): granite's run 3 gave a text different from native in all 3 series. That setting turns 0152's switches off as well.

## Not tested

- Any other sm_100+ card, the RTX 5090 included. A rented one could not be used: the container refused userfaultfd and the driver did not start.
- What the helper after exit does to another program on the same card.
- On the merged tree: the DEFAULTS=0 timings, llama3.1:8b, the 14-run and back-to-back series.
- The torch rows on sm_86: the RTX 3080 Ti runs were dropped because the card refused torch's images there (since fixed by 0155) and CI jobs overlapped.
  granite there showed no difference with the switches off (3 repetitions).

A known timing flake, not from this patch: step 78 of the `stub` suite, looped alone on server3, failed 5 of 59 times on main and 6 of 59 on this branch. Step 129 failed on both
trees there too (main 2 of 3, this branch 3 of 3). Both passed on the rig.
