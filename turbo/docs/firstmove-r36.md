# A first run that never moved to the card (round 36, part Y7)

Patch `turbo/patches/0188-firstmove.patch`. A bug fix in the router, no switch: it acts wherever `Config::route3` is on, which is the default;
`VGPU_HOST_GPU_DEFAULTS=0` is unchanged. Rig: one A10G (sm_86), 8 vCPU, driver 620.70.10, 2026-12-24. Numbers are measured there unless marked inferred.

mini-B first runs, each from an empty route directory. A normal one makes about 30,000 card launches; "never" is under 1,000, "late" 1,000 to 28,999:

| | first runs | never moved | moved late | wall s of the sets |
|---|---:|---:|---:|---|
| before | 160 | 10 | 7 | 10.07 to 12.09 |
| with 0188 | 120 | 0 | 0 | 10.07 to 10.94 |

## 1. The cause

The router lets the default run for 2,000 units and 2 s, then tries the CPU side and the card in short windows. A window ends early as "losing" once 8 or more
repeated launches cost more than 1.3 times the default's prices and 4 ms more. A kernel's first launch in a window is not counted, because it
normally pays the module's load. It does not always: when the card window opens on a kernel whose first launch loads nothing, the second launch, a counted one, pays.

Per-launch trace of a run that did not move (`launches.txt`, run 11; the trace is `scripts/r36-w7-firstmove/launches-diag.patch`, not in the product):

| launch in the window | cost | of it module load | default's price | counted |
|---|---:|---:|---:|---|
| 0, kernel 75fd5 | 0.10 ms | 0 | 0.03 ms | no (first) |
| 11, kernel 75fd5 again | 3.70 ms | 2.70 ms | 0.03 ms | yes |
| all 14 counted, up to launch 34 | 5.38 ms | 2.70 ms | 0.95 ms | window ends as losing, 4.42 ms over |
| the same without launch 11 | 1.68 ms | 0 | 0.92 ms | 0.76 ms over, would have gone on |

In a run that moved, the window opened on another kernel (run 9 of the same file) and ran to its end: 341 launches, 300 counted, about 0.14 s. The kernel it opens on depends on
where in a decode step the 2 s gate and the two windows before it end, so on a few milliseconds of timing.

After an early end the card has no price. It ranks last in the rechecks, so the run either gets to it late or ends first.

Of the 17 affected runs, 15 had this early end of the card window (`windows-*.txt`, `card:a`); with 0188 none of 120 did. The other two
(reproduce s30, final s51) had a complete card window and still tried the CPU side for 3,000 units before the card. That loads were counted in the card's price there too is inferred, not traced.

Not the cause, from the same traces: the wait for the driver's start and the libraries' load were 0 inside the card window, and the admission rules were
not what kept the launches off the card; the router's policy was.

## 2. The fix

- `Router::one_time()`: a launch that paid a module load, the driver's start or a library's load is not a sample of its policy's price. Its kernel is counted from its next launch on.
  The seconds still count against the exploration budget. The runtime calls it before a launch is queued or ends. First pushes of data are not included: a program that makes its data
  anew at every step pays those at every step.
- A window is losing only if it still loses without its one dearest launch. Second launches without a module load were seen at 3.3 ms, nearly the whole 4 ms margin.

What it can cost: a policy that loses through one launch alone runs to the end of its window instead of being cut. The ordinary limits of a window and the exploration
budget still hold. No row below shows a cost.

With `VGPU_HOST_GPU_ROUTE_LOG=1` a line `host_gpu_route_loads: unsampled=.. loads_s=..` is printed. Unit test: `test_turbo_firstmove_r36.cpp`, 6 cases.

## 3. First runs, set by set

Before and after alternated within a set. Every run rc 0, no failed card launch. Uncounted warm-up runs are in the data as series -1.

| set | before: runs / never / late | wall s, range (mean) | after: runs / never / late | wall s, range (mean) |
|---|---|---|---|---|
| reproduce | 40 / 4 / 3 | 10.19 to 12.09 (10.73) | | |
| first | 40 / 4 / 1 | 10.13 to 11.84 (10.71) | 40 / 0 / 0 | 10.20 to 10.80 (10.53) |
| missed | 20 / 0 / 0 | 10.22 to 10.79 (10.54) | 20 / 0 / 0 | 10.08 to 10.80 (10.53) |
| final (merged with r36-pr2 at 577d77207) | 60 / 2 / 3 | 10.07 to 11.85 (10.64) | 60 / 0 / 0 | 10.07 to 10.94 (10.56) |

The rate varies between sets: the "missed" set had none in 20 without the fix. The median first run is hardly changed (10.60 against 10.52 s in "first"); what goes is the slow tail.
A first run is still about 4.6 s over native: the gate and the simulator's part, not this bug (turbo/docs/torchfirst-r36.md).

## 4. What follows a missed move, without the fix

Wall s (card launches), same route directory. The rows are the affected runs of the set "final":

| first run | run 1 | run 2 | run 3 | run 4 |
|---|---|---|---|---|
| never moved, s12 | 11.85 (58) | 10.07 (0) | 12.16 (32,253) | 6.77 (62,438) |
| never moved, s19 | 11.79 (18) | 10.08 (0) | 12.23 (32,261) | 6.84 (62,438) |
| moved late, s13 | 11.14 | 6.77 | 6.78 | 6.34 |
| moved late, s51 | 10.94 | 6.76 | 6.67 | 6.70 |
| moved late, s56 | 10.76 | 6.73 | 6.72 | 6.33 |
| normal, median of 20 | 10.54 (mean) | 6.71 | 6.67 | 6.67 |

A run that never moved settles on the CPU side, so run 2 is a whole CPU run, run 3 tries the card, and only run 4 is on it. The miss costs about 10 s over
the first three runs, most of it after run 1.

## 5. Runs 1 to 5

Median wall s of 3 series (short programs 5), off / off again (A/A) / with 0188; native is one series. Ranges and card launches: `rows.md`.

| program | run 1 | run 2 | run 3 | run 4 | run 5 | native |
|---|---|---|---|---|---|---|
| mini-B | 10.47 / 10.58 / 10.43 | 6.69 / 6.72 / 6.63 | 6.63 / 6.60 / 6.59 | 6.67 / 6.60 / 6.65 | 6.66 / 6.62 / 6.61 | 5.86 to 5.95 |
| mini-h2048 | 6.70 / 6.69 / 6.66 | 5.64 / 5.57 / 5.61 | 6.17 / 6.16 / 6.17 | 5.57 / 5.57 / 5.56 | 5.58 / 5.55 / 5.14 | 5.42 to 5.45 |
| resnet18 | 4.07 / 4.05 / 4.05 | 4.02 / 4.07 / 4.00 | 4.01 / 4.05 / 4.00 | 4.03 / 4.01 / 4.00 | 4.02 / 4.02 / 4.00 | 3.88 to 3.95 |
| 6-layer GPT | 215.61 / 215.49 / 215.99 | 5.41 / 5.36 / 5.35 | 7.14 / 7.17 / 7.12 | 5.38 / 5.34 / 5.33 | 5.34 / 5.35 / 5.38 | 5.41 to 5.43 |
| sc_gpu | 0.725 / 0.728 / 0.732 | 0.692 / 0.690 / 0.695 | 0.759 / 0.763 / 0.769 | 0.720 / 0.721 / 0.727 | 0.493 / 0.498 / 0.487 | 0.531 to 0.587 |
| 3DCONV | 0.696 / 0.695 / 0.696 | 0.400 / 0.399 / 0.403 | 0.561 / 0.559 / 0.557 | 0.397 / 0.401 / 0.399 | 0.397 / 0.397 / 0.402 | 0.512 to 0.571 |

No change to claim in the later runs. The 5.14 of mini-h2048 is not one: single runs of 5.16 and 5.18 occur in the A/A too. sc_gpu with 0188
was 3 to 10 ms above the off rows in runs 1 to 4, so it was run again with 30 series each on the merged trees (`dense.jsonl`): the paired median differences to either
off row are at most 1.1 ms in runs 1 to 4 and -2.1 ms in run 5, those between the two off rows up to 3.4 ms. No cost. The GPT's 215 s is its first run in the simulator (TORCHFIRST is off).

## 6. Outputs

- Token ids, tie-aware: mini-B 26 ok and 1 tie of 27 (the tie is a run without the fix, native gap 2 ulps), mini-h2048 27 ok of 27, none bad.
- sc_gpu and 3DCONV: the same text as native in every run.
- GPT and resnet18 are not native's bits, with or without the fix, and differ by the same amounts: GPT losses equal, tensors within 1.7e-05; resnet18 within 1.1e-04 (`outputs.txt`).

## 7. Proofs

On the A10G, the branch merged with r36-pr2 at 8d07a858c (0190 included) against that base, both Release with LTO off:

| proof | result |
|---|---|
| unit tests | 196 of 196, `test_turbo_firstmove_r36` among them |
| stand-in suites | 20 ok, 0 failed |
| 140 files, nothing set | 140 compared, 0 different, no failed run |
| 140 files, `VGPU_HOST_GPU_DEFAULTS=0` | 140 compared, 0 different, no failed run |
| `apply.sh`, `check.sh`, `turbo-lint.sh` | all patches apply, 615 files, ok |

There is no switch, so no proof with one on. 12 more mini-B first runs on this tree (`last.jsonl`): all moved, 10.25 to 10.77 s, 29,829 to 30,135 card launches. They are not in the 120 above.

## 8. Not tested

- Another card, and first runs of programs other than those above. The bug is about timing, so a program that never showed it may still have it.
- `VGPU_HOST_GPU_TORCHFIRST=1`, where a first run starts on the card and does not depend on this window.
- The rows of section 5 are from the branch before its merges with r36-pr2 (7ab73b8bc); the dense sc_gpu rows and the set "final" is from the first merge.
- The price of the card in the two affected runs with a complete window (section 1).

## 9. Files

`scripts/r36-w7-firstmove/`: `first.py` (series of runs), `windows.py` and `units.py` (readers of the log and of the trace), `rows.sh`, `proofs.sh`. Data in `docs/firstmove-r36-data/`.
