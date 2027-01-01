# Round 34 part D (patch 0130): SAFEWARM, the library's warms before the program's first card work

Patch 0130 (`VGPU_HOST_GPU_SAFEWARM`, off unless set), overlay file `turbo/files/include/vgpu/host_gpu_r34_safewarm.hpp` (what it does, in its
header), unit test `test_turbo_safewarm_r34`, stand-in step 10 of `run_host_gpu_warm_exit_stub.sh`. Part D's rig work was stopped before its doc
was written; this doc is part D's data (`r34-harvest/D`, rig RTX PRO 6000 g7e.4xlarge, Xeon Platinum 8559C, simulated `nvidia/a10g`) and part H's
re-measure under the tie-aware verify (turbo/docs/keepfix-r34.md). Scripts: `scripts/r34-safewarm/` (part D: `decide.sh`, `run.sh`, `run2.sh`,
`repeat.sh`, `bis.sh`, `hookrep.sh`, `nothp.py`, `granite.sh`, `sanity.sh`, `proofs.sh`, `one.sh`) and `scripts/r34-keepfix/` (part H).

## 1. Why

Patch 0125 (`VGPU_HOST_GPU_WARMLOCK`, round 33, on by default) makes patch 0061's warm thread enqueue its cuBLAS calls with the runtime's lock held,
because warms beside the program's own card work gave mini-B other token ids. The lock costs mini-B ~0.43 s of prefill (part D's decide run: dflt
1.726 s, WARMLOCK=0 1.295 s): the launching thread waits at its next card call for each warm's enqueue. SAFEWARM records every shape the warm
thread is given (`<route dir>/<program key>.warm`) and, in later runs, warms them on the driver's start thread before the start is reported done
(`=1`, hold: no card work of the program can run yet, so no lock is needed) or queues them on the warm thread at start (`=queue`).

## 2. Part D's measurements (RTX rig, simulated a10g; ab.sh, WARM 2 + ROUNDS 5 kept, order rotated; medians [min, max])

Decide (origin/main, no 0130), mini-B: dflt 6.63 s whole run, prefill 1.726 s; dflt2 6.64 / 1.728 (A/A 0.1%); DEFAULTS=0 7.05 / 2.125;
WARMLOCK=0 6.14 / 1.295 (-7.5% whole run); LIBS_WARM=0 6.61 / 1.701. The start thread sat ready 1.86 s before the program's first card need while
the 191 warms took 0.62 s in total (`host_gpu_start: thread_s=1.86`): room for every warm before the start is done.

Timing (`run.sh`, the 0130 build):

| row | variant | whole run s | vs dflt | decode tok/s | prefill s |
|---|---|---|---|---|---|
| mini-B | dflt | 6.67 [6.43, 9.73] | +0.0% | 13.9 [11.1, 14.4] | 1.729 |
| mini-B | dflt2 (A/A) | 6.63 [6.55, 9.27] | -0.7% | 14.2 [11.1, 14.5] | 1.739 |
| mini-B | old (DEFAULTS=0) | 7.10 [7.06, 7.46] | +6.4% | 14.1 [10.0, 14.3] | 2.131 |
| mini-B | sw (SAFEWARM=1) | 6.60 [6.08, 8.76] | -1.1% | 14.1 [11.1, 14.3] | **1.347** |
| mini-B | swq (=queue) | 6.67 [6.07, 8.74] | -0.0% | 14.4 [10.6, 14.4] | 1.345 |
| mini-B | wl0 (WARMLOCK=0) | 6.18 [6.07, 8.79] | -7.3% | 14.2 [11.1, 14.7] | 1.304 |
| mini-h2048 | dflt | 3.64 [3.62, 3.67] | +0.0% | 29.7 [29.1, 30.5] | 0.543 |
| mini-h2048 | dflt2 | 3.66 [3.63, 3.72] | +0.5% | 29.7 [26.3, 30.1] | 0.546 |
| mini-h2048 | old | 4.80 [4.20, 4.82] | +32.0% | 35.8 [28.8, 36.2] | 1.509 |
| mini-h2048 | sw | 3.65 [3.63, 3.67] | +0.2% | 29.9 [28.8, 30.6] | 0.547 |
| mini-h2048 | swq | 3.67 [3.63, 4.05] | +0.9% | 29.1 [26.8, 34.6] | 0.544 |
| mini-h2048 | wl0 | 3.65 [3.63, 3.88] | +0.2% | 29.6 [29.2, 33.1] | 0.546 |

SAFEWARM takes back 0.38 of the lock's 0.43 s of mini-B prefill; the whole-run medians move within the A/A spread (the first rounds of a series
carry the router's trials). Run totals from an empty route directory (2 warm + 5 kept runs): mini-B dflt 49.7 s, sw 47.2 s (-5.0%), swq 47.6 s,
wl0 46.3 s.

Verify, part D's count (final logits > 1e-2 off native's), 20 runs each (`repeat.sh`): defaults 0 (a10g) and 0 (rtx profile); SAFEWARM=1 3 and 4;
=queue 3 and 1. Part D then bisected those runs (turbo/docs/keepfix-r34.md section 7) and stopped on "a stale kept chunk". Part H found no stale chunk:
every one of those runs is the same argmax tie at decode step 12, where native's own margin is 1-2 fp16 ulps (turbo/docs/keepfix-r34.md).

## 3. Re-measure under the tie-aware verify (part H)

`scripts/r34-keepfix/rot.sh` (each variant its own route directory, 2 training runs, then rounds of one run per variant with the order rotated),
`tieverify.py` and `table.py`, the clean r34-pr 2fcfdb396 build, simulated a10g. The full tables, with every variant's verdicts: turbo/docs/keepfix-r34.md
section 5. Summary (medians [min, max] of the kept runs; vs dflt = change of the median):

| rig, row, rounds | dflt prefill s | sw prefill s | vs dflt | wl0 prefill s | dflt2 (A/A) | sw decode vs dflt | sw verify: ok / tie / BAD | dflt verify | wl0 verify |
|---|---|---|---|---|---|---|---|---|---|
| A10G mini-B, 20 | 0.845 [0.839, 1.593] | 0.539 [0.532, 1.585] | **-36.2%** | 0.643 | +0.2% | +0.4% | 20 / 0 / 0 | 18 / 2 / 0 | 4 / 16 / 0 |
| A10G mini-h2048, 10 | 0.759 [0.755, 0.971] | 0.495 [0.485, 0.764] | **-34.8%** | 0.596 | +0.2% | +3.3% | 10 / 0 / 0 (8 bit-exact) | 10 / 0 / 0 | 10 / 0 / 0 |
| RTX mini-B, 10 | 1.728 [1.275, 4.903] | 1.177 [1.086, 3.654] | **-31.8%** | 1.207 | +0.1% | +1.0% | 9 / 1 / 0 | 10 / 0 / 0 | 10 / 0 / 0 |
| RTX mini-h2048, 8 | 0.536 [0.525, 0.543] | 0.531 [0.523, 0.541] | -0.8% | 0.536 | +0.5% | -1.1% | 8 / 0 / 0 | 8 / 0 / 0 | 8 / 0 / 0 |
| RTX mini-B, 20 (verify only) | | | | | | | 20 / 0 / 0 | 20 / 0 / 0 | 15 / 5 / 0 |

Ollama rows on the A10G (`scripts/r30-fold/ab.sh` with VARS native,dflt,dflt2,old,sw: simulated a10g, vCPUs 0-7, 2 warm + 5 kept rounds, order rotated, `scripts/r30-fold/table.py`):

| row | variant | whole run s | vs dflt | decode tok/s | first token s | = native text |
|---|---|---|---|---|---|---|
| granite3.1-moe:1b | native | 4.88 [4.86, 4.89] | -22.6% | 414.3 | 1.52 | 5/5 |
| granite3.1-moe:1b | dflt | 6.30 [6.27, 6.32] | 0 | 351.1 | 2.09 | 5/5 |
| granite3.1-moe:1b | dflt2 (A/A) | 6.30 [6.28, 6.33] | -0.1% | 350.2 | 2.09 | 5/5 |
| granite3.1-moe:1b | old (DEFAULTS=0) | 10.53 [10.50, 28.23] | +67.0% | 160.9 | 3.70 | 0/5 |
| granite3.1-moe:1b | sw | 6.16 [6.15, 6.80] | **-2.3%** | 351.0 | 1.95 | 5/5 |
| qwen3.5:4b | native | 12.13 [12.11, 12.19] | -11.5% | 98.3 | | 5/5 |
| qwen3.5:4b | dflt | 13.71 [13.69, 13.71] | 0 | 87.0 | | 5/5 |
| qwen3.5:4b | dflt2 | 13.71 [13.68, 13.92] | +0.0% | 87.0 | | 5/5 |
| qwen3.5:4b | old | 23.23 [23.20, 62.85] | +69.5% | 75.9 | | 5/5 |
| qwen3.5:4b | sw | 13.68 [13.66, 13.75] | -0.2% | 87.0 | | 5/5 |

Run totals from an empty route directory (2 warm + 5 kept): granite dflt 46.9 s, sw 51.5 s (+9.8%); qwen3.5:4b dflt 103.5 s, sw 113.9 s
(+10.1%). Both differences are the series' first run (round -2: granite sw 13.9 s vs dflt 8.2 s, qwen3.5:4b 30.8 vs 20.1 s). In round -2 sw ran
first of the turbo variants after old, so it was the rig's first run to load the card library's kernels for these models: the order, not
separable from SAFEWARM's recording run in this campaign (part D's mini-B totals, where sw was not first, are -5.0%). Later runs: within 0.6 s.

## 4. Recommendation

**Make `VGPU_HOST_GPU_SAFEWARM=1` (hold) the default** (main's call: a flip in `host_gpu_r28_defaults.hpp`, with `DEFAULTS=0` turning it off as
the other 0090 switches; not done on this branch). Measured: 0 BAD in every verify above, mini-B prefill -32% to -36% against the defaults
(more than WARMLOCK=0 wins), mini-h2048 -35%, granite whole run -2.3%, qwen3.5:4b unchanged, decode unchanged, and the steadiest rounding of any
variant (mini-B 9.36e-4 in 18/20 runs, mini-h2048 native's bits in 8/10). Keep WARMLOCK (0125) on: with SAFEWARM it costs nothing in a steady run
(every recorded shape is warm before the program starts) and it still orders the warms of shapes a record lacks. `=queue` gives no more than
hold (part D: 1.345 s vs 1.347 s) and overlaps the program's work; leave it as an option only.
Not measured with SAFEWARM: Qwen4, llama, an RTX profile sweep beyond part D's 20 runs, and a first run on a fresh rig in a position where it is not
the first card-library run (the +10% run-total question above).
