# Round 38 part Y: a first run with the card's own bits (patch 0234)

`VGPU_HOST_GPU_WARMBITS`, **on by default** (`VGPU_HOST_GPU_WARMBITS=0` or `VGPU_HOST_GPU_DEFAULTS=0`: as before). Rows: one A10G (g5.2xlarge), profile nvidia/a10g, unless a row says otherwise.

Every variant has its own route folder and its own kernel history folder (`VGPU_HOST_GPU_HISTORY`), never shared between builds. **First run**: both folders are emptied before every run. **Settled**:
both are empty before the first run of the series and kept after it. The driver's own cache (`~/.nv`) is kept, except in the rows marked cold. "Native's bits" compares every output value with a native run.

## The cause

A first run was not exact because cuBLAS products were computed by something other than cuBLAS. While a thread had the library load the kernel of a new shape (`VGPU_HOST_GPU_LIBS_WARM`, patch 0061), the
shape's calls went to patch 0029's product or to the host, which sum in another order. How many did was a matter of timing, so each run gave other bits.

First runs with native's bits, base 53f9e0177, 7 runs each:

| Program | Default | LIBS_WARM=0 | LIBS_SAME=1 | Largest difference, default | Different results, default | Warm calls, default |
| --- | --- | --- | --- | --- | --- | --- |
| mini-B decode (tokens and final logits) | 0 | 7 | 7 | 0.0034 | 7 | 322..327 |
| GPT training, first step | 0 | 7 | 7 | 3.1e-5 | 1 | 2 |
| GPT training, 200 steps | 0 | 7 | 7 | 3.8e-6 | 1 | 2 |
| 400 shapes, f16 | 0 | 7 | 7 | 0.0020 | 6 | 535..555 |
| 400 shapes, f32 | 0 | 7 | 7 | 5.0e-6 | 1 | 204 |
| small GPT decode (a sum of tokens only) | 7 | 7 | 7 | 0 | 1 | 2 |

Either switch removes the run-to-run variation. No launch ran in the simulator and no call went around the starting driver in these rows, so the warm path is the whole cause there. Part A's counts agree
(119 warm calls; 15 of 15 exact without them).

granite3.1-moe:1b, ten prompts, tokens and log-probabilities against native, default route:

| State | Base, default | LIBS_WARM=0 | LIBS_SAME=1 | 0234 |
| --- | --- | --- | --- | --- |
| empty folders, first run | 2, 2 | 9, 9, 10 | 9 | 9 |
| the same prompts, second run | 9 | 9 | 9 | 9 |
| ten unseen prompts, known folder | 7 | 10 | 10 | 10 |

**A second path**, found by part V with qwen3.5:35b-a3b on an RTX PRO 6000: there LIBS_WARM=0 gave 0 of 10, LIBS_SAME=1 gave 10 of 10. Products under `VGPU_HOST_GPU_LIBS_MIN_WORK` (65,536 multiply-adds; that
model has many of 8,192) stayed on the host. Two more rules can do the same: the measured card-or-host rule, and calls made while the driver starts.

## What 0234 does

* A new shape's first call goes to the card's library at once. It was not free before either: since patch 0125 the load holds the runtime's lock, so the program waited for it at its next card call.
* In a program whose launches so far ran **mostly on the card**, products under the minimum work, those the measured rule keeps on the host and those made while the driver starts go to the library too. With over
  16 MiB of operands to copy first, the rule still decides.
* The shape still goes into `VGPU_HOST_GPU_SAFEWARM`'s record (patch 0130), one line added a shape, so later runs load it on the driver's start thread.
* The first call's time is a one-time load to the router. One of 0.25 s or more had the driver finalize the kernel (6.6 s on the RTX PRO 6000) and is booked as **held** (patch 0145), as the warm thread's was:
  it cannot end a policy's trial and is in no policy's price. `host_gpu_route2: onetime_s=` prints the total with the held part in it.
* It steps aside for `VGPU_HOST_GPU_LIBS_WARM=1` and for `VGPU_HOST_GPU_COLDSTART`.

Functions: `Impl::lib_call`, `libs_summary`, `r34sw_note`, `Runtime::lib_call`, `r28route2_onetime`; step 11 of `run_host_gpu_warm_exit_stub.sh`; `test_turbo_warmbits_r38`.

RTX PRO 6000 check by part V on fdaaa70f6 (qwen3.5:35b-a3b, `ROUTE_DIR=off`, ten prompts of 24 tokens, one run): 10 of 10 (base 0 of 10); 780 library calls (base 389); held 6.591 s, plain 0.

## First runs: exact and not slower

Final commit fdaaa70f6, 5 runs each, medians [min, max]:

| Program | Variant | Native's bits | First token, step or pass, s | Wall s |
| --- | --- | --- | --- | --- |
| mini-B decode | native | 5 of 5 | 0.605 [0.601, 0.613] | 7.19 |
| | base | 0 of 5 | 1.030 [1.017, 1.040] | 8.96 |
| | 0234 | 5 of 5 | 0.853 [0.842, 1.186] | 8.80 |
| GPT training, 1st step | native | 5 of 5 | 1.680 [1.670, 1.690] | 3.78 |
| | base | 0 of 5 | 1.660 [1.650, 1.720] | 3.92 |
| | 0234 | 5 of 5 | 1.680 [1.630, 1.830] | 3.91 |
| 400 shapes, f16 | native | 5 of 5 | 0.238 [0.237, 0.240] | 2.39 |
| | base | 0 of 5 | 1.305 [1.301, 1.313] | 3.94 |
| | 0234 | 5 of 5 | 0.389 [0.387, 0.401] | 2.61 |

## Why not LIBS_SAME=1 or LIBS_WARM=0 as the default

LIBS_SAME=1 turns SAFEWARM's record off as well, so every start loads the kernels again on the program's path. Settled (2 warm + 5 kept), base:

| Program | Default | LIBS_SAME=1 |
| --- | --- | --- |
| mini-B, first token s | 0.474, 0.450 | 0.826 |
| GPT training, first step s | 1.47, 1.50 | 1.64 |
| 400 shapes, first pass s | 0.078, 0.077 | 0.371 |
| granite, first token with the load, s | 1.628, 1.628 | 2.316 |
| granite, prefill tok/s | 9855, 9855 | 8832 |
| granite, decode tok/s | 359, 360 | 342 |

(Two numbers: the base twice, as a control.) LIBS_WARM=0 loses the record in the same way (granite, unseen prompts, first prefill 491 ms against 339 ms, one run) and leaves the small products on the host.

**Small products.** An earlier form sent every small product to the card. A program that is not PyTorch, with 20,000 products of 16 x 16 fed from host memory, then took 1.45 s on its first run (base 0.22 s, native
0.96 s) and gained nothing: its bits were native's already. That is why the launches decide. Final commit: 0.22 s, and 0.24 s at 32 x 32, both as the base.

## No loss once settled

Final commit, 3 warm + 5 kept runs (granite: 2 + 5), order rotated, medians [min, max]; all runs of mini-B, both GPT rows and granite's text have native's output in every variant:

| Row | Native | Base | Base again | 0234 |
| --- | --- | --- | --- | --- |
| mini-B decode, ms a token | 36.66 | 44.25 [43.75, 45.61] | 44.73 [43.67, 45.57] | 44.67 [43.17, 45.12] |
| GPT training, ms a step | 19.88 | 20.36 [20.34, 20.38] | 20.35 [20.34, 20.36] | 20.36 [20.33, 20.38] |
| small GPT decode, ms a token | 1.546 | 2.295 [2.260, 2.303] | 2.265 [2.246, 2.272] | 2.294 [2.275, 2.329] |
| granite decode, tok/s | 414.5 | 358.9 [354.5, 360.5] | 357.9 [351.6, 360.5] | 358.2 [344.7, 358.7] |
| granite prefill, tok/s | 14557 | 9844 [9830, 10100] | 9861 [9752, 10107] | 9891 [9790, 9906] |
| granite first token with the load, s | 1.519 | 1.628 [1.610, 1.815] | 1.625 [1.622, 1.847] | 1.628 [1.622, 1.856] |

qwen3.5:4b and llama3.1:8b were timed on the earlier commit 87dd22a5f, which sent more to the card: equal to the base there too (decode 92.1 against 92.1 and 91.9 tok/s; 88.6 against 88.5 and 88.5).

granite's very first run, five fresh folders each: first token after 5.47 s [5.24, 5.52] on the base, 5.45 s [5.20, 5.49] with 0234.

With an emptied driver cache before each run (3 runs each): mini-B, GPT's first step and 400 f32 shapes are 3 of 3 with 0234 and 0 of 3 on the base, and not slower. On this card the loads stay milliseconds
even so. With the held threshold forced down to 0.2 ms, 0.234 of mini-B's 0.244 s were booked as held, and the four runs took the same plans at the same times as without.

## Still not exact, and not from this path

* **The router's CPU trial**, the third run of a series (`plan=trial cpu`): mini-B then ran 511 to 723 launches in the simulator and its logits were up to 0.3 off, in the base, with LIBS_SAME=1 and with 0234 alike.
  The settled runs after it are exact.
* **granite's first request after a load** on the first two runs of a new folder (prompt 195a). LIBS_SAME=1 misses it too. With `VGPU_HOST_GPU_ROUTE=card` it is exact. The likely cause is the cold plan's launches in
  the simulator; Ollama 0.21 prints no counters at exit, so this is not proven.
* With `VGPU_HOST_GPU_WARMBITS=0` the old way's distance from native depends on timing: 0.003 in nearly every run.
* The small CNN's training does not repeat its own bits natively (5 runs, 5 results), so it says nothing here.

## Proofs (fdaaa70f6 against base 53f9e0177, on the A10G)

| Check | Result |
| --- | --- |
| apply, check.sh, lint, test profile | ok, 615 files, 232 rows |
| unit tests, nothing set and `WARMBITS=0` | 219 of 219, 219 of 219 |
| stand-in suites, nothing set | 29 of 29 |
| stand-in suites, `WARMBITS=1` | 28 of 29 |
| 140 files against the base, nothing set and `DEFAULTS=0` | 0 different, 0 different |

The stand-in suites pin the old defaults (`DEFAULTS=0`), so with nothing set only step 11 of the warm-exit suite has the switch on; the `WARMBITS=1` pass covers the rest. Its one failure is the warm-exit suite itself:
all nine messages ask for a warm made the old way, or for the switch not to act, and it was forced on. The small-product and held rules have unit tests and card rows, no stand-in step.

## Data

`docs/warmbits-r38-data/`: `first-switches.tsv` (base), `first-final.tsv`, `settled-final.tsv`, `ollama-final.tsv`, `cold-cache-first.tsv`, `cold-cache-settled.tsv` and `held.tsv` (fdaaa70f6), `small-first-wide.tsv`
(2d4916aee, every small product to the card), and the files named 87dd22a5f. In `settled-87dd22a5f.tsv` one of the 5 kept runs is the CPU trial (2 warm runs only). Scripts: `scripts/r38-warmbits/`.

## Not run

The final commit's qwen3.5:4b and llama3.1:8b rows. Cards other than the A10G and part V's RTX PRO 6000. An operand over 16 MiB that has to be copied again for each product (the rule decides, as before): no row has one.
