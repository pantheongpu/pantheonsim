# Programs slower with a card visible (round 36 part H4, patch 0171)

Rig: g5.2xlarge, one A10G (sm_86, driver 620.70.10), 8 vCPUs of an EPYC 7R32, Ubuntu glibc 2.39, simulated card `nvidia/a10g`, 2026-12-23. The machine
gives no hardware counters. Base: r36-pr2 at 5eaf45945. Data: `docs/cardvisible-r36-data/`. Scripts: `scripts/r36-w4-pathfinder/`.

`VGPU_HOST_GPU_LATETHREADS=1` (turbo mode, **off unless set**, read through `r28_env`) takes pathfinder from 1.088 to 0.917 s; card-less is 0.923 s.

## 1. pathfinder: the threads we make before main()

All 5 launches are simulated in both cases, yet turbo took 1.09 s with a card visible and 0.93 s without. Two causes, both ours.

**About 0.12 s: the stdio lock.** This pathfinder binary prints 10.2 million numbers, one `printf` each, before its first `cudaMalloc`. glibc skips the lock
of a `FILE` only while the process has never made a thread. With a card visible turbo makes threads when the fat binary is registered, before
main(): HEAPWARM's helper (0149), LOAD's text worker (0074) and, when the run is planned on the card, the driver's start. Card-less makes its first thread at
the first launch.

Time to the first `cudaMalloc` (`stamp.c`, 6 runs, median [min, max]):

| run | s | minor faults |
|---|---|---|
| card-less | 0.779 [0.764, 0.787] | 10,764 |
| **card-less and one thread that only sleeps** | 0.897 [0.892, 0.903] | 10,793 |
| turbo, card visible | 0.900 [0.884, 0.906] | 28,607 |
| turbo, `HEAPWARM=0` (the driver's start and LOAD's worker are left) | 0.894 [0.879, 0.908] | 28,580 |
| turbo, `HEAPWARM=0` and `PRESTART=0` | 0.785 [0.781, 0.792] | 10,770 |

The sleeping thread alone gives the whole loss. The 18,000 faults more are the driver's start on its own thread; the init loop is not slowed by them.
Write tracking, pinned memory and huge-page settings are not involved: the card-less process has none of them and shows the same loss.
In the last row LOAD's worker and the driver's start come after the first `cudaMalloc` (traced), so the init has no second thread.

What one more thread costs per call (`libctax.cpp`, ns, best of 5):

| call | one thread | two |
|---|---|---|
| fputc / fgetc | 3.2 / 2.9 | 13.4 / 12.2 |
| fprintf("%d ") | 61.3 | 76.7 |
| shared_ptr copy | 6.4 | 13.2 |
| rand, malloc+free 64 B, fscanf("%d") | 12.9, 10.0, 66.6 | 12.9, 10.0, 66.8 |
| malloc+free 5 kB | 26.1 | 28.5 |

**About 0.06 s: HEAPWARM's first pass.** The helper wakes 1.0 s after its start and faults in up to 128 MiB of heap (68 to 128 MiB here), just when this
program is ending. `HEAPWARM=0` alone: 1.029 s against 1.087 s. A run that ends just before the helper wakes takes 1.01 s, which is why part V and this part
saw single runs of 1.01 s among those of 1.09 s.

## 2. The fix

With `LATETHREADS` HEAPWARM's helper is not started and LOAD's modules are queued without a worker until a card's driver start begins. A run planned on the
CPU then has no thread before its first launch. A run planned on the card is as before: its driver's start is a thread anyway. A launch that is first to
go to the card in the middle of a run starts both then. A module nobody prepared is read by the launching thread, as before 0074. No result can change.

Medians of 5 kept runs after 8 warm ones, seconds [min, max]; card/simulator launches are the same in all four turbo columns:

| program | native | card-less | card-less, `VGPU_MEMO=0` | turbo today | A/A | LATETHREADS | A/A | card/sim |
|---|---|---|---|---|---|---|---|---|
| 2DCONV | 0.842 [0.836, 0.855] | 0.808 [0.807, 0.812] | 0.806 [0.803, 0.807] | 0.702 [0.695, 0.707] | 0.703 [0.700, 0.708] | 0.705 [0.702, 0.711] | 0.697 [0.696, 0.699] | 1/0 |
| 3DCONV | 0.515 [0.506, 0.518] | 0.544 [0.542, 0.545] | 0.538 [0.533, 0.539] | 0.395 [0.383, 0.397] | 0.390 [0.384, 0.395] | 0.391 [0.384, 0.401] | 0.389 [0.384, 0.395] | 254/0 |
| ATAX | 0.381 [0.379, 0.383] | 0.607 [0.605, 0.608] | 0.604 [0.597, 0.610] | 0.298 [0.295, 0.312] | 0.296 [0.290, 0.304] | 0.302 [0.294, 0.312] | 0.297 [0.291, 0.302] | 2/0 |
| BICG | 0.417 [0.413, 0.424] | 0.239 [0.238, 0.239] | 0.236 [0.235, 0.239] | 0.242 [0.241, 0.245] | 0.243 [0.240, 0.243] | 0.240 [0.236, 0.241] | 0.239 [0.236, 0.243] | 0/2 |
| MVT | 0.526 [0.517, 0.658] | 0.743 [0.734, 0.852] | 0.740 [0.736, 0.756] | 0.433 [0.427, 0.557] | 0.428 [0.424, 0.492] | 0.435 [0.425, 0.556] | 0.438 [0.421, 0.555] | 2/0 |
| GEMM | 0.722 [0.716, 0.723] | 0.544 [0.534, 0.576] | 0.533 [0.528, 0.570] | 0.505 [0.492, 0.536] | 0.513 [0.508, 0.542] | 0.515 [0.489, 0.551] | 0.515 [0.496, 0.541] | 1/0 |
| GESUMMV | 0.484 [0.475, 0.500] | 0.354 [0.350, 0.356] | 0.350 [0.346, 0.353] | 0.354 [0.351, 0.358] | 0.352 [0.331, 0.354] | 0.348 [0.334, 0.357] | 0.347 [0.325, 0.353] | 0/1 |
| sc_gpu | 0.548 [0.546, 0.557] | 0.644 [0.640, 0.646] | 0.612 [0.603, 0.624] | 0.513 [0.510, 0.523] | 0.510 [0.507, 0.522] | 0.514 [0.513, 0.520] | 0.516 [0.511, 0.517] | 1432/0 |
| pathfinder | 1.167 [1.153, 1.171] | 0.923 [0.906, 0.937] | 0.915 [0.898, 0.925] | 1.088 [1.087, 1.089] | 1.089 [1.089, 1.090] | 0.917 [0.912, 0.920] | 0.910 [0.897, 0.919] | 0/5 |
| bilateral | 0.312 [0.304, 0.316] | 0.058 [0.058, 0.062] | 0.270 [0.268, 0.272] | 0.282 [0.272, 0.303] | 0.277 [0.276, 0.297] | 0.276 [0.275, 0.283] | 0.270 [0.268, 0.285] | 3/0 |
| silu | 0.297 [0.293, 0.300] | 0.192 [0.190, 0.199] | 0.185 [0.185, 0.188] | 0.246 [0.244, 0.255] | 0.250 [0.244, 0.252] | 0.249 [0.246, 0.257] | 0.251 [0.244, 0.252] | 50/0 |

With 2 warm runs the kept ones include the router's trials (medians):

| program | native | card-less | turbo today | A/A | LATETHREADS | A/A |
|---|---|---|---|---|---|---|
| 2DCONV | 0.841 | 0.805 | 0.700 | 0.705 | 0.713 | 0.720 |
| 3DCONV | 0.521 | 0.543 | 0.388 | 0.394 | 0.396 | 0.393 |
| ATAX | 0.382 | 0.606 | 0.305 | 0.306 | 0.300 | 0.299 |
| BICG | 0.419 | 0.238 | 0.240 | 0.242 | 0.241 | 0.239 |
| MVT | 0.662 | 0.739 | 0.566 | 0.567 | 0.495 | 0.498 |
| GEMM | 0.724 | 0.536 | 0.526 | 0.514 | 0.519 | 0.532 |
| GESUMMV | 0.479 | 0.322 | 0.327 | 0.329 | 0.327 | 0.324 |
| sc_gpu | 0.549 | 0.641 | 0.518 | 0.509 | 0.511 | 0.516 |
| pathfinder | 1.177 | 0.925 | 1.089 | 1.085 | 0.919 | 0.917 |
| bilateral | 0.307 | 0.059 | 0.273 | 0.276 | 0.279 | 0.273 |
| silu | 0.299 | 0.193 | 0.191 | 0.194 | 0.195 | 0.193 |

Every text equals native's, no launch failed on the card. Only pathfinder moves. All 11 programs got the early threads, but the others print and read little.
The tax is general in mechanism, not in effect: it takes millions of small stdio or `shared_ptr` operations in a program's own code to see it.

**No regression.** mini-B (`scripts/ergo-proxy/mini_ergo.py`), 5 kept runs after 3 (native: after 2, in a series of its own), 62,438 launches on the card and 0 in the simulator:

| | native | today | A/A | LATETHREADS |
|---|---|---|---|---|
| whole run, s | 5.94 [5.88, 5.97] | 6.67 [6.27, 6.72] | 6.70 [6.67, 6.73] | 6.70 [6.64, 6.72] |
| decode, tok/s | 26.96 [26.66, 27.85] | 16.27 [16.05, 16.44] | 16.30 [16.13, 16.37] | 16.28 [16.01, 16.38] |
| prefill, s | 0.589 [0.584, 0.593] | 0.459 [0.457, 0.464] | 0.478 [0.463, 0.487] | 0.461 [0.458, 0.464] |

All 15 turbo runs give the same output. Against native (`tieverify.py --mant 10`, a separate cold and warm run each with and without the switch): the same
token ids, all 4 ok (native again: 2 of 2), no image refused.

granite3.1-moe:1b (Ollama 0.21), 5 kept runs after 2, medians [min, max]:

| | native | today | A/A | LATETHREADS |
|---|---|---|---|---|
| decode, tok/s | 414.0 [413.4, 415.3] | 351.1 [351.0, 351.6] | 351.4 [346.5, 352.2] | 351.5 [344.5, 352.3] |
| prefill, tok/s | 14558 [14541, 14581] | 7100 [5440, 7205] | 7103 [5083, 7178] | 7076 [5090, 7247] |
| first request, s | 1.568 | 2.015 | 2.019 | 2.013 |

The text is the same in all 20 runs and no image was refused. Launch counts are missing: Ollama stops its runner before it prints them.

**What is left.**

* A run planned on the card still pays the stdio lock (its driver's start is a thread before main()), and so do its first cold run and `DEFAULTS=0`. Starting the
  driver later would give up the overlap with the program's set-up. Native also has driver threads once CUDA is up (not measured here).
* HEAPWARM in a run that uses the card and ends a little after 1 s. Pathfinder with every launch on the card ends before the helper wakes: 1.008 s
  [1.004, 1.015] with it, 1.014 s [1.006, 1.017] without. The cost for a longer card run was not measured.

## 3. MVT's swinging CPU loop

Not this, and not ours. The loop takes no lock and calls nothing, and 30 interleaved runs each of native, card-less and turbo have the same median (0.147,
0.148 and 0.149 s) with slow runs in all three (up to 0.357, 0.228 and 0.406 s). It follows the memory it gets: half of it walks a 64 MiB array by
column, 16 KiB a step. With huge pages for the program's arrays (`glibc.malloc.hugetlb=1`) the loop takes 0.39 s in every one of 90 runs, in all three
variants, 2.7 times the usual time and as much as the worst swings. The same loops in a small
C program with no CUDA in it (`frames.c`) swing as well: over 25 runs the column half takes 0.033 to 0.064 s while the row half stays at 0.016 s, so
the clock speed and stolen time are not it. That the cause is which physical pages a run gets is inferred: the share of neighbouring
pages, the one thing read back from the kernel, did not predict which runs were slow.
Turbo had 3 slow runs of 30 against 1 and 1: too few to call a difference.

## 4. granite with COLDSTART=1 from run 11 on

Not reproduced on this A10G. Three series of 14 runs from an empty cache each (`scripts/r36-coldstart/ab.sh`), median wall seconds of runs 11 to 14:

| | series 1 | series 2 | series 3 |
|---|---|---|---|
| off | 4.764 | 4.773 | 4.763 |
| off again | 4.789 | 4.774 | 4.783 |
| COLDSTART | 4.775 | 4.782 | 4.785 |

The 2% seen on the RTX PRO 6000 (turbo/docs/coldstart-r36.md) stays unexplained. COLDSTART gains nothing in this series here either: 75.5 to 75.7 s for 14 runs against 75.0 to 75.1 s.

## 5. Proofs

On the rig, the branch (5eaf45945 plus 0171) built from an empty directory:

* Unit tests: 174 of 174, `test_turbo_latethreads_r36` (6 cases: the switch, the gate, a held store with and without a release) among them.
* Stand-in suites: 17 of 17 with the switch unset, and 17 of 17 with `VGPU_HOST_GPU_LATETHREADS=1`.
* 140 files against the base: 0 different with the switch unset, with `VGPU_HOST_GPU_DEFAULTS=0`, and with the switch on. No card is visible in this proof.
* `apply.sh`, `check.sh` (615 files) and `turbo-lint.sh` pass.

Again on the branch merged with r36-pr2 at 935f29589 (GRAPHWHOLE on by default): unit tests 174 of 174, stand-in suites 17 of 17, 140 files 0 different
with the switch unset and with it on (against 5eaf45945). Pathfinder there (`fin85.jsonl`): today 1.088 s [1.008, 1.090], again 1.032 s [1.007, 1.090],
LATETHREADS 0.917 s [0.897, 0.955], card-less 0.925 s; ATAX and GESUMMV unchanged. 

Again merged with r36-pr2 at 9f02594eb (EVENTTIME on by default, 0160, 0170, 0173; 0171 regenerated to apply between them), built from an empty directory:
unit tests 176 of 176, stand-in suites 18 of 18 (switch unset), 140 files against 5eaf45945: 0 different with the switch unset, with `DEFAULTS=0` and with
the switch on. Pathfinder (`last85.jsonl`): today 1.089 s [1.056, 1.091], again 1.091 s [1.010, 1.092], LATETHREADS 0.917 s [0.908, 0.924], card-less 0.929 s
[0.904, 0.944].

Final tree, merged with r36-pr2 at a76183185 (0168 added): unit tests 177 of 177, stand-in suites 18 of 18 (switch unset), apply, check and lint pass. The 140 files and the timings were not repeated there.

The rows of section 2 were measured on the first tree only.

## 6. Recommended default

**On.** It removes a loss, changes no result, and leaves card runs as they were. Main decides at the fold.

## 7. Not tested

* Other cards, CPUs and C libraries. musl and glibc before 2.39 have their own single-thread shortcuts.
* A program that begins on the CPU, prints or reads a lot, and moves to the card later: it gains until the move, and LOAD's preparation then starts at the move.
* `VGPU_HOST_GPU_HELPER` (0158) together with this switch.
