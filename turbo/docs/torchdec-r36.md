# Round 36 part M5: PyTorch transformer decode in settled runs

A10G (sm_86, driver 620.70.10, 8 vCPUs, us-east-1), base r36-pr2 `5eaf45945`, patch 0177. Programs: `mini-B` (12 layers, hidden 1024) and
`mini-h2048` (4 layers, hidden 2048), both `scripts/ergo-proxy/mini_ergo.py`: a hand-written greedy decode loop with a KV cache, not `generate()`.
64 new tokens. "Settled" means a kept route directory: 4 warm runs, then 5 kept ones. Data: `docs/torchdec-r36-data/`, scripts:
`scripts/r36-w5-torchdec/`.

## Result

Two switches in patch 0177, both off by default. Median [min, max] of 5 kept runs, order rotated, `off2` and `on2` are the A/A of `off` and `on`
(`main2.tsv`). Every launch is on the card, 0 failed, token ids equal native's in every run.

| ms per token | native | off | off2 | HELPKEEP | both (on) | on2 |
|---|---|---|---|---|---|---|
| mini-B | 35.89 [34.28, 36.45] | 60.36 [60.06, 61.55] | 60.41 [59.73, 61.33] | 56.78 [56.27, 57.70] | 53.67 [52.62, 54.59] | 53.56 [52.53, 54.14] |
| mini-h2048 | 18.50 [17.58, 18.83] | 33.47 [32.70, 33.61] | 32.97 [32.83, 33.45] | 28.80 [27.94, 29.23] | 27.78 [27.59, 28.19] | 27.73 [27.36, 28.06] |

Of native's tokens per second: mini-B 59% to 67%, mini-h2048 55% to 67%.

## Where a token's time goes (mini-B)

Counts are the difference of a 64-token and a 16-token run, per token (`counts-*.tsv`). Times by API are shares of a perf profile of the decode
loop (one run each, dwarf stacks) scaled to the measured ms per token (`api-*.tsv`). Nearly all samples are on the program's one Python thread:
the decode is limited by the host, not the card.

| per token | default | HELPKEEP's effect (MEMTRACK=1, MEMTRACK_USER=1) |
|---|---|---|
| launches, card / simulator | 1875 / 0 | 1875 / 0 |
| of them pass-through | 1674 | 1851 |
| cuBLAS calls offered to the card, on the card | 373 | 373 |
| host reads: copies back, MiB | 222, 14.04 | 234, 1.87 |
| time in the driver's copies back | 4.95 ms | 3.19 ms |
| synchronizes, time | 202, 0.78 ms | 202, 0.77 ms |
| copies to the card, MiB | 23, 1.45 | not read |
| time in the driver's launch call | 7.4 ms | 7.1 ms |

| ms per token by API | native | MEMTRACK on | both switches |
|---|---|---|---|
| the program's own code (Python, torch) | 19.8 | 25.2 | 24.4 |
| cudaLaunchKernel: our stack / the driver | 0.3 / 6.8 | 7.8 / 7.1 | 5.9 / 6.7 |
| host reads (cudaMemcpy; native: MemcpyAsync and StreamSynchronize) | 2.2 | 4.7 | 4.6 |
| cublasGemmEx: our stack / the driver | 0.4 / 0 | 2.8 / 0.5 | 2.2 / 0.5 |
| the card's libraries, no entry on the stack | 3.9 | 3.9 | 3.7 |
| our shims, no entry on the stack | 0 | 1.9 | 2.1 |
| cudaGetDevice | 1.3 | 1.2 | 1.0 |

The questions the part was given:

- **Host reads that copy more than was read: yes, the largest cost that was a defect.** By default each read of a few bytes pulls its 64 KiB chunk,
  and the launch after it leaves pass-through because the chunk's state changed.
- **Launch overhead times launches: yes.** About 4 us of our own stack a launch, spread out: no function is above about 1 ms per token.
- **KV cache torch.cat: not a visible cost.** No allocation or residency function shows up in the profile. (PyTorch's caching allocator reuses the
  blocks. This is read from the profile, not from a test without the cache.)
- **cuBLAS plan lookups: no single one.** About 7 us a call, spread over `lib_call`, the regions and the settle entry.
- **The program's own code is 5 to 6 ms slower than native**, evenly over libtorch, Python and libc (`progdiff-mini-B.tsv`). The cause is not known.
  Cache and TLB pressure from our code would look like this, but the rig has no hardware counters, so it was not measured.

C4's two switches do not close this gap (`c4.tsv`, 3 kept): THIN=1 changes nothing, LIBS_MIN_WORK=0 is worth 0.8 ms on mini-B and 0.2 ms on
mini-h2048.

## VGPU_HOST_GPU_HELPKEEP: the card policy's helpers follow the policy

CARDHELP (0135) turns MEMTRACK on once a process, at the router's first card unit. That went wrong in two ways.

1. **Lost at the start.** With a stored plan that says "card", `r27_init` applies the card policy, then `r28memtrack_init` reads the unset variables
   and turns MEMTRACK off, and the once is spent. Which programs: those whose key is known when the runtime starts (`late_key=0`) and whose record
   chooses the card. That is every settled run here. A program whose key is found later (`late_key=1`), or whose first card units are a trial
   window's, applies the policy after that init and is not hit. C4's Qwen4 runs kept MEMTRACK, which fits; its `late_key` was not checked.
2. **Left on.** After a card window of a first run the router returns to another policy and MEMTRACK stays on. Each switch from card to simulator
   then walks every chunk the card holds. Part U saw 63,169 walks and 185 s on Qwen4 (RTX PRO 6000).

With the switch, MEMTRACK and MEMTRACK_USER are on while the router's window is the card policy and go back to the environment's values when it
is not. A variable the user set is never changed. BIGCARD stays latched as in 0135: it decides how a module is classed when it is first read.

First runs, empty route directory, 6 each (`cold.tsv`):

| ms per token | off | off2 | HELPKEEP | walks off / on |
|---|---|---|---|---|
| mini-B | 78.92 [77.81, 81.30] | 79.73 [79.23, 81.72] | 75.58 [74.34, 76.31] | 341 to 538 / 0 |
| mini-h2048 | 55.46 [50.75, 63.20] | 54.77 [51.22, 57.03] | 47.65 [46.48, 49.34] | 80 to 738 / 0 |

On mini-h2048 the router also ended its first run differently (default in 5 of 6 runs with the switch; card or cpu in all 12 without), so not all
of the difference is the walks' own time. Turning the helpers off on leaving was chosen by reasoning over never turning them on in a trial (part N's Qwen4 trial without
them pulled 5.2 TB); the two were not measured against each other. Not tested on Qwen4.

## VGPU_HOST_GPU_LAUNCHREP: a short path for a repeated launch

A launch from a host stub seen before, plain in every respect (default stream, no capture, no profiler, no fault injection, no dynamic shared
memory, no printf or heap), goes from the API lock straight to the router and pass-through. The kernel, its module and its argument buffers are
kept per stub, and dropped when a module is unloaded or the device changes. The API lock, the context, the environment, the router's unit and all of
pass-through's checks still run. A launch pass-through does not take continues on the ordinary path with the router's answer already given. It
sends 87% of mini-B's launches that way without HELPKEEP (`sent=106740`), so it is worth more with it: 3.1 ms on mini-B, 1.0 ms on mini-h2048.

## mini-h2048's 14 to 27 tokens per second

The slow runs are the router still choosing, not an unstable card path (`h2048-plans.tsv`; one row per run). The sequence of a new route directory
here:

| run | plan | launches card / simulator | tokens/s |
|---|---|---|---|
| 1 | cold | 11 to 16,700 / the rest | 16 to 21 |
| 2 | steady, often cpu or default | 0 / 73,594 | 19 to 23 |
| 3 | trial, card | 69,700 to 73,594 / the rest | 26 to 35 |
| 4 | trial, cpu | from 0 to 71,547 on the card | 20 to 27 |
| 5 on | choice, card | 73,594 / 0 | 30 (36 with both switches) |

The order varies between directories. With part P's 2 warm runs a kept run can still be a CPU trial: its two slow runs had 17,739 / 2,047 and 0 / 19,786
launches. 4 warm runs are usually enough and not always: in the merged tree's rows one kept run with both switches on was still a trial of the default
policy, all in the simulator (42.50 ms per token). A different `--new` is a different program to the router and settles again.

Token ids: a mini-h2048 run (bfloat16) with any launches in the simulator nearly always differs from native's from token 31, 41 or 51 on: 57 of the
60 such runs in these tables, with the switches off as well as on. That is what the first table's one A/A run with other ids was (67,802 / 5,792,
`rep.tsv`). The tie-aware verify was run on settled runs only, not on these.

## No-regression rows (both switches on)

| row | native | off | off2 | on | on2 |
|---|---|---|---|---|---|
| granite3.1-moe:1b decode, ms/token (7 runs) | not run | 2.913 [2.905, 2.947] | 2.912 [2.901, 2.925] | 2.919 [2.900, 2.929] | 2.915 [2.902, 3.037] |
| resnet50, torch.compile, ms/call in a 50-call run (5 kept) | 2.812 [2.809, 2.818] | 3.502 [3.493, 3.506] | 3.498 [3.456, 3.534] | 3.543 [3.348, 3.579] | 3.443 [3.335, 3.606] |
| the same, 2,000 calls | 2.798 [2.797, 2.800] | 3.345 [3.306, 3.436] | 3.353 [3.301, 3.366] | 3.354 [3.307, 3.378] | 3.357 [3.271, 3.373] |
| 11 short programs, geomean of median wall seconds (8 warm, 5 kept) | 0.5172 | 0.4106 | 0.4093 | 0.4105 | 0.4099 |

No row moves outside its A/A. The granite texts are the same in every run; resnet50's output is off native's by the same 5.9e-4 relative error in
all four turbo columns; every short program's text equals native's, 0 failed. qwen3.5:4b was not run: its Ollama version is not on this rig.

With HELPKEEP alone (`noreg-help-*`): granite 2.906 [2.901, 2.929] against 2.916 and 2.914; resnet50 at 2,000 calls 3.351 [3.276, 3.374] against
3.317 [3.302, 3.408] and 3.323 [3.275, 3.388]; the 11 short programs 0.4136 s against 0.4190 and 0.4027. All inside the A/A. Same texts, 0 failed.

## Proofs

On the branch before the merge of r36-pr2 (`fin`, against base `5eaf45945`):

| switches | unit tests | stand-in suites | 140 files, different from base |
|---|---|---|---|
| unset | 174 of 174 | 17 ok, 0 failed | 0 |
| VGPU_HOST_GPU_DEFAULTS=0 | not run | not run | 0 |
| HELPKEEP=1 | 174 of 174 | 17 ok, 0 failed | 0 |
| LAUNCHREP=1 | 174 of 174 | 17 ok, 0 failed | 0 |
| both | not run | 17 ok, 0 failed | 0 |

The 140 files run without a card, so they prove the paths without one. Tie-aware verify against native (`tieverify.py`, 2 settled runs a cell):
`ok` for both models with the switches off and on; the worst logit is 1 ulp from native's on mini-B and 0 on mini-h2048.

On the tree with r36-pr2 merged (`mrg`, with 0157 and 0173; `4dcd61eb5`): unit tests 176 of 176; stand-in suites 18 ok, 0 failed, unset and both on;
140 files 0 different unset, DEFAULTS=0, HELPKEEP=1 and both on. Rows, 4 warm and 3 kept (`mrg.tsv`):

| ms per token | native | off | both on |
|---|---|---|---|
| mini-B | 35.08 [34.59, 36.36] | 60.58 [60.38, 61.28] | 54.47 [53.17, 54.84] |
| mini-h2048 | 18.53 [18.45, 18.69] | 33.55 [33.09, 33.98] | 27.44 [27.42, 42.50] (the 42.50 is the router's trial above; ids 2 of 3) |

## Qwen4, and what was not tested

HELPKEEP on Qwen4 was measured by part C4, not here (RTX PRO 6000, 0177 with 0166, one run a side, the router's trial forced with ROUTE_BUDGET=0.04):
857 s to 421 s for the run, 26-27 s to 3.9-4.0 s a token after the trial, 102,092 walks to 1. Leaving the card policy pulled about 57,600 MiB back
once (inferred there from totals); that token took 12.6 s.

Not tested: LAUNCHREP on any card but the A10G, with several GPUs, or in a program that launches from several threads. The two switches together with
0166's CARDSTAY were not timed here; both apply orders of 0166 and 0177 give the same source. MEMTRACK's `exact` flag is read without the lock in
the gate's fast test, as before 0177; with HELPKEEP it can change several times a process instead of once.
