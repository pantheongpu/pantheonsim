# Small models on a large card (round 38 part S, patch 0229)

RTX PRO 6000 Blackwell Server Edition 96 GB (sm_120, driver 13.0), 8 vCPUs. Base: `53f9e0177`. Ollama 0.21 for smollm2:135m and granite3.1-moe:1b, Ollama 0.40.21 for qwen3.5:4b and
llama3.1:8b.

**Result.** With a kept route folder these four models decode at 95 to 99 % of the real card's speed; at base it was 82 to 93 %. Five switches do it, all on by default
(`VGPU_HOST_GPU_DEFAULTS=0`, or each at 0, turns them off). One of them repairs a fault in the router that took the card plan away from any Ollama server that had waited for a request.

Tree `d388ee0b0`, 5 kept runs after 3 warm ones, order rotated, a route folder a variant. Median [min, max].

| decode, tok/s | native | base | off (A/A) | **new** | new / native |
|---|---|---|---|---|---|
| smollm2:135m | 957.4 [953.0, 959.6] | 809.0 [807.2, 811.5] | 808.3 [800.3, 810.5] | **916.7 [912.7, 918.7]** | 96% (base 84%) |
| granite3.1-moe:1b | 702.8 [699.1, 704.2] | 580.2 [571.2, 581.7] | 576.1 [569.6, 579.2] | **682.2 [679.1, 687.0]** | 97% (base 83%) |
| qwen3.5:4b | 214.6 [213.6, 215.2] | 186.4 [185.0, 186.7] | 186.1 [185.9, 186.4] | **210.2 [209.1, 210.8]** | 98% (base 87%) |
| llama3.1:8b | 232.3 [232.1, 232.4] | 216.5 [215.5, 217.1] | 216.3 [215.9, 216.6] | **229.3 [228.3, 229.4]** | 99% (base 93%) |

| settled 195-token prefill, ms | native | base | off (A/A) | **new** |
|---|---|---|---|---|
| smollm2:135m | 3.6 [3.6, 3.7] | 5.5 [5.5, 5.6] | 5.5 [5.5, 5.6] | 5.5 [5.4, 5.6] |
| granite3.1-moe:1b | 9.8 [9.8, 9.9] | 13.2 [13.1, 13.2] | 13.1 [13.1, 13.2] | 10.1 [10.1, 10.1] |
| qwen3.5:4b | 34.4 [34.1, 34.4] | 58.0 [57.9, 58.1] | 57.9 [57.8, 58.1] | 48.4 [48.1, 48.5] |
| llama3.1:8b | 18.8 [18.8, 18.9] | 27.4 [27.4, 27.5] | 27.4 [27.3, 27.4] | 18.9 [18.9, 18.9] |

The same rows, with the page's method and `VGPU_HOST_GPU_ALL=1` beside them, were taken on `9dfb7c62e`, before `ROUTE_SERVER` was added (`rows-9dfb7c62e.tsv`), and agree.

`base` and `off` (the new tree with the five switches at 0) are the A/A pair. Text: the decoded text equals native's in every kept run of granite, qwen and llama. Native smollm2 gives another text in each run, so it cannot be compared; Turbo's is the same in all runs and variants.

**These rows had a warm driver cache.** Each variant had a route folder of its own, but all shared one kernel history (`VGPU_HOST_GPU_HISTORY`), which holds the driver's compile cache, and earlier runs had
compiled the kernels already. With a fresh history a variant 0229 alone did not reach the card: the integrator (part X) measured qwen3.5:4b at 186 tok/s, as base. See "The first run with an empty cache".

## Where a token's time went

What Turbo adds to a token is close to a fixed number of microseconds, so it weighs more the faster the card and the smaller the model. From the driver's calls of a traced decode
(`timelines.tsv`; one traced run a variant, 81 tokens; tracing adds 5 to 20 % to every variant, so only the differences are of use):

| us a token | smollm2 native / base / new | granite native / base / new | qwen native / base / new | llama native / base / new |
|---|---|---|---|---|
| period | 1,467 / 1,653 / 1,482 | 1,842 / 2,117 / 1,821 | 4,762 / 5,388 / 4,768 | 4,428 / 4,682 / 4,424 |
| waiting for the card | 1,017 / 1,051 / 1,007 | 1,364 / 1,473 / 1,328 | 3,151 / 3,387 / 3,093 | 4,090 / 4,120 / 4,055 |
| from the last wait's end to the next graph launch | 21 / 87 / 24 | 30 / 137 / 35 | 4 / 66 / 8 | 4 / 69 / 9 |
| logits back to the host | 14 / 41 / 28 | 13 / 44 / 29 | 8 / 88 / 32 | 7 / 53 / 24 |
| inputs to the card | 40 / 40 / 39 | 37 / 38 / 37 | 40 / 43 / 42 | 39 / 43 / 42 |
| graph launch calls | 9 / 13 / 9 | 10 / 14 / 10 | 32 / 41 / 32 | 17 / 22 / 18 |

The base columns of qwen and llama are from the trace with `VGPU_HOST_GPU_ALL=1` (`s9`); the traced runs with a route folder (`t1`) hit the router's fault below. The new columns are `t2`, on the final commit. A native copy back is queued, so
its cost is inside the wait; ours is made after the wait.

A token is 1 graph launch for smollm2 (about 271 kernels) and granite (656), 4 for qwen (836 kernels) and 2 for llama (624). Turbo's own replay time a graph (its `replay_s` counter, the driver's launch call
included): qwen 31.8 us at base, 8.0 us now (152 and 38 ns a kernel); llama 31.7 us and 9.1 us (102 and 29 ns a kernel).

## The five costs

| | what was paid | switch | saved a token, us (smollm2 / granite / qwen / llama) |
|---|---|---|---|
| 1 | every kernel that ran on the card recorded each of its stores in a write map, which nothing reads once the program is settled on the card | `VGPU_HOST_GPU_CARDSTORES` | 57 / 151 / 216 / 54 |
| 2 | the program's graph was read and compared node by node before each replay, and every chunk of every buffer was marked after it | `VGPU_HOST_GPU_GRAPHSAME` | 64 / 112 / 48 / 67 |
| 3 | the card graph lost the program's programmatic edges, so a kernel waited for the whole kernel before it | `VGPU_HOST_GPU_CARDEDGES` | none / none / 159 / 65 |
| 4 | the logits went through the driver's own buffer, because the driver did not know the program's page-locked block | `VGPU_HOST_GPU_PINREAD` | 20 / 21 / 108 / 62 |
| 5 | a settled server lost its card plan after waiting | `VGPU_HOST_GPU_ROUTE_SERVER` | see below |

Row 1 is from one kept run a variant for smollm2, granite and qwen (`perswitch-routed.tsv`) and, across two series, from three to five for llama (`VGPU_HOST_GPU_PTX_RECORD=0`, `perswitch-all.tsv`); rows 2 and 3 from three
(`perswitch-all.tsv`), row 4 from four (`perswitch-pinread.tsv`). These are screening numbers: the table at the top is the measurement. Ollama 0.21 launches without programmatic edges.

The same recording was most of the prefill's gap: a settled 195-token prefill of llama3.1:8b is 18.9 ms against the card's 18.8 (27.4 at base). qwen's stays at 48 ms against 34; part C's work.

How each stays correct:

1. Recording is left out only when the run's plan is the card's, from its record, and the record's last card run never changed sides. Without a record, on the default route, everything is recorded as before
   (part C measured `PTX_RECORD=0` on the default route with a 35b model: not usable; that case is in the unit test). If the plan ends anyway the run stays on the card instead of going back to the default
   policy. Not under `VGPU_HOST_GPU_ALL=1`, which has no router: `VGPU_HOST_GPU_PTX_RECORD=0` does it there.
2. The table of graphs counts every access that could change a graph; only a graph whose count has not moved is launched unread. The short replay is used only in the pass-through state (patch 0077), while
   the allocation layout is the one the last replay backed.
3. Only for a graph that is one chain, on sm_90 and newer. In any other shape an edge of that kind could let a node start before one it depends on.
4. A block from `cudaMallocHost` (64 KiB to 64 MiB) is registered at its second large read and released before it is freed. A queued write from such a block goes through a copy, since the driver would read it late.

## The router's fault

A settled plan ends when the process has lived longer than the runs in its record. That counted the time a server waits for its next request, and it did not count that a server was asked more. The second such
run ruled the card out for the program for good. qwen3.5:4b, 60 s of waiting before the last request (`server-idle.tsv`):

| tok/s | settled | waited 60 s, first / second / third run | then without waiting |
|---|---|---|---|
| base | 187 | 179 / 180 / 178 | 178 |
| new, `ROUTE_SERVER=0` | 211 | 201 / 200 / 185 | 187 |
| **new** | **211** | **210 / 209 / 209** | **210** |

One run a cell. Idle time is now left out of the bound and of the recorded price; a run with more units than the reference may take proportionally longer; a settled run that did a quarter more or less work than
the priced one prices nothing. A run that is slower for the same work still ends (unit tested).

Before the "stay on the card" rule was added, a plan that ended without recorded stores cost about 12 s (2.5 GiB moved, 10.3 s simulated, one run). That is why the rule is there.

Worst case (`server-forced-kernel.tsv`): a settled qwen3.5:4b in which one small kernel is forced into the simulator. Decode 11.6 tok/s against 8.3 at base, settled prefill 405 to 410 ms against 921. Both
are unusable, the new one is not worse. A program like this is already mis-planned at base.

## The first run with an empty cache (patch 0237)

The router tries the card once, in its third run. That is also the first run in which `CARDSTORES` loads kernels without the recording. They are another text than the recorded kernels, and the driver's cache
goes by the text: the first two runs compiled the recorded ones, so base's trial reads its kernels from the cache (0.07 s), while 0229's trial compiled its own (1.52 s; both from part X's logs). The program waits for
each of them in `r28cold_ready`, and that wait was in no counter the router takes as one-time cost. The trial was found 1.49 s behind at unit 1118 and ended, and the card was out for the program.

`VGPU_HOST_GPU_CARDSTORES_ONCE` (a default, for 0229's plain kernels only):

- the wait for such a kernel, and making its text on the launching thread, are one-time cost: no part of being behind;
- in the card's first run they are left out of the run's price too (a kernel only when its load took 10 ms or more, so was compiled), and out of the bound on one-time cost alone. Otherwise the run would end,
  lose by its price, and not be tried again. A later run is priced with whatever it loads. Not with `CUDA_CACHE_DISABLE`, where every run compiles.

The kernels could instead be compiled in the background while the recorded ones run (the worker takes work behind everything waited for: `submit_later`, patch 0181). It was not done: the driver compiles one
module at a time, so it would compete with the first run's own compiles, and programs that settle on the CPU side would pay for nothing.

Status: not built and not measured when written (no rig). Unit tests are in `test_turbo_smallbig_r38.cpp`; the proofs listed below are of `d388ee0b0`, without 0237.

## Does anything grow with the card?

No. The same model under three simulated cards on this one (`cardsize.tsv`, three runs):

| | native, 96 GB | Turbo as 96 GB | as RTX PRO 4500, 32 GB | as RTX 5090, 32 GB |
|---|---|---|---|---|
| smollm2: load s | 1.01 | 1.30 | 1.29 | 1.30 |
| smollm2: card memory MiB | 1,233 | 1,222 | 1,222 | 1,222 |
| smollm2: runner's host memory MiB | 596 | 2,220 | 2,174 | 2,212 |
| llama3.1:8b: load s | 2.45 | 2.12 | 2.60 | 2.60 |
| llama3.1:8b: card memory MiB | 22,397 | 22,348 | 9,380 | 9,380 |
| llama3.1:8b: runner's host memory MiB | 5,108 | 5,705 | 5,899 | 5,867 |

- Backing follows the live allocations, and the write map is 16 MiB whatever the card. smollm2 leaves about 96,700 of the card's 97,887 MiB unused, llama3.1:8b about 75,500, on the real card and under Turbo alike.
- llama takes 22,348 MiB on a 96 GB card and 9,380 on a 32 GB one. Native takes the same as Turbo on the 96 GB card, so this is Ollama's choice for the memory it is told of (most likely a longer default context), not Turbo's.
- Turbo's cost in host memory (about 1.6 GB for smollm2) is the same for all three cards. It was not looked into.

## What is left

- The page's method, `VGPU_HOST_GPU_ROUTE_DIR=off`, keeps no record, so a program never settles: 0229 brings it to 78 to 91 % (`page` in `rows-9dfb7c62e.tsv`), against 95 to 99 % with a kept folder.
  An Ollama user has a kept folder. The page's rows could be taken that way.
- First request of llama and granite after a load: 111 and 65 ms against 22 and 10. First use of kernels on a new prompt length; not touched.
- qwen's prefill, 48 ms against 34: part C.
- The graph edges inside part C's prefill segments (0219) are not marked: C builds its own node views.

## Control

`VGPU_HOST_GPU_DEFAULTS=0` on `d388ee0b0`, two runs each, decode tok/s: smollm2 598 and 584, granite 341 and 373, qwen 149 and 150, llama 178 and 179.

## Proofs

On `d388ee0b0` (the final code; the commit after it adds only this document, its data and scripts), against `53f9e0177`:

| | result |
|---|---|
| apply.sh, check.sh, turbo-lint | clean |
| unit tests: nothing set / five switches 0 / five switches 1 | 219 of 219, three times |
| stand-in suites: nothing set / five switches exported as 1 | 29 of 29, twice |
| 140 files: nothing set / `DEFAULTS=0` / five switches 0 | 0 different, three times |
| card graph against the same nodes one by one on the card (`VGPU_HOST_GPU_GRAPH_VERIFY=4`, `_SIDE=card`, `ALL=1`), switches off and on | 0 bytes different: smollm2 7 checks, granite 7, qwen 24 |

New tests: `test_turbo_smallbig_r38.cpp`; step 11 of the `graph` stand-in suite (every form of the program with and without the pass-through state, edges on sm_90, page-locked memory written right after a copy,
freed and taken again).

## The same tokens as the card?

Ten prompts of 195 tokens, 24 greedy tokens, top 20 log-probabilities, against native, which repeats itself exactly (`exactness.tsv`; the granite rows of `firstshape.sh` were run twice with the same counts, the others once):

| requests equal to native's | base | new | new, four switches 0 |
|---|---|---|---|
| qwen3.5:4b, settled folder | 10 of 10 | 10 of 10 | 10 of 10 |
| granite3.1-moe:1b, settled folder, prompts it has not seen | 2 of 10 | 2 of 10 | not run |
| granite3.1-moe:1b, the same folder again | not run | 10 of 10 | 10 of 10 |

(The four: all but `ROUTE_SERVER`.) 0229 does not change the count. A second set of ten prompts (`logp.sh`), whose shapes the folder already had, was 10 of 10 for granite, qwen and llama in every variant.

granite's difference is `VGPU_HOST_GPU_LIBS_WARM`, on by default since long before this round. An expert's matrix product has as many rows as tokens chose that expert, so a new prompt brings shapes cuBLAS has not
met, and the first calls of a new shape are computed by Turbo's own multiply while the library loads its kernel. With `LIBS_WARM=0`, `ALL=1` goes from 2 of 10 to 10 of 10 (`firstshape.sh`). Its prefill was
not slower: 12.2 ms against 13.1 (median of one process's requests 2 to 10). On the default policy with no folder 9 of 10 are exact with it; the first request after load still differs. The default is left as it is: the cost
for models with larger kernels to load, and for qwen3.5:35b-a3b, was not measured.


## Files

`final.sh` (rows), `perswitch-*.sh`, `server.sh`, `size.sh`, `timeline.sh`, `verify.sh`, `proofs.sh`, `mkpatch.sh`, `logp.sh` and `firstshape.sh` (tokens) in `scripts/r38-smallbig`.
The scripts' own clean-up was changed after the runs (no more kills by name; the drivers end their process group); nothing they measure changed. Another session (part V) opened a one-second read-only shell on the
rig at 11:13:15 UTC; it fell in a series that had been stopped and deleted, and before the first run of `server-forced-kernel.tsv` (11:13:29). No kept run covers it.
