# Ollama's first request at a new prompt length, and a graph's first replay (round 36 part R6)

Four switches, all **off** unless set to `1` (read through `r28_env`), patch 0181:

- **`VGPU_HOST_GPU_PARSENEXT`**: when a kernel is first used, the kernels of its module that differ from it in one integer template argument are parsed by
  patch 0122's workers, before the program asks for them.
- **`VGPU_HOST_GPU_CARDNEXT`**: the driver compiles (or loads from its cache) the same kernels ahead, on patch 0074's worker.
- **`VGPU_HOST_GPU_PARSEKEEP`**: the kernels a program used are written to its route directory; the next run readies their modules and parses them on the
  workers from the moment the program registers the modules. Nothing with `ROUTE_DIR=off`.
- **`VGPU_HOST_GPU_GRAPHFIRST`**: a new graph whose kernels the card has all run before is made one card graph before its first replay.

`VGPU_HOST_GPU_NEWLEN_STATS=1` times the first-use work (section 1). They change who does the work and when, not what is parsed, compiled or launched.

llama3.1:8b, first request at 183 tokens: **251 -> 71 ms** (native 51), 60 with 2 s between requests. First request after a server restart: **429 -> 98 ms**
(native 178).

A10G (g5.2xlarge, 8 vCPUs, driver 620.70.10), Release, Ollama 0.40.21 (llama3.1:8b, qwen3.5:4b) and 0.21 (granite3.1-moe:1b), `VGPU_MEMO=0`; `ROUTE_DIR=off`
unless said. Data: `docs/newlen-r36-data/`. Scripts: `scripts/r36-w6-newlen/`.

## 1. Where the first request's time went

Own time per span, one run of the defaults (`breakdown.md`: every request), ms:

| | llama 183 tokens, first | llama 459, first | llama, first after the load | qwen 183, first | qwen, first after the load |
|---|---:|---:|---:|---:|---:|
| prefill | 232 | 357 | 388 | 386 | 791 |
| **PTX parse** (kernels) | **143** (6) | **190** (5) | **176** (9) | **211** (10) | **308** (19) |
| making the kernel's own text, tables | 11 | 14 | 15 | 16 | 24 |
| register estimate | 8 | 11 | 13 | 13 | 22 |
| waiting for the driver's compile or cache load | 11 | 11 | 28 | 23 | 51 |
| module load (split, declarations) and its card text | 0 | 0 | 109 | 8 | 241 |
| launches, copies and the card's own work | 46 | 116 | 34 | 82 | 107 |
| not in a span (llama-server) | 13 | 15 | 12 | 33 | 37 |

So it is the parse. ggml has one instance of `mul_mat_q` for each number of columns a tile may take, 35 to 65 ms each to parse, and the prompt's length chooses
which run: each new length meets kernels no request used before. Route decisions and the graph set-up are not in it. The parse has no hot spot left after
part K5 (a flat profile), so it was moved, not made faster.

**qwen's 3,353 launches.** On a second prompt of a length llama-server makes 4 new graphs and launches each at once. Patch 0062 makes a card graph from what a
replay's launches did, so a new graph's first replay always ran node by node, and was then captured as well (66c, 195b, 483b in `breakdown.md`: 22 to 24 ms of
launches and 8 to 9 ms of building).

## 2. The change

**PARSENEXT.** At most 24 kernels per used kernel, the widest value first, then the nearest; at most `VGPU_HOST_GPU_PARSENEXT_MIB` (8) MiB of kernel text a
process. Two threads at nice 10. A guess starts only when the launching thread has met nothing new for 30 ms: without that rule
(`try-noquiet.jsonl`) qwen's first request after the load took 844 ms against 779. The launching thread never waits for a guess that has not begun; it
parses the kernel itself.

**CARDNEXT.** A guess starts after 250 ms with no launch and nothing asked for. The driver compiles one module at a time, so an earlier version that
started at once made first requests slower (424 -> 600 ms). The worker also does the driver's first look at the kernel's function (register count, address
table), which cost the first launch of a kernel with local memory up to 40 ms.

**PARSEKEEP.** `<route dir>/parse-<program>.r36`, one line a kernel: the digest of its fatbin and its name, appended at first use, at most 512. No code is kept, so a changed
library or a torn file costs at most a parse. 157 lines, 19 KB for the three models.

**GRAPHFIRST.** The graph is captured from its own nodes. It is refused, and runs as before, when a kernel has not yet run queued on the card, or a node has other argument
sizes, a new block shape, more shared memory, mapped host memory, a fused kernel's overlapping output, or does not fit the card.

## 3. Results

Medians of 5 kept rounds after 2, prefill ms. `off2` and `on2` are the A/A pairs; **on** = PARSENEXT + CARDNEXT + GRAPHFIRST. Full tables with ranges: `ab-series.md`, `ab-gap.md`,
`ab-restart.md`, `ab-cold.md`, `ab-warm.md`.

Requests one after the other, native / off / off2 / **on** / on2:

| tokens (llama) | request | llama3.1:8b | qwen3.5:4b | granite3.1-moe:1b |
|---|---|---:|---:|---:|
| 63 | first after the load | 178 / 519 / 427 / **436** / 426 | 281 / 791 / 773 / **790** / 800 | 15 / 1439 / 1453 / **1452** / 1447 |
|  | second | 24 / 153 / 147 / **148** / 147 | 63 / 108 / 88 / **116** / 96 | 12 / 128 / 126 / **23** / 24 |
|  | third | 24 / 27 / 27 / **27** / 27 | 63 / 135 / 134 / **88** / 88 | 12 / 18 / 17 / **18** / 18 |
| 183 | first at the length | 51 / 251 / 258 / **71** / 71 | 84 / 398 / 393 / **193** / 190 | 17 / 174 / 137 / **33** / 33 |
|  | second | 51 / 56 / 56 / **56** / 56 | 81 / 152 / 153 / **116** / 96 | 17 / 24 / 25 / **25** / 27 |
|  | third | 51 / 56 / 56 / **56** / 56 | 80 / 94 / 94 / **95** / 94 | 17 / 25 / 24 / **25** / 25 |
| 459 | first | 121 / 368 / 373 / **140** / 140 | 124 / 384 / 386 / **189** / 188 | 57 / 142 / 144 / **118** / 117 |
|  | second | 121 / 127 / 127 / **127** / 127 | 124 / 168 / 187 / **155** / 155 | 63 / 146 / 143 / **115** / 116 |
|  | third | 121 / 127 / 127 / **127** / 127 | 122 / 138 / 138 / **138** / 139 | 37 / 47 / 47 / **47** / 47 |
| 1767 | first | 436 / 462 / 462 / **462** / 462 | 362 / 440 / 439 / **439** / 439 | 114 / 164 / 165 / **164** / 164 |
|  | second | 436 / 462 / 462 / **462** / 462 | 362 / 439 / 437 / **438** / 438 | 113 / 160 / 160 / **161** / 160 |
|  | third | 436 / 462 / 462 / **461** / 461 | 362 / 437 / 439 / **439** / 439 | 113 / 161 / 161 / **160** / 160 |
| all 12 | sum | 2050 / 3077 / 2993 / **2574** / 2565 | 2109 / 3672 / 3663 / **3164** / 3196 | 587 / 2627 / 2604 / **2339** / 2335 |

2 s between requests, the same columns:

| tokens | request | llama3.1:8b | qwen3.5:4b |
|---|---|---:|---:|
| 63 | first after the load | 178 / 412 / 418 / **420** / 418 | 281 / 678 / 669 / **671** / 664 |
|  | second | 25 / 146 / 146 / **28** / 28 | 63 / 87 / 107 / **88** / 87 |
|  | third | 24 / 27 / 27 / **27** / 27 | 63 / 135 / 134 / **82** / 82 |
| 183 | first at the length | 51 / 251 / 254 / **60** / 60 | 83 / 400 / 398 / **173** / 168 |
|  | second | 51 / 56 / 56 / **56** / 56 | 81 / 152 / 151 / **79** / 79 |
|  | third | 51 / 56 / 56 / **56** / 56 | 80 / 94 / 94 / **93** / 93 |
| 459 | first | 121 / 371 / 372 / **130** / 130 | 124 / 384 / 382 / **178** / 179 |
|  | second | 121 / 127 / 127 / **127** / 127 | 124 / 185 / 167 / **166** / 164 |
|  | third | 121 / 127 / 127 / **127** / 127 | 122 / 138 / 137 / **138** / 138 |
| 1767 | first | 436 / 462 / 462 / **462** / 462 | 362 / 432 / 431 / **430** / 430 |
|  | second | 436 / 462 / 461 / **461** / 462 | 362 / 430 / 431 / **429** / 429 |
|  | third | 436 / 461 / 462 / **462** / 462 | 362 / 431 / 430 / **428** / 429 |
| all 12 | sum | 2048 / 2961 / 2966 / **2417** / 2417 | 2109 / 3542 / 3548 / **2961** / 2956 |

The server restarted every round with its route directory kept, native / off / **all four switches** / again:

| tokens | request | llama3.1:8b | qwen3.5:4b | granite3.1-moe:1b |
|---|---|---:|---:|---:|
| 63 | first after the load | 178 / 429 / **98** / 91 | 281 / 657 / **187** / 187 | 15 / 334 / **303** / 298 |
|  | second | 24 / 150 / **36** / 36 | 63 / 103 / **108** / 108 | 12 / 97 / **18** / 18 |
|  | third | 24 / 27 / **27** / 27 | 63 / 129 / **81** / 81 | 12 / 14 / **14** / 14 |
| 183 | first at the length | 51 / 226 / **113** / 113 | 84 / 394 / **146** / 146 | 17 / 121 / **25** / 25 |
|  | second | 51 / 56 / **55** / 55 | 81 / 144 / **109** / 110 | 17 / 21 / **21** / 21 |
|  | third | 51 / 55 / **55** / 55 | 80 / 92 / **92** / 92 | 17 / 21 / **21** / 21 |
| 459 | first | 121 / 344 / **139** / 140 | 124 / 370 / **175** / 175 | 57 / 137 / **63** / 63 |
|  | second | 121 / 127 / **127** / 127 | 124 / 158 / **140** / 141 | 63 / 140 / **60** / 60 |
|  | third | 121 / 127 / **127** / 127 | 122 / 136 / **135** / 135 | 37 / 43 / **43** / 43 |
| 1767 | first | 436 / 461 / **460** / 461 | 362 / 430 / **428** / 429 | 114 / 137 / **137** / 137 |
|  | second | 436 / 461 / **460** / 460 | 362 / 430 / **428** / 427 | 113 / 135 / **135** / 135 |
|  | third | 436 / 461 / **460** / 460 | 362 / 428 / **426** / 428 | 113 / 135 / **135** / 135 |
| all 12 | sum | 2050 / 2923 / **2157** / 2155 | 2109 / 3481 / **2460** / 2454 | 587 / 1338 / **975** / 968 |

Texts: llama and qwen equal native's in every run. granite's differ from native's on 4 of 12 prompts with the switches off and on alike (part P6's subject).

Part P's harness (10 prompts of 195 tokens after three warm-ups, then 256 tokens; `ab-warm.md`):

| model | | native | off | off2 | on | on2 |
|---|---|---:|---:|---:|---:|---:|
| llama3.1:8b | prefill tok/s | 3893 | 2488 (64%) | 2478 | **2796 (72%)** | 2761 |
| | first of the 10, ms | 57 | 288 | 292 | 194 | 200 |
| | decode tok/s | 92.3 | 86.9 | 86.7 | 86.8 | 86.8 |
| qwen3.5:4b | prefill tok/s | 2459 | 1911 (78%) | 1917 | **1995 (81%)** | 1986 |
| | decode tok/s | 97.8 | 89.2 | 89.3 | 89.3 | 89.4 |
| granite3.1-moe:1b | prefill tok/s | 14480 | 6892 (48%) | 6763 | **9993 (69%)** | 9921 |
| | decode tok/s | 414.5 | 342.9 | 342.3 | 341.8 | 342.1 |

An empty driver cache, as on a new machine (llama3.1:8b, 5 s between requests, 3 runs, `ab-cold.md`; `next` = PARSENEXT + GRAPHFIRST):

| tokens, request | native | off | next | on |
|---|---:|---:|---:|---:|
| 63, first after the load | 43736 | 3083 | 3068 | 3085 |
| 63, second | 25 | 1500 | 1391 | **28** |
| 183, first | 51 | 2129 | 1958 | **99** |
| 459, first | 121 | 2964 | 2766 | **130** |

What the tables say:

- **PARSENEXT and CARDNEXT** give the first request at 183 and 459 tokens. With requests back to back CARDNEXT finds no quiet moment and PARSENEXT does nearly all of it; with pauses CARDNEXT takes
  another 10 to 40 ms, and with an empty driver cache it is nearly the whole gain.
- **The second prompt after a load** (llama, 63 tokens: 147 ms) is not helped when it follows at once: the parses have not had time. With a pause, or a record, it is 28 to 36 ms.
- **PARSEKEEP** is the one that helps the first request after the load. It needs a route directory (the default outside these measurements). Load time is the same: 3.07 against 3.12 s, 2.83 against 2.82,
  granite 1.04 against 1.29.
- **GRAPHFIRST** takes 35 to 73 ms off qwen's second prompt at 183 tokens and 46 to 53 ms off the third at 63. All of qwen's new graphs were taken (18 of 18 in a run, none refused). llama does
  not change.
- **Slower:** qwen's second prompt after a load, when it follows at once: 116 and 96 ms against 108 and 88 (`ab-series.md`), 103 against 86 on the final tree, 109 with a record; with a pause it is unchanged. The
  workers are parsing then. granite's decode in the 8-token series, 4.57 / 4.61 -> 4.73 / 4.72 ms a token, for the same reason; over 256 tokens decode is unchanged. Nothing else is outside the A/A pairs.

**Memory.** One run each, peak anonymous memory of the runner: llama 7,317 -> 7,542 MiB, qwen 6,814 -> 7,005 MiB. So the parsed kernels take about 200 MiB; `VGPU_HOST_GPU_PARSENEXT_MIB` bounds them.

**Other programs** (`rows-table.md`, all four switches): mini-B 6.86 / 6.88 / 6.90 s whole run (off / off2 / on), 15.6 / 15.5 / 15.8 tok/s; resnet50 7.1 / 7.3 / 7.2 ms a call with the same output hash.
One uncounted resnet50 run with the switches, the row's second process, took 4.55 s instead of 2.65; four more each with an empty driver cache (`coldtorch.txt`: 2.59 to 2.65 s with and without) did not
repeat it. mini-B from an empty driver cache: 9.61 to 10.01 s with the three switches, 9.95 to 10.41 s without.

**The merged tree** (d8b5259f8, LATETHREADS on by default), the restart rows again, 3 kept rounds (`ab-merged-restart.md`): llama 420 -> 110 ms first, 227 -> 113 at 183 tokens, 344 -> 139 at 459;
qwen 683 -> 188, 400 -> 147, 376 -> 177; granite 335 -> 286, 119 -> 25, 140 -> 62. The same as above.

## 4. VGPU_HOST_GPU_LATETHREADS (part H4, patch 0171) on runs that move to the card midway

Asked of this part because H4 had not measured it. `late.py`; medians of 5 kept after 2 (`late-first.md`, `late-series.jsonl`, `late-midrun.jsonl`, `late-ollama-*.md`), seconds:

| | native | off | off2 | on | on2 |
|---|---:|---:|---:|---:|---:|
| mini-B, first run (no route directory yet) | 6.06 | 10.60 | 10.61 | 10.58 | 11.04 |
| sc_gpu, its second run: starts in the simulator, moves midway (8 series) | 0.539 | 0.706 | 0.705 | 0.714 | 0.715 |
| sc_gpu, third run: 409 of 1,432 launches on the card (8 series) | 0.540 | 0.770 | 0.768 | 0.772 | 0.773 |
| 3DCONV, first run | 0.570 | 0.699 | 0.697 | 0.699 | 0.703 |
| `movemid.cu` (10 million printf lines, small launches, then large) | 1.077 | 1.000 | 0.999 | 1.009 | 1.012 |
| granite prefill / decode tok/s | 14466 / 414.6 | 7033 / 344.3 | 6885 / 342.7 | 7047 / 342.6 | 7059 / 343.8 |
| llama3.1:8b prefill / decode tok/s | 3894 / 92.3 | 2490 / 86.8 | 2473 / 86.7 | 2504 / 86.7 | 2486 / 86.9 |

Outputs equal native's in every program run and every warm Ollama run. Two of 14 mini-B runs never moved to the card with it off, and two of 14 with it on (11.5 to 12.1 s). It costs 3 to 9 ms when
the driver has to start midway, and has been the default since 9c0460230.

## 5. Proofs

`proofs.md`: tree f5a1ec94a, this branch merged with origin/r36-pr2 at 7ab73b8bc, against 7ab73b8bc:

- `apply.sh`, `check.sh` (615 files), `turbo-lint.sh`: pass. Unit tests: 193 of 193, the switches unset and all four on (`test_turbo_newlen_r36`: 7 cases).
- Stand-in suites: 19 of 19, the switches unset and all four on. `graph` has a new step 10 for GRAPHFIRST; its older steps pin the switch off, because they count the first replay's launches.
- 140 files: 0 differ unset, with `DEFAULTS=0`, and with all four on (no card in this proof).
- `VGPU_HOST_GPU_GRAPH_VERIFY=1`, `_SIDE=card` on qwen3.5:4b with GRAPHFIRST (`graph-verify.md`): 166 replays checked against the same nodes launched one by one on the card, 3.8 GB each, no byte different.

Sections 1 to 3 were measured on cbe4df781, before the merges that brought LATETHREADS, CUTVER, CARDSTAY and CARDREGS in as defaults; the proven tree gives
the same rows (`ab-final-tree.md`, 2 kept rounds: llama at 183 tokens 252 -> 71 ms, qwen 397 -> 178; after a restart llama's first request 98 ms, qwen's 171; texts equal native's).

## 6. Recommended defaults

PARSENEXT, CARDNEXT, PARSEKEEP and GRAPHFIRST on together. Before that, in the order of what is at risk:

- a second card generation (all of this is one A10G);
- a machine with 2 vCPUs, where the workers have no core of their own;
- the 200 MiB, if small machines matter: `VGPU_HOST_GPU_PARSENEXT_MIB=2` was not measured.

## 7. What is left

- llama, 183 tokens, back to back: 71 against 51 ms native, of which about 10 are the driver's cache loads and 5 what every request pays (56 the second time).
- After a restart 183 tokens still takes 113 ms: six cache loads of 8 ms. The record could ask CARDNEXT for its kernels as well.
- qwen's first request after a load without a record: 790 ms, 308 of them parse and 184 module loads, all inside one request.
- qwen at 459 tokens, second prompt: 155 against 124 ms. In one timed run 57 ms were in cudaMemcpy and 48 in synchronising, both with the card's own work in them; not looked at further.

Not tested: more than one card, programs that fork, two servers sharing a route directory (the record is appended to a line at a time), models other than these three.
