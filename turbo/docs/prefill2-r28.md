# Round 28 part AE: prefill2 (patch 0084)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch r28-prefill2, on origin/r28-prefill120 f5f93f8e (part AA's 0083). Patch `turbo/patches/0084-prefill2.patch` plus new overlay files. There are two
switches, both off by default:

- `VGPU_HOST_GPU_GRAPHSHAPE=1`: a CUDA graph replay whose nodes match the card graph made for that exec in kind, kernel and argument sizes, but
  not in values, gives the card graph the new values instead of dropping it. "Values" here means grids, block shapes, shared bytes, argument
  bytes and copy ranges.
- `VGPU_HOST_GPU_PARSE1=1`: the card's image fill takes the images the simulator's walk already decompressed, instead of running zstd on the same
  fatbin a second time.

## What was asked, and what changed in the asking
Part AA measured on the RTX PRO 6000 (qwen3.5:4b, Ollama 0.40.21, ALL+LAUNCHQ+PASSTHRU, warm driver cache):

- (a) Prefill card graphs are learned, but replay only when the next prompt has the same token count.
- (b) The first request costs about 3.5 s of first-use module work.

While this part was running, AA's 0083 took the parse half of (b): the ptxcard parser's searches now stop at each line's end, and
`VGPU_HOST_GPU_PARSE_ONCE` was added. Main then asked this part to keep only what 0083 does not cover and to spend the time on (a). 0084
therefore holds no parser work. The only (b) item is the second zstd pass, which AA's profile also names (about 342 ms of its 1.08 s
LOAD=1 first request).

## How GRAPHSHAPE works
llama-server keeps one executable graph per ggml graph. When a node's values change, it updates that same exec in place.

Before this patch, the card graph (patch 0062) was keyed by every node's exact bytes. Such a replay was therefore counted as `mismatched`: the
card graph was dropped, the replay ran node by node, and a new card graph was learned.

With the switch on, the following happens:

- `r26_build` keeps, for every kernel node, the card function it ran (`R26Plan::r28pf2_cards`).
- It also checks that the notes were the program's own launches, with the same grid, block, shared bytes and argument bytes. A plan whose
  notes are not exact is never patched, for example one with a patch-0076 fused copy.
- On a mismatch, `replay_on_card` asks `r28pf2_patch` before dropping the plan. A replay is refused if any of these differ: the node count,
  the kind at any place, the kernel at any place, or an argument count or size. It is also refused if it needs more than 48 KiB of dynamic
  shared memory beyond what the kernel had, or if it passes a pointer into mapped host memory.
- Otherwise the kernels are captured again on the capture stream with the replay's values. These are the same card functions in the same order,
  with patch 0077's copy nodes taken from the replay's keys. `cuGraphExecUpdate_v2` then puts them into the card's exec.
- If the driver refuses the update, a fresh exec is instantiated from the same capture and the old one is freed.
- The plan's keys become the replay's keys, and the replay is one graph launch as before.
- The card's bits are those of the same kernels with the same arguments, which is what the node-by-node card replay gives.
- llama-server also makes a NEW exec for some shapes (it captures and instantiates the ggml graph again). A replay of an exec with no card graph
  first looks for another exec's card graph that passes the same rules (`r28pf2_adopt`, the most recently used one if several do). It moves that
  card graph to the new exec, patching it when the values differ. With none, the replay runs node by node and is learned, as before.

Code: `files/include/vgpu/host_gpu_r28_prefill2.hpp` (rules) and `files/src/runtime/host_gpu_r28_prefill2_members.inc`. Hunks: two lines in
`host_gpu_r26_graph.inc`, two plan fields, and the includes, init and summary in `host_gpu.cpp`. Summary line:
`host_gpu_graphshape: on=1 asked patched updated reinstantiated failed nodes_changed patch_s refused=<reason:count> adopt_asked adopted adopted_same`. With
`VGPU_HOST_GPU_GRAPH_WHY=1`, each of the first 64 patches is logged with its node count, first kernel, the replays the card graph had before,
and the first changed node's grid before and after. Each refusal is logged too, and so is each new exec that took no card graph (with the reasons
the held card graphs gave).

## How PARSE1 works
The images are decompressed by two walks:

- the simulator's walk: `registered_ptx`, which calls `pick_cubin` (the cubins) or `extract_registered_ptx` (the PTX);
- the card's walk: `CardSource::list` → `fill_from_fatbin`, which calls `extract_elf_for` and `extract_ptx` on the same fatbin with the same
  architecture.

With the switch on in turbo mode:

- The first walk's decompressed list is kept in `r28p1::DecodedKeep`, keyed by fatbin, architecture and walk. For the PTX walk this is a memory
  copy, because `pick_best` moves its text out.
- The fill takes the kept list once instead of decompressing.
- When the card's fill comes first (part R's `VGPU_HOST_GPU_LOAD=1` prepares a module's card text on a worker as soon as the program registers it),
  the fill keeps the PTX images that run on the card's architecture, and `extract_registered_ptx` takes them. Those are all the simulator's
  pick can use when its device is of that architecture (`ptx_runs_on`, `pick_ptx`).
- A list nobody takes (a module the card never runs) is pushed out oldest first beyond 1 GiB (qwen3.5:4b keeps 0.74-0.89 GiB over its 23 modules,
  most of it taken right away).

Hunks are in `nvidia/src/fatbin_sass.cpp`, `fatbin.hpp` and one line of `runtime_api.cpp`. Summary line:
`host_gpu_parse1: on=1 kept taken taken_mib missed`. Its `missed` counts each look that found nothing: in the A/B, 23 from the walk that
comes second finding no list under the other key form, and 23 from the look the walk that comes first makes. None of these decompress more than
before.

## Reproduction on the L4 (g6.2xlarge, sm_89, profile nvidia/l4)
Data: `docs/prefill2-r28-data/repro/`. This is the tree before 0084 (origin/r28-prefill120 588f34b7), with ALL+LAUNCHQ+PASSTHRU, route off,
and a warm driver cache, one run.

- The first request (66 tokens) has a wall time of 3.48 s, against native's warm ~0.7 s (from the A/B below).
- Warm prefill: 63 tokens 0.120 s (native 0.062), 483 tokens 0.202 s (0.129), 1899 tokens 0.532 s (0.424).
- Graphs: learned=36 replays=804 mismatched=16.
- On this card too, the simulator and the card get the ggml modules as PTX: 23 modules, `ptx_loads=23`.

perf of the first request (`first-request-children.txt`): `module_card` 44%, `scan_ptx_for_card` ~22%, `ptxcard::parse` 16.6% (the scan and
the rewrite each parse once; PARSE_ONCE was off), and zstd 14.5%. The zstd time splits evenly between `extract_registered_ptx` (250 samples)
and the card's fill (228 samples).

### Where an L4 prefill goes: no graphs
I split each request's busiest-thread samples into prefill and decode (`scripts/r28-prefill2/phases.py`, GRAPHSHAPE on,
`docs/prefill2-r28-data/smoke/`):

| request | prefill ms | copy_out | module | graph make | graph run | launch | program |
|---|---:|---:|---:|---:|---:|---:|---:|
| 63 tok | 120 | 55 | 0 | 0 | 0 | 54 | 9 |
| 483 tok (first) | 652 | 56 | 337 | 0 | 0 | 242 | 10 |
| 483 tok (again) | 203 | 60 | 1 | 16 | 5 | 108 | 10 |
| 1899 tok | 531 | 96 | 0 | 0 | 0 | 406 | 22 |

On the L4 profile, llama-server runs prefill as plain launches, not graphs. The 16 mismatched graphs are graphs in which about 4 nodes change
after each new prompt (64 changed nodes over 16 patches); I take them to be decode graphs. So on this card GRAPHSHAPE can move decode and the
whole run, but not prefill. The rest of an L4 prefill is the per-launch cost (parts Y and U) and the state copy (0083's PREFILL120, off in these
rows).

Running the rtx-pro-6000-server profile on the L4 card is not a stand-in for the big card: 52k launches go to the simulator, prefill falls to
38 tok/s, and the text differs.

## A/B on the L4 (5 alternating rounds + A/A)
`scripts/r28-prefill2/ab84.sh`, data `docs/prefill2-r28-data/l4-ab/`. Tree r28-prefill2 603d5abf on 588f34b7; the rebase onto f5f93f8e changes
only a stand-in check of 0083. Settings: ALL+LAUNCHQ+PASSTHRU, route off (`VGPU_HOST_GPU_ROUTE_DIR=off`), 32 new tokens per request, and one
warm-up run that is not counted. Cells are medians [min-max] over 5 runs; the prefill columns pool 2 requests per run (n=10).

| variant | first request wall s | 63 tok prefill s | 483 tok first s | 483 tok again s | 1899 tok s | decode tok/s | whole run s | text = native |
|---|---|---|---|---|---|---|---|---|
| native | 0.724 | 0.0622 | 0.122 | 0.130 | 0.4225 | 75.9 | 10.67 | - |
| base | 3.510 [3.487-3.521] | 0.1189 [0.1172-0.1224] | 0.634 [0.627-0.637] | 0.2033 [0.2018-0.2058] | 0.5334 [0.5284-0.5388] | 64.73 [64.52-64.87] | 14.63 [14.51-14.81] | yes |
| GRAPHSHAPE | 3.502 [3.489-3.526] | 0.1196 [0.1178-0.1216] | 0.635 [0.627-0.655] | 0.2010 [0.1987-0.2041] | 0.5329 [0.5278-0.5407] | 65.27 [64.82-65.49] | 14.58 [14.48-14.77] | yes |
| PARSE1 | 3.277 [3.269-3.294] | 0.1201 [0.1179-0.1225] | 0.639 [0.627-0.657] | 0.2044 [0.2035-0.2055] | 0.5340 [0.5233-0.5391] | 64.68 [64.47-65.07] | 14.33 [14.19-14.36] | yes |
| both | 3.283 [3.258-3.311] | 0.1195 [0.1184-0.1212] | 0.629 [0.627-0.635] | 0.2005 [0.1997-0.2023] | 0.5331 [0.5275-0.5379] | 65.44 [65.17-65.55] | 14.29 [14.02-14.30] | yes |
| base again (A/A) | 3.508 [3.497-3.526] | 0.1189 [0.1184-0.1213] | 0.629 [0.625-0.637] | 0.2049 [0.2031-0.2053] | 0.5329 [0.5263-0.5363] | 64.82 [64.40-64.85] | 14.75 [14.55-14.82] | yes |

- PARSE1: the first request goes from 3.51 to 3.28 s (-6.6%). The ranges do not overlap, and the A/A row is 3.508. Over 23 modules, 887 MiB of
  zstd output is not made twice. No other row moves.
- GRAPHSHAPE: decode goes from 64.7 to 65.3 tok/s (+0.8%). The ranges touch (64.87 against 64.82), and the A/A is 64.82, so this is at the edge
  of noise. 16 of 16 mismatched replays were patched, mismatched went from 16 to 0, replays from 804 to 820, and the patches took 6.2 ms in
  total. Prefill is unchanged, because there are no prefill graphs on this card.
- Both switches together: whole run 14.63 to 14.29 s (-2.3%).
- Verify: the text of every request in every run equals the native run's. No word compare was run: the card path gives the card's bits either
  way, and GRAPHSHAPE runs the same kernels with the same arguments.

## RTX PRO 6000 (profile nvidia/rtx-pro-6000-server, the card the prefill graphs were seen on)
`scripts/r28-prefill2/abpro.sh`, data `docs/prefill2-r28-data/pro-ab2/` (the final code, 1c576824). Same settings as on the L4. Native is one
run from `pro-ab1/` (the same day, same rig). Block 2 is part R's `VGPU_HOST_GPU_LOAD=1`: each variant has its own route dir with one
record run first (not counted). Medians [min-max] over 5 alternating rounds.

| variant | first request wall s | 63 tok prefill s | 483 tok first s | 483 tok again s | 1899 tok s | decode tok/s | whole run s | text = native |
|---|---|---|---|---|---|---|---|---|
| native | 0.354 | 0.0304 | 0.0510 | 0.0507 | 0.1424 | 221.3 | 6.62 | - |
| base | 2.680 [2.664-2.740] | 0.0958 [0.0903-0.0999] | 0.413 [0.410-0.418] | 0.1448 [0.1420-0.1489] | 0.3095 [0.3014-0.3224] | 148.5 [146.4-149.2] | 10.68 [10.60-10.78] | yes |
| GRAPHSHAPE | 2.674 [2.656-2.761] | 0.0937 [0.0896-0.0994] | 0.413 [0.405-0.420] | 0.1436 [0.1396-0.1482] | 0.3074 [0.2988-0.3134] | 153.0 [151.5-153.3] | 10.64 [10.62-10.74] | yes |
| PARSE1 | 2.509 [2.495-2.538] | 0.0927 [0.0892-0.0968] | 0.410 [0.405-0.414] | 0.1421 [0.1398-0.1468] | 0.3068 [0.3020-0.3170] | 150.8 [149.0-151.4] | 10.22 [10.16-10.27] | yes |
| both | 2.509 [2.503-2.560] | 0.0963 [0.0914-0.0992] | 0.419 [0.411-0.422] | 0.1468 [0.1433-0.1483] | 0.3104 [0.3038-0.3194] | 152.2 [151.7-152.8] | 10.29 [10.18-10.31] | yes |
| base again (A/A) | 2.665 [2.658-2.718] | 0.0938 [0.0914-0.0983] | 0.410 [0.410-0.413] | 0.1441 [0.1392-0.1457] | 0.3078 [0.3004-0.3221] | 149.0 [148.8-150.2] | 10.64 [10.36-10.77] | yes |
| LOAD=1 | 1.352 [1.328-1.353] | 0.0942 [0.0892-0.0955] | 0.414 [0.409-0.427] | 0.1443 [0.1391-0.1527] | 0.3085 [0.2977-0.3167] | 154.7 [154.4-157.4] | 8.14 [8.05-8.33] | yes |
| LOAD=1 + PARSE1 | 0.985 [0.976-0.996] | 0.0922 [0.0891-0.0990] | 0.396 [0.383-0.404] | 0.1421 [0.1385-0.1482] | 0.3076 [0.2984-0.3209] | 158.0 [154.7-158.9] | 7.41 [7.36-7.73] | yes |
| LOAD=1 + both | 0.994 [0.992-1.002] | 0.0929 [0.0899-0.0969] | 0.399 [0.396-0.402] | 0.1429 [0.1402-0.1458] | 0.3074 [0.3009-0.3186] | 161.4 [160.5-162.0] | 7.40 [7.37-7.64] | yes |
| LOAD=1 again (A/A) | 1.323 [1.310-1.331] | 0.0931 [0.0914-0.1010] | 0.399 [0.393-0.404] | 0.1428 [0.1401-0.1464] | 0.3092 [0.3015-0.3170] | 156.3 [154.2-156.8] | 8.21 [8.02-8.29] | yes |

- PARSE1 with LOAD=1: first request 1.35 to 0.985 s (-27%; A/A 1.32, the ranges are far apart). The whole run goes from 8.14 to 7.41 s. With
  LOAD=1 the zstd work is on the first request's path twice: once on the worker, and once for the simulator's registration read, which waits for
  it. Without LOAD, PARSE1 gives 2.68 to 2.51 s (-6.4%; A/A 2.665).
- An earlier build of PARSE1 kept lists only from the simulator's walk. Under LOAD=1 it took nothing (`taken=0 missed=46`) and did not move the
  first request: 1.359 against 1.303/1.317 (`pro-ab1/`). The fill-first keep was added for that.
- GRAPHSHAPE: decode 148.5 to 153.0 tok/s (+3.0%; A/A 149.0, the ranges do not overlap). With LOAD=1 it is 158.0 to 161.4 (+2.2%). The counters
  are the same in every run: 16 of 16 mismatched replays patched (`updated=16`, no refusals, 4.4 ms in total), `mismatched` 16 to 0, `learned` 36
  to 16, `replays` 804 to 824, and 4 of 20 new execs adopted another exec's card graph (all with the same values). Prefill is unchanged in every
  column.

### Which graphs are mismatched, and do prefill graphs replay across token counts?
Data: `docs/prefill2-r28-data/pro-why/` (GRAPH_WHY runs, the final code).

- With 32 new tokens (`new32-why.txt`), all 16 patched graphs are decode graphs. They have 204-209 nodes, start with `rms_norm_f32` or
  `quantize_q8_1` (the one-token kernels), and 4 nodes change with the KV length, for example grid 1,2,16 -> 1,3,16 at node 90/91, after 27, 28,
  56 and 57 replays. These are the 16 `mismatched` that part AA saw.
- The prefill graphs of this card (285-288 and 334-350 nodes) come on new execs, one per prompt length, and each has a different node count from
  every card graph held. Every one of the 16 new execs that took no card graph was refused by all held card graphs for `count` (three of them
  also once for `func`). The node count changes with the token count, so a value patch cannot cover them, and they are learned once per shape, as
  before. I did not map each new exec to its prompt.
- With 1 new token (`new1-why.txt`, so no decode), 8 graphs of 249-252 nodes that start with `quantize_mmq_few_q8_1`, `rms_norm_f32` or
  `k_bin_bcast` do repeat on the same exec across prompt lengths (grid 16 -> 32 -> 128). GRAPHSHAPE patched all 8: `replays` 0 to 8, `learned`
  20 to 12. In that run prefill went 0.1605 to 0.1424 s for 483 tokens and 0.3199/0.3218 to 0.3070/0.3054 s for 1899, but that was one run
  each. The 5-round A/B above shows no prefill change.
- So, on this card: prefill graphs replay across token counts only where llama-server keeps one exec and the node count stays the same. That is
  a small share of the prefill launches: in the 1-token run, 20 graphs of about 250 nodes against 17,899 queued launches. The prefill time is
  plain launches (part U/Y's per-launch cost) and copies, not graph learning. Native is 0.030/0.051/0.142 s against turbo's 0.094/0.144/0.308 s,
  and GRAPHSHAPE does not close that gap.

## Proofs and tests
All on the RTX PRO 6000 rig, final code (tree ~/r28/ae2, branch at 1c576824 plus the doc), output in `docs/prefill2-r28-data/proofs/`:

- 140-file proof (`scripts/r28-prefill2/prove84.sh`, scripts/r6prove: 16 programs and the 19 bench_turbo kernels, simple and turbo, D2H hash
  and counters, no card). Base is part AA's 0083 tree, against 0084 with the switches off and with `GRAPHSHAPE=1 PARSE1=1`: files=140
  different=0 both ways, no empty hashes, no nonzero exits. An earlier L4 run (0084 without the adopt and fill-first parts, base 588f34b7)
  also gave 140/0 both ways.
- Unit tests: the turbo workflow's target list and -R regex, 95/95 passed. That includes `test_turbo_prefill2_r28` (5 tests: the switch
  word, only values may differ, notes must be the keys' own launches, shared memory and host pointers, a kept list is taken once).
- Stand-in driver suites (`scripts/r28-prefill2/checks.sh`): run_host_gpu_multi_stub, run_host_gpu_stub and run_host_gpu_fusion_stub pass with
  the switches off and on. run_host_gpu_graph_stub passes, including the new step 8. Step 8 checks a patched replay (one more graph launch, one
  update, `mismatched=0`), a refused update that falls back to a new exec (`reinstantiated=1`), the copy-node form with PASSTHRU, and the twin
  form (a new exec of the same kernels: `adopted=1`, 2 more graph launches, 1 card graph made instead of 3). Every run's output equals the
  mode-off output.
- `turbo/tools/check.sh`: the turbo layer reproduces the public resolved tree (615 files).
- Verify error per timed row: every timed row's text equals native's, every request in every run. No `VGPU_HOST_GPU_GRAPH_VERIFY` run was made
  (`verify_runs=0` in all rows): GRAPHSHAPE runs the card's own kernels with the replay's own arguments. PARSE1 hands over byte-identical
  decompressed images, so the module texts are the same.

## Recommended defaults
- `VGPU_HOST_GPU_PARSE1`: on. It is a clear win on both cards. With LOAD=1 on the RTX PRO 6000 the first request drops 1.35 to 0.985 s; without
  LOAD it saves 0.17-0.23 s (-6%). It costs up to 1 GiB of kept images, whose lists are freed when taken.
- `VGPU_HOST_GPU_GRAPHSHAPE`: on. Decode is +3.0% on the RTX PRO 6000 (+2.2% with LOAD), +0.8% on the L4 (at the edge of noise). It never
  refused or failed here. It does NOT speed up prefill: prefill graphs come with new node counts per prompt length.
- Both stay off by default in the patch, as asked, until main folds them.

## What was not tested
- Only qwen3.5:4b. granite3.1-moe:1b is installed on the L4 (~/r28/models40) but was not run.
- No graph verify run (`VGPU_HOST_GPU_GRAPH_VERIFY`) and no word compare. Text = native is the check.
- The driver refusing `cuGraphExecUpdate` was tested only on the stand-in (STUB_GRAPH_UPDATE_FAIL); on both real cards every update succeeded.
- Other Ollama versions, other models whose prefill graphs might keep one node count, and multi-GPU.
- 3 of the planned prompt sizes only (63/483/1899) with 32 new tokens; the 1-token runs are single diagnostic runs.
- The L4 A/B ran the 0084 build before the adopt and fill-first parts were added. The RTX PRO 6000 A/B (`pro-ab2/`) is the final code.
