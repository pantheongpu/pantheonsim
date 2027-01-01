# Pass-through: a program whose launches all go to the card (round 28 part U, patch 0077)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Switch: `VGPU_HOST_GPU_PASSTHRU=1`. Off by default. It is built to run with part O's patch 0071
(`VGPU_HOST_GPU_LAUNCHQ=1`), and every number below was measured with both on: set both.
Recommended default: on, once 0071 is on by default (section 6). Main decides.

Everything here was measured on one rig: g5.2xlarge, NVIDIA A10G, 8 vCPUs, us-east-1, CUDA 13.0 toolkit,
driver "13.5" as Ollama reports it natively. Numbers from other rigs are not comparable with these.

## 1. What the stack costs when every launch is on the card (the "decides" measurement)

Question: with `VGPU_HOST_GPU_ALL=1` (0060), how much of each token's time is this stack's own work, as
against the driver's work and the program's? If under about 10 % on every row, stop.

Method: `perf record --call-graph dwarf` of the warm prefill and the warm decode, one run per cell (this
is a profile, not a timed A/B), each sample given to the innermost owner on its stack: the stack (a
library of this build), the driver (libcuda, libnvidia, libcublas), or the program. Scripts:
`scripts/r28-passthru/decide_oll.sh`, `decide_mini.sh`, `split.py`. Data: `docs/passthru-r28-data/decide/`.
Ollama 0.21.0, base tree 5fe1a74e, before 0071.

| row | native ms/token | ALL=1 ms/token | this stack's CPU, ms/token | stack's share of ALL=1 |
|---|---:|---:|---:|---:|
| granite3.1-moe:1b decode | 2.44 | 4.04 | 1.41 | 35 % |
| granite3.1-moe:1b prefill | 0.069 | 0.287 | 0.140 | 49 % |
| smollm2:latest decode | 4.60 | 5.64 | 0.90 | 16 % |
| smollm2:latest prefill | 0.099 | 0.308 | 0.126 | 41 % |
| smollm2:135m decode | 1.86 | 3.27 | 1.24 | 38 % |
| smollm2:135m prefill | 0.033 | 0.252 | 0.046 | 18 % |
| mini-B decode (--new 32) | 38.9 | 99.2 | 40.0 | 40 % |
| mini-B prefill | 4.77 | 12.9 | 8.9 | 70 % |

Over 10 % on every row, so the mode was built. Where the stack's time went:

- Graph decode (Ollama): the runtime's `topological_order` ran before every replay of a card graph, to
  hand the card the nodes in order. It is quadratic in the node count with two ordered maps: 0.95 of
  granite's 1.41 ms per token.
- Prefill (Ollama): `read_wmap` at each wait (the card's write map is copied back and scanned), and the
  wait inside the held cuBLAS product.
- mini-B: the launch path itself: the verdict lookup, the passes over about 2,000 tracked allocations,
  the string-keyed tables, the synchronous wait of each held product.

Part O's decides found the same launch-path costs. The split agreed with main: O (0071) makes the passes
over the allocations incremental and queues the held products; this patch takes the graph replay's order,
the write map, the verdict lookups, and the state itself.

## 2. What the patch does

The state is built on 0060, not beside it. It exists only while admission is card-first (`all_on`):
`VGPU_HOST_GPU_ALL=1`, or the router's card policy for the unit. That is how the router chooses it: it
has no policy of its own; the router's card units are timed with the state's launches in them, so the
card policy's score includes what the state saves.

- Entered when N launches in a row were taken by the card (`VGPU_HOST_GPU_PASSTHRU_N`, default 64), in
  turbo mode with resident memory, queued launches, one simulated device, no verify run, no launch log.
- Left by the first launch the card does not take, or when admission stops being card-first. Nothing has
  to be copied back at that moment for correctness: the simulator's own launch path pulls what the card
  alone holds before it runs (as it always did). Leaving only clears the card's write map, whose marks
  went unread while in the state.

While in the state:

1. No write map. A launch of a recorded PTX module leaves every chunk the card's, as a launch of an
   unrecorded module does. 0060's "nothing changed since the last launch" test then holds between
   launches, and no wait copies back and scans the map.
2. A known kernel is the driver's launch call and little else (`r28passthru_try`). Taken only when the
   ordinary path has already sent this kernel with this grid, block and shared size, the argument sizes
   are the same, no argument points into mapped host memory, the memory layout is the one the last
   ordinary launch left, and no chunk changed state since. Then: no history, no verdict lookup, no fit
   question, no sums, no pass over the allocations. Anything else (a new kernel or shape, something the
   host wrote that has to be pushed, a kernel that prints, a cooperative or cluster launch, constant banks
   to copy) goes through the ordinary path, unchanged.
3. A graph replay's node order is computed in linear time (`r28pt::topo_order`, the same order as the
   runtime's: of the nodes ready to run, the one added first; unit tested against a copy of the runtime's
   algorithm on 400 random graphs, cycles and duplicate dependencies included).
4. Copy nodes in card graphs (section 5; sub-switch `VGPU_HOST_GPU_GRAPH_COPY`, on with the main switch).

What the host reads still comes back chunk by chunk through the gate, as before.

Summary lines at exit: `host_gpu_passthru:` (enters, leaves, launches the state sent, launches the
ordinary path took while in the state, kernels learned) and `host_gpu_passthru_graph:`.

Files: `turbo/files/include/vgpu/host_gpu_r28_passthru.hpp`, `host_gpu_r28_passthru_graph.hpp` (decisions,
no driver), `turbo/files/src/runtime/host_gpu_r28_passthru_members.inc` (Impl members),
`turbo/patches/0077-passthru.patch` (hooks; a diff on top of 0071), `turbo/files/tests/unit/test_turbo_passthru_r28.cpp`.

## 3. Before and after (Ollama 0.21.0 and mini-Ergo)

5 alternating rounds after one round not kept, order rotated and reversed round by round, one process at
a time, pinned to vCPUs 0-7, all variants from the same build (branch at 0b323c5a).
`VGPU_HOST_GPU_ROUTE_DIR=off` in every variant (no route table: every run is a first run).
`OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1` in every Ollama run; the simulator runs reported the
simulated "NVIDIA A10G" (library CUDA, driver 13.0), the native runs the real one.

- lq: `VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_LAUNCHQ=1` (the baseline: 0071 on)
- lq_again: the same again (the A/A control)
- pt: lq + `VGPU_HOST_GPU_PASSTHRU=1`
- route_lq / route_pt: the same pair without `VGPU_HOST_GPU_ALL`, the router deciding
- native: the same program on the card with no simulator

Each Ollama run: server start, load, warm-up, 20 warm prefills of new prompts, one warm decode of 256
tokens; wall is the whole run. Medians (min-max). Scripts `oll_ab.sh`, `mini_ab.sh`, `table.py`; data
`docs/passthru-r28-data/ab1/`.

| row | variant | prefill tok/s | decode tok/s | wall s |
|---|---|---:|---:|---:|
| granite3.1-moe:1b | native | 14528 (14505-14548) | 414 (413-414) | 6.71 (6.69-6.73) |
| | lq | 3648 (3601-3696) | 252 (251-253) | 13.6 (13.6-13.6) |
| | lq_again | 3629 (3619-3673) | 255 (253-256) | 13.6 (13.6-13.6) |
| | pt | 4970 (4956-5024) | 339 (338-339) | 12.9 (12.9-12.9) |
| | route_lq | 701 (666-707) | 251 (250-252) | 21.6 (21.5-22) |
| | route_pt | 695 (679-701) | 326 (325-328) | 21.4 (21.4-21.6) |
| smollm2:latest | native | 10113 (10111-10132) | 218 (217-218) | 6.51 (6.49-6.53) |
| | lq | 3363 (3352-3372) | 179 (179-179) | 13.0 (12.7-13.1) |
| | lq_again | 3371 (3368-3425) | 179 (178-179) | 13.1 (12.8-13.1) |
| | pt | 5398 (5392-5519) | 199 (199-199) | 12.5 (12-12.5) |
| | route_lq | 2898 (2641-3370) | 180 (179-180) | 14.6 (14.6-14.8) |
| | route_pt | 2917 (2619-3383) | 196 (190-197) | 14.3 (14.2-14.8) |
| smollm2:135m | native | 30497 (30360-30723) | 540 (540-543) | 5.78 (5.77-5.81) |
| | lq | 4565 (4543-4569) | 315 (313-320) | 10.1 (10.1-10.2) |
| | lq_again | 4562 (4555-4577) | 317 (312-323) | 10.1 (10.1-10.2) |
| | pt | 6159 (6150-6166) | 432 (431-435) | 9.66 (9.6-9.67) |
| | route_lq | 658 (654-734) | 312 (310-315) | 16.4 (15.8-16.4) |
| | route_pt | 664 (657-741) | 422 (417-428) | 16.1 (15.4-16.2) |
| mini-B (--new 32) | native | 214 (214-218) | 27.2 (26.6-27.3) | 5.94 (5.6-6) |
| | lq | 84.0 (83.5-84.9) | 15.8 (15.5-16.2) | 7.74 (7.64-7.77) |
| | lq_again | 84.3 (83.7-84.4) | 15.8 (15.7-16) | 7.76 (7.69-7.81) |
| | pt | 84.6 (84-84.9) | 17.5 (17.3-18.2) | 7.53 (7.45-7.6) |
| | route_lq | 51.1 (50.9-51.3) | 8.05 (7.92-8.19) | 10.7 (10.6-10.8) |
| | route_pt | 51.1 (50.7-51.3) | 7.50 (7.44-8.16) | 11.1 (10.7-11.2) |
| mini-A (--new 16) | native | 110 (110-112) | 39.2 (38.6-41.4) | 3.42 (3.38-3.44) |
| | lq | 43.4 (43.2-43.6) | 23.3 (23.1-23.5) | 4.56 (4.53-4.6) |
| | lq_again | 43.5 (42.9-43.5) | 23.5 (22.9-23.6) | 4.54 (4.51-4.56) |
| | pt | 43.5 (43-43.7) | 25.4 (25.1-25.5) | 4.50 (4.47-4.52) |
| | route_lq | 47.4 (47-47.6) | 17.3 (17.2-17.4) | 4.63 (4.55-4.68) |
| | route_pt | 47.4 (47.2-47.5) | 17.3 (17-17.4) | 4.65 (4.62-4.67) |

pt against lq, ratio of medians (the A/A control's ratio in brackets):

| row | prefill | decode | wall |
|---|---:|---:|---:|
| granite3.1-moe:1b | x1.36 (x0.995) | x1.35 (x1.012) | x0.945 (x1.000) |
| smollm2:latest | x1.61 (x1.002) | x1.11 (x0.999) | x0.957 (x1.001) |
| smollm2:135m | x1.35 (x0.999) | x1.37 (x1.006) | x0.955 (x1.001) |
| mini-B | x1.01 (x1.003) | x1.11 (x1.005) | x0.973 (x1.003) |
| mini-A | x1.00 (x1.002) | x1.09 (x1.005) | x0.985 (x0.994) |

With card-first admission, pt is faster or equal on every row and metric, outside the A/A spread where it
is faster. mini-Ergo's prefill does not move: it is a few large launches and library products, with
little per-launch work to remove.

Under the router:

- Ollama decode gains the same way (x1.30, x1.09, x1.35): the router sends graph units to the card and
  the state is entered.
- Ollama prefill and mini-Ergo do not change, because the router keeps most of those units off the card,
  so the state has nothing to act on. The router's prefill is several times slower than ALL=1 on granite
  and smollm2:135m (701 against 3648 tok/s, 658 against 4565), and its mini-B decode is half of ALL=1's
  (8.05 against 15.8 tok/s). That is the router's choice on a first run, not this patch; part V (the
  router) should see it.
- mini-B route_pt decode reads 7.50 against 8.05, with overlapping ranges (7.44-8.16 against 7.92-8.19).
  In one of the five runs the router scored the card policy better with the state (score_card 1.00
  against score_default 1.21), explored it longer and switched late; the other four runs are the same as
  route_lq. I count this as not shown either way, not as a loss of the state itself.

Outputs: every pt run printed the text (Ollama) or the sha of the ids (mini-Ergo) of the lq runs, and all
five runs of each agree. The router rows of smollm2:latest and mini-Ergo print more than one output
across runs, with and without the switch (the router mixes card and CPU arithmetic differently from run
to run). mini-Ergo's native sha differs from the simulator runs' (another device, another random
stream); it is there as the speed ceiling only.

What is left against native after this patch (pt, medians): decode 339 against 414 (granite), 199 against
218 (smollm2:latest), 432 against 540 (135m), 17.5 against 27.2 (mini-B). Prefill is still 1.9x to 5x off.
Not profiled again after the patch; what remains is not attributed.

## 4. Bits and the card's error

- Simple mode, exact mode and turbo with no card: 140 program files (scripts/r27/prove65.sh: 16 programs
  and 19 kernels, simple and turbo, D2H hash and counters), base 5fe1a74e against this branch at
  0b323c5a: 0 different, 0 empty, 0 nonzero exit codes. `docs/passthru-r28-data/after1/prove.out`.
  Run before the copy-node change of section 5; that change is behind the same switch, off by default.
- The card path gives the card's bits. Pass-through changes no kernel and no data, only which
  bookkeeping runs, and it is not entered in a verify run. So the error of each timed row is the error of
  the same kernels under `VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_LAUNCHQ=1 VGPU_HOST_GPU_VERIFY=1` (every card
  launch also run by the simulator and compared):

| row | card launches compared | words compared | words different | outside tolerance | worst relative error | worst kernel |
|---|---:|---:|---:|---:|---:|---|
| granite3.1-moe:1b (Ollama 0.21) | 10,767 | 4.45e12 | 11,318 | 2,893 | 2.34 | topk_moe_cuda |
| smollm2:latest (Ollama 0.21) | 7,435 | 4.42e12 | 0 | 0 | 0 | - |
| smollm2:135m (Ollama 0.21) | 10,449 | 1.24e12 | 5,492,658 | 2,991,145 | 1035 | mul_mat_vec_f (half) |
| mini-B (--prompt 16 --new 2) | 5,985 | 1.01e12 | 10,201 | 0 | 2.7e-7 | - |
| mini-A (--prompt 16 --new 2) | 3,891 | 1.26e11 | 3,549 | 0 | 2.5e-7 | - |

  These are the card path's differences as they were before this patch (0060 to 0065), not something
  0077 adds; the large relative errors are on values next to zero (binary16 products in smollm2:135m,
  the top-k kernel of granite). The texts are the same with and without pass-through. Data
  `docs/passthru-r28-data/after2/` (a first set in `after1/` overlapped with other runs on the rig and
  is kept only for the 140-file proof). The mini-Ergo verify rows use a short prompt (a full verify run
  of the timed shape takes too long). qwen3.5:4b on Ollama 0.40.21 has no per-launch verify run (too
  slow in the simulator for a 4b model): it has the text comparison and the card-graph check of section 5.

- The pass-through path itself is checked by output: same text, same ids as without it (section 3), and
  by the stand-in driver (section 7).

## 5. Ollama 0.40: graphs with copy nodes

Main asked why Ollama 0.40.21's graphs were not replayed on the card in part N's profile
(qwen3.5:4b, RTX PRO 6000, sm_120 profile: `host_gpu_graph` with learned=0 built=0 replays=0). Ollama
0.40.21 was installed beside 0.21 on this rig (`~/r28/o40`; qwen3.5:4b pulled into `~/r28/models40`).

What was found here (A10G, sm_86 profile, no patch 0070; 0 kernels refused):

- Ollama 0.40 does not run its own runner any more: it starts llama.cpp's `llama-server`. Its graphs
  come from llama.cpp's ggml-cuda.
- On this rig its graphs are learned and replayed, with `VGPU_HOST_GPU_ALL=1` and with the router on a
  first run (no ALL, policy default): qwen3.5:4b in a short run: learned=12, built=12, replays=168 of 180
  graph launches, graph_units=180 under the router. granite3.1-moe:1b: learned=6, replays=177. So part N's
  learned=0 did not reproduce; it must come from what differs there (the sm_120 profile, 0070's kernels,
  or the warm route table). `VGPU_HOST_GPU_GRAPH_WHY=1 VGPU_QUIET=0` prints the reason on that rig.
- The graphs that did not replay here: `VGPU_HOST_GPU_GRAPH_WHY=1` said "a graph of 285/286/288 nodes
  runs node by node: a copy node". Each holds 273 to 276 kernel nodes and 12 copy nodes, every one
  device to device, one row of 98,304 bytes, between live allocations. 0062 takes a graph only when
  every node is a plain kernel launch, so these ran node by node, each launch through the launch path.
  No host-to-device or device-to-host copy node was seen.

What was built (sub-switch `VGPU_HOST_GPU_GRAPH_COPY`, on with `VGPU_HOST_GPU_PASSTHRU=1`; `=0` keeps
such graphs node by node): a copy node of one row from device memory to device memory is a node of the
card graph. When the card graph is captured from the noted launches, the copy is captured in its place
(`cuMemcpyDtoDAsync` on the capturing stream). At each replay both ranges of every copy must be inside
live allocations (else the replay runs node by node), the host's changes are pushed first as for kernel
nodes, and what the copy wrote is the card's afterwards. A graph whose copy is pointed at another buffer
is a new graph (the key holds the copy's two addresses and size). Other copies (host memory on one side,
several rows, a CUDA array) keep the graph node by node, as before.

A/B, same method as section 3, Ollama 0.40.21, branch at the copy-node commit. lq = ALL=1 + LAUNCHQ=1;
"pt, copy off" = lq + PASSTHRU=1 + `VGPU_HOST_GPU_GRAPH_COPY=0`; pt = lq + PASSTHRU=1; "graphs off" = lq +
`VGPU_HOST_GPU_GRAPH=0` (one kept run: the text's reference). Data `docs/passthru-r28-data/ab40/`, script
`oll40_ab.sh`.

| row | variant | prefill tok/s | decode tok/s | wall s |
|---|---|---:|---:|---:|
| qwen3.5:4b | native | 2451 (2445-2454) | 98.3 (98.3-98.4) | 16.2 (16.2-16.3) |
| | lq | 883 (877-889) | 77.3 (77.1-77.6) | 35.0 (34.9-35) |
| | lq_again | 881 (880-888) | 77.4 (77.2-77.5) | 34.9 (34.9-35) |
| | pt, copy off | 1205 (1204-1221) | 83.7 (83.4-83.9) | 33.2 (32.6-33.3) |
| | pt | 1448 (1446-1452) | 83.7 (83.4-83.9) | 32.7 (32.4-32.7) |
| | graphs off | 745 | 28.2 | 41.6 |
| granite3.1-moe:1b | native | 19725 (19630-19764) | 423 (422-424) | 10.5 (10.5-10.5) |
| | lq | 3326 (3310-3344) | 258 (255-259) | 19.7 (19.7-19.7) |
| | lq_again | 3356 (3304-3384) | 257 (256-260) | 19.7 (19.7-19.7) |
| | pt, copy off | 4936 (4918-4976) | 312 (308-312) | 18.9 (18.8-18.9) |
| | pt | 4930 (4843-4966) | 310 (306-313) | 18.9 (18.8-18.9) |
| | graphs off | 3343 | 50.7 | 23.8 |

- qwen3.5:4b: the copy-node graphs are the prefill's. Prefill x1.20 from the copy nodes on top of
  pass-through (1205 to 1448), x1.64 against lq. Decode graphs hold no copy node and replayed already:
  decode x1.08 from pass-through, nothing more from copy nodes. Wall 35.0 to 32.7 s.
- granite3.1-moe:1b has no copy node: the sub-switch changes nothing (4936 and 4930, ranges overlap).
- Text: on both models every variant, graphs off and native included, printed the same 256 tokens in
  every run.
- The card graph against the card's own node-by-node launches on qwen3.5:4b
  (`VGPU_HOST_GPU_GRAPH_VERIFY=3 VGPU_HOST_GPU_GRAPH_VERIFY_SIDE=card`): 56 checked replays, 210 GB of card
  memory compared, 0 bytes different (4 card graphs with 48 copy nodes among the 16 built). This
  compares the card with itself (graph against single launches), so it shows the copy nodes change
  nothing; it says nothing about the card against the simulator.


## 6. Recommended default

On together with `VGPU_HOST_GPU_LAUNCHQ`, wherever card-first admission is on. Reasons: with
`VGPU_HOST_GPU_ALL=1` it was faster or equal on every row measured, with the same output; without
card-first admission it does nothing; and it is left by the first launch the card does not take. Not
before 0071 is the default: every number here has 0071 on, and pass-through without 0071 was not measured.

## 7. Tests

- Unit: `test_turbo_passthru_r28` (in the `turbo` workflow's target list and regex): the switch, entry
  and exit, which launches the state may send, the shapes table, the linear graph order against the
  runtime's algorithm, the copy node's key, capture order and marked chunks.
- Stand-in driver, `run_host_gpu_stub.sh` step 77: the state is entered after N card launches and sends
  the later ones itself (12 of 16), same driver launches and same output as without the switch; with the
  host reading between launches; with a card too small for one of the kernels (entered and left around
  each one, same output).
- Stand-in driver, `run_host_gpu_graph_stub.sh` step 6: a graph with a device-to-device copy node.
- Results on the rig (CPU turbo unit tests of the workflow, and the three stand-in suites): 82 of 82 unit tests passed; `run_host_gpu_multi_stub`,
  `run_host_gpu_stub` and `run_host_gpu_graph_stub` PASS (at the head's code). One earlier run of the unit
  tests had `test_turbo_ptx_card` fail once under `ctest -j4` and pass alone and in the next full run;
  not looked into (not a test of this patch).
- `turbo/tools/check.sh`: passes (615 files).

## 8. Not tested, not done

- Any card but the A10G; any profile but sm_86 on a same-architecture card.
- Pass-through without `VGPU_HOST_GPU_LAUNCHQ=1` (only a smoke run before 0071 was merged).
- Several simulated devices (the state is not entered), exact mode (not entered), a profiler attached.
- A kernel whose launch call the driver refuses while in the state ends the process (the card holds data
  the simulator does not, as in 0060's own error path). Not exercised on a real card.
- The route table (every run had `VGPU_HOST_GPU_ROUTE_DIR=off`): whether a trained router picks the card
  policy more often with the state on was not measured.
- `r26_replay` still walks every tracked allocation twice per graph replay; not changed here.
- The remaining gap to native was not profiled again.
- Part N's learned=0 on the sm_120 profile: not reproduced here, cause not found.
- Copy nodes other than one-row device-to-device (host memory on one side, rows, arrays): still node by
  node; splitting a replay at such a copy was not built because none was seen.
- The 140-file proof was run before the copy-node change (same switch, off by default); it was not rerun
  on the final head.
- Ollama 0.40.21 under the router was run once (graphs learned and replayed), not timed.
