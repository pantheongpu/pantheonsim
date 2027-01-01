# Round 36 part L: two losses of the router (patch 0161)

Rig: g5.2xlarge, one A10G (sm_86, 24 GB, driver 620.70.10), 8 vCPUs, simulated card `nvidia/a10g`, 2026-12-23. Base: main 5b92e55dc.
Three switches, all **off unless set**, read through `r28_env`: `VGPU_HOST_GPU_ROUTE_EXITCOST`, `VGPU_HOST_GPU_HOSTMEMO`, `VGPU_HOST_GPU_GRAPHWHOLE`.

## 1. Short programs sent to the card although the CPU is faster

Part V found `silu` and `bilateral` faster with no card than with turbo's defaults. They have two different causes.

**silu: the driver's teardown was not in the price.** The router compares whole runs, but reads a run's wall time in the exit hook, before the
driver takes its context down. That teardown took 0.066 to 0.074 s here. The record held card 0.184 s against CPU 0.188 s, so the card won by 4 ms;
its real run is 0.25 s. The start-share, size and first-launch rules had no part in it.
`ROUTE_EXITCOST` adds the teardown to every run whose driver came up: half the time the start took on its thread, or
`VGPU_HOST_GPU_ROUTE_EXIT_S` seconds. The half was measured on this A10G only. With it silu's card run is recorded at 0.252 s.

**bilateral: the 0.06 s is a cached result, not a simulation.** Without a card the engine keeps launch results on disk (`VGPU_MEMO`) and replays them
when the same program runs again on the same data. With a card visible it does not. Simulated, bilateral takes 0.27 s, the same as on the card.
`HOSTMEMO` lets a run that the router planned on the CPU alone use that cache, until something starts the driver. `VGPU_MEMO=0` still turns it off.
It needs `ROUTE_EXITCOST` to help bilateral: alone, the card is still chosen.

Medians in seconds [min, max] of 5 kept runs after 8 warm ones, so that the router's trials are over; card/simulator launches of each kept run in
brackets. "Both" is `ROUTE_EXITCOST` and `HOSTMEMO`. No launch failed on the card and every text equals the native run's.

| program | native | no card | turbo today | A/A | DEFAULTS=0 | EXITCOST | both |
|---|---|---|---|---|---|---|---|
| 2DCONV | 0.849 [0.844, 0.851] | 0.805 [0.802, 0.812] | 0.696 [0.693, 0.698] (1/0) | 0.700 [0.699, 0.705] (1/0) | 0.731 [0.726, 0.740] (1/0) | 0.700 [0.699, 0.713] (1/0) | 0.698 [0.692, 0.709] (1/0) |
| 3DCONV | 0.519 [0.512, 0.526] | 0.540 [0.536, 0.549] | 0.391 [0.381, 0.394] (254/0) | 0.386 [0.381, 0.403] (254/0) | 0.410 [0.405, 0.414] (254/0) | 0.389 [0.386, 0.403] (254/0) | 0.388 [0.385, 0.397] (254/0) |
| ATAX | 0.384 [0.380, 0.390] | 0.600 [0.595, 0.614] | 0.300 [0.294, 0.304] (2/0) | 0.300 [0.296, 0.303] (2/0) | 0.748 [0.741, 0.749] (0/2) | 0.299 [0.296, 0.301] (2/0) | 0.303 [0.292, 0.314] (2/0) |
| BICG | 0.418 [0.415, 0.430] | 0.244 [0.239, 0.246] | 0.242 [0.241, 0.244] (0/2) | 0.243 [0.239, 0.245] (0/2) | 0.239 [0.236, 0.241] (0/2) | 0.241 [0.238, 0.242] (0/2) | 0.241 [0.240, 0.246] (0/2) |
| MVT | 0.513 [0.507, 0.567] | 0.743 [0.727, 0.789] | 0.488 [0.426, 0.583] (2/0) | 0.445 [0.424, 0.481] (2/0) | 0.921 [0.887, 1.046] (0/2) | 0.430 [0.427, 0.470] (2/0) | 0.439 [0.424, 0.475] (2/0) |
| GEMM | 0.720 [0.672, 0.727] | 0.541 [0.526, 0.581] | 0.507 [0.494, 0.520] (1/0) | 0.511 [0.485, 0.525] (1/0) | 0.516 [0.511, 0.559] (1/0) | 0.506 [0.504, 0.522] (1/0) | 0.505 [0.494, 0.528] (1/0) |
| GESUMMV | 0.481 [0.468, 0.490] | 0.328 [0.320, 0.347] | 0.334 [0.327, 0.338] (0/1) | 0.329 [0.326, 0.351] (0/1) | 0.325 [0.322, 0.329] (0/1) | 0.329 [0.326, 0.335] (0/1) | 0.328 [0.326, 0.331] (0/1) |
| sc_gpu | 0.553 [0.549, 0.576] | 0.647 [0.640, 0.668] | 0.529 [0.504, 0.545] (1432/0) | 0.533 [0.504, 0.541] (1432/0) | 0.528 [0.515, 0.546] (1432/0) | 0.534 [0.509, 0.554] (1432/0) | 0.524 [0.515, 0.530] (1432/0) |
| pathfinder | 1.177 [1.153, 1.183] | 0.927 [0.913, 0.955] | 1.089 [1.087, 1.099] (0/5) | 1.089 [1.087, 1.090] (0/5) | 1.097 [1.095, 1.107] (0/5) | 1.089 [1.086, 1.093] (0/5) | 1.090 [1.090, 1.124] (0/5) |
| bilateral | 0.310 [0.303, 0.333] | 0.062 [0.057, 0.062] | 0.281 [0.270, 0.284] (3/0) | 0.276 [0.270, 0.292] (3/0) | 0.281 [0.271, 0.286] (3/0) | 0.273 [0.272, 0.280] (0/3) | 0.060 [0.059, 0.065] (0/3) |
| silu | 0.304 [0.301, 0.311] | 0.192 [0.191, 0.200] | 0.247 [0.189, 0.254] (50/0 x1, 0/50 x1, 50/0 x3) | 0.248 [0.241, 0.253] (50/0) | 0.245 [0.243, 0.254] (50/0) | 0.189 [0.187, 0.190] (0/50) | 0.196 [0.195, 0.197] (0/50) |

With 2 warm and 5 kept runs the kept ones include the router's trials; medians of that protocol:

| program | native | no card | no card, no cache | turbo today | A/A | DEFAULTS=0 | EXITCOST | both |
|---|---|---|---|---|---|---|---|---|
| 2DCONV | 0.846 | 0.805 | 0.805 | 0.704 (0/1 x2, 1/0 x3) | 0.705 (0/1 x2, 1/0 x3) | 0.727 (1/0) | 0.717 (0/1 x2, 1/0 x3) | 0.705 (0/1 x2, 1/0 x3) |
| 3DCONV | 0.518 | 0.541 | 0.538 | 0.391 (234/20 x1, 254/0 x4) | 0.397 (234/20 x1, 254/0 x4) | 0.414 (0/254 x1, 254/0 x4) | 0.392 (234/20 x1, 254/0 x4) | 0.388 (233/21 x1, 254/0 x4) |
| ATAX | 0.385 | 0.603 | 0.599 | 0.303 (1/1 x1, 2/0 x4) | 0.300 (1/1 x1, 2/0 x4) | 0.751 (0/2) | 0.304 (0/2 x2, 2/0 x3) | 0.304 (0/2 x2, 2/0 x3) |
| BICG | 0.422 | 0.236 | 0.236 | 0.241 (0/2) | 0.240 (0/2) | 0.241 (0/2) | 0.242 (0/2) | 0.241 (0/2) |
| MVT | 0.515 | 0.738 | 0.731 | 0.440 (0/2 x2, 2/0 x3) | 0.528 (0/2 x2, 2/0 x3) | 0.884 (0/2) | 0.438 (0/2 x2, 2/0 x3) | 0.426 (0/2 x2, 2/0 x3) |
| GEMM | 0.722 | 0.534 | 0.531 | 0.531 (0/1 x2, 1/0 x3) | 0.512 (0/1 x2, 1/0 x3) | 0.516 (1/0) | 0.521 (0/1 x3, 1/0 x2) | 0.527 (0/1 x3, 1/0 x2) |
| GESUMMV | 0.476 | 0.325 | 0.321 | 0.331 (0/1) | 0.328 (0/1) | 0.324 (0/1) | 0.327 (0/1) | 0.327 (0/1) |
| sc_gpu | 0.556 | 0.642 | 0.607 | 0.517 (409/1023 x1, 0/1432 x1, 1432/0 x3) | 0.523 (409/1023 x1, 0/1432 x1, 1432/0 x3) | 0.511 (0/1432 x1, 1432/0 x4) | 0.528 (409/1023 x1, 0/1432 x1, 1432/0 x3) | 0.514 (409/1023 x1, 0/1432 x1, 1432/0 x3) |
| pathfinder | 1.175 | 0.927 | 0.917 | 1.091 (0/5) | 1.089 (0/5) | 1.093 (0/5) | 1.090 (0/5) | 1.090 (0/5) |
| bilateral | 0.310 | 0.060 | 0.271 | 0.275 (0/3 x2, 3/0 x3) | 0.278 (0/3 x2, 3/0 x3) | 0.274 (3/0) | 0.275 (0/3 x2, 3/0 x1, 0/3 x2) | 0.277 (0/3 x2, 3/0 x1, 0/3 x2) |
| silu | 0.302 | 0.194 | 0.185 | 0.197 (0/50 x3, 50/0 x2) | 0.196 (0/50 x3, 50/0 x2) | 0.245 (50/0) | 0.189 (0/50) | 0.193 (0/50) |

- The six programs that gain from the card keep it, with medians inside the A/A pair's ranges.
- Where nothing is replayed `HOSTMEMO` costs time: silu 0.196 s with both against 0.189 s with `ROUTE_EXITCOST` alone. The card-less run pays the same
  (0.192 s against 0.187 s with the cache off).
- pathfinder is 0.16 s slower with a card visible, though all 5 launches stay in the simulator, and neither switch changes it. The extra time is in
  the program's own host code before its launches, not in the router. Cause not found.

## 2. The CPU trial that costs more than its price

A server without a kept route table tries the CPU side once per process. In part P's logs on the RTX 3080 Ti
(`docs/table-r36-data/slowtrial/slowtrial.md` on r36-table) the trial's first graph node was priced 0.0002 s and the next began 0.231 s later; over
12 runs the trial cost 0.06 to 0.38 s. The first simulated node also pays to bring back what only the card holds, which the price left out. In every
trial read, the third node (`mul_mat_vec_q`, a loop the simulator had not run) has no bounded price and ends the trial: it always cost time and never
measured anything.

**Copy back, timed.** A new line in the route log, `host_gpu_graph_back`, times it. In 5 forced
runs on the A10G the first node spent 0.030 s bringing 108 MiB back, and those trials cost 0.025 to 0.032 s over the card's own time: the copy back is
the trial's cost here. On the 3080 Ti this is inferred (its copies were not timed one by one).

**On the A10G the defaults never open this trial** (0 of 20 runs here, 0 of 28 in part P's): the round is put off or the CPU is predicted out before
the window opens. It was forced with `VGPU_HOST_GPU_ROUTE_PULL_GBS=60 VGPU_HOST_GPU_ROUTE2_TRIAL_RATIO=1000 VGPU_HOST_GPU_ROUTE_GATE_S=6`; the
same three nodes then come in the same order.

`GRAPHWHOLE` prices the whole replay before the window opens: every node, then the memory to bring back. If a node has no bounded price, or the sum is
past patch 0142's bound, the CPU side is ruled out for the process without running a node, which is where the trial ended anyway. A replay with a
kernel not yet seen on the card is left to patches 0142 and 0148 as before.

qwen3.5:4b, Ollama 0.40.21, a fresh server per run (`scripts/r36-router/trial.py`), 10 rounds, medians [min, max]. No image was refused.

| runs | switch | ms/token | trial's cost, s | trials opened | card/simulator launches |
|---|---|---|---|---|---|
| forced, 512 tokens | off | 11.833 [11.784, 11.869] | 0.035 [0.028, 0.042] | 10 of 10 | 454990/35 |
| | off (A/A) | 11.834 [11.796, 11.877] | 0.032 [0.026, 0.043] | 10 of 10 | 454990/35 |
| | GRAPHWHOLE | 11.761 [11.701, 11.788] | 0 | 0 of 10 | 454992/33 |
| defaults, 256 tokens | off | 11.675 [11.645, 11.732] | 0 | 0 of 10 | 244560/33 or 244561/32 |
| | off (A/A) | 11.715 [11.681, 11.747] | 0 | 0 of 10 | 244560/33 or 244561/32 |
| | GRAPHWHOLE | 11.680 [11.592, 11.762] | 0 | 0 of 10 | 244560/33 |

Text is the same in all 30 runs of each block.

Other models, 5 kept runs, all three switches against today's:

| program | today | A/A | all three | card/simulator launches |
|---|---|---|---|---|
| granite3.1-moe:1b decode, tok/s | 345.8 [344.2, 346.1] | 345.1 [344.5, 346.1] | 346.3 [345.5, 347.2] | 8090/25 in both, from one untimed run each |
| granite3.1-moe:1b prefill, tok/s | 5023 [4971, 5046] | 5047 [5023, 5066] | 5057 [5028, 5118] | |
| mini-B whole run, s | 6.760 [6.690, 6.771] | 6.749 [6.367, 6.755] | 6.749 [6.645, 6.805] | 62438/0 in every run |
| mini-B decode, tok/s | 16.07 [15.97, 16.44] | 16.19 [16.09, 16.36] | 16.00 [15.97, 16.79] | |

granite's texts are equal. One of the 5 mini-B runs with today's settings gave another output hash; the A/A and all-three runs agree. Not chased. These
runs set `VGPU_MEMO=0`, as every table does, so `HOSTMEMO` was not active in them.

## 3. Proofs

On the rig, on this branch merged with r36-pr2 (patches 0153 and 0158 included), built from an empty directory:

- Unit tests: 170 of 170, the new `test_turbo_router_r36` among them.
- Stand-in suites: 17 of 17, the `stub` suite included.
- 140 files against main, no difference, with the switches unset and with `VGPU_HOST_GPU_DEFAULTS=0`. With all three switches on: no difference
  either, on the build before patch 0158 was merged. No card is visible in this proof.
- Cached replays: `VGPU_MEMO_VERIFY=1` ran bilateral's 3 launches again and compared them, 0 mismatches.
- `apply.sh`, `check.sh` (615 files) and `turbo-lint.sh` pass. After these proofs r36-pr2's AMD time limit (part O) was merged as well: only these
  three were run again. It shares no source file with this patch.

The timings of sections 1 and 2, granite's aside, are from the tree before two last changes (the copy back is estimated after the queue ends, and
timed in the log). Repeated on the merged tree (`mergedclean.jsonl`, 5 kept runs after 8 warm):

| program | no card | today | EXITCOST | all three |
|---|---|---|---|---|
| bilateral | 0.058 | 0.277 (3/0) | 0.272 (0/3) | 0.063 (0/3) |
| silu | 0.189 | 0.250 (50/0) | 0.185 (0/50) | 0.190 (0/50) |
| ATAX | 0.599 | 0.300 (2/0) | 0.300 (2/0) | 0.297 (2/0) |
| GEMM | 0.536 | 0.505 (1/0) | 0.537 (1/0) | 0.509 (1/0) |

- GEMM's 0.537 s with `ROUTE_EXITCOST` alone is outside today's range in this one series. The plan and launches are the same, and both the all-three
  row here and section 1 (0.506 against 0.507 s) show no loss, so it is read as noise.
- silu can go either way today: in one more series (`fin85.jsonl`) it chose the CPU with no switch set (0.186 s), its prices being 4 ms apart. With
  `ROUTE_EXITCOST` it was the CPU in every kept run of the four series without a helper process.

**With part V's helper** (`VGPU_HOST_GPU_HELPER=1` and all three switches, `merged85.jsonl`): the start costs under 1 ms, so the teardown added is under
1 ms too and the card is chosen: silu 0.065 s, bilateral 0.068 s, ATAX 0.156 s, GEMM 0.321 s. While a helper lived, the other rows of that series
were faster as well (native silu 0.227 s against 0.302 s), because the driver was already up; they are not compared with the tables above.

## 4. Recommended defaults

- `ROUTE_EXITCOST`: **on**. silu 0.247 to 0.189 s; the programs that gain from the card keep it.
- `GRAPHWHOLE`: **on**. It removes a trial that could not finish; nothing else changed here.
- `HOSTMEMO`: **off for now**. It takes bilateral from 0.281 to 0.060 s, but only for a program run again on the same data, and only when the CPU side
  came close enough to the card for the router to try it a second time (in the helper series the first CPU run lost clearly and the cache was never
  found). It costs silu about 7 ms and writes up to the cache's 4 GiB on disk. The helper gives bilateral 0.068 s without replaying anything.

## 5. Not tested

- The RTX 3080 Ti, where the slow trial was seen. That `GRAPHWHOLE` removes it there is inferred: its logs show the same unpriced node.
- The teardown share on any card but the A10G.
- A replay whose nodes are all priced and only the memory to bring back is past the bound (unit test only).
- `VGPU_HOST_GPU_HELPER` with these switches beyond the four programs above.
- `HOSTMEMO` in a run that starts on the CPU and then moves to the card (by design the cache stops there; no program here did it).

Scripts: `scripts/r36-router/` (`short36.py` drives part V's `scripts/r36-helper/short.py`). Data: `docs/router-r36-data/`.
