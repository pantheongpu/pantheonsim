# Round 36 part A4: the router's two switches on two more cards (patch 0161)

`VGPU_HOST_GPU_ROUTE_EXITCOST` and `VGPU_HOST_GPU_GRAPHWHOLE` (turbo/docs/router-r36.md) were measured on one A10G and are off by default. This part repeats
the measurement on an RTX PRO 6000 and a T4 to decide whether they can be on. No code was changed.

| card | instance | host CPU | simulated card | driver |
|---|---|---|---|---|
| RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GB) | us-east-2 | Xeon Platinum 8559C, 16 vCPUs | `nvidia/rtx-pro-6000-server` | 620.70.10 |
| Tesla T4 (sm_75, 16 GB) | us-east-1 | Xeon Platinum 8259CL, 8 vCPUs | `nvidia/t4` | 620.70.10 |

Tree: origin/r36-pr2 at 5eaf45945, release build without LTO, CUDA 13.0, 2026-12-23. The short programs were built on each rig for the card's own target.
"Both" is the two switches together. Times are medians [min, max]. A/A is today's settings a second time.

## 1. Recommendation

| switch | RTX PRO 6000 | T4 | recommended |
|---|---|---|---|
| `GRAPHWHOLE` | decode 1.9% faster | prefill 3% faster | **on** |
| `ROUTE_EXITCOST` | no gain; 0.9 to 1.4 s more, once, for mini-B | no gain; up to 0.7 s more, once per new program | **leave off** |

- `GRAPHWHOLE` removes a CPU trial that opens under the defaults in every qwen3.5:4b server on both cards (it did not on the A10G) and never finished.
- `ROUTE_EXITCOST` adds the right amount (section 2), but it gained nothing on these cards and makes the router try the CPU side more, or for longer
  (section 3). Its one measured gain is silu on the A10G, 0.058 s a run (part L). Each cost is paid once per program and table.
- **Proposed rule, not built or tested**: use the price with the teardown only to choose between sides already measured, and today's price to decide whether to
  start, repeat or stop a trial. That should keep the A10G's gain without the extra trials (inferred). Until then the switch stays opt-in.

## 2. Is the teardown half the start?

Yes, on both. `ROUTE_EXITCOST` adds half of the start as its own clock reads it. Kept runs with the switch on that used the card:

| card | runs | start, s | added, s | teardown, s | teardown / start |
|---|---|---|---|---|---|
| RTX PRO 6000 | 12 | 0.125 [0.123, 0.133] | 0.062 [0.061, 0.066] | 0.057 [0.047, 0.070] | 0.45 |
| T4 | 110 | 0.116 [0.110, 0.139] | 0.058 [0.055, 0.069] | 0.059 [0.051, 0.079] | 0.50 |

- By program the T4's ratio is 0.41 (silu) to 0.52. The teardown is the time from the program's last line to its exit.
- `thread_s` in `host_gpu_start` is another clock: it includes work that overlaps the program's own set-up (0.97 s for pathfinder on the T4). It must not
  be used for this ratio.

The driver alone (`step0.py` over part V's `drvstart.c`, 20 runs, 10 with persistence mode off):

| card | setting | cuInit, ms | context, ms | pin 32 MiB, ms | teardown, ms | teardown / start |
|---|---|---|---|---|---|---|
| RTX PRO 6000 | one work queue (turbo's) | 64.7 | 34.0 | 7.8 | 47.0 [40.0, 55.0] | 0.44 |
| | driver's default queues | 65.1 | 60.6 | 7.0 | 68.0 [62.6, 92.8] | 0.51 |
| | one queue, persistence off | 65.1 | 35.7 | 9.1 | 49.5 [40.5, 65.6] | 0.45 |
| T4 | one work queue (turbo's) | 30.8 | 53.1 | 16.0 | 58.8 [46.4, 64.6] | 0.59 |
| | driver's default queues | 30.9 | 92.8 | 16.0 | 87.1 [81.0, 105.4] | 0.63 |
| | one queue, persistence off | 30.8 | 50.2 | 15.7 | 52.9 [46.4, 62.6] | 0.55 |

The largest error of the rule here is 14 ms (T4, driver's default queues, which turbo does not use). `VGPU_HOST_GPU_ROUTE_EXIT_S` stays as the override.

## 3. The 11 short programs

8 warm and 5 kept runs; card/simulator launches of the kept runs in brackets. Every text equals native's, no launch failed. "No card" has the result cache off.

**T4**

| program | native | no card | today | A/A | EXITCOST | EXITCOST + GRAPHWHOLE |
|---|---|---|---|---|---|---|
| 2DCONV | 0.964 [0.954, 0.972] | 1.567 [1.565, 1.572] | 0.879 [0.872, 0.917] (1/0) | 0.870 [0.867, 0.876] (1/0) | 0.866 [0.865, 0.883] (1/0) | 0.872 [0.868, 0.876] (1/0) |
| 3DCONV | 0.570 [0.568, 0.576] | 1.339 [1.338, 1.343] | 0.491 [0.483, 0.493] (254/0) | 0.489 [0.484, 0.497] (254/0) | 0.496 [0.485, 0.512] (254/0) | 0.489 [0.484, 0.495] (254/0) |
| ATAX | 0.378 [0.376, 0.385] | 6.766 [6.752, 6.849] | 0.282 [0.276, 0.290] (2/0) | 0.283 [0.269, 0.285] (2/0) | 0.280 [0.278, 0.284] (2/0) | 0.277 [0.275, 0.284] (2/0) |
| BICG | 0.407 [0.400, 0.421] | 1.029 [1.025, 1.030] | 0.300 [0.290, 0.309] (2/0) | 0.300 [0.297, 0.305] (2/0) | 0.301 [0.300, 0.311] (2/0) | 0.301 [0.296, 0.305] (2/0) |
| MVT | 0.547 [0.536, 0.548] | 6.900 [6.889, 6.950] | 0.433 [0.425, 0.440] (2/0) | 0.433 [0.427, 0.441] (2/0) | 0.438 [0.424, 0.451] (2/0) | 0.443 [0.419, 0.452] (2/0) |
| GEMM | 0.581 [0.574, 0.615] | 3.025 [3.010, 3.047] | 0.445 [0.422, 0.465] (1/0) | 0.441 [0.439, 0.459] (1/0) | 0.437 [0.435, 0.461] (1/0) | 0.448 [0.434, 0.462] (1/0) |
| GESUMMV | 0.466 [0.458, 0.467] | 1.386 [1.379, 1.389] | 0.370 [0.366, 0.378] (1/0) | 0.372 [0.369, 0.380] (1/0) | 0.373 [0.363, 0.378] (1/0) | 0.374 [0.370, 0.391] (1/0) |
| sc_gpu | 0.571 [0.566, 0.575] | 2.329 [2.327, 2.366] | 0.626 [0.621, 0.636] (1432/0) | 0.627 [0.626, 0.633] (1432/0) | 0.631 [0.624, 0.632] (1432/0) | 0.627 [0.621, 0.631] (1432/0) |
| pathfinder | 1.237 [1.231, 1.261] | 1.121 [1.106, 1.125] | 1.126 [1.118, 1.129] (5/0) | 1.123 [1.113, 1.126] (5/0) | 1.125 [1.118, 1.138] (5/0) | 1.124 [1.119, 1.133] (5/0) |
| bilateral | 0.263 [0.262, 0.266] | 0.676 [0.675, 0.676] | 0.228 [0.226, 0.235] (3/0) | 0.222 [0.220, 0.239] (3/0) | 0.226 [0.225, 0.236] (3/0) | 0.227 [0.222, 0.236] (3/0) |
| silu | 0.339 [0.337, 0.345] | 0.492 [0.488, 0.492] | 0.227 [0.222, 0.230] (50/0) | 0.223 [0.223, 0.230] (50/0) | 0.229 [0.226, 0.238] (50/0) | 0.230 [0.228, 0.233] (50/0) |
| geomean, times today's time | 1.212 | 3.970 | 1.000 | 0.995 | 1.000 | 1.002 |

**RTX PRO 6000**

| program | native | no card | today | A/A | EXITCOST | EXITCOST + GRAPHWHOLE |
|---|---|---|---|---|---|---|
| 2DCONV | 0.797 [0.793, 0.805] | 0.592 [0.589, 0.596] | 0.594 [0.587, 0.598] (0/1) | 0.596 [0.590, 0.599] (0/1) | 0.597 [0.592, 0.598] (0/1) | 0.594 [0.592, 0.596] (0/1) |
| 3DCONV | 0.391 [0.376, 0.398] | 0.348 [0.328, 0.354] | 0.276 [0.266, 0.288] (254/0) | 0.282 [0.271, 0.283] (254/0) | 0.277 [0.271, 0.289] (254/0) | 0.279 [0.265, 0.285] (254/0) |
| ATAX | 0.292 [0.291, 0.299] | 0.218 [0.212, 0.230] | 0.223 [0.215, 0.225] (2/0) | 0.223 [0.215, 0.236] (2/0) | 0.226 [0.215, 0.229] (0/2) | 0.222 [0.218, 0.230] (0/2) |
| BICG | 0.318 [0.311, 0.320] | 0.141 [0.130, 0.145] | 0.144 [0.133, 0.147] (0/2) | 0.142 [0.138, 0.147] (0/2) | 0.144 [0.125, 0.149] (0/2) | 0.143 [0.140, 0.150] (0/2) |
| MVT | 0.373 [0.366, 0.387] | 0.300 [0.285, 0.311] | 0.311 [0.300, 0.313] (2/0) | 0.315 [0.301, 0.318] (2/0) | 0.308 [0.306, 0.310] (0/2) | 0.302 [0.297, 0.306] (2/0 x2, 0/2 x3) |
| GEMM | 0.341 [0.331, 0.345] | 0.202 [0.200, 0.207] | 0.194 [0.193, 0.199] (0/1) | 0.196 [0.193, 0.227] (0/1) | 0.195 [0.194, 0.198] (0/1) | 0.199 [0.196, 0.216] (0/1) |
| GESUMMV | 0.356 [0.350, 0.374] | 0.198 [0.176, 0.198] | 0.190 [0.178, 0.201] (0/1) | 0.193 [0.189, 0.195] (0/1) | 0.195 [0.194, 0.213] (0/1) | 0.189 [0.185, 0.199] (0/1) |
| sc_gpu | 0.447 [0.447, 0.450] | 0.269 [0.244, 0.278] | 0.331 [0.319, 0.346] (0/1432) | 0.254 [0.246, 0.273] (0/1432) | 0.280 [0.241, 0.281] (0/1432) | 0.282 [0.249, 0.286] (0/1432) |
| pathfinder | 0.852 [0.838, 0.863] | 0.528 [0.523, 0.531] | 0.578 [0.574, 0.619] (0/5) | 0.581 [0.580, 0.590] (0/5) | 0.578 [0.573, 0.578] (0/5) | 0.577 [0.572, 0.580] (0/5) |
| bilateral | 0.221 [0.219, 0.227] | 0.097 [0.089, 0.099] | 0.090 [0.090, 0.097] (0/3) | 0.091 [0.090, 0.097] (0/3) | 0.091 [0.090, 0.098] (0/3) | 0.090 [0.090, 0.102] (0/3) |
| silu | 0.302 [0.289, 0.315] | 0.135 [0.130, 0.143] | 0.137 [0.120, 0.153] (0/50) | 0.128 [0.115, 0.155] (0/50) | 0.146 [0.144, 0.161] (0/50) | 0.148 [0.122, 0.156] (0/50) |
| geomean, times today's time | 1.641 | 0.999 | 1.000 | 0.975 | 0.996 | 0.992 |

- T4: the card is kept for all 11 programs in every kept run.
- RTX PRO 6000: the switch moves ATAX and MVT to the CPU at equal time. The other programs were already on the side they stay on.
- sc_gpu's 0.331 s and silu's differences on the RTX PRO 6000 are noise. Repeated with 20 kept runs:

| program | native | no card | today | A/A | EXITCOST | both |
|---|---|---|---|---|---|---|
| silu | 0.289 [0.268, 0.397] | 0.136 [0.117, 0.152] | 0.142 [0.126, 0.157] (card in 0 of 20) | 0.138 [0.118, 0.157] (card in 0 of 20) | 0.130 [0.111, 0.153] (card in 0 of 20) | 0.141 [0.115, 0.156] (card in 0 of 20) |
| sc_gpu | 0.452 [0.446, 0.559] | 0.274 [0.245, 0.286] | 0.269 [0.239, 0.410] (card in 1 of 20) | 0.277 [0.248, 0.447] (card in 1 of 20) | 0.276 [0.241, 0.288] (card in 0 of 20) | 0.257 [0.241, 0.398] (card in 1 of 20) |
| ATAX | 0.296 [0.280, 0.306] | 0.220 [0.205, 0.230] | 0.225 [0.211, 0.237] (card in 20 of 20) | 0.223 [0.211, 0.235] (card in 20 of 20) | 0.216 [0.207, 0.231] (card in 5 of 20) | 0.222 [0.208, 0.231] (card in 2 of 20) |
| MVT | 0.375 [0.359, 0.383] | 0.303 [0.284, 0.312] | 0.306 [0.296, 0.313] (card in 19 of 20) | 0.301 [0.293, 0.315] (card in 20 of 20) | 0.305 [0.287, 0.315] (card in 0 of 20) | 0.308 [0.294, 0.319] (card in 0 of 20) |
| bilateral | 0.223 [0.211, 0.238] | 0.091 [0.089, 0.098] | 0.090 [0.090, 0.101] (card in 0 of 20) | 0.090 [0.090, 0.099] (card in 0 of 20) | 0.091 [0.089, 0.099] (card in 0 of 20) | 0.091 [0.090, 0.099] (card in 0 of 20) |

**The one-time cost.** With the teardown in the card's price, a CPU trial is allowed to run longer before it is stopped. On the T4, whose host is slow, that
shows in a program's first runs, with the same pattern in the EXITCOST and "both" columns and in neither of today's two:

| T4 program | runs 3 and 4, today | A/A | EXITCOST | both |
|---|---|---|---|---|
| bilateral | 0.48, 0.23 | 0.48, 0.23 | 0.69, 0.68 | 0.69, 0.68 |
| BICG | 0.74, 0.29 | 0.76, 0.30 | 1.06, 0.30 | 1.06, 0.29 |
| silu | 0.41, 0.22 | 0.41, 0.23 | 0.49, 0.23 | 0.47, 0.22 |

From run 5 on the choices and times equal today's. Sum of all 143 runs per column, warm ones included: T4 105.9 (today), 105.8 (A/A), 106.9 (EXITCOST),
106.8 s (both); RTX PRO 6000 41.3, 40.9, 40.8, 40.8 s.

**mini-B's trials.** 9 runs in a row from an empty route directory, all counted, the whole sequence repeated (`train.sh`; every run: `train.md` of each card):

| card | | today | A/A | EXITCOST | GRAPHWHOLE | both |
|---|---|---|---|---|---|---|
| RTX PRO 6000, 3 sequences | sum of 9 runs, s | 52.8, 52.8, 52.8 | 52.9, 52.9, 52.8 | 54.2, 54.2, 54.0 | 52.8, 53.0, 52.7 | 54.2, 53.7, 54.0 |
| | sequences with an extra CPU trial of 6.6 s | 0 of 3 | 0 of 3 | **3 of 3** | 0 of 3 | **3 of 3** |
| T4, 2 sequences | sum of 9 runs, s | 72.5, 91.4 | 71.9, 72.2 | 72.0, 91.1 | 72.1, 72.1 | 72.0, 72.2 |

- RTX PRO 6000: the CPU side is about 11% slower there (6.06 against about 5.46 s) and the router tries a side again when it is within 10%. The teardown added to
  the other side brings it inside (inferred from the prices in the route record). The settled choice and speed are the same.
- T4: no extra trial. The two sums of 91 s are first runs that began on the CPU side, once with today's settings and once with `ROUTE_EXITCOST`.

## 4. qwen3.5:4b and the CPU trial

Ollama 0.40.21, a fresh server per run, no kept route table, 10 prefills and a 256-token decode, 10 rounds (native 3). Text is native's in every run, no image
was refused.

| card | switches | decode, ms/token | 10 prefills, s | servers with a trial | trial's cost, s |
|---|---|---|---|---|---|
| RTX PRO 6000 | native | 4.669 [4.669, 4.689] | 0.352 | | |
| | today | 5.983 [5.960, 6.078] | 0.716 [0.711, 0.739] | 10 of 10 | 0.027 [0.026, 0.028] |
| | A/A | 6.017 [5.954, 6.054] | 0.719 [0.711, 0.722] | 10 of 10 | 0.027 [0.026, 0.028] |
| | GRAPHWHOLE | **5.867 [5.848, 5.909]** | 0.717 [0.709, 0.732] | 0 of 10 | 0 |
| | both | 5.861 [5.847, 5.904] | 0.718 [0.708, 0.727] | 0 of 10 | 0 |
| T4 | native | 18.410 [18.406, 18.428] | 1.572 [1.572, 1.573] | | |
| | today | 20.267 [20.211, 20.358] | 2.217 [2.180, 2.275] | 10 of 10 | 0.114 [0.026, 0.163] |
| | A/A | 20.265 [20.231, 20.302] | 2.199 [2.174, 2.272] | 10 of 10 | 0.070 [0.026, 0.161] |
| | GRAPHWHOLE | 20.255 [20.169, 20.311] | **2.141 [2.128, 2.156]** | 0 of 10 | 0 |
| | both | 20.249 [20.201, 20.326] | 2.135 [2.125, 2.141] | 0 of 10 | 0 |

- **The trial opens under the defaults on both cards**: armed in 20 of 20 servers on each, and cut in all of them, so it measured nothing. Card/simulator
  launches: about 244,126/132 (RTX PRO 6000) and 243,786/34 (T4), with `GRAPHWHOLE` 244,126/132 or 244,128/130 and 243,788/32 or 243,790/30.
- RTX PRO 6000: the trial runs one or two small nodes (priced 0.00006 to 0.00015 s, 0.023 to 0.025 s in practice) and stops at `mul_mat_vec_q`, a loop the
  simulator has not run and which has no bounded price. That is in the decode (inferred): 0.027 s over 256 tokens is 0.1 ms a token, the difference measured.
- T4: the same, in the prefill (inferred: the prefill gets shorter and the decode does not); it stops at an unpriced node or, in some servers, at a normalisation priced 0.30 s, past the 0.25 s bound.
- `GRAPHWHOLE` refuses at the first unpriced node before anything runs (`asked=1 refused=1 unbounded=1` in all 40 servers).
- The cost is paid once per server, so the percentages shrink in a longer session.

## 5. No regression with both on

| card | row | native | today | A/A | both |
|---|---|---|---|---|---|
| RTX PRO 6000 | granite3.1-moe:1b decode, ms/token (7 runs) | 1.419 | 1.871 [1.861, 1.879] | 1.866 [1.858, 1.887] | 1.869 [1.845, 1.878] |
| | mini-B whole run, s | 4.866 | 5.704 [5.658, 11.779] | 5.706 [5.616, 11.381] | 5.702 [5.665, 11.729] |
| | mini-B decode, tok/s | 48.78 | 14.81 [14.53, 14.87] | 14.74 [14.54, 15.16] | 14.59 [13.84, 14.92] |
| T4 | granite3.1-moe:1b decode, ms/token (7 runs) | 3.857 | 9.037 [8.654, 9.120] | 9.067 [9.022, 9.119] | 9.044 [8.854, 9.370] |
| | mini-B whole run, s | 6.249 | 7.547 [7.448, 7.572] | 7.467 [7.449, 7.567] | 7.469 [7.450, 7.631] |
| | mini-B decode, tok/s | 25.31 | 13.53 [13.34, 13.86] | 13.72 [13.49, 13.84] | 13.79 [13.34, 13.86] |

- granite's text equals native's in every run. Ollama 0.21's runner ends without printing the launch summary, so there are no launch counts for it.
- mini-B: 3 warm and 5 kept runs. On the T4 every launch is on the card (62438/0); on the RTX PRO 6000 a settled run has all 62,438 in the simulator, with and
  without the switches (the router's choice there, as in turbo/docs/retime-r35.md's speeds). The runs of about 11 s are the router's card trial, in all three columns.
- mini-B's output hash varies between turbo runs, today's included. The tie-aware check against native, 5 runs each of today and both: T4 8 ok and 2 ties at 1 ulp
  (one each), RTX PRO 6000 10 ok; 0 BAD.
- One of the 5 kept "both" runs on the RTX PRO 6000 took 6.86 s: the extra CPU trial of section 3.

## 6. Proofs

On the RTX PRO 6000 rig, main at acf00adb4 against this tree:

- Unit tests: 173 of 173 with the switches unset, 173 of 173 with both on.
- Stand-in suites: 17 of 17 unset, 17 of 17 with both on.
- 140 files against main, no card visible: 0 different unset, 0 different with `VGPU_HOST_GPU_DEFAULTS=0`, 0 different with both on.

## 7. Not tested

- Other cards; `GRAPHWHOLE` on the RTX 3080 Ti, where part P first saw the trial.
- A server that keeps its route table between starts: there the trial would be paid less often (inferred).
- `ROUTE_EXITCOST` together with part V's helper on these cards.
- Why a T4 trial costs 0.026 s in some servers and up to 0.163 s in others was not looked into beyond the nodes it ran.

Scripts: `scripts/r36-w4-routerconf/` (`setup.sh`, `run.sh`, `checks.sh`, `train.sh`, `proofs.sh`, `table.py`, `mini.py`, `step0.py`), driving `scripts/r36-router/` and
`scripts/r36-helper/`. `scripts/r36-router/trial.py` gained `--gpu`, `--cpus` and a native variant. Data: `docs/routerconf-r36-data/`.
