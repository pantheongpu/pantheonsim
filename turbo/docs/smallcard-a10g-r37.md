# Models larger than the host card: A10G, 24 GB (round 37)

Tree 79220eba4. One A10G (22.5 GiB usable), 16 vCPUs, 62 GiB RAM, driver 620.70.10, card libraries 13.5. Data: `smallcard-a10g-r37-data/`; scripts: `scripts/r37-smallcard-a10g/` (`tab.py` makes the figures).

**Result.** When the model does not fit, GPU offload with nothing set ran almost no launch on the card: none once the router has left its first plan, and 9 to 15 a run in the first runs that were short enough to finish.

- Mini h8192 x 6 (30.4 GiB of weights): only matrix products reach the card. That gives 4.1 to 4.3 tok/s against 2.4 for CPU offload. The default does not hold that rate: it gives no result in 30 minutes for the first two runs, then alternates between about 2.3 and 4.2.
- Mini h16384 x 4 (about 42 GiB): 2.95 tok/s against 1.60 for CPU offload, but only from the sixth run. The first two runs give 0.02.
- qwen3.5:35b-a3b under Ollama at its default context: GPU offload gives 0.118 tok/s, no faster than CPU offload (0.127). The real A10G gives 63.7.

How to read the figures:

- Figures are the median [min, max] of the kept runs. Every simulator row has `VGPU_MEMO=0` and one kept route directory a variant.
- Decode counts timed steps. Ollama's time for n new tokens covers n - 1 of them, so its rows are (n - 1) / time. The mini script times one pass a token.
- All rows except the candidate's shared one kernel-history folder (`~/.cache/pantheonsim/host-gpu-history`). Of the runs that printed their counters, only the first Ollama run with an empty route directory declined kernels on that history (47), and it is not a kept run. The full-simulator runs of the default were the router's own CPU trials or choices.
- "a10g, 96 GB" is `--gpu nvidia/a10g --vram-mb 98304`: memory is the only difference from the host card. The rtx-pro-6000-server profile also changes the architecture (sm_120 on an sm_86 card).

Switches: ROUTE=0 is `VGPU_HOST_GPU_ROUTE=0`; evict is `VGPU_HOST_GPU_LIBS=0` with ROUTE=0; CPU offload hides the card from Turbo.

## Mini h8192 x 6: 30.4 GiB of weights, 32.7 GiB live; prompt 32, 16 new

| profile | variant | runs (warm + kept) | decode tok/s | prefill tok/s | whole s |
|---|---|---|---|---|---|
| a10g, 96 GB | default | 9 in order, below | 2.29 [2.25, 4.17], last 5 | 6.87 | |
| a10g, 96 GB | ROUTE=0 | 1 + 3 | 4.347 [4.235, 4.534] | 6.09 [6.03, 6.11] | 189.1 |
| a10g, 96 GB | evict | 1 + 3 | 4.072 [4.060, 4.091] | 5.30 [5.30, 5.34] | 191.6 |
| a10g, 96 GB | CPU offload | 1 + 3 | 2.367 [2.364, 2.373] | 6.72 [6.72, 6.73] | 192.9 |
| rtx-pro-6000-server | default | 2 + 5 | 4.127 [2.302, 4.201] | 6.20 [6.18, 7.02] | 189.3 |
| rtx-pro-6000-server | default again (A/A) | 2 + 5 | 4.089 [2.307, 4.182] | 6.27 [6.23, 6.99] | 189.6 |
| rtx-pro-6000-server | evict | 2 + 5 | 4.037 [3.916, 4.077] | 5.46 [5.43, 5.51] | 191.4 |
| rtx-pro-6000-server | CPU offload | 2 + 5 | 2.368 [2.333, 2.373] | 6.88 [6.74, 6.91] | 193.3 |

Whole runs are nearly equal because making the random weights on the CPU takes most of each run.

**The default on the a10g profile, in order from an empty route directory:** no result in 30 min, no result in 30 min, 2.28, 4.25, 2.29, 2.29, 4.17, 2.30, 2.25. The router compares whole-run times. One CPU run was 30 s shorter than the others, more than the roughly 4 s that the card saves in decode, so the router kept choosing the CPU.

**What the unfinished first run does.** One first run with 2 new tokens instead of 16 finished, in 334 s: prefill 0.49 tok/s (65.7 s), decode 0.022 tok/s (91.2 s for the two). The router's first plan is the card. 7,229 of 7,244 launches were refused for memory and 15 ran on the card; 618 products ran on the card and 603 were refused. The later plans are 100 to 200 times faster.

**Where the work ran.** No launch ran on the card in any kept row; about 33,000 a run ran in the simulator.

| variant | products on the card | refused for lack of room | given back | card memory |
|---|---|---|---|---|
| default, settled (rtx-pro-6000-server) | 2,742 | 1,010 | none | 21.8 GiB |
| ROUTE=0 (a10g, 96 GB) | 2,766 | 994 | none | 21.8 GiB |
| evict (a10g, 96 GB) | 2,794 | 0 | 288 mappings, 9.5 GiB | 21.8 GiB |

The library path keeps weights on the card until about 22 GiB, then refuses further products ("the card could not back the operands") and computes them on the host. It evicts nothing, because mappings that back a library call count as fixed. Launches are refused with "the simulator's memory is larger than the card's".

**Other switches, one run each.** On a10g with 96 GB, `UNBACK=0` gave 0.087 tok/s, and `LIBS=0` alone gave no result in 900 s. On rtx-pro-6000-server, `ALL=1` gave 0.052.

**The card that holds it.** No RTX PRO 6000 figure for this model was found in the docs. The nearest is the L40S (48 GB) with the round 17 build: decode 4.05, prefill 4.02, 4 new tokens.

### Candidate: patch 0232 (3efdb71e3)

A measurement of a candidate whose full proofs have not run. Same command, a10g with 96 GB, nothing set, empty route directory, its own fresh history folder. Five runs in order: no result in 30 min, no result in 30 min, 2.23, 4.235, 4.217. The plans of runs 3 to 5 were a CPU trial, a default trial and the choice of the default. No launch ran on the card in them. The first two runs are not cured. No CPU run was unusually short here, so the case that misleads the base was not tested.

## Mini h16384 x 4: about 42 GiB, a10g with 96 GB; prompt 32, 8 new

| variant | decode tok/s | prefill tok/s | whole s | products on the card / refused | given back |
|---|---|---|---|---|---|
| default, runs 6 to 9 of 9 | 2.947 [2.925, 2.953] | 5.47 [5.45, 5.54] | 227.0 | 768 / 704 | none |
| ROUTE=0 | 2.924 [2.899, 2.984] | 5.49 [5.43, 5.49] | 226.8 | 768 / 704 | none |
| evict | 2.323 [2.283, 2.332] | 4.49 [4.44, 4.60] | 230.8 | 1,014 / 0 | 275 mappings, 20.3 GiB |
| CPU offload | 1.603 [1.594, 1.619] | 5.15 [5.01, 5.17] | 232.8 | | |

ROUTE=0, evict and CPU offload have 1 + 3 runs. No launch ran on the card in the rows above; 11,231 a run ran in the simulator. The card held 21.8 GiB.

**The default, nine runs in order from an empty route directory:** 0.019, 0.017, 1.606, 2.870, 1.595, 2.943, 2.952, 2.953, 2.925. Here the first two runs finish, in 694 and 719 s, because there are only 8 new tokens. Both follow the router's card plan: 11,229 of 11,238 launches refused for memory and 9 run on the card. Runs 3 and 5 are CPU trials. From run 6 the router chose the faster path each time, so on this model the default settles, unlike on h8192 x 6 with the same profile.

The default and ROUTE=0 share an output in most runs; evict and CPU offload each give another. None was checked against exact mode.

## The model of this family that fits: h8192 x 4, 10.1 GiB, a10g with its own 24 GB; 2 + 5 runs

| | decode tok/s | prefill tok/s | whole s |
|---|---|---|---|
| real A10G | 45.40 [44.35, 45.70] | 60.58 [60.43, 61.93] | 60.4 |
| default | 36.59 [4.66, 37.56] | 71.81 [13.88, 73.42] | 61.7 |
| CPU offload | 4.231 [4.191, 4.305] | 13.37 [13.34, 13.52] | 66.4 |

The 4.66 is one router CPU trial. In the other four runs all 20,101 launches ran on the card and the output hash is the real card's. ROUTE=0 gave 11.0 (one run): it helps the model that is too large and is about three times slower than the default when the model fits.

## qwen3.5:35b-a3b, Ollama 0.40.21, a10g with 96 GB, nothing set

At 4,096 context the card buffers are 19.9 GiB and fit. At 262,144, the default context, they are 26.1 GiB and do not. `retime-r35.md`'s "does not fit in 24 GB" is true of the default context only. The real card at 262,144 uses Ollama's own split, with 12 of 41 layers partly on the CPU.

Second prompt of a server, 63 tokens in, 16 new; 1 + 3 runs:

| context | | decode tok/s | prefill tok/s | whole s |
|---|---|---|---|---|
| 262,144 | real A10G | 63.7 [63.2, 63.8] | 245.7 [245.3, 245.7] | 17.1 |
| 262,144 | GPU offload | 0.118 [0.096, 0.126] | 0.807 [0.776, 0.842] | 449.4 |
| 262,144 | CPU offload | 0.127 [0.126, 0.127] | 0.842 [0.840, 0.843] | 424.8 |
| 4,096 | real A10G | 102.1 [101.9, 102.4] | 648 [647, 649] | 13.7 |
| 4,096 | GPU offload | 87.5 [86.5, 87.6] | 612 [610, 612] | 15.3 |
| 4,096 | CPU offload | 0.127 [0.127, 0.127] | 0.843 [0.841, 0.844] | 424.5 |

- **262,144:** none of the 51,754 launches ran on the card. Refused for memory in the three kept runs: 51,754, 16,394 and 0 (the router's card, default and CPU plans). ROUTE=0 does not help: 0.118, one run.
- **4,096:** all 51,754 launches ran on the card.

Ten prefills and one 64-token decode; 2 + 5 runs. GPU offload at 262,144 was too slow for this method.

| context | | decode tok/s | prefill tok/s | whole s |
|---|---|---|---|---|
| 262,144 | real A10G | 63.9 [63.4, 64.1] | 453.7 [453.0, 455.1] | 22.9 |
| 4,096 | real A10G | 100.9 [100.6, 101.6] | 1506 [1505, 1509] | 16.0 |
| 4,096 | GPU offload | 88.7 [88.1, 88.9] | 1304 [1302, 1305] | 18.4 |

The page's RTX PRO 6000 figures, a card that holds the model: 202.7 real, 133.2 GPU offload (64 tokens, probably 1.6% high by the n / time convention).

## Is the output right?

**When the model fits:** yes, with nothing set. The text (Ollama at 4,096) and hash (h8192 x 4) are the real card's in every kept run whose launches ran on the card. ROUTE=0's hash is not (table below).

**When it does not fit: not confirmed.** Distances are in bf16 units in the last place before the first differing token; `tieverify.py` allows 8.

| model | run | against | distance | tokens |
|---|---|---|---|---|
| h8192 x 6 (rtx-pro-6000-server) | CPU offload | exact mode | 6 | all 16 equal |
| | default | exact mode | 12, fails | differ at step 13, top two 3 units apart |
| | evict | exact mode | 11, fails | differ at step 13, top two 3 units apart |
| h8192 x 4 (a10g, 24 GB) | exact mode | real card | 9, fails | differ at step 7 |
| | CPU offload | real card | 10, fails | differ at step 9 |
| | ROUTE=0 | real card | 9, fails | differ at step 11 |

On the model that fits, the real card and exact mode are themselves 9 apart, so a limit of 8 against exact mode is too strict to judge by. The larger model's 11 and 12 are a little above that. One run each.

At 262,144 context GPU offload's text is not the real card's in any kept run. CPU offload's is not either. Whether those differences are ties was not checked.

## Not measured

- The real card on any mini model that is too large for it.
- An RTX PRO 6000 or another larger card in this round.
- The output of h16384, and whether the Ollama differences at 262,144 are ties.
- The output check on the a10g profile with 96 GB: the h8192 x 6 rows in the table above are on rtx-pro-6000-server.
- Patch 0232 beyond its first five runs.

Note: the raw per-run series x6.jsonl (203 KB) is left out of the committed data to stay under the 1 MiB folder cap; its medians and ranges are in the tables above.
