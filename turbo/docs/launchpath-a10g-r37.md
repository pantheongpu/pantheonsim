# VGPU_HOST_GPU_LAUNCHPATH on an A10G, and as a default (round 37 part A)

**Recommendation: on by default.** The switch (patch 0184, `turbo/docs/launchpath-r36.md`) is in both default lists on this branch. On an A10G every decode model and every training program is
faster with it, ResNet-50 inference is unchanged, and nothing is slower. The proofs pass on the tree with r37-pr `b142d471e` merged. `VGPU_HOST_GPU_LAUNCHPATH=0` or `VGPU_HOST_GPU_DEFAULTS=0` turns it off.

## Rows on the merged tree

Tree `2a2546661` (origin/r37-pr `b142d471e` merged: engine pull, 0198 as narrowed, 0199, 0207, 0208). A10G, driver 620.70.10, 8 vCPUs. 5 kept runs after 2 warm ones (5 warm for the
two mini programs), order rotated, the compile cache warmed before each series. Median [min, max]; milliseconds a token or a step, prefill in microseconds a token. Lower is better.

| Program | native | switch 0 | r37-pr | **default** | A/A |
|---|---|---|---|---|---|
| mini-B, token | 37.75 [37.11, 38.06] | 62.71 [60.97, 63.54] | 62.8 [62.44, 64.73] | **45.15 [44.16, 45.69]** | 44.9 [44.11, 45.08] |
| mini-h2048, token | 19 [18.66, 19.27] | 35.68 [34.96, 36.05] | 35.18 [34.49, 35.39] | **23.65 [23.46, 24.07]** | 23.75 [22.79, 23.96] |
| Qwen3-4B, token | 44.39 [43.5, 45.16] | 55.68 [54.89, 56.41] | 55.62 [54.38, 56.96] | **49.83 [48.4, 51.06]** | 48.31 [48.11, 50.19] |
| Ollama qwen3.5:4b decode, token | 10.19 [10.18, 10.2] | 11.1 [11.08, 11.19] | 11.08 [11.04, 11.18] | **10.9 [10.88, 10.98]** | 10.92 [10.91, 11] |
| Ollama qwen3.5:4b prefill, us a token | 405 [404.2, 405.5] | 510.1 [507.1, 516.7] | 511.3 [507.8, 515.8] | **441.7 [440.4, 442.4]** | 442.5 [440.6, 444.1] |
| spectral training | 4.215 [4.182, 4.406] | 6.152 [6.039, 6.282] | 6.131 [5.965, 6.226] | **5.419 [5.381, 5.457]** | 5.372 [5.328, 5.513] |
| fno training | 0.9182 [0.9124, 0.9554] | 1.366 [1.317, 1.374] | 1.348 [1.335, 1.359] | **1.228 [1.208, 1.259]** | 1.233 [1.226, 1.251] |
| gat training | 2.681 [2.68, 2.689] | 4.353 [4.325, 4.445] | 4.374 [4.342, 4.442] | **4.219 [4.151, 4.262]** | 4.22 [4.162, 4.24] |
| gcn training | 3.765 [3.761, 3.776] | 7.369 [7.322, 7.41] | 7.31 [7.199, 7.345] | **7.134 [6.991, 7.157]** | 7.113 [7.062, 7.199] |
| 6-layer GPT training | 14.31 [14.31, 14.32] | 19.87 [19.73, 20.01] | 20 [19.92, 20.02] | **19.32 [19.26, 19.54]** | 19.28 [19.25, 19.37] |
| convnext_tiny training * | 74.95 [74.91, 75.03] | 89.46 [89.11, 89.83] | 89.04 [88.67, 89.22] | **88.36 [88.07, 88.78]** | 88.06 [87.83, 88.74] |
| resnet18 training * | 18.41 [18.41, 18.43] | 19.06 [19.05, 19.09] | 19.07 [19.04, 19.09] | **18.99 [18.98, 19]** | 18.98 [18.96, 18.99] |
| resnet50 training * | 58.98 [58.98, 59] | 59.81 [59.79, 59.85] | 59.81 [59.81, 59.85] | **59.73 [59.72, 59.76]** | 59.73 [59.73, 59.76] |
| resnet50 inference * | 18.83 [18.82, 18.83] | 18.89 [18.88, 18.89] | 18.89 [18.89, 18.91] | **18.89 [18.88, 18.9]** | 18.89 [18.88, 18.9] |

\* measured on the merge before (`0308f4d65`, r37-pr `bdd9a2f7d`, 0198 in its provisional form), against that r37-pr.

A/A is the default a second time; "r37-pr" is the base tree, where the switch is off. Same token ids and same text as native in every kept decode run. No launch failed on the card.
The exit line's policy (where it has one) and `kept_history` are recorded for each run (`rows-merged2.tsv`, `rows-merged.tsv`); `kept_history` is 0 in all of them.

- Qwen3-4B and the 6-layer GPT keep up to 255 launches in the simulator in some runs, with the switch on or off.
- With the switch off, a kept Ollama run in most series settled late (policy default, 42 launches in the simulator). With it on, none did. The medians do not depend on it.
- `DEFAULTS=0` control, one run each (`summary-final-d0.tsv`, `summary-ftrain-d0.tsv`): mini-B, token 126.6; mini-h2048, token 45.62; Qwen3-4B, token 506.9; Ollama qwen3.5:4b decode, token 13.22; Ollama qwen3.5:4b prefill, us a token 1,126; spectral training 774.2; fno training 164.3; gat training 1,182; gcn training 1,056; 6-layer GPT training 5,030; convnext_tiny training 17,420; resnet18 training 8,752; resnet50 training 26,770; resnet50 inference 5,988. With every default off most of these programs' launches stay in the simulator, so these are not a baseline for the switch; the mini, Qwen, Ollama and graph rows are from
  the tree before the merge.

The same rows on the tree before the merge (`e6d100ab7`, on main `9b78cfb09`) agree: `summary-final.tsv`, `summary-ftrain.tsv`.

## Proofs

| | `2a2546661`, against r37-pr `b142d471e` | `0308f4d65`, against r37-pr `bdd9a2f7d` | before any merge, `e6d100ab7`, against main `9b78cfb09` |
|---|---|---|---|
| apply.sh, check.sh, turbo-lint | clean | clean | clean |
| unit tests: nothing set / switch 0 / switch 1 | 210 of 210, three times | 209 of 209, three times | 207 of 207, three times |
| stand-in suites: nothing set / switch exported as 1 | 23 of 23, twice | 23 of 23, twice | 21 of 21 / 20 of 21 (below) |
| 140 files: nothing set / `DEFAULTS=0` / switch 0 | 0 different, three times | 0 different, three times | 0 different, three times, and with the switch at 1 |
| tie-aware verify: mini-B, mini-h2048, Qwen3-4B | not run; same token ids as native | ok (`tie-merged.tsv`) | ok (`tie.tsv`) |
| part U7's 32 other programs, on against off | not run | not run | same output in all 32 (`broad.tsv`) |

r37-pr moved again afterwards, to `529001abb` (0198 heals old records, part U's AMD card path). That is merged into the branch head too, but there only apply.sh, check.sh, turbo-lint and the
test profile were run: **no build and no proof on the branch head itself**.

- The one failed suite was a check this part had added to step 184: it expected no launch sites with `DEFAULTS=0`, while the caller exported the switch as 1, which wins. The check now allows for that.
- `mlp_train` and `gpt_train` among the 32 differ from native, by the same bits with the switch on and off.
- Part U7's `proofs.sh` reads make's target list, so with ninja it builds no unit test and still reports a good build. `scripts/r37-launchpath/proofs.sh` builds them with `turbo-unit-tests.py`.

## The cost with the switch off is real, about 1%

Main with the switch at 0, against main without patch 0184. 8 alternated rounds, two copies of each tree, done twice with the route record trained on one tree and then on the other.
Round 0 and runs with a launch in the simulator are left out. The interval is a bootstrap of the ratio of medians (`offcost-ratio.tsv`).

| Program | without 0184 | with 0184, switch off | ratio [95%] |
|---|---|---|---|
| `many` (1,002,000 small launches), us a launch | 4.044 | 4.102 | 1.014 [1.010, 1.022] |
| mini-B, ms a token | 62.40 | 63.14 | 1.012 [1.006, 1.018] |
| mini-h2048, ms a token | 35.13 | 35.44 | 1.009 [1.006, 1.022] |
| Qwen3-4B, ms a token | 55.03 | 55.55 | 1.009 [0.997, 1.022] |

It is about 60 ns a launch in `many`. The cause is not found: with the switch off the patch adds a few branches a launch, and the rig has no hardware counters to say whether it is those or the
code's layout. As a default the cost is only paid by a run that sets the switch to 0.

## Why Ollama gains little

Part U7 gave the reason as ggml's own streams. That is a small part of it. Of about 244,600 card launches in a session, about 231,500 (95%) are nodes of replayed card graphs, which a launch
site cannot cover; about 13,000 are launched one by one.

A first form of patch 0196 let the sites take launches on a program's own stream, and kernels that can print. It worked, sent 5,494 launches a session, and gained nothing: decode
10.87 -> 10.86 ms a token, prefill 444 -> 442 us a token (2 kept runs, `summary-first-oll.tsv`). It is dropped.

What Ollama does gain (decode 2%, prefill 13%) comes with no launch sent by a site, so from the switch's other parts. Which one was not measured.

## Patch 0196

No switch. In `host_gpu_r36_launchpath_members.inc`:

- **`VGPU_HOST_GPU_ROUTE_LOG=1` no longer turns the launch sites off.** The gate should not stay: a log switch that changes the path misleads whoever measures next. With the log on and a settled
  record, mini-B on r37-pr sends 0 launches by a site and runs at 16.5 to 16.8 tokens/s; with 0196 it sends 121,882 and runs at 21.7 to 22.5 (`routelog.md`). The log still prints
  exploration windows. No row here was taken with the log on.
- **A site finds its kernel's name for the router by the kernel's number, not its address**, as patch 0193 does elsewhere. An address can be used again after a module is unloaded. Found by
  reading; not reproduced.

Stand-in step 184 also checks that the sites are on with nothing set and off with `DEFAULTS=0`. 0196 needed no re-fit after 0207.

## Not tested

- Any card but this A10G in this round (round 36 had an RTX PRO 6000), and any model over 24 GB.
- LAUNCHPATH together with CARDMEM (part C). It was not used here, so the unsettled case was not seen.
- What r37-pr gained after `b142d471e` (above).
- The cost with the switch off, and the 32 other programs, on a merged tree.
- The training programs' results against native, beyond part U7's 32 programs.

## Files

`scripts/r37-launchpath/`: `setup.sh`, `rows.sh`, `tab.py`, `offcost.sh`, `offtab.py`, `proofs.sh`, `after.sh`, `collect.sh`. Data: `docs/launchpath-a10g-r37-data/`.
In `broad.tsv` the variant `off` is the switch at 0. In the `-d0` summaries `over_native` means nothing (no native run beside them). `proofs-a2-first.md` is
the first pass, whose unit tests failed only because they were not built; `proofs-a2-unit.md` is that part again.
