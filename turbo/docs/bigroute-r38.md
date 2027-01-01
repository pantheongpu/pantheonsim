# A program larger than the host card (round 38 part A, patch 0217)

`VGPU_HOST_GPU_BIGROUTE`. Branch `r38-bigroute` on 53f9e0177. Rig: AWS, A10G 24 GB (22,609 MiB), 62 GiB of host memory, 16 vCPUs, PyTorch 2.14.1 with CUDA 13.0, 2026-12-28.

## The defect

A launch may read any address, so turbo backs all live memory on the card before it. When that does not fit, every launch is refused and runs in the simulator. Three things then went wrong together:

- **the card first.** A PyTorch program with no history starts on the card (patch 0183), because at its first launch nobody knows how large it will be. Nothing ended that when it outgrew the card.
- **the walk before the refusal.** Each launch asked the kernel which kept pages had been written before it found that the memory cannot be backed. A 4 s profile of the held-card row below has over 80 % of its samples there, on one thread.
- **a card that is never cleared.** Library products name their operands, so they need not have everything on the card. But the card filled once, in the order of first use, and every product whose matrix came later was refused.

The same happens to a program that would fit an empty card while another process holds a part of it: what counts is what is free.

## The change

One place decides whether the live memory fits (`r38br_judge`, from the layout every launch and product asks for): memory free on the card now, plus what the program has there already, less the 256 MiB reserve. Never the card's total.
It is asked again when the program has grown by 512 MiB, when backing fails, and every 4,096 launches. Once the memory does not fit it has to shrink to 90 % of the capacity to fit again.

While it does not fit:

- the program's own kernels run in the simulator without a check each. What the card held comes back once;
- the first-run rule ends for good, the router tries no policy and records nothing (an earlier checkpoint of the same run is erased);
- a library product runs on the card if its matrix is there or can be brought there. A full card gives up the matrices that have saved the least time lately, and only for one that has saved 1.5 times as much plus the
  copy. So a dense model keeps a fixed part of its matrices on the card and does not copy them in turns; a mixture of experts keeps the experts in use;
- the user is told once, through part J's `r38nt::say` (`host_gpu_r38_notice.hpp`, copied unchanged from r38-notice 922249a0c; one copy is enough after the fold. On this branch alone `VGPU_HOST_GPU_NOTICE` is not a default, so the
  line shows only when it is set).

Mappings are given back only inside a scope that names the operands of the call being made (`R38Room`), so backing the second operand cannot take the first away. All other users of the card's memory see a full card, as before.
Nothing of it runs in exact mode, with several cards (patch 0063's spread, as before), or while part B's split backs the overflow (`r38sp::overflow_host_backed()`, looked up with `__has_include`, so it joins at the fold).

**Limit: the first prompt.** Matrices that are not on the card yet are copied there during the first pass. As `nvidia/rtx-pro-6000-server` on the A10G the first prompt of h8192x6 copies about 22 GiB and is some 0.35 s (8 %) slower
than CPU offload; two generated tokens win it back. As `nvidia/a10g` the weights are on the card from loading and the first prompt is twice as fast. So it is not slower than CPU offload
from the prompt plus about two tokens on, and slower for a run that reads one short prompt and stops.

**Limit.** The program's own kernels stay on the CPU while it does not fit. A program without library products gains only the skipped walk. Running kernels too is part B's subject.

**The router's trials cannot reach the card.** Ending the first-run rule is not enough: on a T4 the same model with that rule off still ran at 0.58 to 2.10 tok/s from run to run, because the router tries the card in later
runs. While the program does not fit this patch answers after the router, for every launch, and it writes no route record. The router still opens its windows, and they change nothing (counters in the rows below). Measured on an
A10G only; no T4 was run with this patch, and the unit test only replays that card's sizes.

**Output does not repeat from run to run.** In the five kept rounds with the card partly held the launches were the same (9 on the card, 38,035 in the simulator), but the card took 2,283, 2,293, 2,315, 2,330 and 2,375 of about
4,143 library products, and the text was different each time. CPU offload gave one text in all five. Two decisions use measured time: the libraries' own card-or-CPU rule, which is older than this patch, and the score above that
decides which matrix may take another's place (27 or 28 times a run).

**No claim of matching output is made for a program that does not fit.** One tie check exists for h8192x6, one run each against simple mode, 32 steps, bf16, limit 8 ulps: with this patch the text parts from simple mode's at
step 3, at a gap of 8 ulps, which counts as a tie. CPU offload was 10 ulps off, outside the limit. CPU offload and this patch write different texts, since the products run in different libraries.

A repeatable placement is a follow-up, not built: fixed rates instead of measured ones in both decisions, for a program that does not fit, behind a switch that is off by default. An estimate is 40 lines, plus all the proofs
again. It would repeat only for the same amount of free memory on the card. Its cost in speed is not measured; it should be small for a dense model, whose matrices are used alike, and larger for a mixture of experts, where
the measured score is what finds the experts in use.

## Tests

- `test_turbo_bigroute_r38` (8 cases, no card): the switch; what fits, with 16 of 22 GiB held by another process; the first-run rule on the T4's numbers; which mappings go; a dense model settles after copying each kept matrix
  once; experts that change are followed.
- stand-in suite `bigroute`: 384 MiB of matrices on a stand-in card of 512 MiB, every output compared with the mode off; matrices given back, changed by a kernel, and brought again. The suite fails if turbo was not on, if an address
  without a mapping is touched, or if more is mapped than the card has.
- the stand-in driver had two limits the test ran into, both fixed: a copy across two mappings failed silently when the lower one was made later, and more than 64 separate ranges lost bytes.

## Rows

mini-Ergo with random weights, bf16, a prompt of 32 tokens and 32 more, on the A10G (24 GB, 62 GiB of host memory). Median [min, max] of the kept runs, tok/s. Every run is in `bigroute-r38-data/runs.tsv`; "base" is 53f9e0177,
"0217" is this patch (98f6cef02), CPU offload is the base without the card. The device `nvidia/a10g` has 98,304 MiB in these rows.

| model and case | variant | runs | decode | prefill |
|---|---|---|---|---|
| h8192 (11 GiB), fits, `nvidia/a10g` | the card itself | 5 | 48.1 [45.7, 48.7] | 60.9 [60.0, 61.3] |
| | base | 5 | 39.1 [8.5, 40.5] | 71.3 [13.7, 73.1] |
| | base, again | 5 | 39.4 [8.1, 41.0] | 72.1 [13.2, 72.5] |
| | 0217 | 5 | 39.5 [8.2, 40.3] | 72.3 [13.5, 72.7] |
| | 0217, `DEFAULTS=0` | 5 | 5.7 [5.5, 5.8] | 16.9 [10.7, 17.0] |
| h8192, another program holds 16,000 MiB | 0217 | 5 | 7.46 [7.39, 7.60] | 19.96 [19.83, 20.04] |
| | CPU offload | 5 | 4.30 [4.28, 4.36] | 13.48 [13.44, 13.49] |
| h8192x6 (37 GiB) | 0217 | 5 | 5.06 [4.95, 5.10] | 13.08 [12.80, 13.10] |
| | 0217, again | 5 | 5.07 [4.97, 5.16] | 13.13 [12.51, 13.22] |
| | CPU offload | 5 | 2.37 [2.35, 2.38] | 6.65 [6.57, 6.75] |
| | base, `LIBS=0 ROUTE=0` (evict) | 5 | 4.09 [4.05, 4.11] | 5.32 [5.21, 5.39] |
| h8192x6 as `nvidia/rtx-pro-6000-server` | 0217 | 5 | 4.98 [4.86, 5.00] | 6.28 [6.21, 6.38] |
| | base | 5 | 4.10 [2.29, 4.19] | 6.17 [5.98, 7.03] |
| | CPU offload | 5 | 2.36 [2.32, 2.38] | 6.83 [6.71, 6.90] |

- The low minimum of the fitting rows is one round, the router's trial of the CPU, in the base too.
- With 0217 no larger run dips: each kept run of h8192x6 as `nvidia/a10g` has 15 launches on the card and 62,392 in the simulator, and no route record is written.
- The base has no kept row for h8192x6 as `nvidia/a10g` or for the held card. Single runs of it were stopped or not finished at 1,003 s and 380 s; a model download overlapped the first minutes of the longer one.
- **Ollama gains nothing from this patch.** qwen3.5:35b-a3b with a context of 262,144, one run of 16 tokens: 0.135 tok/s, against 66.6 on the card itself. llama.cpp has its own kernels and calls no library products, so 0 of
  51,754 launches ran on the card. Part B's split is for such programs.

## How the rows were taken

Each variant has its own route folder, kept over its runs. The kernel history (`VGPU_HOST_GPU_HISTORY`) is not in that folder. In the sets `fit`, `held16`, `big` and `bigpro` all builds shared the default one, which can make one build
plan a run by another's verdict. Checked afterwards: no kept run is explained by it. Every kept run with launches in the simulator has its own reason in its plan, a router trial of the CPU (base, and part B alone) or this patch.
From the pair's rows on, each variant has its own history folder too.

## Against the real card

h8192, bf16, 32 steps, against the same program on the A10G itself; the check allows 8 ulps before the texts part and a gap of 4 ulps where they part.

- **Fits, no product on the CPU** (`warm_calls=0`, no router trial): base and this patch equal the card in all 32 tokens and in the hash of the final logits, 15 of 15 runs.
- **Fits, some products on the CPU:** up to 10 ulps off, with every launch on the card and `VGPU_HOST_GPU_ROUTE=card`. A product whose shape is not prepared on the card yet is computed on the CPU. A first run with a new route
  folder does this for 119 products and parts at step 11. A second run with `VGPU_HOST_GPU_ROUTE=card` still did it for 5 and parted at step 9. This is so without this patch too.
- **Held card (16,000 MiB), this patch:** four runs were 10, 10, 6 and 7 ulps off before they parted, at steps 11, 11, 22 and 14. One passes as a tie, three do not. This is what a mix of card and CPU products gives; no claim of
  matching output is made.

## Together with part B's split (patch 0218)

`VGPU_HOST_GPU_SPLIT` is off by default. While it backs the overflow with host memory this patch stands aside; when it gives up this patch takes over at the next launch. Measured on the paired branch, 9ed4af58d, h8192x6 as
`nvidia/a10g`, one cold run each, development weights:

- **gives up while loading** (budget 4,096 MiB): 5.13 tok/s, 15 launches on the card and 4,973 products, as this patch alone (4.98 tok/s, 15 and 4,918).
- **gives up in mid-run** (budget 12,288 MiB, 2 GiB more allocated at decode step 16, 11,420 MiB in host memory): the step takes 11.3 s, against 1.8 s with room; before it 0.14 s a token, after it 0.23 s (this patch alone
  0.195 s). The run finishes, the added memory keeps its values, and the tokens are those of the split with room for 19 steps, then part on a tie of 1 ulp.
- **SPLIT=1, larger than the card, `nvidia/a10g`** (2 warm and 5 kept): decode 5.28 [5.09, 5.28], prefill 19.4 [19.2, 19.8], all launches on the card, no dip. With 16,000 MiB held, h8192: 10.43 [10.19, 10.49] and 32.1.
- **SPLIT=1, a model that fits:** 4.17 [4.12, 12.5] tok/s against 39.2 for the base, and again 4.14 in a second series. The split started the driver during the router's CPU trial, the trial was not cut short, and the router kept
  the CPU. Part B's 87041cd05 repairs it, in 3 of 3 series: 38.8 [8.6, 40.5] against 39.0, and h8192x6 stays at 5.41 [5.30, 5.41] (1 warm and 3 kept).
- **SPLIT=1 with a simulated card newer than the host card:** h8192x6 as `nvidia/rtx-pro-6000-server` on the A10G made 0.035 tok/s in one run of 1,129 s. The A10G cannot take two of PyTorch's kernels for sm_120 (21,120
  launches refused), and with every other launch held on the card the memory changed sides 21,363 times. With 87041cd05 the run was stopped unfinished at 420 s. The good rows above are all for a simulated card of the host card's generation.
- **Against this patch in one set** (rotated, own fresh history each, 1 warm and 3 kept, h8192x6 as `nvidia/a10g` on the A10G): split 5.41 [5.38, 5.41] decode and 19.77 [19.53, 19.84] prefill, one text, 47.8 GiB of host memory in
  use; this patch 4.98 [4.95, 5.06] and 12.75 [12.73, 12.92], three texts, 36.1 GiB. Here the split is about 8 % faster in decode and 1.55 times in prefill.
- **Ollama, SPLIT=1:** qwen3.5:35b-a3b with a context of 262,144 as `nvidia/a10g` with 98,304 MiB, 1 warm and 1 kept run, 64 tokens after a prompt of 1,950: 88.1 tok/s decode and 1,034 prefill, against 64.7 and 458 for Ollama on
  the A10G itself (warm runs 88.0 and 65.3). Not like for like: on the real card Ollama sees 22 GiB and leaves part of the model to its own CPU code (14.7 of 19.9 GiB of it on the card); with the split all kernels run on the card and
  6.2 GiB lie in host memory. The context was mostly empty; a full one was not measured. Both gave the same text. Runs in `bigroute-r38-data/ollama-split.tsv`.
- **It depends on the card.** On a T4 (part W, `nvidia/t4` with 98,304 MiB, nine runs each) the split was slower in decode than this patch for the same model, 1.56 [1.55, 1.61] against 2.39 [2.36, 2.50], and faster in prefill,
  8.21 against 5.78. There is no general rule that a program too large for the card should be split.
- **With SPLIT unset the pair is the base** for a model that fits: the same tokens and logits in all 7 runs, 38.4 [8.3, 40.0] against 39.2 [8.6, 39.9].

## Proofs

| what | commit | result |
|---|---|---|
| unit tests | f3ebe4763 (engine code of 98f6cef02) | 219 of 219 |
| stand-in suites, defaults and `BIGROUTE=0` | 98f6cef02 | 30 of 30 each |
| 140 files against 53f9e0177, nothing set and `DEFAULTS=0` | 98f6cef02 | 0 different |
| the pair with 0218 and 0227: unit tests | 9ed4af58d | 221 of 221 |
| the pair: stand-in suites, nothing set | 9ed4af58d | 32 of 32 |
| the pair: stand-in suites, `SPLIT=1` | 9ed4af58d | 31 of 32; the suite `bigroute` did not unset the switch, and passes since 805fc0337 |
| the pair: 140 files, nothing set and `DEFAULTS=0` | 9ed4af58d | 0 different |
