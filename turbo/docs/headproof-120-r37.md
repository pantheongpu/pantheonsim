# r37-pr 7c6f8765b on an sm_120 card (round 37 part H)

Rig: AWS g7e.2xlarge, RTX PRO 6000 Blackwell Server Edition, 8 vCPU, driver 620.70.10, PyTorch 2.14.1 with CUDA 13.0, 2026-12-26. Plain r37-pr 7c6f8765b, nothing set, so with its six defaults (LAUNCHPATH, CARDMEM, ROUTE_FIRSTUSE,
LIBSTAY, LIBS2_MORE_SPARSE, TORCHFIRST), patch 0216 and merge sort admitted between architectures. "Base" is 07ca6ea87. Both built from empty. The card's own profile unless said. Everything passes.

| check | result |
|---|---|
| unit tests; stand-in suites, run alone | 217 of 217; 29 of 29 |
| 140 files against base, unset and `DEFAULTS=0` | 0 and 0 differ, no program with an error |
| crash hunt, driver started ahead and not; early library calls | 0 of 40 and 0 of 40; right for all 8 libraries |

## Library rows

ms a step, 2 warm and 5 kept runs, order rotated, median [min, max]. Every row of the new head has native's bytes.

| case | native | base | new head | A/A | new head / native | defaults 0 |
|---|---|---|---|---|---|---|
| spmv | 0.0307 [0.0306, 0.031] | 0.1243 [0.1217, 0.1253] | 0.0335 [0.0333, 0.0338] | 0.0335 | 1.09 | 3.02 |
| spmv_chain | 0.2438 [0.2414, 0.25] | 2.915 [2.732, 2.952] | 0.3018 [0.2983, 0.3075] | 0.3003 | 1.24 | 40 |
| fft | 0.0161 [0.0161, 0.0163] | 0.4194 [0.402, 0.4336] | 0.0254 [0.0254, 0.0257] | 0.0254 | 1.58 | 2.96 |
| gemv | 0.0211 [0.021, 0.0213] | 0.065 [0.0593, 0.0661] | 0.024 [0.0236, 0.0241] | 0.0238 | 1.14 | 3.17 |
| conv | 0.0352 [0.0338, 0.0355] | 0.748 [0.7466, 0.8157] | 0.0377 [0.0368, 0.0391] | 0.0375 | 1.07 | 25.8 |
| spsv_solves | 3.081 [3.081, 3.082] | 49.15 [48.45, 49.49] | 3.108 [3.107, 3.111] | 3.107 | 1.01 | 51.3 |

8,000 products of 512 x 512 with the driver not started ahead, seven processes on one record: runs 2 to 7 take 13.4 to 13.6 s on base (1.5 ms a product, none on the card) and 1.9 to 2.0 s on the new head (0.026 ms; native 0.024), run 3 (the
CPU trial) 3.4 s. The three patches that make this (0186, 0202, 0216) had not been on one tree before.

## Series from empty caches

Seconds, median of 3 series of 6 runs, every cache emptied before a series.

| program | first run: native, base, new head | six runs: native, base, new head | tokens or bits against native, new head |
|---|---|---|---|
| mini-B | 19.6, 20.9, 19.1 | 71.4, 41.8, 40.7 | 16 the same, 2 ties, 0 bad (base 17, 1, 0) |
| mini-h2048 | 19.4, 17.3, 18.0 | 69.3, 36.4, 36.4 | 18 the same (base 18) |
| resnet18 | 10.7, 7.9, 7.9 | 24.8, 21.7, 21.7 | native's bits in 18 of 18 |

A tie is a run whose first other token is at a step where native's two best logits are 1 ulp apart (step 12 in all three).

mini-B is on the card from run 4 on in every series, on both trees. mini-h2048 needs more than six runs on the new head: it chooses the card in run 5 or 6 but may still try the CPU plan once after that. So six more series of 12 runs (`long.md`):

| tree | ends on the card | runs the CPU plan by choice | 12 runs, s | tokens |
|---|---|---|---|---|
| base | 5 of 6 | 2 of 6 series, for 6 and for 8 runs | 57.6 [57.2, 58.9] | 72 the same |
| new head | 6 of 6 | none; one more trial, in run 6 or 10, in 3 series | 57.8 [57.6, 58.0] | 72 the same |

On both trees a run now and then takes 0.3 s longer outside prefill and decode. On base this fell on a card trial twice and the router then chose the CPU plan. Card and CPU plans are 3.5 s and 3.7 s here, so little is lost either way. The first run of
mini-h2048 is 0.7 s slower on the new head.

## PyTorch first runs

Seconds, median of 3 series of 4 runs from empty caches. The A/A copy of the default agrees within 0.04 s on the first run.

| program | first run: native, default, `TORCHFIRST=0` | four runs: native, default, `TORCHFIRST=0` |
|---|---|---|
| 6-layer encoder, inference | 8.21, 6.65, 11.99 | 13.2, 11.7, 17.5 |
| MLP, training | 14.81, 9.00, 14.15 | 26.2, 17.5, 22.8 |
| 6-layer GPT, training | 17.15, 9.28, 118.25 | 31.9, 20.7, 130.7 |

All series settle on the card. The encoder has native's bits in 24 of 24 default runs, the GPT in 23 of 24 (the other 8.0e-07 from native; native itself is 1.4e-07 off once in 12).

The MLP has them in 12 of 24. Runs 1 and 3 of every series differ: losses by up to 7e-05, the weights after 30 steps by 2.3e-03. Runs 2 and 4 are native's. With `TORCHFIRST=0` the same runs differ (1.1e-04, 1.6e-03), so TORCHFIRST is not the cause. Run
3 is the trial of the CPU plan. In run 1 the first three products take the older card path while the card's cuBLAS warms, which rounds differently (inferred from the counters, not tested by itself).

## Merge sort with an A10G simulated

`gcn_train`, ms a step, 5 kept runs: native 1.28, base 256.8 [255.4, 259.6], new head 65.6 [65.2, 65.8]. The kept runs have native's bytes. Part B measured 119.0 on main and 310.9 with 0199 before CARDMEM; main was not built here. On the new head 176
launches a run are still simulated (base 1,026), and two kernels are refused (base five). The first of the two warm runs makes 3 steps instead of 20, natively too, so the script's `WORST` line compares it with the wrong reference; against native's own
first run it is 8.7e-09 off.

## The last head, 79220eba4

2026-12-26, the same card. 79220eba4 (new) adds three things to 7c6f8765b (old): `UNBACK` and `QUEUES=auto` as defaults, `CUTGUARD` built and off, and 0201 off. Both trees were built from empty, and nothing was set.

**The rig powered off before the last part was copied off. Missing: which default causes the two small losses below, the larger count of GPT runs, and `CUTGUARD=1`.** What follows was read while the rig ran (`output-79220eba4.md`). The logs and the per-run
files are lost.

**Proofs.** Unit tests 218 of 218. Stand-in suites, run alone, 29 of 29. The 140 files: 0 different and no non-zero exit, with nothing set and with `DEFAULTS=0`.

**Memory.** `UNBACK` works on this card, with 0 wrong values and `broken=0` throughout:

| program | | native | old | new |
|---|---|---|---|---|
| 1,000 rounds of 128 MiB (one run) | card, MiB, at most | 687 | 96,960 | **976** |
| | ms a round, first / second half | 0.98 / 0.49 | 1.01 / 33.2 | 1.90 / 1.17 |
| 15,000 rounds of 7 MiB, 5 alive (one run) | card, MiB, at most | 591 | 97,050 | **880** |
| | ms a round, first / second half | 0.14 / 0.12 | 0.23 / 1.50 | 0.32 / 0.31 |
| one process, 4 models, 24 times (3 runs) | card, MiB, at most | 2,313 | 60,362 | **2,620** |
| | ms a swap: vit_b_16 / convnext_tiny / resnet50 | 65.1 / 28.6 / 31.8 | 95.3 / 40.0 / 36.5 | 103.9 / 43.6 / 37.8 |
| 4 threads, 600 rounds (5 runs) | s | | 0.42 to 0.55 | 0.65 to 0.79 |

So until the card would have filled, a program that allocates and frees pays for it: 9 % on a vit_b_16 swap, 3 to 4 % on a resnet50 swap, about twice the time in a loop that does little else. The swapped models gave native's outputs in every run. Stray
reads behave as in part F's table (`turbo/docs/queues-r37.md`): a read after free gives zeros instead of the old bytes, and live allocations keep their data.

**Rows**, ms, medians of 5 kept runs after 2 warm ones (the minis: after 4), two series of each tree:

| row | native | old | new |
|---|---|---|---|
| convnext_tiny training | 32.20, 32.53 | 33.90, 33.89 | 33.86, 33.87 (`QUEUES=1`: 33.74) |
| resnet18 training | 5.76, 5.74 | 6.29, 6.31 | 6.30, 6.30 |
| resnet18 inference, 2,000 calls | 0.541 | 0.752, 0.754 | **0.766, 0.765** |
| resnet18 inference, 50 calls | 0.570 | 0.804, 0.807 | 0.821, 0.835 |
| spmv | 0.0308, 0.0307 | 0.0337, 0.0337 | 0.0338, 0.0335 |
| spmv_chain | 0.244, 0.242 | 0.301, 0.301 | **0.307, 0.308** |
| conv | 0.0354, 0.0354 | 0.0375, 0.0374 | 0.0373, 0.0379 |
| mini-B, a token | 20.66 | 25.39, 25.32 | 25.38, 25.35 |
| mini-h2048, a token | 13.08 | 17.62, 17.57 | 17.57, 17.66 |
| GPT training, first run, s (3 series) | 17.12 | 9.29 | 9.31, 9.26 |

- **`QUEUES=auto` gains nothing here.** On the A10G convnext_tiny gained 2 to 5 %; on this card `auto` and `QUEUES=1` are the same within the spread. The log does not print how many queues were asked for, and the check of that did not report.
- **Two small losses**, resnet18 inference +1.7 % and spmv_chain +2 %, in both new series; the ranges overlap. The runs with `QUEUES=1`, with `UNBACK=0` and with both, which would say where they come from, were queued and never read.
- The library rows and resnet18 inference have native's bytes in every kept run; the training rows only time. mini-B and mini-h2048 pass the tie-aware check in 18 of 18 new runs each (old: the same, with one tie on mini-B).
- mini-h2048 has a run at 33 to 35 ms a token now and then, on both trees.
- **GPT training: 2 of 18 new runs differ from native in the last bits** (weights by 1.4e-06 at most, losses equal), 0 of 9 old ones. In the earlier proof 7c6f8765b had 1 of 24 and native 1 of 12, so it need not be new. Nine to 24 runs cannot tell whether it is more frequent.
  24 more runs of each tree were queued and never read.

**Still to run on an sm_100+ card**, in this order: `final120c.sh` (which default costs the 2 %), `gptbits.sh`, `qsee.py` (the queue count), and the last step of `final120b.sh` (`CUTGUARD=1`: images made wrong on purpose, then series with the guard on and off). `CUTGUARD` as a default
therefore still has no result with this head; it should stay off.

## Not tested, on either head

Several devices, CuPy, exact mode beyond the 140 files, a server such as Ollama, the A10G with this head, and merge sort with a simulated T4 or H100 on this card.

## Files

`docs/headproof-120-r37-data/`: `output.md` (all of parts 1 and 2), `rows.tsv`, `cold.jsonl`, `cold-verify.tsv`, `long.jsonl`, `long.md`, `first.jsonl`, `first-verify.tsv`, `gcn-a10g.tsv`. Scripts: `scripts/r37-spmv/head120a.sh`, `head120b.sh`,
`head120c.sh`, `sumseries.py`. For 79220eba4: `output-79220eba4.md`, and the scripts in `scripts-79220eba4/`, which go beside the others in `~/r28/s`.
