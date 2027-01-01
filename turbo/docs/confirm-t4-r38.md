# The too-large-model fixes on a Tesla T4 (round 38 part W)

Question: do patch 0217 (`VGPU_HOST_GPU_BIGROUTE`, part A, measured on an A10G) and the pair 0217 + 0218 (`VGPU_HOST_GPU_SPLIT`, part B) + 0227 (notices, part J) hold on the card where round 37 found the default at its worst?

**Answer.**

- **0217 repairs the default for PyTorch.** The mini model h8192x6 (32.7 GiB on a 15 GiB card) makes 2.36 to 2.50 tokens a second in each of nine runs. Round 37's default gave 0.022 in its first two runs and 1.38 to 2.13 after them; the base's first run repeated here gives 0.022 again.
- **0217 does nothing for Ollama's qwen3.5:35b-a3b:** 0.137, the same as with no card.
- **The split does:** 18.6 to 19.8 tokens a second at 100 new tokens on that model, part B's figures again, now on the paired build.
- **The split is the slower of the two on the dense PyTorch model:** decode 1.56 against 2.385 (34 % less), prefill 8.21 against 5.78 (42 % more). It should not be switched on for every model that does not fit.
- **Models that fit lose nothing** with either build.
- **Outputs of h8192x6 are not settled.** The tie check says BAD for every variant against no card, as in round 37, and BAD for the split against 0217.

## 1. Method

- Rig: AWS g4dn.4xlarge, Tesla T4 (15,360 MiB, driver 620.70.10), 16 vCPUs, 62 GiB RAM, CUDA 13.0, Ollama 0.40.21, PyTorch 2.14.1+cu130. 2026-12-28.
- **Every Turbo row simulates `nvidia/t4` with `--vram-mb 98304`.** Requests, settings and run scripts are those of `docs/smallcard-t4-r37.md`, whose rows (build 79220eba4) are the reference.
- Builds, each in its own folder: `base` 53f9e0177; `big` = r38-bigroute ed68fc323 (0217 on by default); `pair` = r38-bigroute-with-split fa981a74b (9ed4af58d differs only in three measuring scripts).
  In `pair` 0217 and the notices are on by default, the split is off unless `VGPU_HOST_GPU_SPLIT=1` (`pairsplit` in the data).
- **Every variant had its own fresh `VGPU_HOST_GPU_HISTORY` folder** and, for the mini models, its own route folder. A first series of three `big` runs shared one history folder with `base` (2.53, 2.36, 2.38). It was stopped and is in no table.
- One process at a time. Medians with [min, max]. 2 warm and 5 kept runs with the order rotated, except: h8192x6, whose runs are shown from the first on and whose variants ran one after the other; and `base`, one run a model.

## 2. mini h8192x6 (does not fit), 32 prompt tokens, 16 new

| build and setting | runs | decode tok/s | prefill tok/s | whole run s | card in use, most, MiB | host RAM in use, most, MiB | launches card / simulator / refused as too large |
|---|---|---|---|---|---|---|---|
| 0217 (`big`), nothing set | 9 | 2.385 [2.36, 2.50] | 5.78 [5.52, 5.81] | 190.1 | 14,667 | 36,640 | 12 / 32,978 or 32,992 / 0 |
| pair, nothing set | 5 | 2.376 [2.34, 2.51] | 5.76 [5.36, 5.80] | 191.6 | 14,667 | 36,764 | 12 / 32,978 or 32,992 / 0 |
| pair, `SPLIT=1` | 9 | 1.56 [1.55, 1.61] | 8.21 [6.41, 8.22] | 198.7 | 14,757 | 56,162 | 33,004 / 0 / 0 |
| base, no card | 1 | 1.35 | 4.16 | 192.8 | 0 | 35,998 | - |
| base, `ROUTE=0` | 1 | 2.09 | 3.73 | 187.8 | 14,667 | 36,470 | 0 / 32,990 / 0 |
| base, default, first run | 1 | 0.022 | 0.69 | 956.1 | 14,669 | 35,941 | 12 / 32,985 / 32,985 |
| round 37: no card / `ROUTE=0` | 5 | 1.34 / 2.15 | 4.17 / 3.79 | 191.7 / 187.0 | | | |

In order, decode (prefill):

- 0217: 2.37 (5.52), 2.39 (5.77), 2.50 (5.79), 2.38 (5.78), 2.36 (5.81), 2.40 (5.80), 2.50 (5.78), 2.39 (5.81), 2.50 (5.78)
- pair, nothing set: 2.38 (5.36), 2.34 (5.80), 2.50 (5.76), 2.35 (5.73), 2.51 (5.76)
- pair, `SPLIT=1`: 1.61 (6.41), 1.56 (8.22), 1.56 (8.16), 1.57 (8.22), 1.57 (8.20), 1.55 (7.95), 1.56 (8.21), 1.56 (8.21), 1.56 (8.21)

- **First run:** usable in all three. **Dips:** none in 23 runs. **Settles:** from the first run (prefill from the second).
- **Router:** all 14 runs without the split print `host_gpu_route2: on=3 plan=cold policy=default record=0 runs=0 ... saves=0`, and no `host_gpu_route2_record:` line. The router stores no plan for this program, so every run is planned as a first one.
  0217 is designed so. The torch-first rule still starts on the card and is ended at the overflow: `host_gpu_torchfirst: acted=1 back=1`, 14.1 GiB copied back once in 4.1 s.
- **Two levels in 0217's decode** go with the number of cuBLAS products on the card: 1,867 to 1,908 products give 2.36 to 2.40, 2,054 to 2,073 give 2.50.
- The split keeps 18.9 GiB in host memory and takes host RAM in use to 55 of 62 GiB.

## 3. qwen3.5:35b-a3b under Ollama (does not fit)

A fresh server a run, a 66-token prompt, 8 new tokens, context 4,096, 2 warm + 5 kept, `MEMO=0` and `ROUTE_DIR=off` as in round 37:

| build and setting | runs | decode tok/s | prefill tok/s | whole run s | card in use, most, MiB | launches card / simulator |
|---|---|---|---|---|---|---|
| 0217, nothing else set | 5 | 0.137 [0.137, 0.137] | 0.53 [0.53, 0.53] | 220.9 | 105 | 0 / 16,393 |
| pair, `SPLIT=1` | 5 | 13.63 [13.49, 13.68] | 39.29 [39.26, 39.30] | 22.6 | 14,337 | 16,393 / 0 |
| base default | 1 | 0.129 | 0.50 | 309.5 | 283 | 0 / 16,393 |
| pair, nothing set | 1 | 0.134 | 0.52 | 292.0 | 105 | 0 / 16,393 |
| round 37: default and no card | 5 | 0.137 | 0.53 | 222.0 and 220.0 | 283 and 0 | |

- Why 0217 does not help: it lets library products use the card. This model makes 39 cuBLAS products in a run, and all were kept on the host by rule. Its own kernels stay in the simulator.
- 8 tokens are too few to show the split's rate. Part B's request (three prompts, 100 new tokens each; three runs, all shown, one route folder kept):

| run | decode tok/s, prompt a / b / 512 tokens | prefill tok/s |
|---|---|---|
| first | 11.96 / 19.92 / 19.79 | 6.8 / 74.5 / 61.9 |
| second | 18.57 / 19.81 / 19.67 | 42.0 / 74.5 / 199.5 |
| third | 18.62 / 19.83 / 19.69 | 42.3 / 74.5 / 199.3 |
| part B, its own build | 18.7 / 19.9 / 19.8 | 42 / 75 / 203 |

- The first split run on empty folders is slower: 2.23 decode and 6.85 prefill on the short request, with 27 launches in the simulator.

## 4. Models that fit

| model | build | runs | decode tok/s | prefill tok/s | round 37, base default |
|---|---|---|---|---|---|
| llama3.1:8b | 0217 | 5 | 40.97 [40.75, 41.05] | 1026.77 [1012.05, 1031.70] | 40.85 / 1029.84 |
| llama3.1:8b | pair, nothing set | 5 | 40.87 [40.83, 41.05] | 1029.50 [1025.18, 1034.11] | |
| qwen3.5:4b | 0217 | 5 | 50.94 [50.12, 51.01] | 963.39 [958.17, 967.33] | 51.13 / 965.05 |
| qwen3.5:4b | pair, nothing set | 5 | 51.01 [50.13, 51.24] | 965.92 [961.80, 967.65] | |
| mini h8192 | 0217 | 5 | 25.95 [25.88, 26.20] | 48.67 [47.37, 49.47] | 26.20 / 49.27 |
| mini h8192 | pair, nothing set | 5 | 26.11 [4.92, 26.21] | 49.00 [8.73, 49.31] | |

- The base build was run once a model, always on empty folders, so its figures belong beside the first warm run of the other two and not in this table: llama3.1:8b 40.93 / 374, qwen3.5:4b 50.96 / 970, mini h8192 21.7 / 34.6 (`data/rows.md`).
- **Context.** Timed Ollama requests use 2,048 tokens. The untimed first load takes Ollama's default for 96 GB: 131,072 tokens for llama3.1:8b, 262,144 for qwen3.5:4b. For llama3.1:8b that load does not fit the T4 and takes 113 to 115 s of a 131 s run, as in round 37.
- **The slow pair run (4.92 / 8.73) is the router's CPU trial**, not the pair: `plan=trial policy=cpu ref=card`, ended after 2,896 launches. It comes third in every series. 0217's third run had it too (ended after 13 launches), and round 37's base run
  (prefill 5.46, the "cause not looked into" there). Its length varies from run to run. Part U works on it.

## 5. Output

- **Models that fit:** the text or tokens of round 37's native runs in 7 of 7 runs (warm ones included) of each build, for all three models. The base run of each too.
- **qwen3.5:35b-a3b, 8 new tokens:** round 37's text in 7 of 7 runs of 0217 and of the split, and in the one run each of the base and of the pair with nothing set. Eight tokens is a weak check.
- **The split at 100 new tokens:** the first run's text differs from the second's and third's on all three prompts (from characters 152, 20 and 113 on). The second and third are equal. There is no reference for this model on a T4.
- **mini h8192x6, `tieverify.py --mant 7`, one run a variant** (`scripts/r34-keepfix/mini_ergo_margin.py`):

| run | against | verdict | leaves at step | reference's own gap there, units in the last place | most apart before it |
|---|---|---|---|---|---|
| 0217 | no card | BAD | 3 | 5 | 3 |
| pair, nothing set | no card | BAD | 3 | 5 | 3 |
| pair, `SPLIT=1` | no card | BAD | 3 | 5 | 3 |
| pair, nothing set | 0217 | ok | none | - | 3 |
| pair, `SPLIT=1` | 0217 | BAD | 13 | 2 | 12 |

  The script allows 4 units of gap and 8 before the divergence. The first three leave at the step and with the token (934 for 1704) of round 37's `ROUTE=0`. The 12 units of the last row are at step 9 (top logit 6.6875 against 6.34375).
  No native run of this model exists on a T4, so this does not say which run is nearer to right.
- **Repeats of h8192x6 differ:** two token lists in the nine 0217 runs (4 and 5 runs), the same two in the pair's five and in the split's nine (its first run has one, the other eight the other). They part at the 14th token.

## 6. The notices (pair only)

| run | line |
|---|---|
| h8192x6, nothing set, 6 of 6 runs | "this program's GPU memory (19.9 GiB so far) does not fit the host GPU (14.6 GiB, 0.4 GiB of it free), so some or all of its work runs on the CPU, slower" (0.3 GiB in four of them) |
| h8192x6, `SPLIT=1`, 10 of 10 runs | none |
| qwen3.5:35b-a3b, `SPLIT=1`, 10 of 10 runs | none |
| qwen3.5:35b-a3b, nothing set, 1 run | the same line with 19.7 GiB and 14.2 GiB free |
| llama3.1:8b, nothing set, 7 of 7 runs | the same line with 21.3 GiB and 14.2 GiB free, during the first load at 131,072 tokens |
| mini h8192, the CPU trial | "this run is on the CPU, to compare it with the host GPU; later runs take the faster of the two; ..." |

- With the split on, the code prints the line only when the split gives up. So a user is not told that more than half of h8192x6 is read over PCIe.
- "so far" is the memory at the moment of the overflow. The program goes on to 32.7 GiB.
- For llama3.1:8b the line is right for the first load only. The server then answers at full speed on the card, and nothing takes the line back.
- `big` alone prints no notice (its switch is not a default there).

## 7. Not run

- The base default on h8192x6 beyond its first run, which collapsed as in round 37 (0.022).
- Unit tests, stand-in suites and the exactness proof of the pair: not part of this job.
- The pair with nothing set on qwen3.5:35b-a3b as a kept series (one run only); the split on models that fit; another prompt length or more new tokens for h8192x6.

## 8. Files

`docs/confirm-t4-r38-data/`: `rows.md` (medians), `series.tsv` (a line a run, warm rounds negative; counters, router plan, notice). `scripts/r38-confirm-t4/`: `build.sh`, `one.py` (a run; part B's script with a history folder a variant), `rows.sh` (the queue), `table.py`.
