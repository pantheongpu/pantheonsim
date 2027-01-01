# Turbo after the rounds 22-24 fold: simple, turbo on main, turbo on the fold (round 25, part A)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Measurement only, no patch. **main** = enterprise `main` at `4598a7f6` (before rounds 22-24). **fold** = `1ce482ed`: PR #25, patches
0047-0054 on top of main. PR #25 has since been merged to `main` as `92e05315`, so the fold is the current main. Simple mode is the fold's
build (and main's, for the bit comparison) run with `VGPU_ENTERPRISE_MODE=simple`. Drivers: `scripts/r25/` (`build.sh`, `q4.sh`, `oll.sh`,
`ergo.sh`, `table.py`). Raw data: `docs/turbo-r25-data/`. Every table that `table.py` makes, with every cell: `turbo-r25-data/tables.md`.

## Rigs and method

- **Qwen4 + Ollama rig**: AWS r7i.4xlarge `i-0xxxxxxxxxxxxxxxx` (us-east-2), Xeon Platinum 8488C, 16 vCPU, 123 GiB, no GPU.
- **Ergo rig**: AWS r7i.4xlarge `i-0xxxxxxxxxxxxxxxx` (us-west-1), same CPU.
- Each rig had one Release build of each tree, made with `scripts/r25/build.sh` (`scripts/r24/build.sh` with `~/r25` paths, `-DVGPU_LTO=OFF`).
  The Qwen4 rig also built the wrapper and `sign-license` (test licence).
- Everything ran on the same rig as its comparison, one process after another, nothing else running, with an A/A control in every timed A/B.
  The shared CPU fleet drifts between days and rigs, so compare only within one table.
- **Qwen4-35B-A3B-FP8** (`nvidia/h100`, turbo, 16 threads, pinned to vCPUs 0-15):
  - `generate()`: `turbo/docs/real-models.md`'s method (`scripts/r16/qwen_ab.py`), 34 prompt tokens, a 2-token warm-up, then 8 tokens, Hub kernels
    off. 5 rounds of main-a, fold, main-b with the order rotating; main-b is the A/A control.
  - q4prof: `scripts/q4fp8/ab.sh`, Hub kernels on, 4 decode steps, 5 rounds, same rotation.
- **Ollama** v0.21.0 (`cuda_v13`, `nvidia/a10g`): `scripts/r15/ptx_ollama_ab.py`, with `turbo/docs/ergo-flash.md`'s settings (server pinned to
  vCPUs 0-7, `VGPU_THREADS=8`, one-token warm-up, a prefill request, then 16 decode tokens). 5 runs of each variant in rotation: simple-main,
  simple-fold, turbo-main, turbo-fold, and turbo-fold-control (the A/A control). smollm2:135m runs with `GGML_CUDA_DISABLE_FUSION=1`.
- **Ergo**: `Amazon-FMR/Ergo` 6c3135eb, shards 1-9 and `config.json`. The sha256 of all ten files matches round 16/18's records
  (`turbo-r25-data/ergo/ergo_sha256_check.txt`).
  - Programs: `ergo_real`, `ergo_ends`, `ergo_prof` from the fold's `scripts/`, built for sm_100a against main's headers. Profile
    `nvidia/b200`, turbo.
  - 8 threads on vCPUs 0-7, 16 threads on 0-15. A = main, B = fold, AA = main again.
  - Decode and ends: 5 pairs. Prefill: 512 tokens, 5 rounds. Kernel splits: `kprof=1`, 3 rounds of A and B.
  - Steps as `scripts/r24/ab54.sh`: `scripts/r25/ergo.sh`.

Cells below are the median of the runs, with the range in brackets.

## Summary: simple / turbo main / turbo fold

| workload | simple (fold) | turbo, main | **turbo, fold** | fold / main (turbo) | A/A control |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 `generate()` decode, tok/s | 0.0463 (1 run) | 0.2948 [0.2915-0.3035] | **1.0436** [1.0200-1.0658] | **3.54x** | main-b 0.2939 (0.997) |
| Qwen4 `generate()` prefill, s (34 tokens) | 344.6 (1 run) | 6.201 | **4.847** | 0.78 | main-b 6.148 |
| Qwen4 `generate()` load, s | 88.1 (1 run) | 133.6 | **87.6** | 0.66 | main-b 133.1 |
| Qwen4 q4prof decode, tok/s | 0.0947 (1 run, 2 steps) | 1.0776 [1.0150-1.1065] | **1.5337** [1.5175-1.5817] | **1.42x** | main-b 1.0917 (1.013) |
| Qwen4 q4prof prefill, s | 78.3 (1 run) | 5.20 | **3.94** | 0.76 | main-b 5.11 |
| Qwen4 q4prof load, s | 90.2 (1 run) | 137.3 | **92.3** | 0.67 | main-b 138.3 |
| Ollama granite3.1-moe:1b prefill, tok/s | 7.82 | 61.51 | **72.04** | **1.17x** | fold-control 72.34 |
| Ollama granite3.1-moe:1b decode, tok/s | 0.318 | 5.943 | **6.018** | 1.01x (within control) | fold-control 5.975 |
| Ollama smollm2:latest prefill, tok/s | 4.24 | 38.54 | **47.25** | **1.23x** | fold-control 47.16 |
| Ollama smollm2:latest decode, tok/s | 0.111 | 4.183 | **4.789** | **1.14x** | fold-control 4.731 |
| Ollama smollm2:135m prefill, tok/s | 32.30 | 90.07 | **126.86** | **1.41x** | fold-control 126.70 |
| Ollama smollm2:135m decode, tok/s | 0.494 | 0.619 | **0.624** | 1.01x (within control) | fold-control 0.628 |
| Ergo decode, 4-layer group, 16 thr, ctx 512, s | 5.055 | 0.0755 | **0.0594** | **0.79** (1.27x) | AA 0.0772 (1.023) |
| Ergo decode, 16 thr, ctx 32768, s | 10.87 | 0.1011 | **0.0680** | **0.67** (1.49x) | AA 0.1044 (1.033) |
| Ergo decode, 8 thr, ctx 512, s | 5.98 | 0.0774 | **0.0632** | 0.82 | AA 0.0751 (0.970) |
| Ergo decode, 8 thr, ctx 32768, s | 11.68 | 0.1015 | **0.0702** | 0.69 | AA 0.1029 (1.014) |
| Ergo prefill, 512-token chunk, 16 thr, ctx 512, s | 1015.8 (1 run) | 15.07 | **8.07** | **0.54** (1.87x) | AA 15.04 (0.998) |
| Ergo prefill, 16 thr, ctx 32768, s | not run | 18.56 | **11.54** | **0.62** (1.61x) | AA 18.63 (1.004) |
| Ergo prefill, 8 thr, ctx 512, s | not run | 14.83 | **7.75** | 0.52 | AA 14.81 (0.998) |
| Ergo prefill, 8 thr, ctx 32768, s | not run | 19.04 | **11.84** | 0.62 | AA 19.14 (1.005) |
| Ergo ends (embedding, layer 0, head), 16 thr, ctx 512, s | not run | 0.0759 | **0.0646** | 0.85 | AA 0.0783 |
| **Ergo whole decode token, 16 thr, ctx 512 (ESTIMATE)** | - | 1.265 s = 0.790 tok/s | **0.997 s = 1.003 tok/s** | 0.79 | - |
| **Ergo whole decode token, 16 thr, ctx 32768 (ESTIMATE)** | - | 1.682 s = 0.594 tok/s | **1.126 s = 0.888 tok/s** | 0.67 | - |
| **Ergo whole-model prefill, 16 thr, ctx 512 (ESTIMATE)** | - | 237 s/chunk = 2.16 tok/s | **127 s/chunk = 4.03 tok/s** | 0.54 | - |

Notes on the table:

- **Simple column.** Ollama simple is the 5-run median. Ergo simple decode is 3 pairs. Qwen4 simple and Ergo simple prefill are single runs.
- **Simple main vs simple fold.**
  - Ollama: simple-main gave 7.10 / 0.285 (granite), 4.10 / 0.112 (smollm2:latest) and 30.40 / 0.496 (135m).
  - Ergo decode: simple-main is within 1% of simple-fold.
  - Qwen4: simple-main gave 0.0452 tok/s (`generate()`) and 0.0942 (q4prof), the same within the run-to-run spread.
- **Whole-model estimates** are composed, not measured.
  - Decode token = the ends + 47 local + 16 global MoE layers, at layers 4-7's per-layer medians, as in `turbo/docs/ergo-profile-r23.md`.
  - Prefill = 63/4 x the 4-layer group, without the ends' prefill. 8-thread and ctx-32768 rows: `tables.md`.

## Bits

**Turbo, fold vs main: the same output in every workload.**

| workload | main turbo | fold turbo | runs |
| --- | --- | --- | --- |
| Qwen4 `generate()` | ids_sha 01d6575edd1e50e8, last_scores_sha 6ba3cddbe9b8a1b4 | the same | all 14 completed runs of both builds; the same values as rounds 21-22 |
| Qwen4 q4prof | logits sha prefill 1865a0adcdb676c6, last 5dbf8266402c7786 | the same | all 15 runs |
| Ollama (1 thread, prefill + 4 tokens, `ptxjit_same_bits.py`) | logprobs 51343e7b1d31d458 / 2735ef369f08ee77 / 6d53a5045c4e3568 | the same text and log-probabilities | granite / smollm2:latest / 135m |
| Ollama A/B (8 threads, 16 tokens) | one text per model | the same text as main | turbo, all 45 runs |
| Ergo decode | 0d80478fcfee5913 (512), 6a4107afdb257c3f (32768) | the same | all 60 runs; the same as rounds 16-24 |
| Ergo prefill | 482cbe19db1d8f88 (512), f01e46c0b1101a3d (32768) | the same | all 60 runs |
| Ergo ends | 057aaec9ddd24e04 (512), fea07f1ffc7803f6 (32768) | the same | all 60 runs |

**Every launch checked on the fold (turbo):**

- **Qwen4 `generate()`** (`proof-fold.log`): `CHECK=all` / `VERIFY=all` on every checked host path of the fold.
  - FP8 batched (0047): 832 launches checked the same, 0 different, 0 refused.
  - FP8 grouped (0046): 352 checked the same.
  - torch.cat (0053) and turbo_copy (0048): every taken launch verified (mul 7,218, castcopy 5,130, copy 1,650, index 180, cat 2,098 between turbo_cat and turbo_copy), no
    difference.
  - PTX hybrid (0051): it translated none of this model's Triton kernels (0 inline), so it ran nothing to check.
  - Same hashes as above.
- **Ollama** (1 thread): `VGPU_TURBO_PTX_KERNELS=check`, flash `CHECK=all`, PTX hybrid `CHECK=all` on all blocks. 3,690 (granite), 3,075
  (smollm2:latest) and 2,298 (135m) launches `check-same`, no `CHECK-DIFFERENT`, the same log-probabilities as main turbo.
- **Ergo** (16 threads, every trace, `check=1`):
  - CHECK ok in prefill and decode at both contexts (worst 0.5 of the bound, routing 4/4).
  - Counts: MXFP4 GEMM `direct=7274 checked=14 mismatched=0`, MXFP4 GEMV `direct=254 checked=2 mismatched=0`, small kernels `mismatched=0`.
  - 18 `[gattn-view] ... computed` lines; `turbo_gemm16` 64 products in place.

**Simple keeps its bits: main and fold are identical.**

- Ollama, the three models: the same text, log-probabilities and per-launch counters (4,776 / 3,618 / 4,257 launches; counters sha
  1a8f31fe38fba6ab / 6fa5c81cb2259b5c / a8c3d1589f270364).
- Qwen4 `generate()`: ids_sha 22e72db5f3b12c7a and last_scores_sha a1e6be015e130b1e, both builds.
- Qwen4 q4prof: logits sha f751d2ed3f063172 / 88732d2c8de57300, both builds.
- Ergo decode: 97e5968054f6bd49 / 95dea32532a6167e (round 16's simple hashes), 12 runs per build.
- Ergo simple prefill: one fold run only (hash c98e8a4ad15e84f1); main was not run, so simple prefill has no main-vs-fold comparison.

## What is next: fresh profiles of the fold

### Qwen4 `generate()` decode, fold

`scripts/q4fp8b/gen_prof_decode.py`, 7 decode steps, synchronous launches, turbo, 16 threads. Window 7.61 s, 0.95-0.98 s a step. The CUDA
activities came back empty again, so the split is by op (`turbo-r25-data/q4/genprof-fold.ops.txt`, `.shapes.txt`). Self CPU, 6.23 s total:

| op | share | per call | calls | the largest shapes |
| --- | ---: | ---: | ---: | --- |
| `aten::mul` | **21.1%** | 0.16 ms | 8211 | `[1,32,128,128] x [1,32,128,1]` 531 ms (1.26 ms a call), `x [1,32,1,1]` 307 ms, `[1,32,128,1] x [1,32,1,128]` 234 ms: the linear-attention state updates (Hub kernels off), 1.07 s of the 1.31 s |
| `aten::mm` | **15.8%** | 0.22 ms | 4515 | GEMVs: router `[1,2048]x[2048,8192]` and `[1,256]x[256,8192]`, the head `[1,2048]x[2048,248320]` (12 ms a call) |
| `aten::sum` | 10.0% | 0.42 ms | 1477 | |
| `w8a8_block_dynamic_fp8_matmul_batched` (0047) | 8.7% | 0.98 ms | 560 | was 1.48 ms a call in round 22 |
| `aten::any` | 8.7% | **19.3 ms** | 28 | 4 a token |
| `aten::add` | 4.1% | 0.06 ms | 4270 | |
| `aten::copy_` | 3.6% | 0.03 ms | 7958 | was 10.1% in round 22 (0048) |
| `aten::silu` | 3.3% | 0.15 ms | 1344 | |
| `aten::_conv_depthwise2d` | 2.7% | 0.79 ms | 217 | |
| `aten::cat` | 2.5% | 0.14 ms | 1127 | was 3.7% (0053) |
| `aten::mean`, `topk`, `sigmoid` | 2.5%, 2.3%, 2.1% | | | |

Next, by size:

1. The broadcast `mul` on the `[1,32,128,128]` linear-attention state, about 1.07 s of 6.2. Part B (r25-qgen) works on it.
2. The small-`mm` GEMVs.
3. `aten::sum` and `aten::any` (19 ms a call).

The FP8 expert kernel is now under 9%.

### Ergo, fold: kernel split (kprof=1, 3 rounds; share of the fold's group)

Every row and the main column: `tables.md`.

| | 16 thr, ctx 512 | 16 thr, ctx 32768 | 8 thr, ctx 512 | 8 thr, ctx 32768 |
| --- | ---: | ---: | ---: | ---: |
| **Prefill group, s** | 8.105 | 11.60 | 7.689 | 11.76 |
| MXFP4 prefill GEMM, up + down | **57.5%** (4.66 s) | 40.5% | 55.6% | 36.3% |
| bf16 GEMMs n = 512 (wqkv, wo, shared up/down) | **25.8%** (2.09 s) | 17.8% | 27.5% | 17.9% |
| global attention (0026/0052) | 1.3% | **29.9%** (3.47 s, main 3.47 s) | 1.4% | **34.3%** (4.04 s, main 3.90 s) |
| local attention | 4.2% | 3.6% | 4.2% | 4.0% |
| expert rms + relu^2 + gate rms | 7.0% | 4.9% | 6.9% | 4.6% |
| **Decode group, s** | 0.0623 | 0.0675 | 0.0633 | 0.0701 |
| bf16 GEMVs (wqkv, wo, shared up/down, router) | **46.7%** | 40.7% | 48.9% | 43.6% |
| MXFP4 GEMV, up + down | **39.1%** | 34.4% | 35.6% | 30.9% |
| global attention | 2.2% | **14.5%** (9.8 ms, main 31.4 ms) | 2.9% | 13.8% |
| local attention | 7.3% | 6.5% | 8.4% | 7.1% |

What this says:

- **Prefill.** The MXFP4 GEMM is still the largest share, although 0054 halved it (B/A 0.47-0.50). Global attention at 32768 is now
  30-34% of a prefill group, unchanged from main. It is slower at 8 threads than at 16 (4.04 against 3.47 s) and scales only about 5x
  with threads: part C's (a).
  - At context 512 the prefill group is faster at 8 threads (7.69 s) than at 16 (8.11 s): the MXFP4 GEMM 4.27 against 4.66 s, the bf16
    GEMMs about the same.
- **Decode** is the weight streams: the bf16 GEMVs (47%) and the MXFP4 GEMV (39%) at 16 threads, context 512. Global attention at 32768
  went from 31 to 10 ms a group (0052).
- The fold's 16-thread token estimate is 1.00 s at context 512. Round 23's read-bandwidth floor for a whole token was 0.63 s at 16
  threads, so what is left is mostly in the GEMV streams.

## Not tested, and caveats

- **One main-a `generate()` run failed** (`turbo-r25-data/q4/main-a-pair0.log`): the first run after the proof. During weight loading the
  simulated device reported 1.9 MB free of 85 GB, PyTorch logged OOM warnings, then hit an NVML undefined-symbol assert
  (`nvmlDeviceGetComputeRunningProcesses`, which main's `libnvidia-ml` shim does not export). It looks like round 22's unexplained
  failed first proof attempt. Not investigated. main-a has 4 runs; the A/A control (main-b) has 5.
- **The Ollama A/A control is fold-vs-fold.** Turbo-main was run once per round, without a second main variant.
- **Simple mode was not run** for Ergo prefill at 32768, at 8 threads, or on main; nor for the Ergo ends. The Qwen4 simple figures are
  single runs. Simple granite at 8 threads gives 2 to 4 different texts per variant: the known `topk_moe` thread dependence, unchanged
  here. At 1 thread main and fold are identical.
- **The proofs check what the fold's host paths check.**
  - Qwen4 every-launch check: FP8 grouped and batched, cat, copy and the PTX hybrid (which took nothing on Qwen4).
  - Ollama: 0031/0039/0049/0051 at 1 thread.
  - Ergo: the first-launch checks and the stage `CHECK`. An every-launch run of the Ergo MXFP4/bf16 paths was not made.
- **Ollama turbo speeds differ from `turbo/docs/ergo-flash.md`**: there, main's granite prefill was 48.9 tok/s on a c7i.2xlarge; here it is 61.5
  on an r7i.4xlarge's vCPUs 0-7. Only the ratios within this table count.
- The Ergo 1-thread rows were not measured this round (8 and 16 were asked for).
- No card, no other GPU profiles: h100 for Qwen4, a10g for Ollama, b200 for Ergo. AVX-512 hosts only.
- Whole-token and whole-model Ergo figures are estimates (above), composed from 8 of 64 layers.
- The Qwen4 decode profile's CUDA kernel records were empty (as in round 22): an op split only.

## Reproduce

```
# each rig: ~/r25/main = git archive 4598a7f6, ~/r25/fold = git archive 1ce482ed (with scripts/r25 copied in)
bash scripts/r25/build.sh main; bash scripts/r25/build.sh fold          # WRAP=0 on the Ergo rig (no wrapper needed)
# Qwen4 + Ollama rig (Qwen/Qwen4-35B-A3B-FP8 in ~/q4/qwen-fp8, OLLAMA_MODELS=~/env/ollama-models, license by sign-license)
bash scripts/r25/q4.sh proof gen; bash scripts/r25/oll.sh proof; bash scripts/r25/q4.sh q4prof genprof; bash scripts/r25/oll.sh ab; bash scripts/r25/q4.sh simple
# Ergo rig (scripts/r18/dl.sh 1..9 into ~/r25/ergo)
bash scripts/r25/ergo.sh s1 sha prep; bash scripts/r25/ergo.sh s2 bins proof decode prefill ends kdecode kprefill simple sprefill
python3 -I scripts/r25/table.py <dir with q4/ oll/ ergo/>               # turbo-r25-data/tables.md
```
