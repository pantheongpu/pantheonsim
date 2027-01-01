# A bound on what turbo keeps per convolution and library shape

Round 36 wave 7, part B7, patch 0190. A10G (driver 620.70.10), PyTorch 2.14.1+cu130, simulated profile `nvidia/a10g`. No new on/off switch: the bound changes no result.

- **Before**, with `VGPU_HOST_GPU_CONVPLAN=1`, every cuDNN graph a program described stayed for the whole run: about 0.5 MiB of host memory each. After 4,096 graphs new shapes
  went back to cuDNN's older call without saying so, and with it went native's bytes: 773 of 2,802 deterministic results matched.
- **Now** a graph goes when the program lets go of it, and the 4,096 used last stay ready. All 2,802 results are native's bytes. Host memory grows by 600 MiB over 2,400 shapes
  (native 507, before 2,618).
- **Speed.** No change in convnext_tiny, resnet18 and resnet50 training or resnet50 inference (section 4). A new shape is quicker: 14.5 ms against 31.9.
- **The cost.** A shape that was evicted takes 0.6 to 0.75 ms a graph to make again. In the test below the first return to old shapes takes 12.9 ms a step, against 4.7 before.
- **`CONVPLAN` is now in the default list** (section 10); without this patch it should not be.
- **Not fixed here:** card memory that the program frees never goes back to the card, with or without CONVPLAN (section 6).

## 1. What was kept, and what owns it now

| what | before | now |
|---|---|---|
| a graph with its plans and engine configurations (CONVPLAN) | all, up to 4,096 graphs; then new shapes were refused | freed with the program's last descriptor that names it; at most `VGPU_HOST_GPU_PLAN_KEEP` ready |
| a graph the program still holds, but has not used for long | ready | cold: only its description and the chosen engine; made again on use |
| heuristics results | kept | freed once a plan is made |
| shapes of the older call, batch norm, pooling, RNN, CTC, cuFFT (LIBS2) | all dropped at 4,096 | the least recently used one goes |
| cuFFT work areas on the card | no limit in bytes | 512 MiB, least recently used first |

**The program's descriptors decide.** Destroying a plan, an engine configuration or a graph in the program drops turbo's part of it. The driver work is done later, in batches
of 64, after the card has finished, so a plan in use is never freed.

**Making a graph again** starts from the exact description the program gave, asks the card for its engines, and takes the one with the same engine index, notes and knobs as the program
chose. If the card does not offer it, the call falls back as before and `rebuild_failed` counts it. That never happened in these runs.

**The cap** is `VGPU_HOST_GPU_PLAN_KEEP`, default 4,096, from 16 to 1,048,576. It changes speed and memory only. With it at 64, and 4,400 graphs made again, all 1,002 results are still native's bytes.

`host_gpu_convplan:` prints `held_graphs`, `warm_graphs`, `live_plans`, `dropped`, `evicted`, `rebuilt`, `rebuild_failed` and `rebuild_s` at exit; `host_gpu_plancache:` does it for LIBS2.

## 2. Host memory over many shapes

A small network (ordinary, strided, pointwise and depthwise convolutions), trained on 2,400 different batch and image sizes; then the first 200 again, twice (`shapes.py`). One run
a cell. The card's memory less PyTorch's own pool stays flat in every row (native 309 MiB, turbo 380 to 450).

| benchmark off | host MiB at 0 / 1,000 / 2,400 shapes | growth | ms a step: new shape / first return / second return |
|---|---|---|---|
| native | 1,635 / 1,905 / 2,152 | 517 | 8.0 / 4.7 / 1.1 |
| CONVPLAN unset, before | 2,028 / 2,620 / 2,791 | 763 | 34.0 / 32.8 / 1.9 |
| CONVPLAN unset, now | 2,030 / 2,311 / 2,482 | 452 | 34.0 / 32.9 / 1.9 |
| CONVPLAN=1, before | 1,859 / 4,310 / 4,460 | 2,601 | 31.9 / 4.7 / 1.6 |
| CONVPLAN=1, now | 1,861 / 2,322 / 2,531 | 670 | 14.5 / 12.9 / 1.6 |

"Before" the growth stops near 1,000 shapes only because new shapes were refused from there on. The same with deterministic algorithms (`growth-det.md`), every result hashed:

| deterministic | growth, MiB | results with native's bytes, of 2,802 |
|---|---|---|
| native again | 507 | 2,802 |
| CONVPLAN unset, before and now | 713 and 372 | 0 and 0 |
| CONVPLAN=1, before | 2,618 | **773** |
| CONVPLAN=1, now | 601 | **2,802** |

**The cap chosen** (CONVPLAN=1, benchmark off, `growth-cap.md`): host memory at 2,400 shapes is 2,350 MiB at 256, 2,379 at 1,024, 2,531 at 4,096 and 3,597 without a cap. At 1,024 and
below the second return is slow too (8.0 to 8.2 ms). 4,096 costs about 180 MiB more and avoids that for a program with up to about 340 shapes of this network (12 graphs a shape).

**Benchmark on**, 600 shapes (`growth-bench.md`; the program makes and times about 16 plans a convolution):

| benchmark on | host MiB at 0 / 200 / 600 shapes | ms a step: new shape / first return / second return |
|---|---|---|
| native | 1,761 / 1,820 / 1,934 | 188.4 / 0.9 / 0.9 |
| CONVPLAN unset, before | 2,049 / 2,407 / 2,630 | 41.4 / 31.8 / 23.7 |
| CONVPLAN unset, now | 2,050 / 2,243 / 2,326 | 40.8 / 31.6 / 1.8 |
| CONVPLAN=1, before | 1,996 / 3,966 / 4,405 | 93.8 / 3.6 / 1.4 |
| CONVPLAN=1, now | 1,990 / 2,276 / 2,442 | 205.1 / 9.3 / 1.4 |

A new shape is slower than before here because all 600 are now timed on the card, as natively; before, most were refused after the first 4,096 graphs.

## 3. A program that frees its plans, and cuFFT

**The card test** (`plans.cpp`, `plans.sh`): a cuDNN program without PyTorch that makes, runs and frees a plan for each of 6,000 shapes. The output hash is native's in every row.

| variant | host MiB at 1,000 / 3,000 / 6,000 shapes | ran on the program's engine |
|---|---|---|
| native | 718 / 718 / 718 | all |
| CONVPLAN unset, before | 1,228 / 1,690 / 1,944 | |
| CONVPLAN unset, now | 1,033 / 1,105 / 1,146 | |
| CONVPLAN=1, before | 1,046 / 1,342 / 2,136 | 4,096 |
| CONVPLAN=1, now | **903 / 903 / 902** | 6,000 |

**cuFFT**, 2,400 transform lengths (`growth-cufft.md`), card memory less PyTorch's pool: native 257 -> 281 MiB, before 236 -> 3,458, now 236 -> 1,226. Work areas are held to 512 MiB; the
rest is cuFFT's own memory for each kept plan. 2,390 of 2,600 results are native's bytes in both trees. The other 210 look like the short transforms that an older rule keeps on the CPU (inferred from the count).

## 4. Speed

ms a step, median [min, max] of 5 kept runs after 2 warm ones, TF32 off for training. "a / b" are two sets of the same variant (`rows.md`, `runs.tsv`).

| row | native a / b | unset: before | unset: now a / b | CONVPLAN=1: before | CONVPLAN=1: now a / b |
|---|---|---|---|---|---|
| convnext_tiny training | 75.56 / 75.53 | 148.92 | 149.38 / 149.23 | 89.08 | 88.79 / 88.97 |
| resnet18 training | 18.44 / 18.45 | 19.21 | 19.20 / 19.21 | 19.06 | 19.06 / 19.06 |
| resnet50 training | 59.15 / 59.14 | 59.99 | 59.98 / 60.00 | 59.92 | 59.93 / 59.95 |
| resnet50 inference | 18.83 / 18.83 | 18.89 | 18.90 / 18.90 | 18.89 | 18.89 / 18.89 |

Ranges of "before" and "now" overlap in every row. First steps with CONVPLAN=1 are shorter for resnet50 training (618 against 679 ms).

**One convolution against native** (part N6's `bytes.py`: 504 calls, TF32 and deterministic on and off, benchmark off): the counts are the same before and now in all four tables,
and with CONVPLAN=1 no call that native repeats differs from native (`bytes-base-*.md`, `bytes-pc-*.md`).

## 5. Other caches looked at

| cache | bound |
|---|---|
| helper process: descriptors of convolutions | cleared at 4,096; no card objects |
| libraries seen, warmed or measured (`r36hl_seen2`, `lib_seen`, `lib_warming`, `r33pw_met`) | **none**: 8 bytes and a node per shape. Left as is |
| trained method table (route lines) | a maximum number of shapes |
| convolution workspace | one buffer, doubled when needed, the old one freed |
| backward pass's kept forward results | gone with the backward pass |
| LIBS2_PLAN's packed variants | 16 a plan; the plan's heuristics and unused engines are now freed |
| cuSOLVER, cuSPARSE | nothing kept per shape |

## 6. Card memory in benchmark mode: not a plan cache

In benchmark mode, card memory outside PyTorch's pool grows by about 20 MiB a shape in every variant, CONVPLAN unset included, before and now (560 -> 12,360 MiB at 600 shapes; native stays at 311). PyTorch
empties its pool after each timing. The simulator never uses an address twice, and turbo backs its window up to the highest address and never gives any of it back.

`leak.cu` shows it without PyTorch or cuDNN: allocate 128 MiB, launch, check, free, 400 times.

| | card MiB at 10 / 90 / 170 / 400 rounds | ms a round, before / after the card is full |
|---|---|---|
| native | 257 / 257 / 257 / 257 | 2.0 / 2.0 |
| turbo | 1,554 / 11,794 / 22,034 / 22,290 | 1.4 / 101 to 113 |

Once the sum of all allocations passes the card's memory, **no launch goes to the card again**: 229 of 400 ran in the simulator. There is no error and all values are right; it is only about 75 times slower.
This is patch 0194's subject (`turbo/docs/unback-r36.md`).

## 7. Proofs

On the tree merged with `origin/r36-pr2` at a5cf90ef0, which is also "before" here (`proofs.md`):

- Unit tests: 193 of 194 passed, `test_turbo_plancache_r36` among them. `test_turbo_jitexit_r36` failed: it waits a fixed time for a compile, and other work was running on the machine.
  Run alone it passed 3 of 3 times.
- Stand-in suites: 19 of 19 with CONVPLAN unset, 19 of 19 with it on.
- 140-file proof against the tree before: 0 files differ with CONVPLAN unset, with `VGPU_HOST_GPU_DEFAULTS=0`, and with CONVPLAN=1.
- `apply.sh`: every patch applies. `check.sh`: 615 files. `turbo-lint.sh`: ok.

Sections 2 and 4 and the cuFFT rows were measured before that merge (base 7ab73b8bc), the card test of section 3 and the leak of section 6 after it.

## 8. Not tested

- Other cards, several GPUs, the persistent helper, JAX and TensorFlow.
- RNN, CTC and batch norm shapes under eviction on the card (the table's order is unit tested; cuFFT and the older convolution call were evicted on the card).
- Two threads that make and free plans at once.
- More than 2,400 shapes in PyTorch and 6,000 without it.
- `LIBS2_PLAN` with many shapes.

## 9. Files

`scripts/r36-w7-plancache/`: `shapes.py`, `grow.sh`, `growtab.py` (section 2), `plans.cpp`, `plans.sh` (section 3), `rows.sh` (section 4), `campaign.sh` (all). `scripts/r36-w7-unback/`: `leak.cu`, `leak.sh` (section 6).
Unit test: `test_turbo_plancache_r36.cpp`. Data: `docs/plancache-r36-data/`.

## 10. CONVPLAN in the default list

`VGPU_HOST_GPU_CONVPLAN` is on unless set to 0 (a commit of its own, after patch 0194's). No unit test or stand-in step had to change except the list in `test_turbo_defaults_r28.cpp`.

**No-regression pass**, A10G, nothing set against `CONVPLAN=0` on the same tree; median of 5 kept runs after 2 warm ones, two sets each (`default-rows.md`, `default-mini-b.md`, `default-ollama.md`):

| row | native | nothing set | `CONVPLAN=0` |
|---|---|---|---|
| convnext_tiny training, ms a step | 75.58 / 75.58 | **88.78 / 88.96** | 149.17 / 149.19 |
| resnet18 training | 18.44 / 18.45 | **19.07 / 19.06** | 19.19 / 19.19 |
| resnet50 training | 59.15 / 59.14 | 59.93 / 59.94 | 60.00 / 59.98 |
| resnet50 inference | 18.84 / 18.84 | 18.90 / 18.90 | 18.90 / 18.90 |
| first step: convnext_tiny | 839 / 840 | **906 / 904** | 1,272 / 1,277 |
| first step: resnet18 | 440 / 440 | **439 / 438** | 682 / 680 |
| first step: resnet50 training | 503 / 503 | **616 / 619** | 1,516 / 1,523 |
| first step: resnet50 inference | 301 / 299 | **450 / 451** | 784 / 789 |
| mini-B, 32 tokens, s | 1.175 / 1.188 | 1.964 / 1.958 | 1.948 / 1.960 |
| smollm2 1.7B (Ollama), decode tok/s | 217.7 | 204.0 / 203.9 | 203.8 / 203.6 |
| smollm2, warm prefill, ms | 19.9 | 23.9 / 24.0 | 24.0 / 24.0 |

All tokens of mini-B and all texts of smollm2 are native's, in every run. Nothing got slower.

**Benchmark mode is the one place where a new shape costs more:** 205 ms a step against 41 with `CONVPLAN=0` (native 188), because the program now really times the card's methods, as it does natively (section 2).
An evicted shape is also slower on its first return than with the switch on before patch 0190, but quicker than with it off (12.9 against 32.9 ms).

Proofs of that tree: `turbo/docs/unback-r36.md`, section 5. All passed with nothing set, with `CONVPLAN=0` and with `DEFAULTS=0`.
