# Round 36 part D4: training 27 to 59 times slower than native, and the fix (patch 0167, VGPU_HOST_GPU_TRAIN)

Part R saw eager resnet18 training at 268-270 ms a step under turbo against 9.6-9.7 ms native (turbo/docs/resnet-r36.md) and did not profile it. This part did.

**One missing call explains it: batch normalization's backward pass had no card path.** `VGPU_HOST_GPU_TRAIN=1` adds it, and also keeps cuDNN plans for
backward convolutions. A step then takes 1.04 to 1.19 times native's. The switch is off unless set; I recommend turning it on by default (section 6).

Rig: g5.2xlarge, A10G (sm_86, 24 GB), driver 620.70.10, 8 vCPUs, simulated card `nvidia/a10g`, 2026-12-23. PyTorch 2.14.1+cu130, eager, fp32, TF32 allowed.
Base: r36-pr2 5eaf45945. Every number is measured unless marked as inferred.

## 1. Rows

Median ms per training step, [min, max] over 5 kept runs after 2 warm ones, order rotated. A run is 3 warm and 30 timed steps with `loss.item()` every step.
`off`/`off2` and `on`/`on2` are A/A pairs; `on` is `VGPU_HOST_GPU_TRAIN=1`.

| row | native | off | off2 | on | on2 | on / native |
|---|---|---|---|---|---|---|
| resnet18, batch 8, SGD | 10.08 [10.03, 10.09] | 269.9 [268.7, 270.1] | 270.6 [270.0, 271.9] | 11.98 [11.84, 12.18] | 11.89 [11.87, 12.13] | 1.19 |
| resnet18, batch 32, SGD | 31.84 [31.84, 31.85] | 1351 [1349, 1353] | 1354 [1350, 1363] | 33.80 [33.79, 33.82] | 33.82 [33.81, 33.84] | 1.06 |
| resnet18, batch 32, AdamW | 33.03 [33.02, 33.03] | 1356 [1353, 1357] | 1358 [1353, 1362] | 35.00 [34.97, 35.01] | 34.99 [34.97, 35.01] | 1.06 |
| resnet18, batch 128, SGD | 121.0 [121.0, 121.0] | 7101 [7086, 7113] | 7117 [7114, 7150] | 126.3 [126.2, 126.3] | 126.3 [126.2, 126.3] | 1.04 |
| 6-layer GPT, batch 8, SGD | 44.47 [44.47, 44.49] | 48.31 [48.23, 48.35] | 48.33 [48.26, 48.43] | 48.36 [48.22, 48.53] | 48.40 [48.21, 48.50] | 1.09 |
| 6-layer GPT, batch 8, AdamW | 51.32 [51.30, 51.33] | 55.29 [55.28, 55.39] | 55.20 [55.16, 55.51] | 55.38 [55.24, 55.45] | 55.33 [55.29, 55.51] | 1.08 |

- resnet18: all launches on the card in every kept run (2,803 with SGD, 3,094 with AdamW). GPT: one kept run in five left 21 to 24 of about 5,800 to
  6,160 in the simulator. No launch failed on the card.
- The GPT has no batch norm and no convolution, so the switch does nothing there. It shows that the big loss is not training as such.
- Controls, one run each of 1 warm and 2 timed steps, in seconds a step:

| | `DEFAULTS=0` | no card |
|---|---|---|
| resnet18, batch 32 | 19.9 | 22.9 |
| GPT | 16.3 | 20.0 |

## 2. Where the time went

Per step, from the difference between a long and a short run (`perstep.md`):

| | batch 8 off | batch 8 on | batch 32 off | batch 32 on |
|---|---|---|---|---|
| step, ms | 269.8 | 11.95 | 1354 | 33.80 |
| launches card / simulator | 85 / 0 | 85 / 0 | 85 / 0 | 85 / 0 |
| cuDNN convolutions on the card (forward and backward) | 59 | 59 | 59 | 59 |
| cuDNN batch norm calls on the card | 20 | 40 | 20 | 40 |
| cuBLAS calls on the card | 3 | 3 | 3 | 3 |
| MiB pushed / pulled | 77 / 150 | 0 / 0.06 | 304 / 587 | 0 / 0.06 |
| ms pulling / pushing | 33 / 9 | 0.04 / 0.01 | 101 / 37 | 0.04 / 0.01 |

- resnet18 makes 20 forward and 20 backward batch norm calls a step. Only the forward ones reached the card. In the code, `bn_backward` never offered
  itself; it always computed on the host, in double precision.
- Each backward call pulled `x` and `dy` from the card and wrote `dx` back into the simulator's memory, which was then pushed again.
- The copies are about 140 of the 1,354 ms at batch 32. **Inferred:** most of the rest is the host's own arithmetic; it was not timed on its own.
- The other suspects were clear: backward convolutions already ran on the card, no kernel stayed in the simulator, and the optimizer's updates kept
  their residency.

## 3. The change

`include/vgpu/host_gpu_r36_train.hpp` and patch 0167. Two parts, each with a sub-switch that is on with the main one:

- `VGPU_HOST_GPU_TRAIN_BN`: `cudnnBatchNormalizationBackward`, and the Ex form without a fused operation, go to the card's cuDNN as the forward pass does.
  The host still takes the fused forms, in-place calls, and calls without both parameter gradients.
- `VGPU_HOST_GPU_TRAIN_PLAN`: LIBS2_PLAN's kept plans also serve backward data and backward filter convolutions, by the same rule: a plan is kept only
  if it writes the legacy call's exact bytes. In resnet18, 29 of 32 shapes got a plan; the other 3 stay on the legacy call.

What each part gives (5 kept runs):

| | off | batch norm only | both |
|---|---|---|---|
| batch 8 | 269.9 | 13.77 [13.45, 13.95] | 11.98 [11.84, 12.18] |
| batch 32 | 1351 | 33.90 [33.86, 33.91] | 33.80 [33.79, 33.82] |

The kept plans matter only where the host is the limit (batch 8). They make the first step dearer, because each shape's candidates are tried once: 525 ms
against 461 at batch 8, 825 against 693 at batch 32 (off: 751 and 2,037).

## 4. Correctness

- **Case by case** (`libcheck.py`: 12 batch norm and 15 convolution cases, 3 steps each; outputs, gradients and running statistics). With the switch on, 10
  of the 12 batch norm cases have native's exact bytes. The two channels-last ones differ by up to 1.7e-5, the same as with it off. Convolutions: the
  same distance from native off and on, within run-to-run noise (native's own backward filters do not all repeat bit for bit).
- **First-step gradients**, relative error per tensor, against native with the same TF32 setting (median / worst):

| | off | on | native with TF32 against without |
|---|---|---|---|
| resnet18, SGD, TF32 off | 5.9e-6 / 2.1e-5 | 6.2e-6 / 2.1e-5 | |
| resnet18, SGD, TF32 on | 7.2e-2 / 9.5e-2 | 7.2e-2 / 9.5e-2 | 9.8e-2 / 1.3e-1 |
| GPT, AdamW, TF32 off | 6.8e-7 / 9.9e-7 | 6.8e-7 / 9.9e-7 | |
| GPT, AdamW, TF32 on | 2.6e-4 / 3.7e-4 | 2.6e-4 / 3.7e-4 | 5.0e-4 / 6.1e-4 |

- **Loss over 33 steps:** resnet18 with SGD stays within 7.5e-3 of native at every step, off and on alike, from 6.87 down to 0.023; with AdamW within 8.5e-4.
  Turbo's resnet18 training does not repeat bit for bit, with the switch off or on.
- `LIBS2_VERIFY=1` (card against simulator, 3 steps): 120 batch norm calls, largest absolute difference 9.5e-7, none counted wrong.

## 5. No regression, and proofs

With the switch on (2 warm, 5 kept):

| row | native | off | off2 | on | on2 |
|---|---|---|---|---|---|
| resnet18 inference, 50 calls, ms | 1.139 | 1.552 [1.487, 1.674] | 1.568 [1.542, 1.577] | 1.568 [1.486, 1.596] | 1.563 [1.492, 1.679] |
| resnet18 inference, 2,000 calls, ms | 1.119 | 1.456 [1.416, 1.465] | 1.450 [1.440, 1.483] | 1.467 [1.459, 1.484] | 1.455 [1.436, 1.506] |
| resnet50 inference, 50 calls, ms | 2.801 | 3.575 [3.484, 3.599] | 3.592 [3.508, 3.651] | 3.522 [3.414, 3.645] | 3.519 [3.290, 3.588] |
| resnet50 inference, 2,000 calls, ms | 2.792 | 3.365 [3.290, 3.407] | 3.361 [3.328, 3.428] | 3.368 [3.298, 3.396] | 3.396 [3.353, 3.421] |
| mini-B prefill, s | 0.593 | 0.484 [0.458, 0.487] | 0.463 [0.456, 0.483] | 0.461 [0.458, 0.485] | 0.466 [0.463, 0.488] |
| mini-B decode, tok/s | 27.1 | 15.8 [15.6, 16.2] | 16.1 [15.9, 16.9] | 16.2 [15.8, 16.7] | 16.1 [16.0, 16.3] |

Output bytes of the inference loops are the same off and on. mini-B: tie-aware verify ok in all 20 turbo runs, at most 1 ulp.

- Unit tests: 174 of 174 (`test_turbo_train_r36` is new, 4 cases).
- Stand-in suites: 17 of 17, with the switch unset and on. They have no stand-in for cuDNN's batch norm, so only the card runs above cover the new call.
- 140 files without a card, base against this branch: 0 different with the switches unset, with `DEFAULTS=0` and with `TRAIN=1`.

**Merged tree** (origin/r36-pr2 at a76183185, with 0168, 0170 and 0173, plus 0167; `merged-tree.txt`): unit tests 177 of 177; stand-in suites 18 ok, 0 failed, with the
switch unset and on; 140 files, 0 different (unset, `DEFAULTS=0`, `TRAIN=1`). 3 runs each, ms a step, off / on / on2: resnet18 batch 8 270.2 / 11.96 /
11.99, batch 32 1352 / 33.79 / 33.81, GPT 48.40 / 48.23 / 48.33.

## 6. Two training gaps from part J5: vit_b_16 and convnext_tiny

Part J5's cases with its own harness (batch 16, SGD, TF32 off; 1 warm + 3 kept rounds of 20 steps), ms a step, median [min, max]. Both gaps
reproduce. `TRAIN` does not change them: neither model has batch norm.

| row | native | off | on | on2 | on + `THIN=1` (1 run) |
|---|---|---|---|---|---|
| vit_b_16 | 144.9 [144.8, 145.0] | 337.4 [335.6, 338.5] | 338.0 [337.3, 338.2] | 336.5 [335.9, 337.4] | 151.5 |
| convnext_tiny | 75.32 [75.31, 75.33] | 149.7 [149.5, 149.7] | 149.4 [149.3, 149.8] | 149.5 [149.4, 149.5] | 149.3 |

`MEMTRACK=1` with `MEMTRACK_USER=1`, and `LIBS_MIN_WORK=0`, change neither (within 1 ms). `ALL=1` gives vit 151.6 and leaves convnext at 149.4. Per step, `TRAIN=1`:

| | vit_b_16 | convnext_tiny |
|---|---|---|
| launches card / simulator | 586 / 0 | 390 / 0 |
| cuDNN convolutions on the card / on the host | 2 / 0 | 65 / 0 |
| cuBLAS and cuBLASLt calls on the card | 147 | 111 |
| MiB pushed / pulled | 338 / 341 | 4.1 / 4.1 |
| ms pushing / pulling | 48 / 69 | 0.02 / 1.9 |
| ms in launches and copies | 55 | 5.8 |

**vit_b_16: device-to-device copies go through the simulator's memory.** Timed operator by operator with the card drained (`optime.py`),
`select_backward` takes 157 ms a step against 4.9 natively and `add` 46 against 11; the other operators are close to native. Of the seven helpers that
`ALL=1` turns on, `VGPU_HOST_GPU_THIN` (round 29 part C) alone closes the gap, and `ALL=1` without it does not (338 ms). With it, 872 device-to-device
copies (6,979 MiB in 20 steps, about 349 MiB a step, the amount pushed and pulled above) run on the card. The results after 20 steps are the same bytes
with and without it. `THIN` is on by default only while `VGPU_HOST_GPU_ALL` is set, and TORCHK's admission turns on card-first launches without setting
it (read from the code). Proposal: turn `THIN` on with that admission. Not done here: it is not a missing library path, and no no-regression rows were run for it.

**convnext_tiny: slower algorithms for channels-last backward convolutions.** `convolution_backward` takes 95 ms a step against 30 natively; the rest is within
a few ms. The model permutes around its layer norms, so its 7x7 depthwise convolutions run in channels-last layout. One call, ms (`cltime.py`):

| filter gradient (F) or input gradient (D) | native | turbo | turbo, experiment |
|---|---|---|---|
| D, 96 channels, 56x56 | 0.169 | 2.052 | 0.171 |
| D, 192 channels, 28x28 | 0.092 | 0.925 | 0.094 |
| D, 384 channels, 14x14 | 0.052 | 0.413 | 0.053 |
| F, 96 channels, 56x56 | 2.526 | 19.50 | 3.392 |
| the same shapes in the default layout | | within 3% of native | |

Turbo runs these through cuDNN's older call (`cudnnConvolutionBackwardData/Filter`); PyTorch natively runs the graph interface. A kept plan (round 35's
`LIBS2_PLAN`, extended to backward calls by 0167) is taken only when it writes the older call's exact bytes, and here none does. The rule is
stricter than native: for the input gradients native's bytes are the plan's, and turbo's differ from native by 1.4e-7 to 1.7e-7.

Experiment, not in the patch: the first plan cuDNN offers, taken without the byte check, gives convnext 88.3 [88.0, 88.5] ms (3 runs) and native's exact bytes on
every depthwise input gradient. **It cannot ship like that:** on the ordinary 2x2 convolutions, where turbo is within 1.1e-7 of native today, it is 2.9e-4
away. That is the size of a TF32 result (inferred), and the program had TF32 off. The fix is to take the engine configuration the program itself finalized in its own
graph, or to filter the offered ones by the program's TF32 and determinism settings, and then drop the byte check. It changes round 35's
acceptance rule, so it is left for a decision.

## 7. Recommendation and what is left

**On by default:** add `VGPU_HOST_GPU_TRAIN` to 0090's list. It is 22 to 56 times faster on every row with batch norm, nothing else moved, and the gradients
are as close to native as before.

- **A PyTorch program with no cuDNN call is slow in its first run.** The GPT's first run simulated about 11 steps at 15.3-15.6 s each before the router
  moved it to the card; from run 2 on it starts there. `VGPU_HOST_GPU_ROUTE_GATE_MAX_S=5` cuts that to 2 slow steps. Part L5 owns this.
- **vit_b_16 (2.3 times native) and convnext_tiny (2.0 times)**: causes and proposals in section 6, neither fixed here.
- **The GPT's remaining 9%** (about 4 ms a step) was not traced. It still moves about 7 MiB each way a step.
- Not tested: other cards and drivers, sm_100 and newer, mixed-precision training as a whole program, more than one card, SyncBatchNorm, JAX or
  TensorFlow. The fused batch norm forms still run on the host.

Scripts: `scripts/r36-w4-train/`. Data: `docs/train-r36-data/`.
