# Convolutions on the configuration the program chose: `VGPU_HOST_GPU_CONVPLAN`

Round 36 wave 6, part N6, patch 0178. **Off by default.** A10G (driver 620.70.10), PyTorch 2.14.1+cu130, cuDNN 9.24, simulated profile `nvidia/a10g`.

- **Bytes.** With benchmark off, turbo gives native's bytes on every convolution where native repeats itself: depthwise and ordinary, forward and both backward
  passes, fp32 and fp16, TF32 on and off, deterministic on and off (section 2). With the switch off it does not.
- **Speed.** convnext_tiny training: 149.3 -> 88.8 ms a step, against 75.6 native. resnet18 and resnet50 train slightly faster, inference is unchanged, first steps
  are shorter (section 4).
- **`cudnn.deterministic` works.** Two deterministic resnet18 runs end with the same weights with the switch on, and with different ones (4.1e-2 apart) with it off (section 2).
- **What is left of convnext's gap** is not the choice of algorithm. About 2.5 ms is turbo's single driver work queue. The other 11 ms is spread over many operators.
- **Benchmark mode** has no single native answer. Turbo's choices lie as close to native's as one native process lies to another, or slightly further (section 3).

## 1. The rule

PyTorch does not call cuDNN's convolution functions. It describes a graph, asks cuDNN's heuristics for engine configurations, drops those its settings forbid (TF32 off:
the note TENSOR_CORE; deterministic: NONDETERMINISTIC), times what is left if `benchmark` is set, and finalizes one. The simulator used to answer that query with two
engines of its own and run the convolution through cuDNN's older call, which picks its own algorithm.

With the switch on:

1. a heuristics query over a graph of one convolution is passed to the card's cuDNN, with the graph rebuilt from every attribute the program set, in the mode it asked for;
2. the program gets the card's list: engine index, numerical and behaviour notes, knobs. A plan's JSON form, which PyTorch's errata check reads, is the card's too;
3. the program filters or times the list itself. Turbo reads none of the settings and guesses none of them;
4. the configuration the program finalizes is the one the card runs.

The graph must be the program's exactly. With the strides the tensors report instead of the ones PyTorch declares, only 80 of 116 depthwise calls gave native's bytes; with
the declared ones, 116 of 116 (`decides-tensor.jsonl`, `decides.jsonl`: native only, no simulator).

The simulator's own list is given, and the older call runs as before, when the card would not take the convolution: the router keeps it on the CPU, cuDNN is not loaded, the
persistent helper holds it, or the card refuses the graph. A configuration that fails on the card falls back to the older call. Neither fallback happened in any row here.

## 2. Bytes against native, benchmark off

17 shapes, 3 calls each, both layouts, both types (`bytes.py`). "n of m": calls with native's bytes, of the calls where two native processes agree. PyTorch runs
default-layout depthwise convolutions on its own kernels, without cuDNN, so they are not counted.

| convolution | TF32 0, det. 0: off / on | TF32 0, det. 1: off / on | TF32 1, det. 0: off / on | TF32 1, det. 1: off / on |
|---|---|---|---|---|
| depthwise fwd f32 | 18 / **18** of 18 | 18 / **18** of 18 | 18 / **18** of 18 | 18 / **18** of 18 |
| depthwise fwd f16 | 12 / **18** of 18 | 12 / **18** of 18 | 12 / **18** of 18 | 12 / **18** of 18 |
| depthwise data f32 | 0 / **18** of 18 | 0 / **18** of 18 | 0 / **18** of 18 | 0 / **18** of 18 |
| depthwise data f16 | 0 / **18** of 18 | 0 / **18** of 18 | 0 / **18** of 18 | 0 / **18** of 18 |
| depthwise filter f32 | 12 / **12** of 12 | 18 / **18** of 18 | 12 / **12** of 12 | 12 / **18** of 18 |
| depthwise filter f16 | 0 / **18** of 18 | 0 / **18** of 18 | 0 / **18** of 18 | 0 / **18** of 18 |
| ordinary fwd f32 | 60 / **66** of 66 | 60 / **66** of 66 | 45 / **66** of 66 | 45 / **66** of 66 |
| ordinary fwd f16 | 66 / **66** of 66 | 66 / **66** of 66 | 66 / **66** of 66 | 66 / **66** of 66 |
| ordinary data f32 | 48 / **54** of 54 | 51 / **66** of 66 | 57 / **63** of 63 | 51 / **66** of 66 |
| ordinary data f16 | 66 / **66** of 66 | 66 / **66** of 66 | 66 / **66** of 66 | 66 / **66** of 66 |
| ordinary filter f32 | 9 / **12** of 12 | 12 / **66** of 66 | 24 / **48** of 48 | 24 / **66** of 66 |
| ordinary filter f16 | 66 / **66** of 66 | 66 / **66** of 66 | 66 / **66** of 66 | 66 / **66** of 66 |
| **all** | 357 / **432** of 432 | 369 / **504** of 504 | 366 / **477** of 477 | 360 / **504** of 504 |

- The calls where native does not repeat itself run engines that cuDNN notes as nondeterministic. There turbo is as far from native as native is from itself (at most 2.5e-7).
- With the switch off, TF32 on: up to 3.0e-4 from native on fp32. fp16 depthwise filter gradients are 1.5e-3 off at any setting.

**A whole training step** (deterministic, every operator's inputs and outputs hashed, `operators.md`): with the switch on, all 20 of resnet18's forward convolutions
get native's inputs and give native's bytes, TF32 on and off. The only operator that gets native's inputs and gives other bytes is `addmm`, the fully connected layers
(cuBLAS); it does so with the switch off too. It comes before the backward pass, so in a whole step no backward convolution gets native's inputs; those are covered by the table above.
**So the weights after training are still not native's bytes** (`weights-10-steps.md`), and this switch alone does not bring them closer: after 10 steps convnext_tiny is
5.8e-7 off (6.7e-7 with the switch off), resnet18 3.1e-2 (3.0e-2) and resnet50 1.2 (1.2) in the worst tensor, relative to its norm (TF32 off). Which tensor, and why resnets drift that far, was not traced.

**Repeatability.** The same 10 deterministic steps of resnet18 run twice in turbo (one pair, TF32 off): all 123 tensors the same bytes with the switch on; 20 of 123 with it off, the worst 4.1e-2 apart.
The older call has no such setting to pass on; a graph's program filters the nondeterministic engines out itself.

## 3. Benchmark mode

The program times the configurations and keeps the fastest, so two native processes need not agree. 8 native processes a setting, 504 calls; the count is of calls whose
bytes none of the (other) native processes gave (`benchmark-*.md`). Turbo is compared with 8 native processes, each native one with the 7 others.

| TF32, deterministic | native, each process | turbo on (2 runs) | turbo off |
|---|---|---|---|
| 0, 0 | 69 to 81 | 90, 87 | 207 |
| 0, 1 | 0 to 6 | 9, 12 | 204 |
| 1, 0 | 30 to 39 | 51, 48 | 225 |
| 1, 1 | 0 to 9 | 24, 12 | 231 |

Turbo with the switch on is just above native's range in all four settings. The farthest it gets from the nearest native process is 1.8e-3, which native processes also reach among
themselves (6.1e-4 to 1.8e-3). It is not the single work queue: with 8 queues the counts are 87/93, 6/9, 39/54 and 15/12. The likely cause (inferred, not
tested) is that turbo's event times are the host's clock, so near ties fall differently.

## 4. Speed

ms a step, batch 16, SGD for training, median [min, max] of 5 kept rounds after 2 warm ones; every variant ran as an A/A pair (`rows.md`; the pairs agree within
0.2%; the merged tree's rows, `rows-merged.md`, agree with these within 0.4%). No launch ran on the simulator and none failed, in any row.

| row | native | off | on | on, 8 queues |
|---|---|---|---|---|
| convnext_tiny training, TF32 off | 75.55 [75.43, 75.59] | 149.27 [148.98, 149.49] | 88.81 [88.55, 89.44] | 86.74 [86.24, 86.98] |
| resnet18 training, TF32 off | 18.43 [18.42, 18.43] | 19.18 [19.15, 19.22] | 19.04 [19.01, 19.07] | 19.04 [19.02, 19.06] |
| resnet50 training, TF32 off | 59.10 [59.08, 59.11] | 59.97 [59.94, 59.99] | 59.89 [59.89, 59.92] | 59.90 [59.89, 59.93] |
| convnext_tiny training, TF32 on | 68.62 [68.58, 68.63] | 142.45 [142.23, 142.92] | 82.64 [82.47, 83.28] | 80.49 [79.91, 80.68] |
| resnet18 training, TF32 on | 17.14 [17.13, 17.14] | 18.55 [18.51, 18.56] | 17.77 [17.76, 17.79] | 17.78 [17.75, 17.80] |
| resnet50 training, TF32 on | 50.60 [50.60, 50.64] | 51.95 [51.95, 52.00] | 51.37 [51.33, 51.39] | 51.39 [51.37, 51.42] |
| convnext_tiny inference | 17.95 [17.94, 17.96] | 18.87 [18.84, 18.89] | 18.86 [18.84, 18.89] | 18.87 [18.83, 18.89] |
| resnet18 inference | 5.90 [5.90, 5.91] | 5.97 [5.96, 5.98] | 5.97 [5.96, 5.98] | 5.96 [5.96, 5.97] |
| resnet50 inference | 18.84 [18.84, 18.84] | 18.91 [18.90, 18.91] | 18.90 [18.89, 18.91] | 18.90 [18.90, 18.90] |

`VGPU_HOST_GPU_DEFAULTS=0` (control, 1 run): convnext_tiny 17,142 ms a step, 1,501 of 1,558 launches on the simulator.

First step, ms: resnet50 training 1,565 -> 722 (native 503), resnet18 training 707 -> 471 (439), convnext_tiny training 1,336 -> 961 (834): very likely because the older call's
algorithm search and round 35's trial of plans against its bytes are gone (inferred). A run makes one card plan per shape (23 in convnext, 32 in resnet18, 68 in resnet50), and
the queries cost 0.08 to 0.2 s of the whole run.

**What is left on convnext_tiny.** One call, ms (`one-call-ms.tsv`):

| channels-last depthwise | native | off | on |
|---|---|---|---|
| input gradient, 96 channels, 56x56 | 0.169 | 2.051 | 0.170 |
| input gradient, 192, 28x28 | 0.093 | 0.924 | 0.093 |
| filter gradient, 96, 56x56 | 2.562 | 19.506 | 3.400 |
| filter gradient, 192, 28x28 | 2.655 | 2.355 | 2.664 |

The one slower call is the 96-channel filter gradient. Turbo sets `CUDA_DEVICE_MAX_CONNECTIONS=1` for its driver unless the user has set the variable, to start faster.
Native with 1 queue takes 3.36 ms too, and turbo with 8 takes 2.56. Where the operands and the workspace lie does not matter (`workspace-placement.md`). With 8 queues
convnext_tiny is at 86.7 ms; the other models do not move. This is an existing setting and 0178 does not change it.

The remaining 11 ms, operator by operator with the card drained (`operators-ms.tsv`): `sum` 7.0 against 4.5 ms (55 calls), `mm` 19.5 against 18.3, convolution backward 32.3 against 30.6 with 8 queues,
the rest under 1 ms each.

## 5. Proofs

On the branch's final tree (merged with origin/r36-pr2 at 688e77525) against that base (`proofs-tip.md`); the two earlier trees gave the same answers (`proofs-merged.md`, `proofs-first-tree.md`).

| proof | result |
|---|---|
| unit tests | 189 of 189 |
| stand-in suites, switch unset / on | 19 ok, 0 failed / 19 ok, 0 failed |
| 140 files, base against branch: switches unset / `DEFAULTS=0` / switch on | 0 / 0 / 0 different |
| convolutions with the switch on against off, turbo without a card and simple mode (first tree, 3 settings) | 612 of 612 the same bytes, each |
| `check.sh`, `turbo-lint.sh` | 615 files reproduce, 139 patches apply, lint ok |
| convnext_tiny training on the final tree, native / off / on | 75.6 / 149.4 / 89.1 ms |

The bytes of section 2 with benchmark off and the TF32-off and inference rows of section 4 were repeated on the second tree with the same result; benchmark mode (section 3) and the TF32-on rows were measured on the first tree only.

No stand-in for cuDNN's graph interface exists, so the suites show that the switch breaks nothing else; they do not run the new path. The unit test covers the switch,
the graph's key and the tensor numbering. The path itself is covered by the card runs above.

## 6. Recommendation

**On by default**, by adding `VGPU_HOST_GPU_CONVPLAN` to 0090's list. It is closer to native on every kind of convolution, no row is slower, a deterministic program repeats itself, and convnext_tiny is 1.7 times faster. Two things
to weigh first:

- the results of convolutions change against today's turbo (to native's);
- it was measured on one card, one cuDNN and one PyTorch.

Separately: the fully connected layers (`addmm`, cuBLAS) are now the first operator that differs from native, and a second work queue is worth a look (2 queues: 2.66 ms on the call above,
against 3.4 with 1 and 2.6 with 8).

Not tested: other cards, drivers and cuDNN versions; sm_100 and newer; more than one card; JAX and TensorFlow; transposed, dilated and 3D convolutions; fp64 and bfloat16; graphs of more than one operation
(the simulator's path, as before); the persistent helper (it gets the simulator's list); the failure fallback on the card; memory held by plans of a program that benchmarks many
shapes (turbo keeps every plan the program made: 5,201 in the largest benchmark run).

## 7. Files

`turbo/patches/0178-convplan.patch`, `include/vgpu/host_gpu_r36_convplan.hpp`, `src/runtime/host_gpu_r36_convplan_members.inc`, `nvidia/src/cudnn_r36_convplan.inc`,
`tests/unit/test_turbo_convplan_r36.cpp`; scripts in `scripts/r36-w6-convplan/`, data in `docs/convplan-r36-data/`. The exit summary has a line `host_gpu_convplan:`.
