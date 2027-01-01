# Round 38 part V: confirmation on a second card generation (sm_120)

No engine code. Every number here is from one RTX PRO 6000 Blackwell (96 GB, sm_120, AWS g7e.4xlarge,
CPUs 0-7) with the card's own profile, `nvidia/rtx-pro-6000-server`.

Builds: base 53f9e0177, part C's 0219 at 84f6ae9ef, part Y's 0234 at 87dd22a5f and fdaaa70f6.

## Answers

| question | answer on sm_120 |
|---|---|
| Is 0219 (graph segments, pre-made host buffers) right? | Yes. It changes no output against the base, and does native's work. |
| Does 0219 help? | qwen3.5:35b-a3b 39 -> 60 % of native's ten-prompt rate, qwen3.5:4b 53 -> 67 %. Nothing for llama3.1:8b and granite3.1-moe:1b. No decode loss. |
| Is any row faster than native, as on the L40S? | No. The best rows are 1 to 4 % slower than native. |
| Do the two MoE models give native's tokens on the default route? | Not on the base, and not with 0219. For the 35b the cause is Turbo's own multiply; 0234 gives 10/10. |
| Can FRAMEWORKS be a default? | No. JAX does not run its three programs. TensorFlow's MLP and GPT give native's bits when every launch is on the card. |

## How the rows are made

- 2 warm + 5 kept runs a variant, variants in turn, median [min, max], and an A/A of the base (`base2`).
- "Prefill" is one settled 195-token prompt; "ten prompts" is the rate over all ten, the first ones included.
- Kernel history. The history folder is shared between builds. 0219's default-route rows and the PyTorch
  no-loss row were made with ONE history folder for all builds. Every later row (LIBS, 0234, defaults) has
  its own folder a variant. The 35b default row made again with its own folder agrees (78.0 ms and
  147.9 tok/s against 78.1 and 147.8). The four models' default-route rows were made again with own folders, 2 warm
  + 3 kept (`recheck-rows.tsv`); prefill ms / ten prompts tok/s / decode tok/s, base -> 0219: 35b 135.2 / 1413 / 147.5
  -> 80.8 / 2109 / 148.0; 4b 58.0 / 3026 / 179.0 -> 45.4 / 3656 / 178.0; llama 28.5 / 4897 / 205.5 -> 28.5 / 4928 / 205.8;
  granite 15.2 / 12763 / 537.6 -> 15.2 / 12743 / 541.2. The findings hold. The PyTorch no-loss row was not made again.
- `VGPU_HOST_GPU_ROUTE_DIR=off` in the rows, so every run is planned as a first run. See "Four runs".
- `count.cpp`, `same.py` and `same.sh` were part C's, not yet committed when they were copied.

## Task 1: 0219

### Rows

Prefill ms / ten prompts tok/s / decode tok/s, medians. Ranges: `prefill-rows.tsv`.

| variant | qwen3.5:35b-a3b | qwen3.5:4b | llama3.1:8b | granite3.1-moe:1b |
|---|---|---|---|---|
| native | 54.0 / 3531 / 199.7 | 34.5 / 5530 / 213.5 | 18.8 / 10018 / 232.3 | 9.8 / 26928 / 710.8 |
| base | 136.4 / 1382 / 147.3 | 58.9 / 2957 / 178.8 | 28.6 / 4852 / 205.5 | 15.2 / 12719 / 534.2 |
| base again (A/A) | 136.2 / 1394 / 147.6 | 58.9 / 2983 / 178.9 | 28.5 / 4889 / 206.2 | 15.1 / 12723 / 542.3 |
| 0219 | 78.1 / 2119 / 147.8 | 45.2 / 3688 / 178.3 | 28.6 / 4890 / 206.5 | 15.1 / 12708 / 539.2 |
| 0219 again | 77.6 / 2163 / 147.9 | 45.4 / 3695 / 178.3 | 28.5 / 4873 / 206.0 | 15.1 / 12726 / 540.9 |
| base, all on card, recording on | 86.5 / 2216 / 157.8 | 59.1 / 3343 / 185.8 | 27.4 / 5015 / 216.5 | 13.2 / 14073 / 585.2 |
| 0219, all on card, recording on | 64.6 / 2886 / 157.5 | 44.3 / 4332 / 185.9 | 27.4 / 5033 / 216.2 | 13.2 / 14019 / 585.0 |
| base, all on card, recording off | 79.7 / 2395 / 180.6 | 50.0 / 3755 / 196.0 | 19.0 / 6437 / 218.7 | 10.1 / 16852 / 640.5 |
| 0219, all on card, recording off | 55.8 / 3270 / 180.9 | 35.4 / 4753 / 195.6 | 19.0 / 6370 / 218.4 | 10.1 / 16732 / 645.4 |

PyTorch no-loss row (5 warm + 5 kept), tok/s: mini-B native 50.43, base 42.28, A/A 42.52, 0219 42.25,
0219 with the switches off 42.42; mini-h2048 94.34, 76.67, 76.76, 76.65, 76.76. Ids equal native's in every
kept run. In every Turbo variant one warm run (the third) put 11,584 to 65,535 launches in the simulator:
the router's trial, on the base too.

### Output

- The real-card program with cuBLAS calls inside a graph: 28 of 28 hashes equal native's with the switches
  off, on and in verify mode; 204 replay checks, none with a byte different.
- qwen3.5:4b and llama3.1:8b: native's exact tokens and log-probabilities on 10 of 10 prompts, on the default
  route and with every kernel on the card.
- qwen3.5:35b-a3b and granite3.1-moe:1b: 0219 equals the BASE exactly on 10 of 10 prompts, but neither equals
  native:

| exact prompts of 10, against native | 35b | granite |
|---|---|---|
| default route (base and 0219) | 0 | 2 |
| every kernel on the card (base and 0219) | 9 | 2 |
| native, prompts in reverse order | 10 | 10 |
| native, num_batch 128 or 64 | 0 | 0 |

  Two of the 35b's different tokens are not ties (gaps 0.322 and 0.171). The size of the difference is within
  what native shows against itself with another batch size (up to 1.95 for the 35b, 0.42 for granite), but
  native at the same settings repeats itself, so this is a real difference. Part S found the 35b's cause; see
  the next section. granite's cause was not looked for here.

### Same work, and is anything skipped

Kernel launches, library products, copies, graphs and bytes equal native's at every state save for the 35b,
the 4b and llama. granite registers no buffer, so it has no such count.

Native pays 15 to 16 ms (35b), 12 to 13.5 ms (4b) and about 6 ms (llama) inside `cudaHostRegister`, mostly to
make pages. With the pages made first, native goes from 51.7 to 48.3 ms (35b) and 34 to 31 ms (4b), and stays
at 18.6 to 18.7 ms for llama (one run each). So page-making is
a cost native pays in these rows. The L40S row that beat native was not reproduced here.

## The 35b's bits: Turbo's own multiply

0219 tree, each variant with its own history. "Calls" are cuBLAS calls that ran in the card's library.

| variant | exact of 10 | calls | prefill ms | ten prompts tok/s | decode tok/s |
|---|---|---|---|---|---|
| native | - | - | 53.9 | 3543 | 200.1 |
| all on card | 9 | - | 64.7 | 2891 | 157.7 |
| all on card, LIBS_WARM=0 | 10 | - | 64.6 | 2919 | 157.9 |
| all on card, LIBS_SAME=1 | 10 | - | 64.3 | 2927 | 158.1 |
| default | 0 | 389 | 78.0 | 2134 | 147.9 |
| default, LIBS_WARM=0 | 0 | 390 | 78.2 | 2159 | 147.6 |
| default, LIBS_SAME=1 | 10 | 780 | 74.8 | 2229 | 148.1 |

Sending every product to the card's library costs nothing that these rows can see. LIBS_WARM=0 alone does not
fix the default route.

### 0234 (exact products by default)

At 87dd22a5f: 10 of 10 exact (780 calls) against the base's 0 of 10 (389 calls); WARMBITS=0 equals the base
10 of 10. Rows, load s / prefill ms / ten prompts / decode: native 5.67 / 53.9 / 3537 / 200.2; base
15.26 / 135.9 / 1396 / 147.4; base again 15.12 / 134.9 / 1398 / 148.1; 0234 15.12 / 131.6 / 1436 / 148.0;
WARMBITS=0 15.12 / 133.7 / 1416 / 148.1. These rows were stopped in their last round: 4 kept runs a variant,
5 for WARMBITS=0. No loss.

At fdaaa70f6 (the commit to fold): 10 of 10 exact, 780 calls, once_s=0.000, held_s=6.591. Kept rows, 2 warm + 5 kept, no
failed run (`warmbits-fdaaa70f6-rows.tsv`):

| variant | load s | prefill ms | ten prompts tok/s | decode tok/s | text = native's |
|---|---|---|---|---|---|
| native | 5.65 [5.63, 5.68] | 54.0 [53.9, 54.1] | 3534 [3530, 3544] | 200.1 [199.4, 200.5] | 7/7 |
| base | 15.34 [15.10, 15.37] | 135.8 [134.7, 137.7] | 1395 [1374, 1416] | 147.3 [146.4, 147.7] | 0/7 |
| base again (A/A) | 15.13 [15.12, 15.35] | 135.1 [133.7, 137.0] | 1402 [1393, 1422] | 147.9 [146.6, 148.0] | 0/7 |
| 0234 | 15.13 [15.09, 15.35] | 132.1 [130.6, 132.8] | 1449 [1429, 1460] | 147.7 [146.9, 148.9] | 7/7 |
| 0234, WARMBITS=0 | 15.12 [15.09, 15.37] | 135.6 [133.6, 136.2] | 1405 [1376, 1418] | 147.8 [147.0, 148.5] | 0/7 |

These builds do not hold 0219: the two together were not measured on this card.

### Four runs

Default route, empty route and history folders before run 1, both kept between runs. One sequence a build, so
one sample a cell (`four-runs.tsv`). Plan and policy were the same on the base, 87dd22a5f and fdaaa70f6: cold /
default, steady / default, trial / card, choice / card. No trial was ended. Prefill goes from about 131 to
135 ms in run 1 to 87 ms in run 4, and decode from 148 to 158 tok/s.

- The library load was only about 0.28 s in this sequence, against 6.59 s in the exact-count run; why is not
  known. So it does NOT show that a trial survives a 6.6 s load.
- Load in run 2 was 14.6 s on both 0234 builds and 7.6 s on the base, one sample each. Not explained; the kept
  rows above show no load difference.

### Short programs, and a long load inside a trial

One 66-token prompt and 16 tokens, route and history folders empty before run 1, one sequence a build.

- smollm2:135m and granite3.1-moe:1b, folders untouched (`short-programs.txt`): the same plans and times on all
  three builds (cold / default, trial / card, trial / cpu, choice / card). The first load is booked as held_s
  2.81 and 6.24 s on fdaaa70f6, as once_s 2.82 and 6.22 on 87dd22a5f.
- granite, the driver's compile cache emptied before run 2 (`long-load-in-trial.txt`): the 6.2 s load is inside
  the trial, but it is made ahead on its own thread, so 0234 books nothing. No build loses the card. The same
  with the kernel history removed too (`long-load-in-trial-nohistory.txt`).
- granite, the route folder's `<key>.warm` (the shapes to load ahead) removed as well: the load comes on a first
  call inside the trial (`long-load-in-trial-first-call.txt`). Whole run s:

| build | run 2, trial / card | run 3, trial / cpu | run 4 |
|---|---|---|---|
| base | 10.85 | 4.93 | 1.85, choice / card |
| 87dd22a5f | 11.10 (once_s 6.220) | 6.44 | 2.14, trial / DEFAULT, 257 launches simulated |
| fdaaa70f6 | 11.05 (held_s 6.194) | 4.98 | 1.88, choice / card |

  fdaaa70f6 behaves as the base; 87dd22a5f does not settle on the card by run 4 (not followed further). No
  build's card trial was ended.
- On every build, the base included, a slow run 2 lets the CPU trial of run 3 run longer, because its limit
  follows run 2's time: 10.5 to 11.3 s against 2.6 s when the load is made ahead. Paid once.

## Task 2: FRAMEWORKS

Base with CUDA 12.9, switch on, 2 warm + 5 kept, ms a step. One FIXED command line a variant: E1's rows.sh put
the round number into `--dump`, which is part of the route record's key, so every one of its runs was a first
run. `rows2.sh` copies the dump away after each run instead.

| program | native | switch on | result |
|---|---|---|---|
| TensorFlow MLP | 0.698 | 1.046 | native's bits in 12 of 14 runs; run 3 of each arm is up to 0.60 off (below) |
| TensorFlow cnn | 1.564 | 2.792 | native does not repeat itself either |
| TensorFlow gpt | 2.119 | 3.340 | native's bits in 14 of 14 runs |
| CuPy | 4.633 | 5.357 | 2 of 8 results differ in every run, by at most 2.6e-9 of the largest (below) |
| JAX mlp | runs | no first result in 600 s (5 runs) | FAILS |
| JAX gpt | runs | no first result in 120 s | FAILS |
| JAX cnn | runs | "Failed to add kernel node to a CUDA graph: CUDA_ERROR_NOT_SUPPORTED" | FAILS |

- TensorFlow MLP: the two runs that differ are the router's CPU trials (255 and 180 launches in the simulator).
  Every run with all launches on the card has native's bits, and so do all 10 runs of the probe
  (`frameworks-bits.tsv`: switch on, LIBS_SAME=1, LIBS_WARM=0, ALL=1). This is not shown to be a matter of sm_120: E1's
  runs were all first runs, so none of them reached a CPU trial.
- CuPy: the sum of `cp.linalg.solve` and the sum of `cp.linalg.eigh`'s eigenvalues differ in the last bits, on every
  setting of the probe and with every launch on the card. `turbo/docs/fwspeed-r37.md` has native's bits on the A10G. Cause
  not found.

Smallest JAX program (`jaxmin.py`, one jitted 1024x1024 product): it finishes, with the first result after
58.4 s against 2.15 and 924 launches simulated. The PTX scan refuses XLA's `gemm_fusion_dot_*` kernels as
"class never", naming `elect.sync`, an sm_90+ form. So the MLP that is fine on an A10G (sm_86)
fails here.

Switch unset (today's default), one run each: JAX mlp, cnn and gpt stop in 3 to 4 s with "Not able to get the
device_ordinal for ptr"; `turbo/docs/frameworks-r36.md` already has this, and it is not a matter of sm_120. The TensorFlow MLP
runs: first result 15.06 s, 3.58 ms a step, 0.62 off native's parameters, 1,299 launches simulated.

Switch off, TensorFlow and CuPy rows (1 warm + 2 kept, 150 s limit; `frameworks-off.tsv`): MLP 1.18 ms a step against 1.05 to
1.06 with the switch on; CuPy 34.25 ms against 5.36; GPT aborts in 4 to 10 s with JAX's "device_ordinal" message; the cnn
does not finish in 150 s. MLP bits by run: native's in the run with 0 launches simulated, 0.62 and 0.31 off in the two with
2,375 and 172. That fits the finding above: the bits go when a part runs in the simulator.

### Why JAX fails

`jax-probe2.txt`, `jax-forms.txt`. The module texts were read from the memory of our own running Turbo process.

- For sm_120 XLA compiles products with Triton. 99 texts hold `elect.sync` for the small product, 269 for the
  MLP and 243 for the GPT (the autotuner's candidates included). EVERY one also holds another form the scan
  refuses, `griddepcontrol` among them, and together they hold hundreds of `cp.async.bulk.tensor` copies.
- `elect.sync` only picks a lane of a warp, and patch 0069 already lets it through for the simulator's own
  cubins of the same generation: from the code and notes it looks safe on an sm_90+ host (not tried on the card).
  Allowing it alone changes nothing. `cp.async.bulk.tensor` reads a tensor-map descriptor, which the scan's
  comment says is the simulator's own: sent untranslated it is not safe.
- With Triton products off (`--xla_gpu_enable_triton_gemm=false`) native runs all three programs and Turbo stops
  after 2 to 13 s. The small product and the MLP log "cublasLtMatmulAlgoCapGetAttribute: an internal operation
  failed"; the other two logs were not read. Whether that is specific to sm_120 is not known.
- BIGCARD=1: no result in 60 s.

### Sorts against NumPy

`sorts37.py`, switch on, every kernel on the card (ALL=1), CUDA 12.9 build (`sorts.txt`). Own profile only; no other
simulated architecture was run.

| framework | native wrong | Turbo wrong |
|---|---|---|
| TensorFlow | 0 of 214 | 0 of 214 |
| CuPy | 0 of 497 | 0 of 497 |
| JAX | 0 of 497 | no wrong value, but 89 pair sorts refused, then the script stops at `jnp.unique` |

JAX's refusals are "Failed to add kernel node to a CUDA graph: CUDA_ERROR_NOT_SUPPORTED". `turbo/docs/fwspeed-r37.md` has the
same message for JAX's stable pair sorts as an h100, before 0201 and in exact mode too: a gap of the simulator, cause not
found. The JAX cnn above stops with the same message; whether it is the same place was not checked.

### PyTorch with the switch on: no loss

Base (CUDA 13.0), 2 warm + 5 kept, no failed run, kept ms a step, medians [min, max] (`pytorch-switch.tsv`):

| program | native | off | off again (A/A) | on | on again |
|---|---|---|---|---|---|
| gen | 0.668 | 0.987 [0.978, 0.994] | 0.983 [0.978, 0.993] | 0.982 [0.978, 0.985] | 0.984 [0.974, 0.996] |
| gpt | 6.149 | 6.626 [6.617, 6.637] | 6.618 [6.618, 6.626] | 6.622 [6.612, 6.625] | 6.619 [6.617, 6.622] |
| cnn | 2.132 | 2.368 [2.361, 2.372] | 2.368 [2.363, 2.378] | 2.365 [2.359, 2.375] | 2.363 [2.360, 2.366] |
| mix | 1.635 | 1.917 [1.915, 1.919] | 1.915 [1.912, 1.920] | 1.903 [1.898, 1.905] | 1.902 [1.896, 1.914] |

gen and mix have native's bits in every run. gpt has them in 23 of 28 Turbo runs: the first run of every arm and one later
run with the switch off differ by 9.0e-8, so that is not the switch's doing (cause not looked for). cnn does not repeat
itself natively.

## Not run

- 0219 and 0234 in one build.
- The PyTorch no-loss row of 0219 with own history folders.
- JAX kept rows for the cnn and the gpt; JAX with fixed autotuner picks (`task2.sh picks`).
- Sorts on other simulated architectures.
- 87dd22a5f beyond run 4 of the long-load sequence; a new product shape met inside a trial.
- `elect.sync` sent to the card; the causes of CuPy's two last-bit differences, of PyTorch gpt's 9.0e-8 and of granite's
  difference from native.
