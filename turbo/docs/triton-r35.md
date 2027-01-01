# Round 35 part C: other Triton / LLVM PTX programs on the card (VGPU_HOST_GPU_STEADYLOAD, VGPU_HOST_GPU_LIBS2_PLAN)

Branch `r35-triton` off origin/r34-pr f46778bad. Two switches, both in 0090's list (the number 0147 is not used):
- `include/vgpu/host_gpu_r35_steadyload.hpp` (new): VGPU_HOST_GPU_STEADYLOAD, a guard on route3's rule 4 (section 4);
- `include/vgpu/host_gpu_r29_router3.hpp`: three lines (the include, one guard in `r3::ratio`, one in `r3::choose_steady`);
- `include/vgpu/host_gpu_r35_libs2plan.hpp` + `src/runtime/host_gpu_r35_libs2plan_members.inc` (new) and `patches/0151-libs2plan.patch`
  (the hooks in the r28 LIBS2 files, which earlier patches already change): VGPU_HOST_GPU_LIBS2_PLAN, a cuDNN backend plan kept per forward
  convolution shape (section 6.3);
- 0090's list (`include/vgpu/host_gpu_r28_defaults.hpp`): STEADYLOAD and LIBS2_PLAN "1"; tests `tests/unit/test_turbo_steadyload_r35.cpp`,
  `tests/unit/test_turbo_libs2plan_r35.cpp` (new), `test_turbo_defaults_r28.cpp` (the list);
- scripts `scripts/r35-triton/`: the programs (`tri_set.py`, `tri2_set.py`, `compiled.py`, `clang_set.cu`, `launchrate.py`), `clang_build.sh`
  (clang 20 against CUDA 13), `run.sh` (rows through `scripts/r26/ab26.py`), `census.sh` + `census.py` (one logged run, per-kernel summary),
  `cmp.py` (error against native's outputs), `table.py`, `rows.sh` (the final rows). Data in `docs/triton-r35-data/`.

Question (ROUND35.md part C): 0135's PTXLLVM lets the card read LLVM's NVPTX text, but only Qwen4's Triton matmuls were tried. Run torch.compile
(Inductor, Triton kernels) on small models, a hand Triton kernel set and a clang-built CUDA program; real GPU vs turbo defaults vs DEFAULTS=0 vs
PTXLLVM=0; fix what the reader or the card path refuses.

Answer: the reader refuses nothing. Every Triton module tried (hand kernels including atomics, scans, libdevice, inline PTX, block pointers and a
fused attention; Inductor's kernels for a small GPT and resnet18, device asserts included) parses, gets a write map and runs on the card, with the
real card's bits for every hand kernel and resnet18. clang's modules reach the card as their sm_86 cubin, so PTXLLVM does not touch them. The one
card-path loss was the router: a clang-built program settled on the default policy 2.7x slower than its own card run, because route3's rule 4
judged it by a "steady part" of 16 launches. STEADYLOAD fixes that (clang row 1.493 s -> 0.556 s, native 0.683 s), and changes no other row.
resnet18's steady per-call gap (3.5 ms against native's 1.2) was mostly cuDNN 9 rebuilding an execution plan inside every legacy
`cudnnConvolutionForward` LIBS2 makes; LIBS2_PLAN keeps a backend plan per shape (only one that writes the legacy call's bytes) and takes resnet18
to 2.0 ms a call, bit-identical. KRENT=all (round 34) as a default was measured and stays off (section 6.4).

## 1. Rig and method

- AWS g5.2xlarge us-east-1 (i-0xxxxxxxxxxxxxxxx), NVIDIA A10G (sm_86, 24 GiB), driver 620.70.10, AMD EPYC 7R32 8 vCPUs, 30 GiB, Deep Learning AMI
  with the round's user data (`ud8.sh`: CUDA 13.0, torch 2.14.1+cu130, triton 3.8.0, Ollama 0.21.0 with granite3.1-moe:1b); torchvision 0.29.1 +
  pillow added for resnet18; clang 20.1.2 from Ubuntu 24.04.
- Trees under `~/r35` (= `~/r28` = `~/r29` by link): `base` = origin/r34-pr f46778bad, `fin` = this branch (r34-pr + STEADYLOAD), both built by
  `scripts/r27/build.sh` (Release, LTO off). Simulated profile `nvidia/a10g`, every process pinned to vCPUs 0-7, one at a time.
- Rows: `scripts/r35-triton/run.sh` -> `scripts/r26/ab26.py`: 1 warm round not kept, then 5 kept rounds, the order rotated and reversed round by
  round. Every variant has its own route directory, Triton cache and Inductor cache, kept across rounds (round -1 fills them: the kept rounds are a
  user's later runs, with compiled kernels and a trained router). Medians [min, max] of the 5 kept runs.
- Programs (each prints its times and a hash of its outputs, and dumps the outputs; `cmp.py` gives max |x - ref| / max |ref| and the share of
  elements that differ, against native's dump of the same round order):
  - `tri`: hand Triton vector add (16M fp32), row softmax (4096x1024), fp16 matmul with `tl.dot` (1024^3), layernorm (4096x1024); each kernel's
    first call (compile + launch) timed alone, then 20 calls.
  - `tri2`: a histogram with `tl.atomic_add`, `tl.cumsum`, gelu through `libdevice.erf`, `tl.inline_asm_elementwise` (`mul.lo.u32`), a
    block-pointer matmul (`tl.make_block_ptr` / `tl.advance`), a fused attention forward (online softmax, two `tl.dot`).
  - `gpt`: `torch.compile` (Inductor, default mode) of a 4-layer fp16 decoder (hidden 512, 8 heads, seq 256, batch 4): Triton for the norms and
    pointwise ops, cuBLASLt for the linears, PyTorch's flash attention. First call, then 10 calls (`steady_ms` per call).
  - `resnet`: `torch.compile` of torchvision's resnet18 (fp16, batch 8, 224x224, eval): cuDNN convolutions, Triton for the fused batch norms/relu.
  - `clang`, `clangptx`, `clangg`: `clang_set.cu` (vector add, grid-stride saxpy, shared-memory reduction with atomics, 16x16-tiled sgemm, 20
    launches each) built by clang 20 (`clang_build.sh`): sm_86 cubin only / plus PTX (`--cuda-include-ptx=all`) / plus PTX with
    `-gline-tables-only` (LLVM's `.loc` lines and DWARF `.section` blocks).
- Variants: `native` (the real card, no PantheonSim), `dflt` and `dflt2` (fin, nothing set: the 0090 defaults; the A/A pair), `sl0` (fin,
  STEADYLOAD=0), `d0` (fin, DEFAULTS=0), `base` (r34-pr's defaults); the decides screen also `ll0` (PTXLLVM=0).
- clang 20 against CUDA 13 needed two stand-ins (`clang_build.sh`): CUDA 13 dropped `texture_fetch_functions.h` / `texture_indirect_functions.h`,
  which clang's CUDA wrapper still includes (empty files on the include path), and CUDA 13's `fatbinary` no longer takes `--image=profile=sm_86,file=`
  (a CUDA root whose `fatbinary` rewrites it to `--image3=kind=elf,sm=86,file=`).

## 2. The decides screen (tree base = r34-pr, `docs/triton-r35-data/decide/`, census in `census/census.md`)

### 2.1 Census: one logged run (VGPU_HOST_GPU_LOG=1, fresh route directory and caches) per row and setting

| row | defaults: launches card / sim | why kept (defaults) | PTXLLVM=0: card / sim | DEFAULTS=0: card / sim |
|---|---|---|---|---|
| tri | 83 / 2 | vadd_k's first 2 (rent or buy) | 1 / 84 (all four Triton kernels by the cost test) | 1 / 84 |
| tri2 | 128 / 24 | the histogram's `zero_()` fill (256 ints) | 2 / 150 | - |
| gpt | 172 / 274 | 229 `FillFunctor<int>` (2.3), 44 flash attention: the cost test | 1 / 415 (33 "module variable" `assertFunc_0`) | 1 / 415 |
| resnet | 4807 / 2 | 2 first launches | 4831 / 2 | (2584 `FillFunctor<int>` in the simulator) |
| clang, clangptx, clangg | 60 / 20 | saxpy (grid-stride: 32 static instructions, the cost test) | 60 / 20 | 60 / 20 |

- No module was refused by the parser under the defaults. Every Triton kernel (tri, tri2, Inductor's) got its card image from its PTX
  (`card image compute_86 PTX`) and an instruction count; none showed the "0 instructions" of Qwen4's refused modules (qwen4speed-r34.md 2).
- With PTXLLVM=0 the Triton modules are refused as in round 34: the cost test keeps every launch (tri 11.4 s vs 2.4 s cold; tri2 43.7 s vs 3.5 s),
  and Inductor's embedding kernels stay as "a module variable the module can reach" (the `assertFunc_0` of a device assert, which the reader
  handles once it can read the module).
- clang's modules go to the card as `sm_86 cubin` in all three builds: the card takes the cubin and never reads the PTX, so PTXLLVM changes nothing
  for them (and the `.loc`/DWARF build is no different).

### 2.2 Rows (5 kept rounds)

| row | native | dflt | dflt2 | DEFAULTS=0 | PTXLLVM=0 |
|---|---|---|---|---|---|
| tri total s | 1.352 [1.347, 1.356] | 1.333 [1.276, 1.785] | 1.343 [1.332, 1.783] | 10.395 [10.388, 10.477] | 1.325 [1.320, 1.899] |
| tri2 total s | 1.977 [1.942, 1.989] | 2.005 [2.000, 2.106] | 2.002 [1.916, 2.023] | 2.150 [2.112, 45.444] | 2.008 [1.990, 2.798] |
| gpt total s | 3.582 [3.576, 3.637] | 3.508 [3.480, 3.896] | 3.466 [3.435, 3.928] | 6.797 [6.758, 13.685] | 4.303 [4.252, 7.103] |
| gpt steady ms/call | 0.956 [0.951, 0.993] | 1.849 [1.845, 2.059] | 1.843 [1.838, 2.026] | 269.2 [268.0, 920.4] | 78.1 [77.6, 275.3] |
| resnet total s | 4.117 [4.099, 4.158] (4 runs) | 4.347 [4.316, 4.385] | 4.341 [4.323, 4.361] | 25.9 [17.9, 26.9] (3) | 4.246 [4.242, 4.292] (3) |
| resnet steady ms/call | 1.224 [1.221, 1.234] | 3.476 [3.346, 3.513] | 3.469 [3.442, 3.502] | 1998.7 [1270.0, 2082.0] | 3.267 [3.260, 3.319] |
| clang total s | 0.452 [0.451, 0.453] | 1.290 [0.362, 2.635] | 1.301 [0.354, 2.709] | 1.366 [1.360, 1.391] | 1.291 [0.361, 2.788] |

(resnet's partial counts: the table was cut while it ran, its dump against native in the rows below.) After round -1 the router has put tri and
tri2 on the card under PTXLLVM=0 too (route3's trial), so the reader matters for a program's first run, as for Qwen4.

The clang row is the loss: its round 0 (the router's card trial, pass-through after 64 launches) took 0.36 s, its round 1 (the cpu trial) 2.6 s,
and every later round settled on the default at 1.29 s, saxpy in the simulator. Its route2 record had the card's whole run at 0.405 s and the
default's at 1.342 s; route3 chose the default anyway (section 3).

## 3. Why the clang program settled on the default

route3's rule 4 (round 29, turbo/docs/router3-r29.md; `r3::choose_steady` and `r3::ratio` in `host_gpu_r29_router3.hpp`): a program whose steady part
(busy time from the first checkpoint where the tracked allocations reached 95% of their peak, less one-time costs) is under 10% of its whole run
in every priced run is "mostly its load", and is judged by the steady part. It was made for real Ergo: ~370 s of weights on every policy, then two
token groups.

The clang program makes all its buffers first and runs 80 launches. Its only checkpoint is unit 64, and its steady part is the 16 launches after
it: default 0.0005 s, card 0.0032 s. Both are under 10% of their whole runs (1.342 s and 0.405 s), so rule 4 applied and chose the default on the
noise of 16 sgemm launches. What came before the steady part was not a load: it was the program's work (saxpy's 0.89 s in the simulator on the
default, 0.03 s on the card).

## 4. The change: VGPU_HOST_GPU_STEADYLOAD

Rule 4 is right when the part before the steady part costs every policy about the same (a common load); then the steady part is what differs.
With STEADYLOAD, rule 4 (in `choose_steady`, and the ratio route3 uses to rule policies out) applies only while the candidates' parts before the
steady part (whole run less steady part) are within `ratio` of each other: dearest <= ratio x cheapest. Otherwise route2's whole-run rules decide,
as for every other program. "1" (in 0090's list): ratio 1.5; a number > 1 sets the ratio; "0" or DEFAULTS=0: rule 4 as before. The clang record:
parts before 1.3415 s and 0.4018 s, 3.3x: whole runs decide, the card. Ergo's shape (each policy ~370 s of load, the card's steady part cheaper):
within 1.03x, rule 4 as before (unit test `steadyload_ergo_shape_keeps_rule4`).

## 5. Rows (`scripts/r35-triton/rows.sh sl`, data `docs/triton-r35-data/rows/`, `rows/table.md`)

Part rows (`run.sh`, 1 warm round + 5 kept; every variant its own route directory and caches): whole run (`total_s`), and per call for the
torch.compile rows. Errors against native in `rows/*-cmp.md` (every hand kernel and resnet18: identical to native; gpt: 6.7e-4 of the largest
logit, the same in every turbo variant; clang: identical but the atomic sum, whose order differs as native's own does).

| row | native | dflt | dflt2 (A/A) | sl0 (STEADYLOAD=0) | base (r34-pr) | DEFAULTS=0 |
|---|---|---|---|---|---|---|
| clang total s | 0.683 [0.652, 0.688] | **0.556** [0.550, 0.775] | 0.548 [0.546, 0.776] | 1.493 [0.546, 4.013] | 1.494 [0.553, 2.839] | 1.606 [1.560, 2.145] |
| clangptx total s | 0.679 [0.677, 0.684] | **0.554** [0.548, 0.809] | 0.551 [0.546, 0.774] | 1.485 [0.550, 2.851] | 1.495 [0.553, 2.878] | 1.590 [1.572, 1.635] |
| gpt total s | 3.616 [3.582, 3.658] | 3.481 [3.432, 3.859] | 3.482 [3.469, 3.855] | 3.473 [3.433, 3.855] | 3.464 [3.441, 3.845] | 6.776 [6.733, 13.800] |
| gpt steady ms/call | 0.966 [0.951, 0.973] | 1.834 [1.777, 2.020] | 1.835 [1.785, 2.059] | 1.846 [1.776, 2.045] | 1.850 [1.824, 2.034] | 268.8 [267.4, 926.0] |
| resnet total s | 4.137 [4.102, 4.166] | 4.338 [4.283, 4.371] | 4.337 [4.300, 4.348] | 4.327 [4.252, 4.354] | 4.336 [4.273, 4.375] | 25.877 [17.985, 26.790] |
| resnet steady ms/call | 1.221 [1.215, 1.224] | 3.507 [3.409, 3.532] | 3.472 [3.398, 3.514] | 3.433 [3.357, 3.493] | 3.489 [3.335, 3.509] | 1995.4 [1270.0, 2071.5] |
| tri total s | 1.356 [1.340, 1.360] | 1.341 [1.335, 1.796] | 1.339 [1.334, 1.790] | 1.341 [1.334, 1.794] | 1.342 [1.291, 1.789] | 10.420 [10.387, 10.467] |
| tri2 total s | 1.990 [1.969, 2.002] | 2.020 [1.994, 2.069] | 2.010 [2.004, 2.021] | 2.007 [2.004, 2.013] | 2.020 [2.013, 2.073] | 2.134 [2.122, 45.525] |

(The clang rows write a 160 MB dump in every run here, so native is 0.68 s against 0.45 s in section 2.)

No-regression rows (`scripts/r30-fold/ab.sh fin`, B = base as "r29"; 2 warm + 5 kept rounds; `mini/table.md`; A/A whole run 0.4% / 0.3%):

| row | variant | whole run s | decode tok/s | verify / text | run total, 7 runs from an empty route directory |
|---|---|---|---|---|---|
| mini-B | native | 5.91 [5.58, 5.96] | 28.6 | - | 41.2 s |
| mini-B | base (r34-pr) | 6.79 [6.39, 6.80] | 16.2 | ids = native, worst abs / largest 1.17e-3 | 50.7 s |
| mini-B | dflt | 6.78 [6.73, 6.82] | 16.2 | ids = native, 1.23e-3 | 51.3 s |
| mini-B | dflt2 | 6.81 [6.76, 6.85] | 16.1 | ids = native, 1.40e-3 | 50.8 s |
| mini-B | sl0 | 6.80 [6.78, 6.86] | 16.1 | ids = native, 1.17e-3 | 51.2 s |
| mini-B | DEFAULTS=0 | 9.84 [9.78, 12.09] | 8.4 | ids = native, 1.40e-3 | 72.6 s |
| granite3.1-moe:1b | native | 4.88 [4.84, 4.89] | 415.4 | text = native 5/5 | 84.8 s (6 runs) |
| granite3.1-moe:1b | base | 6.10 [6.08, 6.12] | 350.9 | 5/5 | 45.5 s |
| granite3.1-moe:1b | dflt | 6.10 [6.08, 6.14] | 350.7 | 5/5 | 45.1 s |
| granite3.1-moe:1b | dflt2 | 6.12 [6.09, 6.15] | 351.1 | 5/5 | 45.3 s |
| granite3.1-moe:1b | sl0 | 6.09 [6.07, 7.03] | 349.3 | 5/5 | 50.9 s |
| granite3.1-moe:1b | DEFAULTS=0 | 10.64 [10.59, 28.15] | 159.0 | 0/5 | 157.7 s |

STEADYLOAD changes only the clang rows (2.7x faster than r34-pr, 19% faster than native's run with its dump); every other row is within its A/A
pair. mini-B's verify is the logits check of `scripts/r30-fold/verify.sh` (ids equal to native's; tieverify.py's STEP lines are for the LLM rows,
none of which has a tie here).

## 6. The torch.compile steady gap (gpt 1.9x, resnet18 2.8x native per call)

### 6.1 FillFunctor<int>: not the gap

The `at::native::FillFunctor<int>` launches seen in the census are Triton's `do_bench` L2 flush (`cache.zero_()` on an int32 buffer) during
Inductor's autotuning on a cold cache. Native shows them too on a cold cache; no warm run has any. They are not in the steady loop.

### 6.2 Where the steady time goes

Both programs' steady loops are host-bound: the time to issue a call is the call's time (`issue_ms` in the tables, native 0.92 of 0.95 ms for gpt,
1.08 of 1.22 for resnet18). Launch microbenchmark (`launchrate.py`, data `lr/`, `lr2/`): a Triton launch costs 17.9 us under turbo against 13.8
native, a torch elementwise op 8.6 against 6.0; launches of long kernels stay asynchronous (200 x 0.14 ms kernels: issue 27.6 us against 16.5,
total 144.3 ms against 142.6). That accounts for ~0.15 ms of resnet18's 2.3 ms and ~0.3 ms of gpt's 0.9 ms gap.

perf over a 4000-call resnet18 steady loop (tree fin, trained route directory; `perf/`): 24.5% of the turbo process's samples are under
`r28libs2_run_conv -> cudnnConvolutionForward`, inside which cuDNN 9 builds a backend plan on every call (`cudnn::backend::execute`,
`EngineHeuristics`, operation-graph and tensor descriptors). cuDNN's libraries take 18.6% of turbo's samples against 3.4% of native's (PyTorch
keeps its own plans). Turbo's own code (pass-through, settle, launch) is ~3%.

### 6.3 The change: VGPU_HOST_GPU_LIBS2_PLAN

A forward convolution LIBS2 sends to the card (beta 0, 2 spatial dimensions, one float type) runs the legacy call on its first call of a shape as
before; on its second, after the legacy call, a backend operation graph is built (the legacy descriptors' tensors, the filter's strides from its
format, alignment 16 when every address allows), and heuristic mode A's engine configurations are tried in order: each plan runs into scratch,
and the first whose output equals the legacy call's bytes is kept. Every later call is a variant pack and `cudnnBackendExecute`. No candidate
matching, any refusal, an address below the plan's alignment, or an execute error: the legacy call (the shape is marked and not tried again).
Counters: `host_gpu_libs2plan:` (LOG).

On resnet18 all 11 conv shapes were kept with the first candidate (no_match 0, refused 0, failed 0).

Rows (`scripts/r35-triton/lprows.sh`, tree lp = f0f3d9b79 with the switch set by hand; runs 1-5 from an empty route directory and caches, all
kept; `libs2plan/part-table.md`):

| row | native | dflt | dflt2 (A/A) | lp | lp2 (A/A) | DEFAULTS=0 |
|---|---|---|---|---|---|---|
| resnet18 steady ms/call | 1.222 [1.200, 1.227] | 3.506 [3.360, 6.427] | 3.486 [3.427, 6.458] | **2.031** [1.925, 5.023] | 1.967 [1.924, 4.942] | 1990.5 [1269.3, 2063.0] |
| resnet18 total s | 4.184 [4.129, 9.346] | 4.336 [4.282, 10.431] | 4.369 [4.331, 10.544] | 4.337 [4.330, 10.410] | 4.335 [4.319, 10.390] | 25.897 [18.037, 40.033] |
| gpt steady ms/call | 0.951 [0.950, 0.964] | 1.884 [1.847, 65.178] | 1.875 [1.836, 64.956] | 1.839 [1.800, 64.635] | 1.869 [1.840, 65.140] | 269.8 [238.1, 935.4] |
| gpt total s | 3.655 [3.618, 7.285] | 3.509 [3.448, 8.942] | 3.487 [3.449, 9.043] | 3.506 [3.486, 8.879] | 3.471 [3.467, 8.952] | 10.826 [6.783, 13.851] |

Errors against native: resnet18 0 in every turbo variant but DEFAULTS=0 (4.9e-4 of the largest, its own simulator path); gpt 6.7e-4 of the
largest logit in every variant (as section 5). The whole runs do not move: the program's steady loop is 50 calls.

No-regression rows (`scripts/r30-fold/ab.sh lp`, 2 warm + 5 kept rounds; `libs2plan/mini-table.md`):

| row | variant | whole run s | decode tok/s | verify / text | run total, 7 runs from an empty route directory |
|---|---|---|---|---|---|
| granite3.1-moe:1b | native | 4.88 [4.87, 4.89] | 415.5 | text = native 5/5 | 29.3 s (6 runs) |
| granite3.1-moe:1b | dflt | 6.10 [6.09, 6.11] | 350.8 | 5/5 | 45.2 s |
| granite3.1-moe:1b | dflt2 | 6.11 [6.09, 6.12] | 350.3 | 5/5 | 45.3 s |
| granite3.1-moe:1b | lp | 6.11 [6.10, 6.13] | 350.3 | 5/5 | 45.4 s |
| granite3.1-moe:1b | lp2 | 6.10 [6.09, 6.13] | 351.2 | 5/5 | 45.4 s |
| granite3.1-moe:1b | DEFAULTS=0 | 14.82 [14.78, 35.84] | 158.2 | 0/5 | 128.6 s |
| mini-B | native | 5.91 [5.50, 5.99] | 28.3 | - | 40.8 s |
| mini-B | dflt | **10.12** [10.11, 12.15] | 8.1 | ids = native, 1.29e-3 | 74.3 s |
| mini-B | dflt2 | 6.79 [6.46, 6.83] | 16.3 | ids = native, 1.17e-3 | 50.3 s |
| mini-B | lp | 6.79 [6.76, 6.81] | 16.4 | ids = native, 1.23e-3 | 50.7 s |
| mini-B | lp2 | 6.78 [6.75, 6.81] | 16.4 | ids = native, 1.40e-3 | 50.6 s |
| mini-B | DEFAULTS=0 | 9.86 [9.78, 12.04] | 8.3 | ids = native, 1.08e-3 | 72.4 s |

mini-B has no convolution, so LIBS2_PLAN cannot touch it. The dflt series is a failed A/A pair. Its cold run's in-run router ended on the cpu
policy without ever scoring the card (`host_gpu_route: policy=cpu ... aborts=4 score_card=0.000`), and route3 then kept that policy
(`plan=steady`, `cold_inc=cpu`) for all 6 later runs. dflt2, lp and lp2 had the same tree and switches apart from LIBS2_PLAN, and each scored the
card on its cold run. This is an existing cold-run flake in round 34's in-run router (STEADYLOAD's guard only acts in `choose_steady`, which
never ran here). It is reported, not fixed.

### 6.4 KRENT=all as a default: no

Round 34's KRENT=all (every kept launch re-priced with its measured time and rent) on the cold runs (`krent.sh`, tree fin, runs 1-5 from an empty
route directory, all kept; `krent/`): gpt's cold run 70.6 -> 7.8 ms a call (the median does not move, 2.04 -> 1.88), clang's first run 1.34 ->
0.58 s; resnet18, tri, tri2 and granite within their A/A pairs. But mini-B's 7 runs from an empty route directory cost 69.3 / 69.0 s against
50.9 / 50.0 (+36%), one of its two variants' verify gave other ids than native (4.5e-2 of the largest logit), and part B saw Qwen4's cold load
buy a 57 GB push with no write map and stall. It stays off; a version guarded against pushes during load or of untracked writes would have to be
re-measured on Qwen4.

## 7. Proofs

On the rig, tree fin2 = 862c32096 (this branch merged with origin/r35-pr), `scripts/r30-fold/proofs.sh fin2 base` (base = r34-pr f46778bad):
- apply.sh: rc 0, no "does not apply"; check.sh: "turbo layer reproduces public resolved (615 files checked)";
  `scripts/ci/turbo-lint.sh`: "all 113 patches apply", "12 stand-in suites checked", "turbo-lint: ok".
- Unit lists (`scripts/r28-fold/checks.sh u`): 161 of 161 passed, CHECKS PASS. Includes `test_turbo_libs2plan_r35` 5/5, `test_turbo_steadyload_r35`
  4/4, `test_turbo_defaults_r28` 14/14, `test_turbo_krent_r34` 6/6.
- Stand-in suites (`scripts/ci/standin-suites.sh`): 17 ok, 0 failed.
- 140-file proof (`scripts/r28-libs2/prove.sh`, no card) base against fin2: switches unset, files=140 different=0 rc_nonzero=0; with
  VGPU_HOST_GPU_DEFAULTS=0 on both, files=140 different=0 rc_nonzero=0.

The mini-B flake's evidence (section 6.3) is in `flake-minib/`: each series' route3 table, plus the route/route2/route3/split/policy summary lines of
all 7 runs (dflt failed, dflt2 is its A/A partner).

## 8. Recommendation

- STEADYLOAD on, in 0090's list (as committed). It removes the clang row's 2.7x loss and leaves every other row within the A/A pair's noise.
- LIBS2_PLAN on, in 0090's list (as committed): resnet18 3.5 -> 2.0 ms a call, bit-identical, every other row within its A/A pair.
- KRENT=all stays off (section 6.4).
- No reader change: PTXLLVM (round 34) already covers every Triton and Inductor module tried here; keep it on.

Not tested: Triton on sm_120 / sm_90 cards (A10G only), torch.compile `max-autotune` and CUDA-graph modes, Triton's TMA descriptors
(`tl.make_tensor_descriptor`, needs sm_90), training (backward kernels), clang-built programs that ship only PTX (clang always embedded the cubin
here), STEADYLOAD on Ergo/Qwen4 (its rule-4 programs; the Ergo shape only in the unit test), the RTX PRO 6000 rows. LIBS2_PLAN: backward
convolutions (training), 1-D/3-D and beta != 0 convolutions (they keep the legacy call), cuDNN other than 9.24, other cards (the plan is
matched to the legacy bytes on each card at run time).
