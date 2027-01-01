# More library calls on the card's own libraries: cuDNN, cuFFT, cuSOLVER, cuSPARSE (round 28 part Q, patch 0073)

Branch `r28-libs2`, patch `turbo/patches/0073-libs2.patch` plus new files under `turbo/files/`. Switch `VGPU_HOST_GPU_LIBS2` (default **off**).
Rig: g5.4xlarge, one NVIDIA A10G, 16 vCPUs (AVX2, no AVX-512), driver with CUDA 13 libraries in `/usr/local/cuda/lib64`, PyTorch 2.14.1+cu130 with
cuDNN 9.24 in its wheel. Every number below was measured on that rig on 2026-12-11; nothing is estimated unless it says so.

## 1. Summary

- Patch 0061 hands cuBLAS products to the card's real cuBLAS. For every other library the shim computes on the host, also in turbo with a card. A
  PyTorch ResNet-50 forward (batch 1, 224 x 224, random weights) takes 690 ms CPU-only and 723 ms with the card (today's default), against 10.6 ms natively: 74% of it
  is cuDNN convolution and 20% cuDNN batch normalization, both on the host.
- With `VGPU_HOST_GPU_LIBS2=1` those calls run in the card's own libraries. Median of 5 alternating rounds, call time:
  ResNet-50 forward 723 -> 141 ms (0.195), diffusion UNet step 776 -> 265 ms (0.342), in half precision 724 -> 234 ms (0.323); single convolutions
  0.011 to 0.087 of the card default, batch norm 0.15 to 0.16, FFTs 0.039 to 0.117, `eigh` 0.013, `svd` 0.124, LU 0.35 to 0.43, SpMV 0.033, CSR SpMM
  0.137. Whole-process wall time of the model runs: 0.51 (ResNet-50), 0.60 and 0.63 (UNet).
- The card's result is the card's: convolution, batch norm, FFT, LU, SVD, SpMV and SpMM outputs are **bit-identical to PyTorch run natively on the
  A10G** in 16 of the 20 handed-over micro cases (0 differing elements; the other four, `conv3x3_b8`, `solve`, `cholesky` and `eigh`, are within
  5e-06 of native in the norm). Against the simulator's own result the handed-over calls differ at rounding level, except where the
  simulator and the card choose differently (section 5). No wrong value, NaN or crash in any run.
- It is **not** faster on every row, so the switch stays off by default (section 6): `cholesky` is 1.32x slower than the card default per call (a
  library call first brings back everything the card alone holds, a cost inherited from 0061's call path that the router does not price), and a
  program that runs for 2 s pays about 0.1 to 0.2 s once for loading cuDNN and making the first plan.
- Also in the patch: an engine bug that crashed every PyTorch 2.14 convolution in every mode (section 2), and thread keys 32 to 63 for the
  namespace (section 3).

## 2. Step 0 and what decided the order

Base `r28-base` 5fe1a74e built on the rig; unit tests 79 of 80 (the one failure, `test_turbo_fp4_gemm`, is the AVX-512 case fixed by 5c4ea8bf, which
this branch has merged); the four stand-in-driver suites pass.

**An engine bug came first.** On the base, `torch.nn.functional.conv2d` on a TF32-capable profile segfaults in simple mode and in turbo:
`CUDNN_ATTR_ENGINEHEUR_RESULTS` wrote the one engine configuration PyTorch's cudnn-frontend asked for but reported a count of 2 (the TF32 engine and
engine 0); the frontend sized its list by the count and its filter read a null entry. Fix (in 0073 until the engine carries it; sent to main for the
public engine): with a result array the count is `min(requested, available)`. Test: `nvidia/tests/e2e/dnn_conv_tf32.cu` asks for one result and
prints a FAIL line when the count is not 1 (ctest `e2e_dnn_conv_tf32`): without the fix the a10g, rtx3060 and h100 steps fail, with it all five pass.
Every number in this document is with that fix in both the "before" and the "after" build (without it there is no before: the program crashes).

**Where the time goes** (the `host`, `card` and `native` columns of section 4 are the measurement; `scripts/r28-libs2/decide.py` times every leaf
module of the two models with a synchronize around it; medians of 5 rounds, ms per forward):

| model | variant | Conv2d | BatchNorm2d / GroupNorm | Linear | activation | pooling |
|---|---|---|---|---|---|---|
| resnet50 | host (CPU-only) | 500.2 | 137.6 | 3.0 | 19.9 | 15.5 |
| resnet50 | card (default) | 504.2 | 139.9 | 35.8 | 22.9 | 9.8 |
| resnet50 | libs2 | 32.5 | 32.1 | 35.9 | 21.3 | 7.4 |
| resnet50 | native | 3.6 | 2.8 | 0.1 | 1.4 | 0.0 |
| unet | host (CPU-only) | 559.9 | 109.8 (GroupNorm) | 47.4 | 13.2 | - |
| unet | card (default) | 559.7 | 111.1 | 22.8 | 13.7 | - |
| unet | libs2 | 54.6 | 107.1 | 19.9 | 13.7 | - |
| unet | native | 4.4 | 3.2 | 2.4 | 1.2 | - |

So the order is the brief's: cuDNN convolution (74% of ResNet-50, 77% of the UNet step), cuDNN batch normalization (20% of ResNet-50), then cuFFT
(108 to 131 ms a call against 0.1 natively), cuSOLVER (`eigh` 186 ms, `svd` 74 ms, LU 18 to 21 ms), cuSPARSE (8 to 21 ms). Two things the brief
expected are not library calls in PyTorch 2.14: pooling (max pool 61 ms CPU-only but 0.12 ms with the card already: PyTorch's own kernel, which
today's default sends to the card) and GroupNorm (PyTorch's own kernels; after this patch it is the largest part of the UNet step, 107 of 265 ms, and
no library hand-over can reach it).

## 3. What patch 0073 does

Switch: `VGPU_HOST_GPU_LIBS2=1` (default off: nothing below runs, no library is opened, no line is printed). Turbo with a host GPU only; exact mode
and simple mode never reach it (`lib2_wanted`, unit-tested, and stub step 5).

A library shim's routine, before its host path, describes the call to the runtime (`vgpu_turbo_lib2_call_v1`): the family, the operation, the integer
and floating parameters and the tensors it reads and writes (address, element type, dimensions, strides). The runtime does what 0061 does for a cuBLAS
product: it settles what the simulator still owes those bytes, pushes the read regions to the card (only what the card does not already hold), runs the
card library's own entry point on the card's addresses, waits (`cuCtxSynchronize`), and marks the written regions as the card's, to be pulled back when
the simulator next reads them. The shim returns at once. When the card does not take the call the shim's host path runs exactly as before.

| family | calls handed over (shim routine) | card entry point | switch |
|---|---|---|---|
| conv | graph-API convolution forward, backward data, backward filter: one plain operation of a graph (`Runner::run_op`, which is what PyTorch's `conv*d` and their gradients reach) | `cudnnConvolutionForward` / `BackwardData` / `BackwardFilter` with the algorithm `cudnnGetConvolution*Algorithm_v7` ranks first | `VGPU_HOST_GPU_LIBS2_CONV` |
| norm | `cudnnBatchNormalizationForwardInference`, `cudnnBatchNormalizationForwardTraining` (and their `Ex` forms without a fused add or activation) | the same two | `VGPU_HOST_GPU_LIBS2_NORM` |
| fft | every `cufftExec*` / `cufftXtExec` of a single- or double-precision plan on one device (1-D to 3-D, batched, advanced layouts, in place or not) | `cufftMakePlanMany64` once per shape, `cufftXtExec` | `VGPU_HOST_GPU_LIBS2_FFT` |
| solver | `cusolverDn{S,D}getrf`, `cusolverDnXpotrf`, `cusolverDnXsyevBatched`, `cusolverDn{S,D}gesvdj` (real types) | the same entry points, workspace sized by the library's own `_bufferSize` | `VGPU_HOST_GPU_LIBS2_SOLVER` |
| sparse | `cusparseSpMV`, `cusparseSpMM` on a CSR matrix (real types, host scalars, no batch) | `cusparseCreateCsr`, `cusparseSpMV` / `cusparseSpMM` | `VGPU_HOST_GPU_LIBS2_SPARSE` |

Not handed over (the host path as before): pooling and group norm (PyTorch runs its own kernels for them, not cuDNN), fused batch norm (add /
activation), vectorized or ragged cuDNN layouts, graphs of more than one operation whose result a later operation reads, half-precision and
multi-device FFT plans and plans with LTO callbacks, complex solver types, `getrs` / `potrs` / `geqrf` / `orgqr`, COO / CSC / BSR matrices
(`spmm_coo` in the table still hands its SpMM over: PyTorch converts to CSR first, and the conversion stays on the host).

### Libraries and the namespace

The card's libraries are opened in the link namespace 0061 made for the real driver (`dlmopen`), each by its path and in dependency order, so that
a library's own `dlopen` by name finds the real one already there and never the simulator's shim of the same name. Search order:
`VGPU_HOST_GPU_LIBS2_DIR`, `VGPU_HOST_GPU_LIBS_DIR`, the directory 0061 found cuBLAS in, the wheel directories beside a loaded PyTorch
(`.../nvidia/cudnn/lib`, `.../nvidia/cu13/lib`), then `$CUDA_HOME/lib64`, `/usr/local/cuda/lib64`. A family whose library is missing, lacks an entry
point, or fails to create its handle is not used (one line says why) and its calls go as before; the others are unaffected. Each family loads on its
first call (cuDNN: 0.09 s, cuFFT 0.07 s on the rig), so a program that never calls one pays nothing for it.

Per distinct shape the runtime keeps the card library's objects (cuDNN descriptors and the chosen algorithm, the cuFFT plan): `lib2_plan_key` is every
parameter except addresses and scalars. The first call of a shape pays the plan (it is not a rate sample).

### Thread keys 32 to 63

0061 sets apart 12 thread keys under 32 for the namespace's C library. cuDNN alone needs more: measured with PyTorch, with 15 set apart the namespace
ran out, 17 were not free, and with 16 cuDNN's constructor got a key over 32 that Python's copy of the C library also used, read Python's value and
crashed. So with the switch on the program's copy also reserves, at load, every free key from 32 to 63, and the namespace's copy takes exactly those.
With the switch off nothing changes (12 keys under 32, as before).

- If the program already holds keys in 32 to 63 when the shim is loaded (a shim opened late by `dlopen` rather than preloaded), those keys stay the
  program's: only keys that were free are set apart, and the namespace never takes a key outside its set. The namespace then has fewer; if it runs out,
  `r26_ns_keys_ok` sees a key outside the set after the library's load and the family is not used (the line names the counts).
- The program's own later keys come from 64 upwards (glibc has 1024).
- The runtime is linked into two shim libraries (libcudart and libcuda), so the reserving constructor runs twice; the first copy takes the block and
  leaves a mark as the main thread's value of each key, the second reads its mask from the marks. The marks are set to null (by the program's C library)
  on every thread before the namespace runs anything on it, which also makes each thread's block of values for these keys the program's to free.

### The rule (what the router is given)

Each family has its own cell in a rate book (`r28libs2_rates`, the same structure as 0061's): work units per second measured on the card (the whole
hand-over: push, library, wait) and on the host (the shim reports its host path's time through `vgpu_turbo_lib2_done_v1`). The work unit per call:

| family | work of a call |
|---|---|
| conv | multiply-adds: N x K x output points x C/groups x filter points |
| norm | elements of x |
| fft | points x log2(points of one transform) |
| solver | m n min(m, n) (LU), n^3 (Cholesky), 9 n^3 per matrix (eigen), 20 m n min(m, n) (SVD) |
| sparse | 64 x stored values (x dense columns for SpMM) |

The card is tried first for a shape class it has no rate for; after that the side with the better measured rate gets the call, and the host is
re-probed as in 0061. Until the host has been measured its rate is a ceiling per family (`VGPU_HOST_GPU_LIBS2_HOST_CEIL_<FAMILY>`). Calls under
`VGPU_HOST_GPU_LIBS2_MIN_WORK` (65,536) are not offered at all. 0067's router gates apply before the rule: under `VGPU_HOST_GPU_ROUTE=cpu`, or while
the router holds library calls aside, the call is refused and the host computes. `VGPU_HOST_GPU_LIBS2_FORCE=1` skips the rule (tests).
So the router has, per family, the two measured rates and the counts `card= host_by_rule=` in the summary; what it does not yet do is price the pull
of a result back for a simulated kernel that follows (section 6).

### Verify

`VGPU_HOST_GPU_LIBS2_VERIFY=1`: the card computes the call, the result is pulled into a side buffer, the simulator computes the same call, the
simulator's result is what the program gets, and the two are compared element by element (`host_gpu_libs2_verify: family=... calls= calls_differing=
elements= differing= differing_bytes= worst_rel= mean_rel_of_differing= worst_abs= wrong=`; `wrong` counts a NaN or infinity on one side only).
`VGPU_HOST_GPU_LOG=1` prints one line per call.

## 4. The A/B

`scripts/r28-libs2/ab.sh`: every case under five variants, 5 alternating rounds after one unrecorded warm-up round (the order rotates and reverses
each round), one process at a time, every run pinned to vCPUs 0-15 (`taskset`). Each run is a fresh process: `decide.py <case> 5` makes its inputs on
the CPU with a fixed seed, calls the operation once (first call), then 5 times with a synchronize after each (the median of the 5 is the run's
"median call"). Variants: `host` = CPU-only turbo (card hidden), `host2` = the same again (the A/A control), `card` = turbo with the card,
`VGPU_HOST_GPU_LIBS2` unset (before), `libs2` = the same with `VGPU_HOST_GPU_LIBS2=1` (after), `native` = PyTorch on the real driver, no simulator.
**Every simulator variant ran with `VGPU_HOST_GPU_ROUTE_DIR=off`** (no route table kept between runs) and `VGPU_MEMO=0`. Cells are the median over
the 5 rounds with the range; ratios are of medians; only numbers of this one A/B are compared. Raw lines: `docs/libs2-r28-data/ab.txt`.

Cases (single precision unless said; exact code: `scripts/r28-libs2/decide.py`): `conv3x3` 1x64x56x56 with 64 3x3 filters and a bias; `conv1x1`
1x256x56x56 to 64; `conv7x7s2` 1x3x224x224 to 64, stride 2; `conv3x3_f16` the first in half precision; `conv3x3_b8` batch 8; `convT` transposed,
1x128x28x28, 4x4, stride 2; `bn_eval` / `bn_train` BatchNorm2d over 8x64x56x56; `maxpool` 8x64x112x112 (a control: not a library call); `fft1d` /
`ifft1d` 2^20 complex points; `rfft2` 4x512x512 real; `fftn3` 64^3 complex; `solve` (16 right-hand sides), `cholesky`, `lu` 512x512; `svd`
(`svdvals`), `eigh` (`eigvalsh`), `qr` 256x256 (`qr` is a control: its routines are not handed over); `spmv`, `spmm_csr` (16 dense columns),
`spmm_coo` on a 100,000 x 100,000 matrix with 10^6 stored values; `resnet50` a ResNet-50 forward, batch 1, random weights; `unet` one step of a small
latent-diffusion UNet (1x4x32x32, three levels of 128 / 256 / 256 channels, attention at the two lower ones), `unet_f16` the same in half precision.

### median call, ms: median of 5 rounds (range)

| case | host | host2 | card | libs2 | native | libs2 / card | libs2 / host | host2 / host |
|---|---|---|---|---|---|---|---|---|
| conv3x3 | 18.4 (18-19.3) | 18.4 (17.9-18.6) | 17.8 (17.4-18.1) | 1.56 (1.54-1.58) | 0.0511 (0.0494-0.0563) | 0.087 | 0.085 | 0.998 |
| conv1x1 | 14.7 (14.6-14.8) | 14.5 (14.5-14.8) | 14.7 (14.6-14.8) | 0.343 (0.325-0.351) | 0.0352 (0.0348-0.0365) | 0.023 | 0.023 | 0.991 |
| conv7x7s2 | 14.3 (14-14.4) | 14.1 (14.1-14.3) | 14.3 (14.1-14.5) | 0.761 (0.74-0.819) | 0.057 (0.0563-0.0609) | 0.053 | 0.053 | 0.991 |
| conv3x3_f16 | 18.2 (17.8-18.6) | 18.5 (18-18.8) | 17.1 (16.5-17.3) | 0.915 (0.9-0.939) | 0.0698 (0.064-0.0889) | 0.054 | 0.050 | 1.016 |
| conv3x3_b8 | 158 (157-158) | 157 (156-158) | 157 (156-158) | 1.69 (1.6-1.72) | 0.147 (0.146-0.155) | 0.011 | 0.011 | 0.994 |
| convT | 11.1 (11.1-11.2) | 11.1 (11.1-11.3) | 11.1 (11.1-11.2) | 0.369 (0.359-0.378) | 0.054 (0.0533-0.0594) | 0.033 | 0.033 | 1.000 |
| bn_eval | 8.74 (8.63-8.87) | 8.73 (8.65-8.78) | 8.65 (8.59-8.79) | 1.38 (1.35-1.41) | 0.0605 (0.06-0.0671) | 0.160 | 0.158 | 0.999 |
| bn_train | 11.9 (11.7-12) | 11.9 (11.7-12) | 12 (11.8-12.1) | 1.82 (1.78-1.83) | 0.0917 (0.0912-0.104) | 0.152 | 0.153 | 1.005 |
| maxpool | 60.9 (57.8-61.1) | 61 (60.8-61.1) | 0.123 (0.122-0.124) | 0.131 (0.127-0.134) | 0.117 (0.115-0.119) | 1.066 | 0.002 | 1.001 |
| fft1d | 111 (108-125) | 124 (108-126) | 125 (110-126) | 4.85 (4.79-4.93) | 0.104 (0.103-0.105) | 0.039 | 0.044 | 1.117 |
| ifft1d | 128 (115-130) | 128 (127-170) | 131 (115-132) | 6.87 (6.71-6.91) | 0.136 (0.134-0.136) | 0.052 | 0.054 | 0.998 |
| rfft2 | 29.5 (29.4-29.5) | 29.4 (29.2-29.6) | 29.3 (28.8-29.4) | 1.44 (1.42-1.46) | 0.0466 (0.0463-0.047) | 0.049 | 0.049 | 0.998 |
| fftn3 | 10.1 (9.88-10.7) | 10 (9.87-10.6) | 10.1 (9.96-10.6) | 1.18 (1.18-1.2) | 0.0336 (0.0326-0.0345) | 0.117 | 0.117 | 0.995 |
| solve | 21 (20.9-21.1) | 21 (20.9-21.1) | 27.6 (27.5-27.8) | 11.8 (11.6-11.9) | 1.44 (1.44-1.45) | 0.426 | 0.562 | 0.999 |
| cholesky | 7.53 (7.25-7.66) | 7.37 (7.24-7.77) | 14.1 (14-14.1) | 18.6 (18.3-18.8) | 0.287 (0.282-0.296) | 1.319 | 2.464 | 0.979 |
| svd | 74.3 (73.9-78.7) | 74.2 (73.9-74.5) | 74 (73.5-74.6) | 9.21 (9.18-9.22) | 8.89 (8.87-8.91) | 0.124 | 0.124 | 0.999 |
| eigh | 186 (179-190) | 179 (179-181) | 178 (178-189) | 2.29 (2.29-2.3) | 1.96 (1.96-1.97) | 0.013 | 0.012 | 0.967 |
| qr | 4.23 (4.17-4.38) | 4.22 (4.12-4.33) | 4.28 (4.16-4.63) | 4.62 (4.23-4.75) | 1.01 (1-1.01) | 1.079 | 1.092 | 0.999 |
| lu | 18.2 (18.2-18.3) | 18.3 (18.1-18.5) | 24.9 (24.8-25) | 8.78 (8.69-8.81) | 1.17 (1.17-1.18) | 0.352 | 0.483 | 1.006 |
| spmv | 8.09 (8-8.11) | 8.07 (8.05-8.3) | 8.25 (8.22-8.32) | 0.269 (0.256-0.278) | 0.0615 (0.0602-0.062) | 0.033 | 0.033 | 0.998 |
| spmm_csr | 21.1 (20.8-21.4) | 21.3 (21.1-21.4) | 21.6 (21.1-21.7) | 2.95 (2.88-3.17) | 0.229 (0.229-0.232) | 0.137 | 0.140 | 1.010 |
| spmm_coo | 40 (39.2-41) | 40.1 (38.9-40.2) | 68.7 (68.7-70) | 59.9 (58.3-60.5) | 0.368 (0.367-0.369) | 0.871 | 1.496 | 1.002 |
| resnet50 | 690 (685-692) | 688 (687-690) | 723 (721-727) | 141 (139-144) | 10.6 (10.5-11.1) | 0.195 | 0.204 | 0.998 |
| unet | 798 (792-798) | 795 (793-798) | 776 (769-778) | 265 (264-266) | 16.9 (16.1-17) | 0.342 | 0.332 | 0.996 |
| unet_f16 | 744 (743-747) | 742 (742-746) | 724 (719-726) | 234 (231-235) | 16.7 (16.4-17.4) | 0.323 | 0.314 | 0.997 |

### process wall time, s: median of 5 rounds (range)

| case | host | host2 | card | libs2 | native | libs2 / card | libs2 / host | host2 / host |
|---|---|---|---|---|---|---|---|---|
| conv3x3 | 1.83 (1.82-1.86) | 1.84 (1.83-1.86) | 1.99 (1.98-2) | 2.2 (2.19-2.22) | 2.09 (2.07-2.11) | 1.104 | 1.200 | 1.003 |
| conv1x1 | 1.79 (1.78-1.81) | 1.79 (1.78-1.79) | 1.94 (1.93-1.96) | 2.06 (2.05-2.06) | 2.05 (2.05-2.07) | 1.061 | 1.149 | 0.999 |
| conv7x7s2 | 1.8 (1.8-1.81) | 1.8 (1.79-1.83) | 1.94 (1.94-1.97) | 2.1 (2.09-2.12) | 2.08 (2.08-2.11) | 1.083 | 1.167 | 1.001 |
| conv3x3_f16 | 1.84 (1.82-1.84) | 1.84 (1.82-1.85) | 1.98 (1.97-2) | 2.19 (2.17-2.21) | 2.07 (2.06-2.07) | 1.107 | 1.192 | 1.000 |
| conv3x3_b8 | 2.71 (2.69-2.72) | 2.69 (2.68-2.7) | 2.83 (2.82-2.85) | 2.19 (2.17-2.21) | 2.08 (2.06-2.11) | 0.773 | 0.807 | 0.994 |
| convT | 1.77 (1.76-1.79) | 1.77 (1.76-1.78) | 1.91 (1.9-1.92) | 2.06 (2.04-2.07) | 2.06 (2.04-2.07) | 1.080 | 1.164 | 1.001 |
| bn_eval | 1.8 (1.79-1.82) | 1.8 (1.79-1.83) | 1.95 (1.94-1.97) | 2.02 (2.01-2.04) | 1.99 (1.98-1.99) | 1.037 | 1.121 | 0.995 |
| bn_train | 1.84 (1.83-1.84) | 1.84 (1.83-1.86) | 1.98 (1.97-1.99) | 2.05 (2.04-2.06) | 2.02 (1.99-2.03) | 1.035 | 1.115 | 1.000 |
| maxpool | 2.22 (2.2-2.23) | 2.22 (2.21-2.23) | 1.91 (1.9-1.92) | 1.91 (1.91-1.92) | 2.01 (1.99-2.01) | 1.001 | 0.859 | 0.997 |
| fft1d | 2.55 (2.51-2.61) | 2.63 (2.52-2.65) | 2.78 (2.7-2.8) | 2.05 (2.04-2.07) | 2 (1.99-2) | 0.738 | 0.805 | 1.031 |
| ifft1d | 2.65 (2.58-2.67) | 2.65 (2.63-2.89) | 2.84 (2.74-2.85) | 2.09 (2.08-2.11) | 2 (2-2.01) | 0.734 | 0.787 | 0.998 |
| rfft2 | 1.91 (1.9-1.92) | 1.91 (1.9-1.92) | 2.05 (2.04-2.07) | 1.97 (1.95-2) | 1.96 (1.94-1.97) | 0.965 | 1.035 | 1.004 |
| fftn3 | 1.78 (1.77-1.79) | 1.78 (1.77-1.79) | 1.92 (1.91-1.93) | 1.96 (1.95-1.99) | 1.94 (1.93-1.95) | 1.022 | 1.104 | 1.002 |
| solve | 1.93 (1.91-1.94) | 1.92 (1.91-1.93) | 2.21 (2.2-2.23) | 2.15 (2.12-2.16) | 2.1 (2.09-2.13) | 0.970 | 1.113 | 0.996 |
| cholesky | 1.81 (1.8-1.82) | 1.82 (1.8-1.82) | 2.11 (2.1-2.12) | 2.15 (2.15-2.17) | 2.07 (2.06-2.09) | 1.020 | 1.190 | 1.004 |
| svd | 2.2 (2.18-2.21) | 2.18 (2.17-2.19) | 2.38 (2.37-2.39) | 2.02 (2.02-2.04) | 2.12 (2.11-2.13) | 0.847 | 0.917 | 0.990 |
| eigh | 2.86 (2.82-2.89) | 2.82 (2.8-2.84) | 3.01 (3.01-3.07) | 2 (1.99-2.01) | 2.1 (2.1-2.11) | 0.663 | 0.699 | 0.987 |
| qr | 1.78 (1.77-1.81) | 1.77 (1.77-1.79) | 1.98 (1.98-2) | 1.98 (1.97-2.01) | 2.08 (2.06-2.1) | 0.999 | 1.111 | 0.995 |
| lu | 1.87 (1.86-1.87) | 1.87 (1.86-1.88) | 2.16 (2.15-2.17) | 2.09 (2.09-2.09) | 2.07 (2.06-2.09) | 0.968 | 1.120 | 1.000 |
| spmv | 1.93 (1.91-1.94) | 1.92 (1.92-1.94) | 2.08 (2.07-2.08) | 2.17 (2.14-2.2) | 2.12 (2.1-2.12) | 1.042 | 1.124 | 0.997 |
| spmm_csr | 2.04 (2.03-2.06) | 2.04 (2.03-2.06) | 2.23 (2.22-2.24) | 2.24 (2.23-2.25) | 2.17 (2.15-2.18) | 1.008 | 1.099 | 1.000 |
| spmm_coo | 2.18 (2.18-2.18) | 2.18 (2.17-2.2) | 2.46 (2.45-2.49) | 2.5 (2.49-2.53) | 2.15 (2.13-2.18) | 1.014 | 1.146 | 0.998 |
| resnet50 | 6.09 (6.06-6.13) | 6.09 (6.07-6.11) | 6.66 (6.65-6.69) | 3.39 (3.37-3.4) | 2.5 (2.49-2.51) | 0.509 | 0.557 | 0.999 |
| unet | 6.85 (6.82-6.87) | 6.84 (6.82-6.85) | 7.06 (7.02-7.09) | 4.25 (4.23-4.29) | 2.6 (2.6-2.63) | 0.602 | 0.620 | 0.998 |
| unet_f16 | 6.58 (6.55-6.59) | 6.55 (6.55-6.6) | 6.96 (6.95-6.97) | 4.37 (4.36-4.38) | 2.77 (2.77-2.79) | 0.628 | 0.664 | 0.996 |

### first call, ms: median of 5 rounds (range)

| case | host | host2 | card | libs2 | native | libs2 / card | libs2 / host | host2 / host |
|---|---|---|---|---|---|---|---|---|
| conv3x3 | 37.2 (36.8-37.9) | 37.3 (37.2-38.1) | 63.7 (63.1-64) | 311 (310-313) | 142 (141-142) | 4.886 | 8.369 | 1.003 |
| conv1x1 | 22.6 (22.4-23.6) | 22.7 (22.3-22.8) | 22.6 (22.4-23.4) | 174 (172-175) | 102 (101-103) | 7.694 | 7.705 | 1.003 |
| conv7x7s2 | 21 (20.7-21.2) | 21.1 (21-21.3) | 20.9 (20.9-21.2) | 202 (201-205) | 123 (122-123) | 9.631 | 9.608 | 1.006 |
| conv3x3_f16 | 37.9 (37.4-38.2) | 38.4 (37.6-38.8) | 63.7 (63.2-64.1) | 284 (283-286) | 116 (116-116) | 4.463 | 7.505 | 1.015 |
| conv3x3_b8 | 177 (173-178) | 175 (175-178) | 176 (175-177) | 240 (237-243) | 88.2 (88-89.2) | 1.365 | 1.356 | 0.990 |
| convT | 14.8 (14.7-15.8) | 14.9 (14.8-15.4) | 14.7 (14.5-15.7) | 171 (167-173) | 96.8 (96.5-97.5) | 11.655 | 11.536 | 1.006 |
| bn_eval | 14.4 (14.2-14.5) | 14.5 (14.2-15) | 14.5 (14-14.5) | 96.5 (96.3-97.6) | 14.5 (14.5-14.6) | 6.680 | 6.707 | 1.004 |
| bn_train | 37.1 (36.6-37.3) | 37 (36.7-37.3) | 37.1 (36.8-37.4) | 122 (120-123) | 40.9 (40.6-41.2) | 3.276 | 3.278 | 0.998 |
| maxpool | 89.4 (86-99.4) | 81.8 (81.1-88.7) | 9.82 (9.56-9.84) | 9.78 (9.47-9.79) | 1.69 (1.67-1.72) | 0.996 | 0.109 | 0.914 |
| fft1d | 221 (220-236) | 236 (220-238) | 244 (230-251) | 93.3 (92.9-93.7) | 1.72 (1.69-1.73) | 0.383 | 0.423 | 1.069 |
| ifft1d | 245 (227-246) | 245 (242-285) | 261 (244-264) | 112 (112-115) | 9.41 (9.38-9.46) | 0.431 | 0.459 | 1.003 |
| rfft2 | 32.6 (32.5-37.4) | 32.5 (32.3-33) | 32.4 (32.3-32.9) | 74 (73.5-74.4) | 1.78 (1.75-1.81) | 2.286 | 2.273 | 0.998 |
| fftn3 | 15.2 (15-15.7) | 15.2 (14.9-15.8) | 15 (14.9-15.5) | 73.4 (72.9-73.9) | 1.81 (1.78-1.85) | 4.887 | 4.830 | 0.999 |
| solve | 79.6 (79.3-79.8) | 79.7 (79.1-80.1) | 124 (123-124) | 127 (126-127) | 63.6 (63.1-64.1) | 1.024 | 1.594 | 1.000 |
| cholesky | 33.3 (33.2-33.9) | 33.2 (32.7-33.6) | 83.6 (83.4-84.1) | 104 (103-105) | 30.5 (30.3-30.5) | 1.242 | 3.119 | 0.997 |
| svd | 94.2 (90.2-95.5) | 89.9 (89.5-94) | 97.2 (92.4-97.3) | 49.4 (49.3-49.7) | 32.4 (32.4-32.6) | 0.509 | 0.525 | 0.954 |
| eigh | 205 (198-209) | 199 (198-203) | 202 (200-211) | 64.6 (64.6-64.8) | 48.8 (48.5-49) | 0.320 | 0.316 | 0.973 |
| qr | 32 (31.4-32.3) | 31.9 (31.8-32.4) | 38.2 (37.3-38.5) | 38.3 (37.8-38.5) | 26.9 (26.9-27.2) | 1.004 | 1.199 | 0.999 |
| lu | 38.7 (38.6-39.7) | 38.8 (38.4-39.2) | 83.4 (82.9-83.7) | 86.3 (86.2-88.4) | 28.4 (28.3-28.9) | 1.034 | 2.230 | 1.003 |
| spmv | 8.34 (8.26-8.66) | 8.42 (8.17-8.57) | 11.5 (11.4-12.3) | 99.7 (98.9-100) | 5.82 (5.75-5.91) | 8.657 | 11.963 | 1.010 |
| spmm_csr | 33.6 (33.3-33.9) | 33.7 (32.8-34.1) | 60.7 (60.3-61.5) | 114 (114-114) | 18.8 (18.4-19.2) | 1.878 | 3.392 | 1.004 |
| spmm_coo | 101 (100-103) | 100 (99.3-102) | 127 (127-129) | 189 (187-190) | 32.6 (32.4-33.3) | 1.486 | 1.867 | 0.991 |
| resnet50 | 745 (740-756) | 745 (743-747) | 941 (934-949) | 556 (552-567) | 282 (282-286) | 0.591 | 0.747 | 1.001 |
| unet | 947 (937-949) | 943 (940-950) | 1.12e+03 (1.12e+03-1.13e+03) | 806 (798-813) | 353 (352-356) | 0.718 | 0.851 | 0.995 |
| unet_f16 | 871 (869-875) | 875 (870-881) | 1.19e+03 (1.18e+03-1.19e+03) | 989 (987-991) | 477 (476-480) | 0.834 | 1.135 | 1.004 |

### the output against PyTorch on the card without the simulator (native), and libs2 against CPU-only: |a-b|_2 / |a|_2, differing elements of all

| case | native vs host | native vs card | native vs libs2 | host vs libs2 | wrong |
|---|---|---|---|---|---|
| conv3x3 | 2.17e-04, 200679 of 200704 | 2.17e-04, 200679 of 200704 | 0.00e+00, 0 of 200704 | 2.17e-04, 200679 of 200704 | 0 |
| conv1x1 | 8.55e-07, 196993 of 200704 | 8.55e-07, 196993 of 200704 | 0.00e+00, 0 of 200704 | 8.55e-07, 196993 of 200704 | 0 |
| conv7x7s2 | 2.18e-07, 691280 of 802816 | 2.18e-07, 691280 of 802816 | 0.00e+00, 0 of 802816 | 2.18e-07, 691280 of 802816 | 0 |
| conv3x3_f16 | 2.28e-05, 204 of 200704 | 2.28e-05, 204 of 200704 | 0.00e+00, 0 of 200704 | 2.28e-05, 204 of 200704 | 0 |
| conv3x3_b8 | 1.84e-06, 1592785 of 1605632 | 1.84e-06, 1592785 of 1605632 | 4.81e-07, 1501775 of 1605632 | 1.85e-06, 1592519 of 1605632 | 0 |
| convT | 1.65e-06, 198684 of 200704 | 1.65e-06, 198684 of 200704 | 0.00e+00, 0 of 200704 | 1.65e-06, 198684 of 200704 | 0 |
| bn_eval | 7.65e-08, 1282958 of 1605632 | 7.65e-08, 1282958 of 1605632 | 0.00e+00, 0 of 1605632 | 7.65e-08, 1282958 of 1605632 | 0 |
| bn_train | 5.82e-08, 691116 of 1605632 | 5.82e-08, 691116 of 1605632 | 0.00e+00, 0 of 1605632 | 5.82e-08, 691116 of 1605632 | 0 |
| maxpool | 0.00e+00, 0 of 1605632 | 0.00e+00, 0 of 1605632 | 0.00e+00, 0 of 1605632 | 0.00e+00, 0 of 1605632 | 0 |
| fft1d | 3.10e-07, 1925510 of 2097152 | 3.10e-07, 1925510 of 2097152 | 0.00e+00, 0 of 2097152 | 3.10e-07, 1925510 of 2097152 | 0 |
| ifft1d | 3.10e-07, 1924815 of 2097152 | 3.10e-07, 1924815 of 2097152 | 0.00e+00, 0 of 2097152 | 3.10e-07, 1924815 of 2097152 | 0 |
| rfft2 | 2.49e-07, 940052 of 1052672 | 2.49e-07, 940052 of 1052672 | 0.00e+00, 0 of 1052672 | 2.49e-07, 940052 of 1052672 | 0 |
| fftn3 | 2.36e-07, 466938 of 524288 | 2.36e-07, 466938 of 524288 | 0.00e+00, 0 of 524288 | 2.36e-07, 466938 of 524288 | 0 |
| solve | 7.91e-05, 8190 of 8192 | 7.91e-05, 8190 of 8192 | 4.93e-06, 8142 of 8192 | 7.86e-05, 8191 of 8192 | 0 |
| cholesky | 2.05e-07, 124028 of 262144 | 2.05e-07, 124028 of 262144 | 2.02e-07, 123794 of 262144 | 8.28e-08, 106923 of 262144 | 0 |
| svd | 3.04e-05, 256 of 256 | 3.04e-05, 256 of 256 | 0.00e+00, 0 of 256 | 3.04e-05, 256 of 256 | 0 |
| eigh | 9.75e-08, 161 of 256 | 9.75e-08, 161 of 256 | 1.07e-07, 158 of 256 | 1.00e-07, 148 of 256 | 0 |
| qr | 3.98e-07, 30403 of 65536 | 3.98e-07, 30403 of 65536 | 3.98e-07, 30403 of 65536 | 0.00e+00, 0 of 65536 | 0 |
| lu | 5.91e-06, 250634 of 262144 | 5.91e-06, 250634 of 262144 | 0.00e+00, 0 of 262144 | 5.91e-06, 250634 of 262144 | 0 |
| spmv | 6.25e-08, 56022 of 100000 | 6.25e-08, 56022 of 100000 | 0.00e+00, 0 of 100000 | 6.25e-08, 56022 of 100000 | 0 |
| spmm_csr | 6.45e-08, 851178 of 1600000 | 6.45e-08, 851178 of 1600000 | 0.00e+00, 0 of 1600000 | 6.45e-08, 851178 of 1600000 | 0 |
| spmm_coo | 6.22e-08, 896773 of 1600000 | 6.22e-08, 896773 of 1600000 | 0.00e+00, 0 of 1600000 | 6.22e-08, 896773 of 1600000 | 0 |
| resnet50 | 1.79e-04, 1000 of 1000 | 1.79e-04, 1000 of 1000 | 2.36e-05, 998 of 1000 | 1.78e-04, 1000 of 1000 | 0 |
| unet | 6.29e-04, 4096 of 4096 | 6.25e-04, 4096 of 4096 | 6.20e-04, 4096 of 4096 | 5.53e-04, 4095 of 4096 | 0 |
| unet_f16 | 1.25e-03, 3247 of 4096 | 1.26e-03, 3231 of 4096 | 1.27e-03, 3261 of 4096 | 1.25e-03, 3205 of 4096 | 0 |

### verify (VGPU_HOST_GPU_LIBS2_VERIFY=1): every card call against the simulator's result of the same call

| case | family | calls | calls differing | elements | differing | worst relative | mean relative of differing | worst absolute | wrong |
|---|---|---|---|---|---|---|---|---|---|
| conv3x3 | conv | 6 | 6 | 1204224 | 1204140 | 0.238 | 0.00121 | 0.00164 | 0 |
| conv1x1 | conv | 6 | 6 | 1204224 | 1181958 | 0.00033 | 1.89e-06 | 4.77e-06 | 0 |
| conv7x7s2 | conv | 6 | 6 | 4816896 | 4147680 | 0.000153 | 5.91e-07 | 1.91e-06 | 0 |
| conv3x3_f16 | conv | 6 | 6 | 1204224 | 4572 | 0.000976 | 0.000535 | 0.00195 | 0 |
| conv3x3_b8 | conv | 6 | 6 | 9633792 | 9555114 | 0.000752 | 4.09e-06 | 1.67e-05 | 0 |
| convT | conv | 6 | 6 | 1204224 | 1192104 | 0.000736 | 3.63e-06 | 1.19e-05 | 0 |
| bn_eval | norm | 6 | 6 | 9633792 | 7697748 | 1.32e-07 | 8.35e-08 | 4.77e-07 | 0 |
| bn_train | norm | 6 | 6 | 9635328 | 4147425 | 3.65e-05 | 8.8e-08 | 4.77e-07 | 0 |
| fft1d | fft | 6 | 6 | 12582912 | 11553060 | 0.000223 | 1.19e-06 | 0.00195 | 0 |
| ifft1d | fft | 6 | 6 | 12582912 | 11548890 | 0.000239 | 1.19e-06 | 0.00195 | 0 |
| rfft2 | fft | 6 | 6 | 6316032 | 5640312 | 0.000169 | 1.03e-06 | 0.000488 | 0 |
| fftn3 | fft | 6 | 6 | 3145728 | 2801628 | 0.000168 | 9.19e-07 | 0.000854 | 0 |
| solve | solver | 6 | 6 | 1575942 | 1503804 | 0.00409 | 7.58e-06 | 0.000992 | 0 |
| cholesky | solver | 6 | 6 | 1572870 | 641538 | 7.12e-06 | 2.53e-07 | 5.72e-06 | 0 |
| svd | solver | 6 | 6 | 394758 | 394752 | 5.17 | 0.994 | 5 | 0 |
| eigh | solver | 6 | 6 | 394758 | 198258 | 403 | 1.2 | 321 | 0 |
| lu | solver | 6 | 6 | 1575942 | 1503804 | 0.00409 | 7.58e-06 | 0.000992 | 0 |
| spmv | sparse | 6 | 6 | 600000 | 336132 | 3.74e-05 | 2.53e-07 | 1.91e-06 | 0 |
| spmm_csr | sparse | 6 | 6 | 9600000 | 5107068 | 5.23e-05 | 2.17e-07 | 2.86e-06 | 0 |
| spmm_coo | sparse | 6 | 6 | 9600000 | 5380638 | 3.67e-05 | 2.42e-07 | 1.91e-06 | 0 |
| resnet50 | conv | 318 | 318 | 66683904 | 61839594 | 0.309 | 0.000152 | 0.000325 | 0 |
| resnet50 | norm | 222 | 222 | 62619648 | 50035578 | 1.32e-07 | 8.36e-08 | 2.38e-07 | 0 |
| unet | conv | 300 | 300 | 20471808 | 20085777 | 0.0073 | 1.12e-05 | 3.14e-05 | 0 |
| unet_f16 | conv | 300 | 300 | 20471808 | 138337 | 0.00187 | 0.000596 | 0.000977 | 0 |

Reading the timing tables:

- **A/A control** (`host2 / host`): 0.967 to 1.016 on the call time, except `fft1d` at 1.117, whose host runs fall in two groups (108 to 111 and 124
  to 126 ms) in every variant that computes it on the host; its `libs2` range (4.79 to 4.93 ms) is far outside either. Differences under about 3% are
  not resolved by this A/B.
- **Call time, rows that get faster** (`libs2 / card` under 0.9): all six convolutions, both batch norms, the four FFTs, `solve`, `lu`, `svd`,
  `eigh`, `spmv`, `spmm_csr`, `spmm_coo` (0.871: only its SpMM is handed over, the COO to CSR conversion is not) and the three models.
- **Call time, rows that get slower**: `cholesky` 14.1 -> 18.6 ms (1.32; and 2.46 against CPU-only, where today's card default is already 1.87).
  The factorization itself takes 0.5 ms on the card (log lines). The rest: before a library call the runtime brings back everything the card alone
  holds (0061's `lib_call` does the same before a cuBLAS product): 263.2 MiB came back in a 5-call run against 135.4 MiB with the solver family off
  (`VGPU_HOST_GPU_LOG=1`, one run each), that is about 25 MiB more a call, from PyTorch's own kernels around the factorization, which today's default
  puts on the card. The same cost is in `solve` and `lu` (still faster overall) and in every model row.
  `maxpool` (a control, nothing handed over) 0.123 -> 0.131 ms (1.066, ranges do not overlap): 8 microseconds a call that I did not trace; the one
  thing the switch changes for such a program is the thread-key reservation. `qr` (a control) 1.079 with overlapping ranges.
- **Process wall time**: the model rows 0.51 to 0.63; `eigh`, `fft1d`, `ifft1d`, `conv3x3_b8`, `svd` 0.66 to 0.85. The short micro cases (about 2 s
  of process, almost all of it Python and PyTorch start-up) are 0.97 to 1.11: the first call of a family loads its library (cuDNN 0.09 s, cuFFT
  0.07 s) and the first call of a shape makes its plan (the first `conv3x3` call takes 311 ms against 63.7 ms with the card default and 37.2 ms CPU-only; natively it takes 142 ms: see the first-call table), which 5 fast calls do
  not win back. Against CPU-only the same rows are 1.10 to 1.20 because turbo with a card starts the driver (also true of `card`).

Reading the error tables:

- `native vs libs2` = 0 differing elements for 16 of the 20 handed-over micro cases: through the card's own library the simulator returns exactly what the card
  returns to PyTorch without the simulator. `conv3x3_b8` differs at 4.8e-07 (the legacy entry point ranks another algorithm first for that shape than
  the graph API does natively); `cholesky`, `eigh`, `solve` and the models differ because other operations of the case still run in the simulator.
- `native vs host`: the simulator's own results are within 1e-6 of the card except `conv3x3` (2.2e-04: the simulator computes it as TF32, the card
  ranks FP32 Winograd first), `solve` / `svd` (different algorithms) and the models.
- Verify (against the simulator, call by call): `wrong` is 0 everywhere. The large rows are expected and are not errors: `conv3x3` and ResNet-50
  (worst relative 0.24 and 0.31 on elements near zero, mean 1.2e-3 and 1.5e-4: TF32 against FP32 as above), half precision (one unit in the last
  place of a half, 4 in 1,000 elements), and `svd` / `eigh`, where the comparison is element by element over memory that is not comparable (these
  cases ask for values only, and the routine then leaves its own scratch in the input matrix, which is most of the compared bytes). For those two the
  meaningful check is the native column: `svd` identical, `eigh` 1.07e-07.

## 5. What the card's bits are

The card runs the library's own routine with the algorithm the library ranks first, so results are the card's and may differ from the simulator's:

- convolution: `cudnnGetConvolution*Algorithm_v7`'s first supported algorithm whose workspace is under 1 GiB; math type `CUDNN_DEFAULT_MATH` when the
  simulator's plan chose the TF32 engine (PyTorch's `allow_tf32`, on by default), `CUDNN_FMA_MATH` otherwise, `CUDNN_TENSOR_OP_MATH` for 16-bit
  tensors. `VGPU_HOST_GPU_LIBS2_CONV_MATH=<n>` overrides (measuring only).
- everything else: the same entry point the program called, same parameters.

The verify switch reports the difference per family; section 4's tables are its output for every timed row.

## 6. Default, and what the router needs

Recommended default: **`VGPU_HOST_GPU_LIBS2` off** (as shipped in this patch). The rule for this wave is "on only when faster on every row or when
the router can price it": `cholesky` is slower, and short programs pay the library load. Recommended use today: set it for PyTorch convolutional
models, FFT, `eigh` / `svd` and sparse products, where the gain is 3x to 90x a call.

What would let it be on by default, in order:

1. **The settle before a library call** (`r28libs2_call`, copied from 0061's `lib_call`: when the card alone holds anything, all of it comes back
   first). Bringing back only what overlaps the call's regions would remove the `cholesky` regression and part of every model row. It is 0061's cost
   too (the brief's `gemm_bf16_small` regression has the same shape), so it belongs to the router part or a follow-up on both paths. Not done here.
2. **A price for the first call** (library load and plan): the rule treats a new shape as unknown and tries the card; a router that knows the load
   costs 0.07 to 0.09 s and a plan up to 0.3 s could keep a program with few library calls on the host.
3. The per-family rates this patch measures are in the summary (`host_gpu_libs2: family=... card= host_by_rule= card_s= lib_s= host_s=`) for the
   router to read; `VGPU_HOST_GPU_ROUTE=cpu` and the router's hold already keep these calls on the host.

## 7. A hazard in 0061's namespace found on the way: the environment (not fixed here)

The namespace's C library is a second copy of libc. At its load it takes the address of the program's environment array as its own `environ`. It
never learns of a later change. The program's `setenv`, when it adds a variable, may move the array:

1. the array a process starts with is on the stack and is never freed: the namespace's copy reading it later sees stale but valid strings;
2. the first `setenv` that adds a variable copies the array to the heap; the next one that adds a variable `realloc`s that heap array, which may free
   the old block;
3. a namespace loaded between 1 and 2 holds the heap array of step 1, and after step 2 its `getenv` walks freed memory.

Seen once, by my own doing: a first version of the key reservation called `setenv` in the shim's constructor (which made the array a heap array before
the namespace's load); PyTorch's import then added variables while the starter thread was in the real driver's `cuInit`, and the process died in

    #0 __GI_getenv (name="CUDA_DEVICE_ORDER")   (the namespace's libc)
    #1..#7 libcuda.so.1, cuInit
    #8 vgpu::hostgpu::Runtime::Impl::begin_start()::{lambda()#1}

Every run with `VGPU_HOST_GPU_LOG=1` (9 of 9), none of 5 without it, none under gdb (timing). 0073 does not call `setenv` any more, and the crash is
gone (every run of sections 4 and 5). The hazard itself is 0061's and remains for a program that adds environment variables on its own before and
after the namespace's load, on any thread, while a namespace library reads the environment (the driver at `cuInit`, cuDNN and cuBLAS at their first
calls). Without the constructor `setenv` I did not reproduce it: the starting array is the stack's, and one program `setenv` only makes the namespace's
view stale. A repro needs two growing `setenv`s around the namespace's load; a C program that does `setenv("A","1",1)` first thing in `main`, starts
turbo (first CUDA call), then adds a few hundred variables in a loop while a second thread makes cuBLAS products should show it; I did not build it.

A fix would be small (the namespace's `environ`, found with `dlsym(ns_libc, "environ")`, pointed at a private copy the runtime refreshes under its
lock before each namespace call) but it touches every namespace entry and wants its own test, so it is left for the PR #26 follow-up, as main asked.

## 8. Tests and proofs

All on the rig, on a clean build of commit 14620efe (the branch with every code file of this patch; later commits change only this document, its
data and `scripts/r28-libs2/`), against the base build 5fe1a74e. The A/B of section 4 ran on the development build of the same runtime sources; a 3-round repeat of four rows on the clean build agrees
(`docs/libs2-r28-data/spot/table.md`: `libs2 / card` 0.091 `conv3x3`, 1.352 `cholesky`, 0.013 `eigh`, 0.200 `resnet50`, against 0.087, 1.319, 0.013
and 0.195).

| proof | result |
|---|---|
| 140 program files, simple mode and CPU-only turbo, base against the branch (`scripts/r28-libs2/prove.sh`, which is `scripts/r27/prove65.sh` with the build names as arguments: 16 programs and the 19 `bench_turbo` kernels, D2H hash and counters) | files=140 different=0, no empty hash file, no non-zero exit on either side |
| the switch in simple mode and in CPU-only turbo (`decide.py` output hash with and without `VGPU_HOST_GPU_LIBS2=1`) | `conv3x3`, `fft1d`, `spmv`, `resnet50`: the same hash in all four (simple, simple with the switch, CPU-only turbo, CPU-only turbo with the switch) |
| turbo unit tests, the workflow's own target list and `-R` expression (`scripts/r28-libs2/unit.sh`) | 81 of 81 pass, among them the new `test_turbo_r28_libs2` (8 cases: regions, masks, merged regions, switches off by default and per family, never in exact or simple mode, library files and search list, plan key, filter format); the base has 79 of 80 (`test_turbo_fp4_gemm`, fixed by 5c4ea8bf) |
| stand-in-driver suites (`scripts/r28-libs2/stubs.sh`) | 5 of 5 PASS: `run_host_gpu_multi_stub`, `run_host_gpu_stub`, `run_host_gpu_alt_stub`, `run_host_gpu_vmm_stub` and the new `run_host_gpu_r28_libs2_stub` |
| `e2e_dnn_conv_tf32` with the heuristics-count check | 5 of 5 steps ok on the branch; on the base with the new check the a10g, rtx3060 and h100 steps fail |
| `turbo/tools/check.sh`, `turbo/tools/apply.sh` | "turbo layer reproduces public resolved (615 files checked)"; the patch applies after 0067 and the resolved tree equals the tree that was built |

The new stub test (`nvidia/tests/e2e/run_host_gpu_r28_libs2_stub.sh`, in the workflow's stub job) needs no card: the stand-in driver goes into the
namespace as the real one does, and stand-in libraries in `VGPU_HOST_GPU_LIBS2_DIR` "compute" a transform as input plus one. It checks: switch unset
= mode-off output and no line; forced = both calls in the stand-in library and its result reaches the program (card=2, one plan); verify = the
simulator's output kept, 2 calls compared, all differing, none wrong; a refused plan = counted, host computes; family switch off, exact mode, a
library without the entry points = nothing on the card; the measured rule tries the card first. The stand-in driver gained `cuMemAlloc_v2` /
`cuMemFree_v2` behind `-DSTUB_CARD_ALLOC`, so the other suites' driver is unchanged. The stub test covers the common path (namespace load, push, run,
pull, verify, refusal) with the cuFFT family; the cuDNN, cuSOLVER and cuSPARSE runners are covered by the card runs of section 4 only.

CI wiring (`.github/workflows/turbo.yml`): `test_turbo_r28_libs2` in the unit step's target list and `-R` expression; the stub job builds
`vgpucufft` and runs the new script after `run_host_gpu_stub.sh`.

## 9. Not tested, not done

- One card (A10G, sm_86), one PyTorch (2.14.1+cu130), cuDNN 9.24, CUDA 13 libraries. No Hopper or Blackwell card, no cuDNN 8, no CUDA 12 libraries
  (the file names in `lib2_files` are the 13-toolkit ones: `libcufft.so.12`, `libcusolver.so.12`, `libcusparse.so.12`, `libnvJitLink.so.13`).
- Training: backward data and backward filter convolutions and batch-norm training are handed over and `bn_train` is timed, but no backward pass of a
  model was run; `convT` exercises backward data only.
- Real model weights: the models run with random weights (no weights downloaded, none committed).
- 3-D convolutions, grouped and dilated convolutions beyond what the two models contain (the UNet has none grouped; ResNet-50 none): the code passes
  them through, no case times them.
- Double precision for every family, complex FFT in double, advanced (strided) FFT layouts, in-place real transforms: handled in the code, not timed
  or compared; the stub test covers single-precision batched C2C only.
- The cuDNN legacy convolution entry points (`cudnnConvolutionForward` called by a program directly) are not hooked: only the graph API, which is
  what PyTorch uses. Fused batch norm, pooling, activation, softmax, RNN: not handed over.
- `getrs`, `potrs`, `geqrf`, `orgqr`, the batched and complex solver routines, COO / CSC / BSR sparse formats, SpGEMM: not handed over.
- Several cards: the plans and handles are per runtime; no multi-card run was made.
- The 8 microseconds on `maxpool` with the switch on was not traced.
- The settle before a library call (section 6, item 1) and the environment hazard (section 7) are described, not fixed.
- The route table was off in every timed variant; no run with a learned route table.
- Ollama and the other round-28 workloads were not run with the switch on (they make no call of these libraries).
