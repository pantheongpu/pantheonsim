# Why trained weights left native's, and how to get native's bytes

Round 36 wave 7, part A7, patch 0189. A10G (driver 620.70.10), PyTorch 2.14.1+cu130, cuBLAS 13.1.1.3, simulated profile `nvidia/a10g`. 0189 has no switch.

- **Native repeats itself** bit for bit in deterministic mode, on every tensor of every step of the four models, TF32 off and on. So the difference was turbo's.
- **The first differing call** of the CNNs with TF32 off is a fully connected layer's `cublasLtMatmul`. (With TF32 on, the resnets' is a convolution; section 2 has every case.) The card ran it, with native's inputs, but turbo did not pass on the workspace limit
  the program had set (1 MiB; turbo offered 32 MiB). cuBLASLt then cuts the 512-deep sum into 5 parts instead of 4 and rounds differently. 0189 passes the program's
  settings on.
- **Native's bytes are now reachable.** With 0189 and three switches that already exist (`VGPU_HOST_GPU_LIBS_SAME=1 VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_CONVPLAN=1`), resnet18,
  resnet50, convnext_tiny and a small transformer end 10 training steps with every weight tensor equal to native's. The same switches without 0189 do not get there.
- **With the switches unset, weights still differ after 0189**, for the reasons in section 2. The size of the drift after 10 steps does not change.
- **The size of the drift is the network's.** Native with one weight of the last layer moved by its last bit ends 1.2 from itself on resnet50, as turbo does (section 4).
- 0189 also fixes a **crash**: a program that set environment variables while turbo was starting the driver died in 30 of 30 runs, now in none (section 5).

## 1. Tracing it

`det36.py` trains with `use_deterministic_algorithms`, `cudnn.deterministic`, benchmark off and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, on one fixed batch (so no data loader is
involved). It hashes every activation, loss, gradient and weight of each step, or every operator's inputs and outputs. resnet18, TF32 off, 3 steps, 735 tensors:

| run | tensors that differ from native's | first |
|---|---|---|
| native again | 0 | - |
| turbo before 0189 | 547 | step 0, output of the fully connected layer (12,645 of 16,000 elements, 1.5e-7) |
| the same, limit forced to 1 MiB | 542 | step 0, backward `mm` (16, 1000) x (1000, 512), 8.2e-7 |
| the same, and no first calls on the simulator, and CONVPLAN=1 | **0** | - |

The differing call and its arguments, from cuBLASLt's own log on both sides: 512x1000 transposed by 512x16, bias epilogue, `COMPUTE_32F`, null stream. The inputs were
equal, so batch-norm statistics, optimiser kernels and earlier layers are ruled out. Native: limit 1 MiB, tile 64x32, 4 parts. Turbo: limit 32 MiB, tile 32x32, 5 parts.
The `cublasGemm` calls had the same workspace on both sides (`:4096:8` is 32 MiB) and picked the same algorithms. Both sides used the same cuBLAS build.

## 2. All the causes, and what decides each

| cause | where it shows | what removes it |
|---|---|---|
| cuBLASLt's preference was dropped (cuBLAS: `cublasSetWorkspace`'s size) | forward fully connected layers | **0189, always on** |
| the first calls of a new cuBLAS shape run in the simulator while the card's kernel loads (`LIBS_WARM`) | backward `mm` | `VGPU_HOST_GPU_LIBS_SAME=1` |
| small products stay on the CPU by the measured rule | the transformer's `bmm` | `VGPU_HOST_GPU_LIBS_SAME=1` |
| cuDNN picks its own convolution algorithm (part N6) | TF32 on: the first 3x3 forward convolution; TF32 off: backward convolutions | `VGPU_HOST_GPU_CONVPLAN=1` |
| small kernels run in the simulator, whose softmax is not the card's to the last bit | the transformer's softmax (4.5e-8) | `VGPU_HOST_GPU_ALL=1` |

The CNNs did not need `ALL=1` in the runs of 1 to 3 steps made without it (resnet18 and resnet50 TF32 off, convnext_tiny TF32 off and on). No new switch was added: the ones above cover it, and they
choose where work runs, which has a cost for some programs. Whether any becomes a default is not decided here.

The first differing operator on its own inputs, by model (`first-difference.md`):

| model | TF32 | before 0189 | after 0189, switches unset | after 0189, the three switches |
|---|---|---|---|---|
| resnet18 | 0 | addmm #108 `[(1000,), (16, 512), (512, 1000)]`, 1.5e-07 | mm #117 `[(16, 1000), (1000, 512)]`, 8.2e-07 | none of 399 |
| resnet18 | 1 | convolution #8 `[(16, 64, 56, 56), (64, 64, 3, 3)]` | convolution #8 `[(16, 64, 56, 56), (64, 64, 3, 3)]` | none of 399 |
| resnet50 | 0 | addmm #279 `[(1000,), (16, 2048), (2048, 1000)]`, 2.5e-07 | mm #288 `[(16, 1000), (1000, 2048)]`, 7.8e-07 | none of 1005 |
| resnet50 | 1 | convolution #13 `[(16, 64, 56, 56), (64, 64, 3, 3)]` | convolution #13 `[(16, 64, 56, 56), (64, 64, 3, 3)]` | none of 1005 |
| convnext_tiny | 0 | addmm #114 `[(384,), (3136, 1536), (1536, 384)]` | mm #304 `[(16, 1000), (1000, 768)]`, 7.7e-07 | none of 1434 |
| convnext_tiny | 1 | addmm #65 `[(192,), (12544, 768), (768, 192)]` | convolution #103 `[(16, 192, 28, 28), (384, 192, 2, 2), (384,)]` | none of 1434 |
| gpt | 0 | bmm #18 `[(32, 64, 64), (32, 64, 64)]`, 1.1e-07 | bmm #18 `[(32, 64, 64), (32, 64, 64)]`, 1.1e-07 | none of 515 |
| gpt | 1 | addmm #6 `[(768,), (512, 256), (256, 768)]`, 6.1e-07 | bmm #18 `[(32, 64, 64), (32, 64, 64)]`, 2.9e-04 | none of 515 |

## 3. Ten steps against native

Weight tensors with native's bytes, worst relative difference of a tensor (2-norms), and ms a step (median of 5 kept after 2 warm [min, max]; each value is 10 steps). Two
runs each, a / b. Native was run twice and repeated itself in every row.

| model | TF32 | CONVPLAN | before 0189 | after 0189 | before, `LIBS_SAME=1 ALL=1` | after, `LIBS_SAME=1 ALL=1` |
|---|---|---|---|---|---|---|
| resnet18 | 0 | unset | 20 / 20 of 122, 3.2e-02 / 3.1e-02 | 20 / 20 of 122, 3.2e-02 / 3.0e-02 | not run | 20 / 20 of 122, 2.9e-02 / 2.9e-02 |
| resnet18 | 0 | 1 | 20 / 20 of 122, 3.1e-02 / 3.1e-02 | 20 / 20 of 122, 2.9e-02 / 2.9e-02 | 20 / 20 of 122, 3.0e-02 / 3.0e-02 | **122 of 122**, 0 |
| resnet18 | 1 | unset | 20 / 20 of 122, 9.1e-02 / 8.7e-02 | 20 / 20 of 122, 1.0e-01 / 8.6e-02 | not run | 20 / 20 of 122, 9.0e-02 / 9.9e-02 |
| resnet18 | 1 | 1 | 20 / 20 of 122, 7.2e-02 / 7.2e-02 | 20 / 20 of 122, 7.2e-02 / 7.2e-02 | 20 / 20 of 122, 7.6e-02 / 7.6e-02 | **122 of 122**, 0 |
| resnet50 | 0 | unset | 53 / 53 of 320, 1.2e+00 / 1.2e+00 | 53 / 53 of 320, 1.3e+00 / 1.2e+00 | not run | 53 / 53 of 320, 1.2e+00 / 1.2e+00 |
| resnet50 | 0 | 1 | 53 / 53 of 320, 1.2e+00 / 1.2e+00 | 53 / 53 of 320, 1.2e+00 / 1.2e+00 | 53 / 53 of 320, 1.2e+00 / 1.2e+00 | **320 of 320**, 0 |
| resnet50 | 1 | unset | 53 / 53 of 320, 1.5e+00 / 1.5e+00 | 53 / 53 of 320, 1.5e+00 / 1.5e+00 | not run | 53 / 53 of 320, 1.5e+00 / 1.5e+00 |
| resnet50 | 1 | 1 | 53 / 53 of 320, 1.3e+00 / 1.3e+00 | 53 / 53 of 320, 1.4e+00 / 1.4e+00 | 53 / 53 of 320, 1.4e+00 / 1.4e+00 | **320 of 320**, 0 |
| convnext_tiny | 0 | unset | 40 / 36 of 182, 6.3e-07 / 7.0e-07 | 38 / 38 of 182, 6.3e-07 / 7.3e-07 | not run | 40 / 40 of 182, 3.9e-07 / 3.2e-07 |
| convnext_tiny | 0 | 1 | 37 / 37 of 182, 5.8e-07 / 5.8e-07 | 36 / 36 of 182, 6.5e-07 / 6.5e-07 | 38 / 38 of 182, 4.1e-07 / 4.1e-07 | **182 of 182**, 0 |
| convnext_tiny | 1 | unset | 18 / 19 of 182, 2.2e-04 / 2.0e-04 | 18 / 18 of 182, 2.3e-04 / 2.4e-04 | not run | 18 / 18 of 182, 1.9e-04 / 2.1e-04 |
| convnext_tiny | 1 | 1 | 18 / 18 of 182, 1.9e-04 / 1.9e-04 | 18 / 18 of 182, 2.1e-04 / 2.1e-04 | 18 / 18 of 182, 1.9e-04 / 1.9e-04 | **182 of 182**, 0 |
| gpt | 0 | unset | 7 / 7 of 41, 2.1e-07 / 2.1e-07 | 7 / 7 of 41, 2.1e-07 / 2.1e-07 | not run | **41 of 41**, 0 |
| gpt | 0 | 1 | 7 / 7 of 41, 2.1e-07 / 2.1e-07 | 7 / 7 of 41, 2.1e-07 / 2.1e-07 | 7 / 7 of 41, 1.5e-07 / 1.5e-07 | **41 of 41**, 0 |
| gpt | 1 | unset | 0 / 0 of 41, 1.3e-04 / 1.3e-04 | 0 / 0 of 41, 1.2e-04 / 1.2e-04 | not run | **41 of 41**, 0 |
| gpt | 1 | 1 | 0 / 0 of 41, 1.3e-04 / 1.3e-04 | 0 / 0 of 41, 1.2e-04 / 1.2e-04 | 0 / 0 of 41, 1.2e-04 / 1.2e-04 | **41 of 41**, 0 |

ms a step:

| model | TF32 | CONVPLAN | native | before 0189 | after 0189 | after, `LIBS_SAME=1 ALL=1` |
|---|---|---|---|---|---|---|
| resnet18 | 0 | unset | 21.67 [21.67, 21.68] | 19.99 [19.98, 20.00] / 19.99 [19.97, 20.00] | 19.99 [19.98, 20.01] / 19.99 [19.98, 20.05] | 20.00 [19.98, 20.07] / 19.99 [19.97, 20.01] |
| resnet18 | 0 | 1 | 21.67 [21.67, 21.68] | 22.38 [22.36, 22.50] / 22.31 [22.30, 22.37] | 22.34 [22.33, 22.36] / 22.33 [22.31, 22.36] | 22.34 [22.31, 22.35] / 22.33 [22.32, 22.34] |
| resnet18 | 1 | unset | 18.38 [18.38, 18.39] | 19.39 [19.39, 19.39] / 19.40 [19.37, 19.44] | 19.37 [19.37, 19.39] / 19.36 [19.35, 19.41] | 19.39 [19.35, 19.40] / 19.36 [19.34, 19.39] |
| resnet18 | 1 | 1 | 18.38 [18.38, 18.39] | 19.07 [19.02, 19.10] / 19.04 [19.01, 19.06] | 19.06 [19.03, 19.07] / 19.07 [19.05, 19.09] | 19.06 [19.02, 19.08] / 19.04 [19.01, 19.06] |
| resnet50 | 0 | unset | 89.56 [89.56, 89.61] | 63.29 [63.27, 63.30] / 63.29 [63.26, 63.33] | 63.34 [63.33, 63.38] / 63.28 [63.23, 63.30] | 63.26 [63.23, 63.32] / 63.23 [63.22, 63.24] |
| resnet50 | 0 | 1 | 89.56 [89.56, 89.61] | 89.26 [89.23, 89.30] / 89.26 [89.24, 89.34] | 89.27 [89.22, 89.30] / 89.26 [89.24, 89.29] | 89.23 [89.21, 89.25] / 89.23 [89.23, 89.27] |
| resnet50 | 1 | unset | 54.79 [54.78, 54.79] | 55.49 [55.46, 55.50] / 55.47 [55.47, 55.49] | 55.50 [55.46, 55.52] / 55.49 [55.47, 55.50] | 55.45 [55.45, 55.49] / 55.51 [55.49, 55.64] |
| resnet50 | 1 | 1 | 54.79 [54.78, 54.79] | 55.55 [55.53, 55.58] / 55.55 [55.54, 55.61] | 55.54 [55.53, 55.58] / 55.56 [55.55, 55.59] | 55.58 [55.55, 55.63] / 55.54 [55.52, 55.59] |
| convnext_tiny | 0 | unset | 127.63 [127.51, 128.01] | 149.77 [149.34, 150.02] / 150.11 [149.65, 150.16] | 149.64 [149.42, 149.96] / 149.64 [149.51, 150.14] | 149.87 [149.74, 150.09] / 149.85 [149.53, 150.03] |
| convnext_tiny | 0 | 1 | 127.63 [127.51, 128.01] | 138.38 [138.10, 138.82] / 138.33 [137.93, 138.67] | 138.03 [137.92, 138.47] / 138.38 [138.14, 138.53] | 138.55 [137.87, 138.82] / 138.37 [138.19, 138.80] |
| convnext_tiny | 1 | unset | 77.50 [77.47, 77.51] | 142.50 [142.49, 142.85] / 142.41 [142.30, 142.78] | 142.76 [142.48, 143.07] / 142.49 [142.11, 142.61] | 142.32 [142.00, 142.52] / 141.97 [141.83, 142.12] |
| convnext_tiny | 1 | 1 | 77.50 [77.47, 77.51] | 86.67 [86.62, 86.82] / 86.63 [86.60, 86.69] | 86.30 [86.24, 86.34] / 86.55 [86.40, 86.65] | 86.42 [86.38, 86.45] / 86.24 [86.18, 86.27] |
| gpt | 0 | unset | 5.77 [5.64, 5.81] | 10.47 [10.18, 16.87] / 10.39 [10.23, 20.26] | 11.08 [10.71, 17.84] / 10.48 [10.15, 67.61] | 8.02 [7.99, 8.06] / 7.62 [7.59, 7.72] |
| gpt | 0 | 1 | 5.77 [5.64, 5.81] | 10.25 [10.16, 20.39] / 10.54 [10.18, 15.24] | 10.13 [10.01, 16.40] / 10.26 [10.23, 16.87] | 7.98 [7.96, 8.00] / 7.69 [7.66, 7.70] |
| gpt | 1 | unset | 6.06 [6.05, 6.09] | 10.74 [10.66, 21.20] / 10.61 [10.19, 16.95] | 10.38 [10.25, 17.67] / 10.13 [10.03, 17.75] | 7.70 [7.69, 7.75] / 7.84 [7.79, 7.85] |
| gpt | 1 | 1 | 6.06 [6.05, 6.09] | 10.65 [10.54, 17.91] / 10.64 [10.51, 20.59] | 9.99 [9.90, 19.14] / 10.32 [10.16, 17.98] | 7.88 [7.84, 7.89] / 7.83 [7.75, 7.91] |

- With `CONVPLAN=1`, runs a and b show the same worst difference in every row; unset, the CNNs' differ between runs.
- 0189 does not slow a step: the before and after columns agree within the spread of the A/A pairs or within 0.4 ms (convnext_tiny); the transformer's runs have wide ranges.
- `LIBS_SAME=1 ALL=1` do not slow a step either, against the same CONVPLAN setting, and the transformer gets faster (about 10.4 to 7.8 ms). First steps were not compared.
- resnet18 and resnet50 with TF32 off are slower with `CONVPLAN=1` than without (22.3 against 20.0 ms, 89.3 against 63.3) because native's deterministic choice is
  the slower algorithm: native takes 21.7 and 89.6 ms.

## 4. Why resnets end so far away

Native against native, with one weight of the last layer changed before training (`perturb.md`):

| model | TF32 | change | tensors with the same bytes | worst relative difference |
|---|---|---|---|---|
| resnet18 | 0 | 1 unit in the last place | 20 of 122 | 3.2e-2 |
| resnet50 | 0 | 1 unit in the last place | 53 of 320 | 1.2 |
| resnet18 | 1 | 0.1 percent | 20 of 122 | 7.7e-2 |
| resnet50 | 1 | 0.1 percent | 53 of 320 | 1.4 |

(With TF32 on, one unit in the last place is rounded away inside the product and stays at 1e-10, so a larger change was used.) These are the sizes seen under turbo. The worst
tensors are always batch-norm biases. They start at zero, so after 10 small steps they consist only of accumulated gradient; that this is why they stand out is an
inference, not measured. A relative difference of 1 there says little about whether a run is wrong; the bytes, or the first step, do.

## 5. The crash in getenv

The driver lives in a link namespace with its own C library, which started with the address of the program's array of environment variables. glibc frees that array when a
program sets a new variable, and the driver's `cuInit`, on turbo's start thread, then read freed memory. Part C7 met the same crash importing JAX and TensorFlow.

0189 gives the namespace a private copy, array and strings, that nothing frees. The program's thread takes it just before the start thread is made.
`run_host_gpu_r36_setenv_card.sh`, 30 runs each:

| program | before | after | native |
|---|---|---|---|
| the thread that calls CUDA also sets variables | 30 of 30 crashed | **0 of 30** | 0 of 30 |
| a second thread sets variables without a pause | 30 of 30 crashed | 0 of 30 | 7 of 30 crashed |

The driver started in all 30 runs of each "after" cell. An earlier run of the second program shared one route table between its runs, so the router had learned to stay on the
CPU: there 8 of 30 still crashed after the fix, and the driver had started in only 4. Those 8 were not traced.

Against the points raised on part C7's version:

- **Strings.** Copied, so a string that a program gave `putenv` and then frees does no harm. The exceptions are turbo's own two entries (`EnvSlot`), which are shared on
  purpose: they never move, and turbo changes their name in place to show them to the driver.
- **Later changes.** The driver and its libraries do not see variables set after the start began. A program that sets, say, `CUBLAS_WORKSPACE_CONFIG` after that still has
  it honoured where the program passes the size itself, as PyTorch does.
- **The copy itself.** Another thread can be in `setenv` while it is made. The array is read through the kernel (`process_vm_readv`), which cannot fault, and read again until
  two readings agree. Where a container forbids that call a plain copy is made, with the old small race.
- **What is left.** Turbo's own `getenv` calls, and native CUDA's, take no lock either. A thread that sets variables without a pause can still kill either.

## 6. What 0189 does

- `cublasLtMatmulPreferenceSetAttribute` keeps the attributes. The heuristic marks the algorithm it returns with their number (the last 16 of its 64 bytes, unused by the
  shim), and `cublasLtMatmul` reads the mark back and gives the card's heuristic the same preference. A null algorithm is passed on as null with the program's workspace size.
  An algorithm without a mark runs as before.
- cuBLAS calls (products, triangular solves, the routines called by name) use a card handle with the program's workspace size. Handles that never got one share a second
  handle that never got one either.
- The persistent helper gets the same fields; its protocol number is 3, so an older helper is not reused.
- Outside turbo, or with the card's libraries off, algorithms stay all zeros as before.

Limits:

- Sizes above turbo's own workspace (32 MiB, `VGPU_HOST_GPU_LIBS_WS_MIB`) are cut to it. In a native probe 128 and 512 MiB gave the bits of 32 MiB on the shapes read, not on every possible one.
- cuBLAS's atomics mode is still not passed on. No call here set it.
- The card's cuBLAS is looked for in `VGPU_HOST_GPU_LIBS_DIR`, `$CUDA_HOME` and `/usr/local/cuda`, not in PyTorch's own wheel. Here they are the same build. On a machine
  where they are not, bits may differ; point `VGPU_HOST_GPU_LIBS_DIR` at the wheel's directory.

## 7. Tests and proofs

- Unit test `test_turbo_libsettings_r36`. Card tests, which SKIP without a card, PyTorch and a licence: `run_host_gpu_r36_train_card.sh` (resnet18, 3 deterministic steps, TF32
  off and on, all state and losses equal to native's) and `run_host_gpu_r36_setenv_card.sh`.
  The training test passes on the final tree and fails on the tree before 0189, where all four of its turbo runs crash (section 5).
- After a last merge (r36-pr2 d94662524, patch 0188) the unit tests, stand-in suites and both card tests passed again; the 140-file proof and the rows were not repeated.
- On the branch merged with r36-pr2 8d07a858c (patches 0190 and 0193): 196 unit tests pass, 20 stand-in suites pass, and the 140-file proof shows no difference with the
  switches unset, with `VGPU_HOST_GPU_DEFAULTS=0`, and with `LIBS_SAME=1 CONVPLAN=1` (`proofs.md`). 0189 has no switch of its own to turn on.
- `apply.sh`: no patch fails to apply. `check.sh`: 615 files. `turbo-lint: ok`.
- The rows of section 3 were taken on the first tree with 0189. They were repeated on two later ones, the second being the tree of the proofs above, with `LIBS_SAME=1 ALL=1 CONVPLAN=1`:
  every weight tensor had native's bytes in every run, at the same speeds (convnext_tiny with TF32 on: 86.6 to 87.7 ms against 86.2 to 86.4; `ten-steps-merged.md`).

Not tested: other cards, AMP (fp16) training, more than one GPU, data loaders with workers, dropout, optimisers other than SGD with momentum, the persistent helper on a card,
and runs longer than 10 steps for the weights.

Scripts: `scripts/r36-w7-addmm/`. Data: `docs/addmm-r36-data/`.
