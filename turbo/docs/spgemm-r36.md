# Sparse work on the card's cuSPARSE (round 36 part W7)

Patch 0186, `VGPU_HOST_GPU_LIBS2_MORE_SPARSE=1`, off by default; it needs `VGPU_HOST_GPU_LIBS2_MORE` (part J5, patch 0174), which became a default on r36-pr2 during this work, so the switch is enough by itself. Measured on one A10G (sm_86, driver 620.70.10,
8 vCPUs), PyTorch with CUDA 13, 2026-12-24. "Native" is the same program on the real driver. Everything is measured unless a sentence says otherwise.

## Result

- A sparse product (`m @ m`, 8,192 rows, 8 entries a row): 0.583 ms a step; 5.87 with 0174 alone, 100 with neither switch, 0.458 native. The largest one tried: 7.1 ms against 459, native 6.94.
- `cusparseSpSV_solve` and `cusparseSpSM_solve` run on the card: twenty solves after one analysis take 4.9 ms against 62.8, native 3.5.
- Of the 296 sparse checks native repeats its own bytes in 177 (last run). 174 of those have native's bytes with the switch and 54 with 0174 alone (34 with neither, on the tree before 0174 was a default).
  Two of the other three pass their scalars in device memory, which stays on the host. The third, `spsv.f64.i32.coo`, differs by 1.2e-17; native did not repeat itself there in the earlier runs, and did in the last.
- J5's 140 library cases: of the 134 in which native repeats itself 106 have native's bytes, before and after; on the last tree 113, before and after. The others are dense linear algebra, not sparse.

## Why the product can stay on the card

0174 ran the whole product at `cusparseSpGEMM_compute`, read it back, and wrote it out at `cusparseSpGEMM_copy`, because the program allocates the result only after it has been told the size.
`scripts/r36-w7-spgemm/probe.py` and `probe2.py` asked the card's own library where the product is in between:

| changed between compute and copy | does the result change? |
|---|---|
| A's values, A's column indices | no |
| the first (work estimation) buffer overwritten | no |
| the second (compute) buffer overwritten | yes |
| the scalar given to copy | yes: copy scales with it (found by the check, not by the probes) |

So the runtime keeps that buffer and the card's descriptor under a ticket the shim's descriptor holds. `_copy` writes the program's arrays on the card, and they come back only if the
program reads them. The solves are alike: after the analysis a solve reads the analysis buffer and the right-hand side, not the matrix.

## What the patch does

- **Kept state**: SpGEMM compute and copy; SpSV and SpSM analysis, solve and `updateMatrix`. At most 256 descriptors at once (further ones take 0174's path). Buffers are reused; up to 8 blocks or 1 GiB lie idle.
- **Offered whole**: SpMV and SpMM for COO and CSC and mixed dense layouts, `cusparseSDDMM`, `SparseToDense`, `DenseToSparse`. CSR SpMV and SpMM were on the card already.
- **By name, through 0174's flat calls**: `Csr2cscEx2`, `Xcsrgeam2Nnz` and `csrgeam2` (PyTorch's sum of CSR matrices), `Xcoosort`, `Xcsrsort`.
- **Copies**: PyTorch copies these results with `cudaMemcpy`, device to device. `VGPU_HOST_GPU_THIN` copies on the card only when it holds both sides; otherwise the result came back through the host.
  A copy of 16 KiB or more now also goes to the card when only the source is there, once the process has used the card's cuSPARSE. This alone took the CSR sum from 4.1 to 0.80 ms (single runs).
- `cusparseSpGEMM_getNumProducts` counts when asked; before, every work estimation copied both operands to the host to count.

If the card refuses a copy, the host makes the product again from the operands the program passes; if it refuses a solve, the host solves from the matrix.

## Timed rows

Taken on the tree at r36-pr2 0e89aa974, where 0174 was off unless set; five of them again on the last tree (`rows-merged.tsv`): the switch's rows are within 3% of these.
ms a step: the median of 5 kept rounds [min, max], after 2 warm ones, a process each, order rotated. `rows.sh`, `sp36.py`; A/A is the same variant a second time in the rotation. "Unset" and "defaults 0"
(`VGPU_HOST_GPU_DEFAULTS=0`) are one run each. "Gain" is LIBS2_MORE over SPARSE. Cases from `spsv` on that torch has no call for go to the library through ctypes, as CuPy does.

| case | native | A/A | LIBS2_MORE | A/A | with SPARSE | A/A | gain | of native | unset | defaults 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| gemm_8k_d8 | 0.458 [0.451, 0.472] | 0.457 | 5.874 [5.835, 5.943] | 5.883 | 0.583 [0.573, 0.611] | 0.590 | 10.1 | 1.27 | 100 | 107 |
| gemm_64k_d4 | 0.520 [0.513, 0.528] | 0.524 | 14.7 [14.2, 14.8] | 14.8 | 0.655 [0.634, 0.659] | 0.635 | 22.4 | 1.26 | 181 | 187 |
| gemm_16k_d32 | 6.944 [6.940, 6.945] | 6.940 | 459 [454, 464] | 457 | 7.105 [7.086, 7.123] | 7.097 | 64.6 | 1.02 | 3486 | 3572 |
| spsv | 1.089 [1.083, 1.093] | 1.088 | 3.099 [3.083, 3.126] | 3.083 | 1.164 [1.158, 1.179] | 1.158 | 2.7 | 1.07 | 3.112 | 3.119 |
| spmv | 0.061 [0.060, 0.062] | 0.060 | 0.207 [0.203, 0.209] | 0.203 | 0.203 [0.202, 0.211] | 0.206 | 1.0 | 3.33 | 0.205 | 5.144 |
| spmm | 0.189 [0.188, 0.190] | 0.189 | 0.231 [0.230, 0.239] | 0.229 | 0.230 [0.228, 0.236] | 0.229 | 1.0 | 1.22 | 0.235 | 15.0 |
| gcn_train | 1.677 [1.668, 1.704] | 1.664 | 2.678 [2.648, 2.739] | 2.725 | 2.741 [2.700, 2.750] | 2.706 | 1.0 | 1.63 | 10.8 | 342 |
| gcn2_train | 1.291 [1.277, 1.300] | 1.294 | 4.551 [4.534, 4.575] | 4.609 | 2.188 [2.140, 2.234] | 2.187 | 2.1 | 1.69 | 20.7 | 205 |
| gemm_read | 0.693 [0.692, 0.702] | 0.695 | 6.763 [6.693, 6.901] | 6.902 | 1.016 [1.013, 1.032] | 1.046 | 6.7 | 1.47 | 102 | 105 |
| gemm_use | 1.497 [1.494, 1.504] | 1.498 | 77.3 [77.2, 77.3] | 77.3 | 1.834 [1.821, 1.863] | 1.863 | 42.1 | 1.23 | 245 | 289 |
| spsv_solves | 3.502 [3.497, 3.508] | 3.498 | 62.8 [62.5, 63.2] | 62.7 | 4.884 [4.873, 5.023] | 4.911 | 12.9 | 1.39 | 63.7 | 62.3 |
| spsm | 1.241 [1.240, 1.251] | 1.251 | 7.891 [7.777, 8.112] | 7.895 | 1.325 [1.308, 1.330] | 1.307 | 6.0 | 1.07 | 7.947 | 7.868 |
| torch_trisolve | 1.046 [1.045, 1.047] | 1.047 | 2.819 [2.784, 2.902] | 2.876 | 1.157 [1.150, 1.167] | 1.157 | 2.4 | 1.11 | 2.855 | 2.824 |
| csr_add | 0.634 [0.632, 0.641] | 0.637 | 53.4 [52.9, 66.0] | 53.3 | 0.804 [0.791, 0.814] | 0.800 | 66.4 | 1.27 | 82.9 | 89.4 |
| sampled_addmm | 0.194 [0.193, 0.196] | 0.193 | 31.6 [31.0, 32.4] | 31.5 | 0.284 [0.278, 0.286] | 0.278 | 111.4 | 1.46 | 35.4 | 31.0 |
| spmv_f64 | 0.072 [0.071, 0.073] | 0.072 | 0.279 [0.278, 0.294] | 0.285 | 0.277 [0.276, 0.289] | 0.283 | 1.0 | 3.85 | 0.285 | 5.813 |
| spmv_coo | 0.141 [0.139, 0.142] | 0.141 | 0.252 [0.245, 0.254] | 0.255 | 0.249 [0.245, 0.256] | 0.254 | 1.0 | 1.77 | 3.187 | 21.5 |
| spmm_coo | 0.296 [0.296, 0.298] | 0.297 | 0.382 [0.377, 0.385] | 0.375 | 0.379 [0.369, 0.386] | 0.388 | 1.0 | 1.28 | 2.788 | 61.5 |
| spmm_csc | 1.906 [1.904, 1.912] | 1.913 | 12.9 [12.8, 13.0] | 12.9 | 3.028 [3.016, 3.071] | 3.015 | 4.3 | 1.59 | 13.1 | 163 |
| spmv_csc | 0.083 [0.081, 0.085] | 0.083 | 10.5 [10.4, 10.5] | 10.5 | 0.130 [0.130, 0.137] | 0.137 | 80.4 | 1.57 | 10.7 | 10.5 |
| to_dense | 0.330 [0.329, 0.332] | 0.330 | 127 [94.6, 141] | 136 | 0.387 [0.382, 0.391] | 0.385 | 327.6 | 1.17 | 135 | 136 |
| to_sparse | 0.221 [0.218, 0.223] | 0.221 | 31.2 [31.0, 31.3] | 31.0 | 0.375 [0.373, 0.389] | 0.380 | 83.2 | 1.70 | 31.3 | 31.2 |
| csr2csc | 0.339 [0.335, 0.342] | 0.338 | 24.1 [24.0, 24.5] | 24.2 | 0.410 [0.396, 0.413] | 0.402 | 58.7 | 1.21 | 24.3 | 24.3 |
| coosort | 5.826 [5.818, 5.834] | 5.829 | 155 [154, 157] | 155 | 6.022 [5.998, 6.031] | 6.022 | 25.8 | 1.03 | 154 | 155 |

| case | native, A/A | LIBS2_MORE | with SPARSE | A/A | unset | launches card / simulator, SPARSE | refused |
|---|---|---|---|---|---|---|---|
| gemm_8k_d8 | same | same | same | same | 3.5e-09 | 146 / 4 | 0 |
| gemm_64k_d4 | same | same | same | same | 5.4e-10 | 149 / 1 | 0 |
| gemm_16k_d32 | same | same | same | same | 1.1e-08 | 146 / 4 | 0 |
| spsv | same | 1.6e-08 | same | same | 1.6e-08 | 24 / 1 | 0 |
| spmv | same | same | same | same | same | 0 / 0 | 0 |
| spmm | 9.0e-10 | 1.0e-09 | 1.0e-09 | 9.3e-10 | 9.8e-10 | 24 / 1 | 0 |
| gcn_train | same | same | same | same | 6.8e-09 | 2124 / 1 | 0 |
| gcn2_train | 1.3e-08 | 1.2e-08 | 1.2e-08 | 1.2e-08 | 1.5e-08 | 1144 / 6 | 0 |
| gemm_read | same | same | same | same | 3.5e-09 | 146 / 4 | 0 |
| gemm_use | 1.6e-09 | 2.8e-09 | 2.0e-09 | 3.6e-09 | 8.8e-09 | 346 / 4 | 0 |
| spsv_solves | same | 1.1e-07 | same | same | 1.1e-07 | 1000 / 1 | 0 |
| spsm | same | 1.6e-08 | same | same | 1.6e-08 | 24 / 1 | 0 |
| torch_trisolve | same | 1.6e-08 | same | same | 1.6e-08 | 0 / 0 | 0 |
| csr_add | same | same | same | same | same | 197 / 3 | 0 |
| sampled_addmm | same | 7.5e-08 | same | same | 7.5e-08 | 24 / 1 | 0 |
| spmv_f64 | same | same | same | same | same | 0 / 0 | 0 |
| spmv_coo | same | same | same | same | same | 99 / 1 | 0 |
| spmm_coo | 2.1e-10 | 2.1e-10 | same | same | 2.1e-10 | 149 / 1 | 0 |
| spmm_csc | 7.9e-10 | 7.7e-10 | 9.5e-10 | 9.6e-10 | 8.4e-10 | 711 / 14 | 0 |
| spmv_csc | 7.1e-08 | 8.6e-08 | 7.3e-08 | 7.4e-08 | 8.6e-08 | 24 / 1 | 0 |
| to_dense | same | same | same | same | same | 25 / 0 | 0 |
| to_sparse | same | 1.4e+00 | same | same | 1.4e+00 | 74 / 1 | 0 |
| csr2csc | same | same | same | same | same | 72 / 3 | 0 |
| coosort | same | same | same | same | same | 26 / 1 | 0 |

`to_sparse` differs on the host by order only: the card's library leaves the columns of a row unsorted, the host sorts them (its arrays equal a CPU reference's). With the switch the order is native's.
`gemm_use`, `gcn2_train`, `spmm`, `spmm_csc` and `spmv_csc` differ from native by no more than about what native differs from itself.

## What is still slow

- `spmv` (0.20 ms against 0.06) and `spmv_f64`: on the card before this part too. What is left is turbo's own cost for a library call, which this part did not touch.
- `gcn_train` (2.7 against 1.7) is unchanged: its products were on the card with 0174. The rest is launches, part V7's subject.
- `spmm_csc`: 14 of 725 launches run in the simulator, all as too small; most of the step is PyTorch's own conversion kernels.

## No regression

Both switches on, 2 warm + 5 kept. Data: `docs/spgemm-r36-data/noreg.tsv`.

| program | native | off | off, A/A | on | on, A/A |
|---|---|---|---|---|---|
| resnet18, torch.compile, 50 calls, ms a call | 1.140 | 1.564 | 1.572 | 1.491 | 1.487 |
| resnet18, 2,000 calls | 1.118 | 1.474 | 1.457 | 1.466 | 1.475 |
| mini-B prefill, s | 0.596 | 0.460 | 0.458 | 0.457 | 0.462 |
| mini-B decode of 32 tokens, s | 1.169 | 1.958 | 1.959 | 1.952 | 1.963 |

resnet18's outputs have native's bytes and mini-B's tokens are native's, in every variant.

## Proofs

On the rig, 685be23f0 (this branch with r36-pr2 d94662524 merged) against d94662524:

- unit tests 197 of 197, the new `test_turbo_spkeep_r36` among them; stand-in suites 20 ok, 0 failed, with the switches unset and with both on;
- the 140 files (no card): 0 different with the switches unset, `DEFAULTS=0`, and both on;
- `check.sh`: 615 files checked; `turbo-lint: ok`, 147 patches apply. 0190 applies after 0186 only since 0186's summary call moved into `r36lm_summary`.

r36-pr2 moved once more (0189, cuBLAS workspace settings) after this. It is merged, and the layer applies with it; that tree was not built.
The timed rows were taken before the last merges: `rows.tsv` and `noreg.tsv` on the first tree, `rows-merged.tsv` and `libcheck140.tsv` on 3f1928e9d.

## Not covered

- Host path as before: scalars in device memory, half precision, mixed types, batched matrices, BSR and ELL, `SpGEMMreuse`, a product with `beta * C`, the older incomplete factorisations and `gtsv`.
- Not tested: other cards (sm_120 above all), several devices, CuPy itself (it did not start here; its calls were made through ctypes), many host threads, and a card so full that the idle buffers matter.
  They are freed when this part's own allocation fails, not when another allocation of the runtime's does.
- `VGPU_HOST_GPU_LIBS2_VERIFY` does not check these calls: in a verify run none of them is offered, and the host computes them.

Recommendation: a candidate for a default. No program measured got slower and every repeatable result is native's. Before that, one confirmation on an sm_120 card, as for LIBS2_MORE.

Data: `docs/spgemm-r36-data/` (`rows.tsv`, `rows-merged.tsv`, `spcheck.tsv`, `libcheck140-before-merge.tsv`, `libcheck140.tsv`, `noreg.tsv`). Scripts: `scripts/r36-w7-spgemm/`.
