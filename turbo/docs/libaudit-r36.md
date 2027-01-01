# Library calls the turbo layer computes on the host (round 36 part J5)

Patch 0174, `VGPU_HOST_GPU_LIBS2_MORE=1`, off by default when written, on since turbo/docs/round36.md, "Defaults proved together". Measured on one A10G (sm_86, driver 620.70, 8 vCPUs), PyTorch with CUDA 13, 2026-12-23. "Native" is the same
program on the real driver. Everything below is measured unless a sentence says it is inferred.

## What was asked and what came out

Part D4 found ResNet training 29 to 42 times slower than native because one cuDNN routine was computed on the host. This part looked for others like it.

- No library routine runs as simulator kernels: each one is on the card's library, or computed on the host with its operands copied, or touches no device memory.
- 53 (program, routine) pairs of the workload set reached a host-computed routine. The worst were cuDNN's recurrent passes: LSTM training took 14.0 s a step against 8.3 ms.
- With the switch on, 29 of the 31 timed programs are faster, by 1.15 to 2,266 times. The other two wait on batch-norm backward, which is D4's.
- Not every program gets close to native: see "What is still slow".

## The audit

`scripts/r36-w5-libaudit/audit.py` reads the machine code of the built shims: the call graph of each exported entry and which runtime exports it reaches. Full tables:
`docs/libaudit-r36-data/audit.tsv` (before this patch) and `audit-0174.tsv` (with it, before 0167). It is static: "card" means the entry can offer itself to the card, not that it does for every type.

| library | card | card with 0174 | host | host with 0174 | no device memory |
|---|---|---|---|---|---|
| cuDNN | 6 | 15 | 44 | 35 | 170 |
| cuBLAS | 44 | 126 | 651 | 569 | 52 |
| cuBLASLt | 1 | 1 | 0 | 0 | 34 |
| cuSPARSE | 2 | 5 | 207 | 204 | 251 |
| cuFFT | 7 | 7 | 8 | 8 | 38 |
| cuSOLVER | 6 | 46 | 288 | 248 | 277 |
| cuRAND | 0 | 0 | 11 | 11 | 16 |
| NPP | 0 | 0 | 6,644 | 6,644 | 1,122 |

Before this patch the "card" entries of cuFFT, cuSOLVER and cuSPARSE still went to the host for half-precision (cuFFT) or complex types.

## What programs reach

`survey.sh` ran the cases of `lib36.py` natively and in turbo, then again under an entry-point tracer (`libtrace.py`, no change to the shims). `steps-base.tsv` has a line a program,
`calls-base.tsv` a line a routine: calls, ms and MiB read and written a step. The tracer adds to the ms there; the timed rows below ran without it.
torchvision inference, transformers, `torch.rand` and dropout reach no host-computed routine that matters. CuPy could not be measured: its wheel links the CUDA runtime statically and
fails under the simulated driver (error 103). NPP was not measured: no program of the set uses it.

## What 0174 adds

- cuDNN: recurrent passes (LSTM, GRU, RNN; bidirectional, projected, packed, dropout), CTC loss, grid sampler, affine grid.
- cuBLAS: gemm, gemv and dot in the types that were left, strided products, batched LU, inverse, solve and QR.
- cuSOLVER: QR and its Q, Cholesky solve, LU solve, batched Cholesky, gesvd, gesvda, batched Jacobi SVD, symmetric and Hermitian eigenproblems.
- cuSPARSE: COO to CSR and back, SpGEMM, complex SpMV and SpMM. cuFFT: half precision.

Most use one by-name call: the shim gives the routine's name and arguments, the runtime does the coherence and the call. `_DNN=0` and `_FLAT=0` take one half out.
The line `host_gpu_libs2_more` counts the calls by name.

### Two faults found on the way

- **Thread keys.** `libcudnn_graph` takes 39 of the thread keys set apart for the driver's namespace and `libnvJitLink` (cuSOLVER, cuSPARSE, cuFFT) 38; 44 were set apart. A program
  that used cuDNN and then one of those lost the later libraries, on the base too, and one process with the switch on crashed in `libnvJitLink` at its end. Part E4 found the same shortage
  at the same time; its patch 0168 (keys to 127) is what the tree has, and 0174 needs it. With it a program of all seven families uses 84 of 108.
- **Batched SVD without vectors.** The card's `gesvdjBatched` was given null U and V and the card's context was lost, with the data only it held. That null pointers are the reason is inferred: the fault went away with real ones. The shim now passes the program's own
  pointers and leaves the call on the host when they are null.

## Timed rows

ms a step, median [min, max] of 5 kept rounds after 2 warm ones, a process each, order rotated. "Error" is the worst relative error of the results against native ("same": every byte;
"steps": not comparable, the slow variant stops after fewer training steps). "Defaults 0" is one run with every turbo default off. Launch counts and refusals: `rows.tsv`.
These rows are from the tree before 0167, 0168 and 0170 were merged; the tables after this one repeat some on the merged trees.

| program | native | off | off, A/A | on | on, A/A | off/on | on/native | error off | error on | defaults 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| LSTM_eval | 2.72 [2.72, 2.73] | 6824 [6785, 6920] | 6828 [6804, 6925] | 3.01 [2.99, 3.02] | 3 [3, 3.01] | 2266 | 1.11 | 2.3e-07 | same | 6799 |
| BiLSTM_train | 17 [16.9, 17] | 39619 [39148, 39692] | 39756 [39371, 40018] | 20.6 [20.5, 20.6] | 20.6 [20.5, 20.6] | 1927 | 1.21 | steps | same | 39848 |
| LSTM_train | 8.34 [8.32, 8.38] | 14034 [13695, 14479] | 14025 [13703, 14300] | 11.3 [11.3, 11.4] | 11.3 [11.3, 11.3] | 1239 | 1.36 | steps | same | 14311 |
| GRU_train | 6.92 [6.91, 6.93] | 9726 [9711, 9853] | 9658 [9585, 9763] | 9.57 [9.56, 9.58] | 9.56 [9.56, 9.59] | 1017 | 1.38 | steps | same | 9650 |
| RNN_train | 4.22 [4.14, 4.23] | 3307 [3300, 3335] | 3329 [3305, 3336] | 5.7 [5.69, 5.71] | 5.71 [5.69, 5.76] | 580 | 1.35 | steps | same | 3385 |
| ctc_train | 6.29 [6.26, 6.38] | 907 [907, 912] | 908 [907, 911] | 6.46 [6.44, 6.47] | 6.47 [6.44, 6.52] | 141 | 1.03 | 6.2e-09 | 2.6e-09 | 936 |
| LSTM_packed_train | 3.03 [3.01, 3.06] | 473 [471, 476] | 473 [471, 475] | 3.5 [3.48, 3.5] | 3.55 [3.49, 3.59] | 135 | 1.15 | 2.9e-09 | 1.9e-09 | 520 |
| spmm_c64 | 0.137 [0.136, 0.139] | 16.6 [16.6, 16.7] | 16.7 [16.5, 16.8] | 0.179 [0.175, 0.182] | 0.177 [0.175, 0.183] | 92.9 | 1.31 | 9.8e-08 | 1.2e-09 | 16.5 |
| LSTM_token_decode | 2.97 [2.92, 3.09] | 321 [306, 325] | 322 [320, 323] | 3.74 [3.73, 3.94] | 3.88 [3.74, 3.92] | 86 | 1.26 | 7.8e-08 | 7.5e-08 | 588 |
| eigh_c64 | 1.82 [1.82, 1.83] | 125 [117, 126] | 126 [125, 130] | 1.97 [1.94, 1.98] | 1.95 [1.95, 2] | 63.5 | 1.08 | 1.2e-07 | same | 124 |
| vdot_c64 | 0.024 [0.023, 0.025] | 2.99 [2.96, 3.12] | 3.01 [2.98, 3.1] | 0.056 [0.054, 0.059] | 0.056 [0.055, 0.056] | 53.4 | 2.33 | 3.3e-07 | same | 2.99 |
| mv | 0.055 [0.055, 0.055] | 4.64 [4.46, 4.72] | 4.56 [4.53, 4.87] | 0.117 [0.115, 0.117] | 0.118 [0.117, 0.122] | 39.6 | 2.13 | 8.4e-07 | same | 4.69 |
| dot | 0.036 [0.036, 0.037] | 2.3 [2.29, 2.37] | 2.31 [2.29, 2.33] | 0.072 [0.069, 0.073] | 0.07 [0.069, 0.071] | 32 | 2.00 | 2.8e-07 | same | 2.29 |
| mm_c64 | 0.034 [0.034, 0.034] | 3.07 [3.04, 3.09] | 3.02 [2.92, 3.14] | 0.188 [0.186, 0.193] | 0.191 [0.188, 0.194] | 16.4 | 5.53 | 2.1e-07 | same | 3.01 |
| stn_train | 0.95 [0.94, 0.957] | 35.8 [35.6, 50.1] | 35.7 [35.5, 50.1] | 2.23 [2.19, 2.26] | 2.23 [2.22, 2.25] | 16.1 | 2.35 | 3.9e-06 | 2.9e-08 | 68.9 |
| fft_f16 | 0.029 [0.029, 0.03] | 4.59 [4.57, 4.59] | 4.59 [4.57, 4.59] | 0.308 [0.305, 0.337] | 0.307 [0.306, 0.315] | 14.9 | 10.62 | 1.5e-03 | same | 4.61 |
| spgemm | 0.466 [0.459, 0.471] | 93.2 [92.9, 93.6] | 93.1 [92.3, 93.4] | 7.09 [6.89, 7.23] | 6.94 [6.89, 7.1] | 13.1 | 15.21 | 3.8e-09 | same | 108 |
| cholesky_b | 0.117 [0.115, 0.122] | 2.75 [2.69, 2.94] | 2.73 [2.69, 3.01] | 0.242 [0.242, 0.258] | 0.256 [0.247, 0.262] | 11.4 | 2.07 | 5.7e-08 | same | 8.79 |
| svd_gesvda | 2.19 [2.18, 2.19] | 24 [23.6, 24.1] | 23.9 [23.7, 24.1] | 2.31 [2.31, 2.32] | 2.33 [2.31, 2.33] | 10.4 | 1.06 | same | same | 24.1 |
| inv_b | 0.144 [0.141, 0.148] | 3.59 [3.57, 3.6] | 3.6 [3.57, 3.65] | 0.384 [0.371, 0.401] | 0.375 [0.372, 0.38] | 9.34 | 2.67 | 1.2e-05 | same | 3.57 |
| svd_b | 0.331 [0.331, 0.333] | 3.96 [3.95, 4.05] | 3.96 [3.95, 3.98] | 0.454 [0.45, 0.472] | 0.452 [0.448, 0.453] | 8.71 | 1.37 | 1.1e-06 | same | 3.95 |
| spmm_coo | 0.168 [0.165, 0.169] | 1.55 [1.55, 1.6] | 1.55 [1.47, 1.55] | 0.27 [0.261, 0.28] | 0.269 [0.257, 0.28] | 5.76 | 1.61 | same | same | 40.1 |
| qr | 1.4 [1.39, 1.4] | 8.03 [7.88, 8.05] | 7.94 [7.78, 8.01] | 1.54 [1.53, 1.56] | 1.54 [1.54, 1.54] | 5.21 | 1.10 | 2.1e-07 | same | 10.5 |
| fno_train | 0.903 [0.893, 0.92] | 14.5 [14.5, 14.6] | 14.6 [14.5, 14.6] | 8.79 [8.74, 8.89] | 8.9 [8.79, 8.93] | 1.65 | 9.74 | 3.9e-10 | same | 165 |
| cg | 2.69 [2.57, 2.75] | 7.69 [7.29, 7.82] | 7.7 [7.61, 7.78] | 4.73 [4.54, 4.83] | 4.83 [4.72, 4.87] | 1.63 | 1.76 | 2.6e-08 | same | 12.3 |
| cholesky_solve | 0.556 [0.552, 0.56] | 2.47 [2.46, 2.5] | 2.48 [2.45, 2.54] | 1.55 [1.5, 1.62] | 1.51 [1.51, 1.54] | 1.6 | 2.79 | 1.1e-07 | same | 10.4 |
| lstsq | 0.836 [0.833, 0.837] | 1.58 [1.57, 1.64] | 1.58 [1.55, 1.58] | 1.08 [1.07, 1.08] | 1.08 [1.06, 1.09] | 1.46 | 1.29 | 3.8e-07 | same | 1.45 |
| gcn_train | 3.77 [3.76, 3.77] | 42 [41.6, 42.4] | 42 [41.5, 42.3] | 35.7 [35.4, 36] | 35.9 [35.7, 36.2] | 1.18 | 9.49 | same | same | 1077 |
| gp_train | 2.05 [2.04, 2.07] | 8.18 [8.16, 8.25] | 8.23 [8.17, 8.35] | 7.12 [7.04, 7.15] | 7.1 [7.08, 7.36] | 1.15 | 3.48 | 9.1e-07 | 5.8e-07 | 352 |
| norms_train | 2.54 [2.54, 2.55] | 87.5 [87.1, 88.2] | 87.6 [87, 90.8] | 87.6 [87.5, 87.8] | 87.5 [87.3, 91.2] | 0.999 | 34.44 | 2.0e-08 | 2.9e-08 | 2094 |
| unet3d_train | 4.49 [4.49, 4.49] | 88.1 [87.8, 89.9] | 88.6 [87.8, 89] | 88.3 [88.1, 88.6] | 87.9 [87.3, 88.1] | 0.997 | 19.67 | 8.7e-08 | 8.7e-08 | 806 |

The same programs with 0168 and 0170 merged (`rows-merged.tsv`):

| program | native | off | off, A/A | on | on, A/A | off/on | on/native | error off | error on | defaults 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| ctc_train | 6.31 [6.28, 6.45] | 899 [895, 923] | 897 [895, 902] | 6.46 [6.35, 6.49] | 6.45 [6.39, 6.5] | 139 | 1.03 | 6.2e-09 | 2.6e-09 | 918 |
| LSTM_token_decode | 2.92 [2.91, 3.06] | 309 [306, 312] | 316 [308, 323] | 3.88 [3.75, 3.93] | 3.77 [3.75, 3.92] | 79.4 | 1.33 | 7.8e-08 | 7.5e-08 | 586 |
| eigh_c64 | 1.82 [1.82, 1.83] | 126 [125, 128] | 125 [117, 126] | 1.96 [1.94, 1.96] | 1.96 [1.94, 1.98] | 64.2 | 1.07 | 1.2e-07 | same | 126 |
| mv | 0.055 [0.055, 0.056] | 4.48 [4.43, 4.67] | 4.61 [4.25, 4.63] | 0.118 [0.117, 0.124] | 0.121 [0.117, 0.122] | 38 | 2.15 | 8.4e-07 | same | 4.7 |
| spgemm | 0.461 [0.455, 0.461] | 92 [91.8, 92.1] | 92 [91.3, 92.5] | 6.97 [6.83, 7] | 6.87 [6.78, 7.02] | 13.2 | 15.11 | 3.8e-09 | same | 105 |
| svd_gesvda | 2.18 [2.18, 2.18] | 24 [23.7, 24.1] | 24.1 [24, 24.1] | 2.31 [2.31, 2.32] | 2.31 [2.31, 2.31] | 10.4 | 1.06 | same | same | 24 |
| inv_b | 0.146 [0.144, 0.15] | 3.6 [3.58, 3.61] | 3.6 [3.6, 3.63] | 0.378 [0.377, 0.391] | 0.378 [0.376, 0.393] | 9.52 | 2.59 | 1.2e-05 | same | 3.57 |
| spmm_coo | 0.165 [0.165, 0.166] | 1.52 [1.48, 1.56] | 1.48 [1.47, 1.53] | 0.264 [0.262, 0.272] | 0.267 [0.261, 0.278] | 5.76 | 1.60 | same | same | 39.9 |
| fno_train | 0.899 [0.888, 0.92] | 14.4 [14.2, 14.4] | 14.3 [14.2, 14.4] | 8.77 [8.73, 8.92] | 8.78 [8.73, 8.79] | 1.64 | 9.75 | 3.9e-10 | same | 164 |
| gpt_eval | 2.94 [2.93, 2.94] | 3.35 [3.32, 3.37] | 3.35 [3.31, 3.36] | 3.31 [3.31, 3.36] | 3.34 [3.31, 3.36] | 1.01 | 1.13 | 4.5e-07 | 4.5e-07 | 374 |
| resnet50_eval | 18.9 [18.9, 18.9] | 18.9 [18.9, 18.9] | 18.9 [18.9, 18.9] | 18.9 [18.9, 19] | 18.9 [18.9, 18.9] | 1 | 1.00 | 2.4e-07 | 2.4e-07 | 6072 |

With 0167 merged too, its switch on by default (`rows-final.tsv`):

| program | native | off | off, A/A | on | on, A/A | off/on | on/native | error off | error on | defaults 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| ctc_train | 6.34 [6.3, 6.41] | 900 [896, 901] | 900 [892, 925] | 6.48 [6.41, 6.51] | 6.44 [6.41, 6.47] | 139 | 1.02 | 6.2e-09 | 2.6e-09 | 923 |
| LSTM_token_decode | 2.91 [2.9, 3] | 309 [297, 319] | 311 [304, 320] | 3.86 [3.74, 3.92] | 3.87 [3.71, 3.96] | 80 | 1.32 | 7.8e-08 | 7.5e-08 | 566 |
| gcn_train | 3.77 [3.76, 3.78] | 41.7 [41.2, 42] | 41.7 [41.5, 41.8] | 35.7 [35.5, 35.8] | 35.7 [35.4, 35.7] | 1.17 | 9.48 | same | same | 1062 |
| resnet18_train | 18.5 [18.5, 18.5] | 19.2 [19.2, 19.3] | 19.3 [19.2, 19.3] | 19.2 [19.2, 19.3] | 19.2 [19.2, 19.3] | 1 | 1.04 | 1.2e-01 | 1.4e-01 | 9348 |
| norms_train | 2.54 [2.54, 2.54] | 2.93 [2.92, 2.94] | 2.94 [2.93, 2.95] | 2.94 [2.92, 2.96] | 2.94 [2.92, 2.97] | 0.998 | 1.16 | 1.3e-08 | 1.5e-08 | 2126 |
| unet3d_train | 4.49 [4.48, 4.5] | 5.34 [5.33, 5.35] | 5.35 [5.33, 5.37] | 5.35 [5.35, 5.36] | 5.36 [5.33, 5.37] | 0.998 | 1.19 | 7.3e-09 | 3.9e-09 | 893 |

`resnet18_train` is not deterministic: four native runs differ from each other by 1.4e-01 to 1.6e-01, so its error column says nothing about the patch. `norms_train` differs natively by up
to 2.8e-08. Three programs on the last tree the proofs ran on: `rows-last.tsv`.

## Results against native, case by case

`libcheck36.py`: 140 cases (shapes, four types, options, singular inputs, two passes kept open), three rounds each. With the switch on 106 are native's bytes. The others are within the
error the switch-off path has, or, for the grid cases, within what two native runs differ by. Table: `libcheck.tsv`.

## No-regression rows

Medians [min, max]. "off" and "on" are the switch; off2 and on2 are their A/A. 5 kept after 2 warm (granite: 7 fresh servers). No image was refused in any row.

| row | native | off | off2 | on | on2 |
|---|---|---|---|---|---|
| resnet18, 50 calls, ms a call | 1.141 [1.140, 1.143] | 1.571 [1.491, 1.596] | 1.580 [1.519, 1.674] | 1.570 [1.516, 1.669] | 1.581 [1.523, 1.601] |
| resnet50, 50 calls | 2.803 [2.800, 2.805] | 3.461 [3.375, 3.567] | 3.546 [3.533, 3.642] | 3.559 [3.406, 3.755] | 3.544 [3.356, 3.674] |
| resnet18, 2,000 calls | 1.118 [1.116, 1.119] | 1.471 [1.442, 1.484] | 1.477 [1.466, 1.483] | 1.485 [1.470, 1.501] | 1.475 [1.471, 1.513] |
| resnet50, 2,000 calls | 2.785 [2.781, 2.786] | 3.419 [3.363, 3.450] | 3.397 [3.362, 3.423] | 3.360 [3.311, 3.480] | 3.382 [3.359, 3.423] |
| mini-B decode, tokens/s | 26.829 [26.150, 27.606] | 16.131 [15.790, 16.255] | 15.860 [15.691, 15.967] | 15.918 [15.759, 16.166] | 16.037 [15.839, 16.224] |
| mini-B prefill, s | 0.603 [0.595, 0.608] | 0.470 [0.462, 0.497] | 0.490 [0.488, 0.494] | 0.488 [0.481, 0.495] | 0.489 [0.486, 0.490] |
| granite3.1-moe:1b decode, ms/token | 2.409 [2.404, 2.413] | 2.906 [2.892, 2.924] | 2.904 [2.895, 2.927] | 2.916 [2.892, 2.939] | 2.900 [2.894, 2.922] |

On and off are inside each other's A/A spread. ResNet: the same output hash on and off, the same launches (2 in the simulator); resnet18's hash is native's, resnet50's differs from native's
with the switch off too. mini-B: tie-aware verify ok for all 20 kept turbo runs (worst 1 ulp before a divergence, none diverged), 62,663 launches on the card, none in the simulator.
granite: the same text in all 35 runs, native included; that run does not print launch counts.

## Proofs

On the rig, the branch at 8b752cef6 (origin/r36-pr2 5cc2fbedc and 0174) against 5cc2fbedc:

- Unit tests: 181 of 181 pass, `test_turbo_libs2more_r36` among them (the switch, regions, and a routine per family called through its real prototype).
- Stand-in suites: 19 of 19 pass, with the switch unset and with it on.
- 140-file proof without a card: no file differs, with the switches unset, with `VGPU_HOST_GPU_DEFAULTS=0` and with the switch on.
- The 140 library cases: 106 native's bytes; only the four singular-matrix cases raise, natively too.

The branch was then merged with r36-pr2 b254f3675 (0176, off by default). On that tip 182 of 182 unit tests pass and the 140 library cases give the same count; the stand-in suites, the
140-file proof and the timed rows were not run again there.

## What is still slow

- `norms_train`, `unet3d_train` and the torchvision training rows waited on batch-norm backward: D4's patch 0167, see the last table above.
- `gcn_train` (9.5 times native) and `fno_train` (9.7): library calls are under 2% of the traced step with the switch on. The rest was not looked into.
- `spgemm` (15 times): the product comes back to the host and is written out by the copy call. `fft_f16` (11 times, 0.3 ms): inferred to be the copy back of each step's result.
- Left on the host: `cusparseSpSV_solve` (0.32 ms a step against 0.19), which is over the 5% line of its own program but about 0.1 ms; `Xgeev` (at native speed already) and `Ssytrf`
  (faster than native).
- `vit_b_16` and `convnext_tiny` training are 2 times native without any host-computed library call.
- A program's first run can be far slower than later ones (gpt_eval 0.4 s a step against 3 ms). Base, switch off and switch on do it alike: it is the router's, not this patch's.

## Limits

- If the card stops between the two backward passes of a recurrent network, the second returns an error. If it stops between a forward pass with dropout and the backward pass, so does the
  first. Without dropout the host redoes the forward pass. None of this was exercised by a test on the card.
- With the driver in 0158's helper process the new routines stay on the host by design; not measured.
- One card, one PyTorch version. sm_120, multi-GPU and other CUDA versions were not tested.

## Recommended default

On, after one confirmation on a second card generation (sm_120): the gains are large, no row got slower beyond its A/A, and results are as close to native's as before or closer. Until
then off. What argues for waiting: one card and one PyTorch version so far, and the untested fallback of recurrent networks (Limits, above).
