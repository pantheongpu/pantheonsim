# Card libraries, round 26 part D (patch 0061)

This covers turbo mode with a host GPU on an NVIDIA L4 (sm_89, g6.4xlarge, eu-north-1, driver 620.70.10, CUDA 13.5's libcublas 13.10 in
`/usr/local/cuda/lib64`). The cuBLAS and cuBLASLt shims' products now run on the card's own NVIDIA libraries. Before this patch they ran on patch 0029's
product kernel (`tools/card-gemm`) and on 0034's hand-written sums. Patch 0061 is a turbo-overlay patch on 0058. `engine/` is untouched.

## Summary

All numbers were measured on the L4 rig on 2026-12-10, for the branch head's code. Each row ran 5 alternating rounds, every variant pinned to
vCPUs 0-15. Each cell is the median with the range over rounds in brackets.

Variants:

* `card_after`: this branch, turbo mode.
* `card_before`: base `cb96636c`, turbo mode.
* `host`: this branch with the card hidden (`VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent`).
* `host_again`: the same as `host`, as the A/A control. It came out at 0.96x to 1.01x, except `lib-gemv_bf16` at 1.13x to 1.16x (a 0.2 ms row).
* `simple`: simple mode.
* `native`: the program on the real driver and libraries.

Results:

* **Library products, per call (median_ms, card_after against card_before).**
  * Lt epilogues: 18.7x with bias, 55.8x with GELU.
  * Strided batched: 26.2x. Pointer-array batched: 6.7x.
  * bf16 GEMM 4096x32x4096: 7.2x. f16 GEMM of the same size: 6.6x. bf16 GEMM 4096x256x4096: 14.9x.
  * `Sgemm` 512: 5.5x.
  * Torch: `F.linear` with bias 12.3x, `bmm` 14.8x.
  * FP8 (sm_89): cuBLASLt went from 12.3 s to 0.11 ms a call, and `torch._scaled_mm` from 13.5 s to 0.27 ms a call. Before this patch both ran
    on the host's emulation.

  Whole runs (total_ms, which includes the first call's cold kernel load) gain less: 1.25x to 6.8x on most rows, and 356x / 382x on the FP8 rows.
* **Rows that got worse.** Section 3 explains each one with what was measured:
  * `lib-gemm_bf16_small`: 0.75x per call, 0.56x whole run.
  * `lib-grouped_bf16` whole run: 0.61x.
  * `torch-linear_bf16_32` whole run: 0.93x.
  * The three `moe-cublas` proxies: 0.65x to 0.74x.
  * Ollama granite3.1-moe:1b second prefill: 0.55x.
  * mini-A and the h1024/h2048 prefills: 0.92x to 0.94x.

  The larger mini models gained: h4096 decode 1.07x to 1.15x, h4096 prefill with a 256-token prompt 1.09x.
* **Native ceiling, per call.** The card through the simulator is still 2.3x to 8.6x slower than native on the bf16/f16/FP8 products that 0061
  takes, and 33x on pointer-array batched (section 2).
* **Error vs the simulator.** It was measured with `VGPU_HOST_GPU_LIBS_VERIFY=1` on every timed row, Ollama included (section 4). The count of
  wrong elements (NaN/finite mismatches) is 0 everywhere. The differences come from accumulation order. For Ollama they also come from its
  `CUBLAS_COMPUTE_16F` products, which the card does in f16.
  * granite and smollm2:1.7b produce the same text as the host and native.
  * smollm2:135m's text depends on that f16 arithmetic.
* **Proofs.** Simple mode and card-less turbo keep their bits on the head's build:
  * 140 files, 0 different;
  * 38 library rows (simple and card-less turbo, base against fin), 0 different (section 5).

## 1. What runs where

* **One driver, in a link namespace of its own.** The program runs on the simulator's `libcuda.so.1`, `libcublas.so.13` and `libcublasLt.so.13`.
  Those are the same sonames as the real libraries, and `LD_LIBRARY_PATH` finds the simulator's first. The real `libcublas` needs the real
  `libcublasLt` (DT_NEEDED) and the real driver (its static CUDA runtime dlopens `libcuda.so.1`).

  So in turbo mode with `VGPU_HOST_GPU_LIBS` not 0, host_gpu loads the real driver with `dlmopen(LM_ID_NEWLM)`, and later loads `libcublasLt` and
  `libcublas` into that namespace by path (`host_gpu_r26_libs_ns.inc`, `libs_load`). host_gpu's own launches use the same driver and context, so the
  library works on the card's window of the simulator's addresses. Exact mode and `VGPU_HOST_GPU_LIBS=0` load the driver as before (`dlopen`).
* **A namespace has a C library of its own.** Two problems came from that, and both were measured as crashes:
  1. **Thread keys.** Each copy hands out pthread keys from its own table, but the values live in the thread, which both copies share. In Python,
     the driver read the interpreter's key 0 as its own, and `cuInit` crashed inside its first `pthread_getspecific`. The fix: at load time (a
     constructor), the program's copy reserves the 12 highest free keys under 32. Before the driver loads, the namespace's copy takes every key under
     32 except those. The driver, cuBLASLt and cuBLAS used 4 keys. If the namespace ever goes outside them, the libraries are not used
     (`r26_ns_keys_ok`).
  2. **Per-thread character tables.** The namespace's `__ctype_init` never runs on threads the program started, so `isspace` crashed there. This
     happened in cuBLASLt's heuristics on the warm thread and in the driver's PTX compiler on Ollama's main thread. `r26_thread_enter` calls it
     once per thread, at each of these points: `Runtime::for_device` (every `runtime.cpp` entry), the start thread, the warm thread, the gate's pull,
     and before a library call.
* **Calls.** The routines below become one `LibCall` each (`vgpu/host_gpu_r26_libs.hpp`): cuBLAS `GemmEx`, `GemmStridedBatchedEx`,
  `GemmBatchedEx`, the grouped batched forms and `Sgemm`, and cuBLASLt `Matmul`. Each call keeps the program's types, compute type, the handle's math
  mode, the matmul descriptor's attributes (epilogue, bias, FP8 scale pointers, `amax`), the layouts, and the operand regions.

  The shim offers the call (`R26Try` / `R26LtTry`) before its host path. `Runtime::lib_call` pushes the operands to the card's window (as 0029
  does), runs the call there, then pulls the written regions back into the simulator's memory through `lib_deliver`. That one function is the
  interface to part B's card-homed memory.
* **Not taken.** The following stay on the shim's host path as before:
  - int8, double, complex;
  - emulated FP64;
  - Lt `D` output scale, aux outputs and per-row scale modes;
  - epilogues other than default, ReLU, GELU and their bias forms;
  - non-column-major orders;
  - stream capture;
  - calls under 65,536 multiply-adds.
* **Who decides.** These pieces decide where a call runs:
  - **Card-first rule.** `lib_choose` sits on 0036's RateBook. It probes the card first, but only when the bytes still to move take less time than
    the fastest host could do the call: 2e11 multiply-adds a second, or 2e9 for 8-bit floats, whose host path takes 12.5 s for a
    4096 x 32 x 4096 product. Once the card's estimate is under that, the host is never probed for that cell. Otherwise the RateBook's rule decides,
    including its rule that weights read only once stay on the host.
  - **Cold kernels.** cuBLAS loads each kernel on first use: 150 ms for a new bf16 shape on the L4, against 0.06 ms after that (the same natively).
    So a new shape that 0029 (or the host, cheaply) can do goes that way, while a thread of its own runs the shape once on scratch memory (`lib_warm_start`).
  - **Driver still starting.** A call that arrives while the driver is still starting does not wait for it (up to 0.67 s). If 0029 takes the
    product, the call goes there as it did before this patch. Otherwise it runs on the host. There are exceptions that do wait: verify mode,
    force mode, and any call the fastest host would take over 0.1 s on (`lib_waits_for_start`).
* **Verify switch.** `VGPU_HOST_GPU_LIBS_VERIFY=1` makes the card compute every call it can take while the simulator computes it too. The simulator's
  result is kept, and the two are compared element by element (`lib_compare`): differing bytes and elements, worst relative and absolute error, and
  NaN/finite mismatches counted as wrong.

## 2. Library products

The programs:

* `scripts/r26/lib_bench.cpp`: one cuBLAS or cuBLASLt routine, called 400 times (5 times for FP8).
* `scripts/r26/lib_torch.py`: one torch op on CUDA, called 200 times (5 times for FP8).

Each prints:

* `first_ms`: the first call;
* `median_ms` and `min_ms`: per call;
* `total_ms`: the whole loop.

Every call is synchronised and its output is hashed. Data: `card-libs-r26-data/table4` and `table3` (the FP8 rows), with native from `native2`.

| workload | metric | card_after | card_before | host | host_again | simple | native | card_after/card_before | card_after/host | host_again/host | native/card_after |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lib-batched_bf16 | total_ms | 517.2 (510.9 to 523.3) | 1399 (1394 to 1401) | 1394 (1388 to 1401) | 1394 (1388 to 1398) | 7037 (7008 to 7042) | 163.7 (163.4 to 164.1) | 2.71x | 2.70x | 1.00x | 3.16x |
| lib-batched_bf16 | median_ms | 0.5215 (0.5172 to 0.5239) | 3.486 (3.474 to 3.49) | 3.476 (3.46 to 3.493) | 3.475 (3.46 to 3.484) | 17.54 (17.47 to 17.55) | 0.0157 (0.0156 to 0.017) | 6.68x | 6.67x | 1.00x | 33.22x |
| lib-batched_bf16 | first_ms | 4.971 (4.688 to 5.174) | 4.271 (3.681 to 4.518) | 3.638 (3.607 to 3.686) | 3.633 (3.599 to 3.675) | 17.89 (17.86 to 17.95) | 157.3 (157.1 to 157.6) | 0.86x | 0.73x | 1.00x | 0.03x |
| lib-gemm_bf16_256 | total_ms | 591.3 (565.7 to 689.8) | 2918 (2909 to 2928) | 1.478e+04 (1.475e+04 to 1.485e+04) | 1.477e+04 (1.476e+04 to 1.478e+04) | 1.426e+05 (1.425e+05 to 1.429e+05) | 212.1 (210.1 to 213.7) | 4.93x | 24.99x | 1.00x | 2.79x |
| lib-gemm_bf16_256 | median_ms | 0.4615 (0.4608 to 0.4623) | 6.859 (6.833 to 6.867) | 36.81 (36.75 to 37) | 36.8 (36.76 to 36.83) | 355.5 (355.2 to 356.1) | 0.1298 (0.1271 to 0.136) | 14.86x | 79.76x | 1.00x | 3.56x |
| lib-gemm_bf16_256 | first_ms | 45.48 (43.63 to 46.33) | 41.72 (41.48 to 46.04) | 44.99 (40.66 to 45.53) | 40.58 (40.38 to 43.88) | 364 (359.1 to 364.7) | 157.5 (155 to 158.4) | 0.92x | 0.99x | 1.11x | 0.29x |
| lib-gemm_bf16_32 | total_ms | 386.6 (382.5 to 390.5) | 499 (495.2 to 503.6) | 2101 (2087 to 2105) | 2094 (2090 to 2100) | 5.103e+04 (5.097e+04 to 5.116e+04) | 175.7 (175.1 to 179) | 1.29x | 5.43x | 1.00x | 2.20x |
| lib-gemm_bf16_32 | median_ms | 0.1235 (0.1214 to 0.125) | 0.8863 (0.8849 to 0.8873) | 5.232 (5.199 to 5.238) | 5.207 (5.202 to 5.231) | 127.2 (126.9 to 127.4) | 0.0443 (0.0443 to 0.0444) | 7.18x | 42.36x | 1.00x | 2.79x |
| lib-gemm_bf16_32 | first_ms | 7.508 (6.752 to 8.226) | 6.707 (6.497 to 6.958) | 7.241 (6.082 to 8.333) | 6.295 (6.098 to 8.661) | 127.1 (126.4 to 129.6) | 157.8 (157.2 to 161) | 0.89x | 0.96x | 1.15x | 0.05x |
| lib-gemm_bf16_small | total_ms | 277.5 (219.4 to 291.7) | 155.5 (152.5 to 161.2) | 167.4 (167.1 to 167.9) | 167.3 (167.1 to 168.7) | 626.7 (608.7 to 641.2) | 163.1 (161.9 to 164.4) | 0.56x | 0.60x | 1.00x | 1.70x |
| lib-gemm_bf16_small | median_ms | 0.0532 (0.0444 to 0.0578) | 0.0399 (0.0389 to 0.0405) | 0.4148 (0.4131 to 0.4157) | 0.4145 (0.4136 to 0.4179) | 1.551 (1.485 to 1.577) | 0.0139 (0.0139 to 0.015) | 0.75x | 7.80x | 1.00x | 3.83x |
| lib-gemm_bf16_small | first_ms | 2.029 (0.7131 to 2.139) | 1.859 (0.7356 to 1.978) | 0.5185 (0.5175 to 0.5377) | 0.5252 (0.5083 to 0.5421) | 6.373 (6.139 to 6.518) | 157.3 (156.1 to 158.7) | 0.92x | 0.26x | 0.99x | 0.01x |
| lib-gemm_f16_32 | total_ms | 395.1 (393.4 to 404) | 494.3 (489.3 to 499.6) | 2210 (2202 to 2213) | 2205 (2197 to 2207) | 5.793e+04 (5.772e+04 to 5.804e+04) | 177.3 (175.8 to 178.4) | 1.25x | 5.59x | 1.00x | 2.23x |
| lib-gemm_f16_32 | median_ms | 0.1325 (0.1304 to 0.1338) | 0.8742 (0.8723 to 0.8745) | 5.504 (5.479 to 5.516) | 5.494 (5.476 to 5.5) | 144.3 (143.8 to 144.6) | 0.0444 (0.0443 to 0.0445) | 6.60x | 41.54x | 1.00x | 2.98x |
| lib-gemm_f16_32 | first_ms | 7.572 (7.468 to 8.124) | 6.711 (6.647 to 7.384) | 8.238 (6.689 to 8.355) | 6.973 (6.56 to 7.948) | 143.5 (142.9 to 147.1) | 159.4 (157.8 to 160.4) | 0.89x | 1.09x | 1.18x | 0.05x |
| lib-gemv_bf16 | total_ms | 103.2 (96.63 to 223.8) | 100.5 (96.34 to 166.2) | 94.7 (77.12 to 97.71) | 81.46 (80.45 to 97.82) | 8055 (7995 to 8255) | 183.2 (181.1 to 186.2) | 0.97x | 0.92x | 1.16x | 0.56x |
| lib-gemv_bf16 | median_ms | 0.2095 (0.2061 to 0.2496) | 0.2026 (0.0636 to 0.2315) | 0.2208 (0.1842 to 0.226) | 0.1946 (0.1904 to 0.2061) | 20.09 (19.94 to 20.59) | 0.0354 (0.0353 to 0.0355) | 0.97x | 1.05x | 1.13x | 5.92x |
| lib-gemv_bf16 | first_ms | 2.098 (1.977 to 2.227) | 1.991 (1.953 to 2.076) | 2.125 (1.892 to 2.188) | 1.925 (1.756 to 2.041) | 21.85 (21.76 to 22.44) | 168.9 (166.8 to 171.9) | 0.95x | 1.01x | 1.10x | 0.01x |
| lib-grouped_bf16 | total_ms | 429.8 (426.5 to 438.3) | 263.1 (258.1 to 268.8) | 1652 (1648 to 1662) | 1652 (1635 to 1659) | 2.983e+04 (2.979e+04 to 2.985e+04) | 19.04 (18.98 to 19.08) | 0.61x | 3.84x | 1.00x | 22.57x |
| lib-grouped_bf16 | median_ms | 0.3492 (0.3487 to 0.3575) | 0.3786 (0.3734 to 0.3833) | 4.115 (4.102 to 4.128) | 4.113 (4.068 to 4.129) | 73.87 (73.74 to 73.95) | 0.0434 (0.0434 to 0.0436) | 1.08x | 11.78x | 1.00x | 8.05x |
| lib-grouped_bf16 | first_ms | 4.59 (4.572 to 4.625) | 105.9 (98.14 to 108) | 4.423 (4.284 to 4.471) | 4.416 (4.386 to 4.426) | 82.07 (81.38 to 82.29) | 1.534 (1.516 to 1.539) | 23.07x | 0.96x | 1.00x | 2.99x |
| lib-lt_bias_bf16 | total_ms | 408.5 (403 to 414.8) | 1042 (1031 to 1059) | 2364 (2360 to 2376) | 2376 (2363 to 2379) | 1.011e+04 (1.007e+04 to 1.02e+04) | 17.54 (17.51 to 17.61) | 2.55x | 5.79x | 0.99x | 23.29x |
| lib-lt_bias_bf16 | median_ms | 0.1198 (0.1188 to 0.1208) | 2.235 (2.212 to 2.295) | 5.891 (5.885 to 5.923) | 5.92 (5.889 to 5.934) | 25.19 (25.13 to 25.39) | 0.0434 (0.0434 to 0.0435) | 18.66x | 49.17x | 1.00x | 2.76x |
| lib-lt_bias_bf16 | first_ms | 8.552 (7.849 to 9.579) | 7.691 (7.484 to 8.522) | 7.585 (7.458 to 7.748) | 7.631 (7.556 to 9.659) | 29.19 (27.29 to 29.43) | 0.0943 (0.0922 to 0.0964) | 0.90x | 0.89x | 0.99x | 90.69x |
| lib-lt_fp8 | total_ms | 207.5 (206.8 to 210.9) | 7.385e+04 (7.38e+04 to 7.44e+04) | 7.502e+04 (7.476e+04 to 7.568e+04) | 7.525e+04 (7.479e+04 to 7.651e+04) |  | 0.2118 (0.2078 to 0.2585) | 355.95x | 361.61x | 1.00x | 979.52x |
| lib-lt_fp8 | median_ms | 0.1138 (0.1082 to 0.1151) | 1.231e+04 (1.228e+04 to 1.233e+04) | 1.248e+04 (1.245e+04 to 1.252e+04) | 1.247e+04 (1.246e+04 to 1.268e+04) |  | 0.0283 (0.028 to 0.0332) | 108184.35x | 109645.11x | 1.00x | 4.02x |
| lib-lt_fp8 | first_ms | 206.9 (206.2 to 210.3) | 1.232e+04 (1.229e+04 to 1.25e+04) | 1.25e+04 (1.248e+04 to 1.266e+04) | 1.265e+04 (1.247e+04 to 1.267e+04) |  | 0.0639 (0.0616 to 0.0647) | 59.55x | 60.43x | 0.99x | 3237.19x |
| lib-lt_gelu_f16 | total_ms | 428.5 (422.6 to 435.9) | 2912 (2908 to 2921) | 4298 (4270 to 4303) | 4295 (4282 to 4298) | 1.267e+04 (1.257e+04 to 1.278e+04) | 20.98 (20.97 to 21.03) | 6.80x | 10.03x | 1.00x | 20.43x |
| lib-lt_gelu_f16 | median_ms | 0.1242 (0.1234 to 0.1243) | 6.924 (6.923 to 6.944) | 10.71 (10.64 to 10.73) | 10.7 (10.67 to 10.71) | 31.61 (31.33 to 31.84) | 0.0463 (0.0462 to 0.0463) | 55.75x | 86.24x | 1.00x | 2.68x |
| lib-lt_gelu_f16 | first_ms | 13.7 (12.27 to 14.73) | 12.51 (12.15 to 13.22) | 12.54 (12.2 to 12.74) | 12.89 (12.52 to 14.35) | 35.12 (34.19 to 35.92) | 2.345 (2.335 to 2.427) | 0.91x | 0.92x | 0.97x | 5.84x |
| lib-sbatched_bf16 | total_ms | 393.9 (391.2 to 395.1) | 1405 (1400 to 1407) | 1396 (1394 to 1407) | 1396 (1391 to 1397) | 7060 (7021 to 7067) | 163.4 (163 to 165.4) | 3.57x | 3.54x | 1.00x | 2.41x |
| lib-sbatched_bf16 | median_ms | 0.1334 (0.1321 to 0.1337) | 3.501 (3.488 to 3.505) | 3.478 (3.474 to 3.507) | 3.479 (3.467 to 3.483) | 17.6 (17.5 to 17.63) | 0.0155 (0.0154 to 0.0161) | 26.24x | 26.07x | 1.00x | 8.61x |
| lib-sbatched_bf16 | first_ms | 5.002 (4.827 to 5.052) | 4.407 (3.699 to 4.528) | 3.65 (3.635 to 3.772) | 3.636 (3.615 to 3.703) | 17.93 (17.84 to 18.06) | 157.1 (156.4 to 159.1) | 0.88x | 0.73x | 1.00x | 0.03x |
| lib-sgemm_512 | total_ms | 349.1 (347.8 to 351.5) | 591 (574.5 to 600.1) | 558.7 (540.1 to 570.3) | 555.1 (547.1 to 558.2) | 558.8 (538.5 to 567.6) | 81.66 (80.68 to 82.46) | 1.69x | 1.60x | 1.01x | 4.28x |
| lib-sgemm_512 | median_ms | 0.2532 (0.2518 to 0.2574) | 1.394 (1.359 to 1.419) | 1.384 (1.337 to 1.41) | 1.376 (1.359 to 1.383) | 1.385 (1.338 to 1.411) | 0.0367 (0.0366 to 0.0369) | 5.51x | 5.47x | 1.01x | 6.90x |
| lib-sgemm_512 | first_ms | 3.282 (3.127 to 3.324) | 3.176 (2.99 to 3.354) | 2.978 (2.95 to 3.103) | 2.928 (2.844 to 3.157) | 2.993 (2.762 to 3.111) | 66.8 (65.76 to 67.62) | 0.97x | 0.91x | 1.02x | 0.05x |
| torch-bmm_bf16 | total_ms | 381.1 (377.6 to 381.3) | 636.4 (633.4 to 641.9) | 630.7 (628.7 to 631.3) | 633 (630 to 635.8) | 4296 (4266 to 4300) | 147.3 (146.7 to 148.3) | 1.67x | 1.66x | 1.00x | 2.59x |
| torch-bmm_bf16 | median_ms | 0.2132 (0.2118 to 0.2218) | 3.163 (3.146 to 3.195) | 3.131 (3.123 to 3.136) | 3.144 (3.13 to 3.159) | 21.36 (21.22 to 21.39) | 0.0413 (0.0401 to 0.0426) | 14.84x | 14.69x | 1.00x | 5.16x |
| torch-bmm_bf16 | first_ms | 5.581 (5.514 to 5.588) | 3.566 (3.507 to 3.953) | 3.527 (3.501 to 3.548) | 3.54 (3.518 to 3.56) | 21.74 (21.62 to 21.84) | 138.8 (137.7 to 139.7) | 0.64x | 0.63x | 1.00x | 0.04x |
| torch-linear_bf16_1 | total_ms | 63.54 (60.89 to 65.07) | 63.07 (61.45 to 65.64) | 60.76 (59.34 to 63.55) | 63.11 (60.68 to 64.84) | 4026 (3997 to 4041) | 167.3 (166.4 to 168.6) | 0.99x | 0.96x | 0.96x | 0.38x |
| torch-linear_bf16_1 | median_ms | 0.2923 (0.2839 to 0.3045) | 0.2878 (0.2833 to 0.3062) | 0.2823 (0.2754 to 0.2999) | 0.2919 (0.2844 to 0.2963) | 20.02 (19.9 to 20.09) | 0.0467 (0.0465 to 0.0471) | 0.98x | 0.97x | 0.97x | 6.26x |
| torch-linear_bf16_1 | first_ms | 2.762 (2.696 to 2.831) | 2.766 (2.627 to 2.82) | 2.637 (2.588 to 2.643) | 2.622 (2.509 to 2.668) | 22.03 (22.01 to 22.45) | 157.6 (156.7 to 159) | 1.00x | 0.95x | 1.01x | 0.02x |
| torch-linear_bf16_32 | total_ms | 369.7 (367.9 to 375.5) | 343.5 (341.6 to 352.8) | 1098 (1092 to 1105) | 1098 (1091 to 1104) | 2.549e+04 (2.54e+04 to 2.557e+04) | 159.2 (158 to 160.4) | 0.93x | 2.97x | 1.00x | 2.32x |
| torch-linear_bf16_32 | median_ms | 0.9246 (0.9218 to 0.9291) | 0.9166 (0.9134 to 0.9174) | 5.437 (5.394 to 5.467) | 5.443 (5.392 to 5.453) | 126.6 (126.4 to 127) | 0.0561 (0.0553 to 0.0571) | 0.99x | 5.88x | 1.00x | 16.48x |
| torch-linear_bf16_32 | first_ms | 9.88 (9.635 to 10.2) | 8.799 (7.699 to 8.959) | 8.363 (7.79 to 8.663) | 8.264 (7.791 to 8.399) | 129 (127.7 to 129.9) | 147.5 (146.6 to 148.8) | 0.89x | 0.85x | 1.01x | 0.07x |
| torch-linear_bias_bf16_32 | total_ms | 403 (400.1 to 410.1) | 616.6 (615.6 to 619.6) | 1231 (1227 to 1232) | 1235 (1226 to 1237) | 5087 (5051 to 5136) | 164.7 (163.7 to 165.2) | 1.53x | 3.05x | 1.00x | 2.45x |
| torch-linear_bias_bf16_32 | median_ms | 0.1852 (0.1837 to 0.1866) | 2.271 (2.27 to 2.276) | 6.079 (6.067 to 6.1) | 6.096 (6.07 to 6.119) | 25.31 (25.08 to 25.5) | 0.0818 (0.0807 to 0.0826) | 12.26x | 32.83x | 1.00x | 2.26x |
| torch-linear_bias_bf16_32 | first_ms | 11.28 (10.93 to 12.77) | 9.379 (9.061 to 10.13) | 10.42 (8.848 to 10.44) | 9.894 (9.263 to 10.52) | 29.73 (29.29 to 30.66) | 148.1 (147.1 to 148.7) | 0.83x | 0.92x | 1.05x | 0.08x |
| torch-mm_f32 | total_ms | 312.1 (308.5 to 320.2) | 323.5 (312.8 to 325.5) | 315.4 (313.7 to 326.2) | 321.7 (320.7 to 325.4) | 320.9 (320.2 to 324.4) | 77.54 (76.93 to 78.03) | 1.04x | 1.01x | 0.98x | 4.02x |
| torch-mm_f32 | median_ms | 1.618 (1.6 to 1.639) | 1.59 (1.542 to 1.596) | 1.551 (1.544 to 1.606) | 1.587 (1.58 to 1.598) | 1.579 (1.575 to 1.599) | 0.0449 (0.0438 to 0.0454) | 0.98x | 0.96x | 0.98x | 36.03x |
| torch-mm_f32 | first_ms | 5.754 (5.524 to 6.982) | 3.815 (3.78 to 3.94) | 3.779 (3.766 to 3.929) | 3.776 (3.753 to 3.933) | 3.808 (3.775 to 3.947) | 68.46 (67.76 to 68.75) | 0.66x | 0.66x | 1.00x | 0.08x |
| torch-mm_tf32 | total_ms | 306 (299.5 to 308.7) | 337.9 (333.3 to 340.4) | 339 (333.4 to 346.3) | 345.4 (343.1 to 346) | 2415 (2414 to 2426) | 63.69 (63.02 to 64.24) | 1.10x | 1.11x | 0.98x | 4.80x |
| torch-mm_tf32 | median_ms | 1.675 (1.603 to 1.683) | 1.666 (1.637 to 1.677) | 1.671 (1.64 to 1.705) | 1.699 (1.692 to 1.704) | 11.98 (11.97 to 11.99) | 0.028 (0.0274 to 0.0294) | 0.99x | 1.00x | 0.98x | 59.81x |
| torch-mm_tf32 | first_ms | 5.77 (5.46 to 6.701) | 3.917 (3.866 to 3.985) | 3.931 (3.838 to 4.028) | 3.955 (3.884 to 4.094) | 15.13 (14.97 to 22.04) | 57.67 (57.24 to 58.09) | 0.68x | 0.68x | 0.99x | 0.10x |
| torch-scaled_mm_fp8 | total_ms | 212.4 (209.7 to 216.6) | 8.119e+04 (8.111e+04 to 8.13e+04) | 8.259e+04 (8.252e+04 to 8.342e+04) | 8.256e+04 (8.246e+04 to 8.341e+04) |  | 7.775 (7.519 to 7.877) | 382.20x | 388.75x | 1.00x | 27.32x |
| torch-scaled_mm_fp8 | median_ms | 0.2708 (0.2395 to 0.3267) | 1.351e+04 (1.351e+04 to 1.353e+04) | 1.375e+04 (1.374e+04 to 1.39e+04) | 1.374e+04 (1.373e+04 to 1.391e+04) |  | 0.0518 (0.05 to 0.0572) | 49902.78x | 50779.30x | 1.00x | 5.23x |
| torch-scaled_mm_fp8 | first_ms | 211.1 (207.9 to 215.2) | 1.362e+04 (1.354e+04 to 1.367e+04) | 1.39e+04 (1.378e+04 to 1.393e+04) | 1.387e+04 (1.376e+04 to 1.391e+04) |  | 7.461 (7.236 to 7.575) | 64.54x | 65.84x | 1.00x | 28.30x |

Notes:

* **Native's first call.** Native's `first_ms` is about 157 ms on every bf16 row. That is cuBLAS loading the kernel on first use, so native's
  whole run is dominated by it too.
* **`torch-mm_f32` and `torch-linear_bf16_1`.** These stay on the host by the measured rule, so they match `host`.
* **`torch-mm_tf32`.** It ran on the card in some rounds of earlier runs (0.30 ms) and on the host in this one. That is the RateBook's probe
  outcome, not a fixed choice.

## 3. Models and proxies, and the rows that got worse

Data: `card-libs-r26-data/table4`, with native from `native`. The mini models run on the simulated L40S (`mini_ergo.py`, scripts/r18). The moe
rows are `bin/moe_ergo` with `impl=cublas`. Ollama runs through scripts/r15/r15_ollama.py. Qwen4 FP8 does not fit in 24 GB, so the moe and FP8 rows
stand in for it.

| workload | metric | card_after | card_before | host | host_again | simple | native | card_after/card_before | card_after/host | host_again/host | native/card_after |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mini-A | decode_tps | 20.92 (20.8 to 21.02) | 22.37 (22.17 to 22.73) | 23.75 (23.53 to 23.83) | 23.55 (23.25 to 23.84) |  | 43.74 (43.16 to 44.45) | 0.94x | 0.88x | 0.99x | 2.09x |
| mini-A | prefill_tps | 59.6 (59.33 to 59.81) | 64.03 (63.94 to 64.35) | 60.36 (59.85 to 60.52) | 60.56 (60.32 to 60.6) |  | 131.9 (131.5 to 132) | 0.93x | 0.99x | 1.00x | 2.21x |
| mini-B | decode_tps | 9.599 (9.553 to 9.785) | 9.686 (9.588 to 9.778) | 10.4 (10.19 to 10.58) | 10.37 (10.25 to 10.44) |  | 30.13 (29.88 to 30.58) | 0.99x | 0.92x | 1.00x | 3.14x |
| mini-B | prefill_tps | 68.49 (67.62 to 68.7) | 68.99 (68.86 to 69.16) | 57.15 (56.89 to 57.33) | 57.33 (56.96 to 57.55) |  | 248.2 (246.7 to 248.6) | 0.99x | 1.20x | 1.00x | 3.62x |
| mini-h1024-decode | decode_tps | 32.59 (31.81 to 32.89) | 33.16 (32.68 to 33.43) | 34.04 (33.77 to 34.74) | 34.35 (33.78 to 34.81) |  | 62.77 (61.9 to 63.12) | 0.98x | 0.96x | 1.01x | 1.93x |
| mini-h1024-decode | prefill_tps | 34.71 (34.68 to 34.84) | 37.56 (37.45 to 37.6) | 37.42 (37.36 to 37.52) | 37.49 (37.43 to 37.67) |  | 70.4 (70.01 to 70.46) | 0.92x | 0.93x | 1.00x | 2.03x |
| mini-h1024-p256 | decode_tps | 18.21 (16.78 to 18.78) | 19 (18.62 to 19.35) | 19.75 (19.43 to 19.87) | 19.59 (19.38 to 19.89) |  | 47.02 (46.28 to 47.68) | 0.96x | 0.92x | 0.99x | 2.58x |
| mini-h1024-p256 | prefill_tps | 190.8 (189.2 to 191.7) | 204.1 (202.6 to 204.4) | 196.1 (195.4 to 196.3) | 195.9 (195.2 to 196.8) |  | 546.1 (544.7 to 547) | 0.93x | 0.97x | 1.00x | 2.86x |
| mini-h2048-decode | decode_tps | 24.84 (24.49 to 25.06) | 24.86 (24.38 to 25.15) | 24.13 (24.02 to 24.63) | 24.35 (23.9 to 24.46) |  | 60.66 (60.38 to 62.07) | 1.00x | 1.03x | 1.01x | 2.44x |
| mini-h2048-decode | prefill_tps | 30.12 (29.96 to 30.56) | 32.88 (32.7 to 33.02) | 32.44 (32.36 to 32.54) | 32.48 (32.47 to 32.61) |  | 70.36 (70.23 to 70.95) | 0.92x | 0.93x | 1.00x | 2.34x |
| mini-h2048-p256 | decode_tps | 13.82 (13.68 to 14) | 13.67 (13.58 to 13.76) | 14.12 (14.04 to 14.33) | 14.27 (13.85 to 14.44) |  | 47.08 (45.26 to 48.56) | 1.01x | 0.98x | 1.01x | 3.41x |
| mini-h2048-p256 | prefill_tps | 143.7 (142.8 to 144.1) | 148.7 (148.4 to 148.9) | 134 (133.7 to 134.2) | 134.2 (133.5 to 134.6) |  | 530 (526.2 to 534.3) | 0.97x | 1.07x | 1.00x | 3.69x |
| mini-h4096-decode | decode_tps | 19.84 (19.61 to 19.94) | 18.52 (18.24 to 18.83) | 12.9 (12.69 to 13.02) | 12.96 (12.78 to 13.06) |  | 59.44 (58.78 to 59.91) | 1.07x | 1.54x | 1.00x | 3.00x |
| mini-h4096-decode | prefill_tps | 23.38 (23.34 to 23.47) | 23.74 (23.68 to 23.78) | 23.29 (23.07 to 23.34) | 23.23 (23.17 to 23.36) |  | 66.22 (66.09 to 66.88) | 0.98x | 1.00x | 1.00x | 2.83x |
| mini-h4096-p256 | decode_tps | 10.8 (10.68 to 11.08) | 9.399 (9.187 to 9.549) | 8.561 (8.457 to 8.63) | 8.544 (8.498 to 8.635) |  | 47.2 (46.42 to 47.49) | 1.15x | 1.26x | 1.00x | 4.37x |
| mini-h4096-p256 | prefill_tps | 99.68 (99.63 to 99.98) | 91.67 (91.36 to 92.1) | 76.6 (76.47 to 77.08) | 76.57 (76.42 to 77.02) |  | 523.1 (518.8 to 536.1) | 1.09x | 1.30x | 1.00x | 5.25x |
| mini-larger | decode_tps | 15.86 (15.79 to 15.94) | 14.72 (14.67 to 14.87) | 11.44 (11.32 to 11.5) | 11.39 (11.35 to 11.55) |  | 50.45 (49.79 to 51.29) | 1.08x | 1.39x | 1.00x | 3.18x |
| mini-larger | prefill_tps | 23.34 (23.26 to 23.48) | 23.72 (23.69 to 23.75) | 23.19 (23.09 to 23.37) | 23.22 (23.15 to 23.35) |  | 66.68 (66.62 to 67.56) | 0.98x | 1.01x | 1.00x | 2.86x |
| moe-cublas-32 | kernel_loop_s | 0.2577 (0.254 to 0.2599) | 0.19 (0.1872 to 0.1911) | 0.3114 (0.3088 to 0.314) | 0.3119 (0.3105 to 0.3141) |  |  | 0.74x | 1.21x | 1.00x |  |
| moe-cublas-grouped | kernel_loop_s | 0.1701 (0.1693 to 0.173) | 0.1101 (0.1099 to 0.1108) | 0.1089 (0.1087 to 0.1099) | 0.1092 (0.1089 to 0.1098) | 2.124 (2.116 to 2.146) |  | 0.65x | 0.64x | 1.00x |  |
| moe-cublas | kernel_loop_s | 0.1733 (0.1727 to 0.2378) | 0.1129 (0.1128 to 0.1133) | 0.1117 (0.1114 to 0.1119) | 0.1122 (0.1118 to 0.1132) | 2.142 (2.127 to 2.143) |  | 0.65x | 0.64x | 1.00x |  |
| ollama-granite3-1-moe-1b | prefill2_tps | 638.5 (634.8 to 642.9) | 1155 (1136 to 1225) | 18.1 (18 to 18.15) | 18.08 (18.05 to 18.1) |  | 1.575e+04 (1.568e+04 to 1.583e+04) | 0.55x | 35.27x | 1.00x | 24.67x |
| ollama-granite3-1-moe-1b | decode2_tps | 18.59 (18.44 to 18.74) | 19.76 (19.56 to 19.99) | 14.17 (14.11 to 14.24) | 14.43 (14.1 to 14.5) |  | 346.3 (335 to 347.5) | 0.94x | 1.31x | 1.02x | 18.63x |
| ollama-granite3-1-moe-1b | prefill_tps | 99.85 (99.73 to 101.1) | 112.9 (112.4 to 113.6) | 14.85 (14.83 to 14.85) | 14.87 (14.83 to 14.88) |  | 1.325e+04 (1.316e+04 to 1.37e+04) | 0.88x | 6.72x | 1.00x | 132.67x |
| ollama-granite3-1-moe-1b | decode_tps | 13.15 (12.76 to 13.23) | 13.49 (13.07 to 13.56) | 14.23 (14.14 to 14.35) | 14.11 (14.08 to 14.13) |  | 293.5 (290.9 to 303) | 0.97x | 0.92x | 0.99x | 22.33x |
| ollama-granite3-1-moe-1b | load_s | 3.78 (3.77 to 3.79) | 3.62 (3.61 to 3.62) | 9.99 (9.95 to 10.01) | 9.98 (9.73 to 9.98) |  | 1.24 (1.23 to 1.24) | 0.96x | 2.64x | 1.00x | 3.05x |
| ollama-smollm2-135m | prefill2_tps | 545.7 (539.2 to 549.2) | 512 (509.9 to 520.9) | 156.3 (155.5 to 156.6) | 156.6 (155.6 to 158.2) |  | 3.629e+04 (3.609e+04 to 3.741e+04) | 1.07x | 3.49x | 1.00x | 66.50x |
| ollama-smollm2-135m | decode2_tps | 35.74 (33.02 to 36.97) | 37.11 (33.61 to 37.28) | 3.104 (3.082 to 3.123) | 3.091 (3.086 to 3.123) |  | 538 (519.2 to 549.1) | 0.96x | 11.51x | 1.00x | 15.05x |
| ollama-smollm2-135m | prefill_tps | 136.6 (136.3 to 137.3) | 140.5 (140.3 to 140.8) | 109.9 (109.6 to 110.2) | 110.4 (109.8 to 110.5) |  | 3.199e+04 (3.108e+04 to 3.357e+04) | 0.97x | 1.24x | 1.00x | 234.30x |
| ollama-smollm2-135m | decode_tps | 18.91 (18.84 to 19.1) | 18.91 (18.72 to 19.16) | 3.04 (3.003 to 3.057) | 3.039 (3.025 to 3.051) |  | 494.2 (484.7 to 501.4) | 1.00x | 6.22x | 1.00x | 26.13x |
| ollama-smollm2-135m | load_s | 2.26 (2.26 to 2.26) | 2.17 (2.17 to 2.19) | 1.96 (1.95 to 1.96) | 1.96 (1.95 to 1.96) |  | 0.99 (0.99 to 1) | 0.96x | 0.87x | 1.00x | 2.28x |
| ollama-smollm2-latest | prefill2_tps | 2167 (1906 to 2210) | 2132 (2116 to 2188) | 7.709 (7.699 to 7.713) | 7.723 (7.705 to 7.74) |  | 1.015e+04 (1.011e+04 to 1.015e+04) | 1.02x | 281.14x | 1.00x | 4.68x |
| ollama-smollm2-latest | decode2_tps | 22.56 (22.36 to 22.85) | 22.31 (22.02 to 22.62) | 7.97 (7.92 to 7.981) | 7.941 (7.901 to 8.037) |  | 139.4 (137.4 to 139.5) | 1.01x | 2.83x | 1.00x | 6.18x |
| ollama-smollm2-latest | prefill_tps | 81.92 (81.58 to 82.83) | 82.51 (81.84 to 83.36) | 6.939 (6.933 to 6.954) | 6.94 (6.928 to 6.949) |  | 8916 (8838 to 9046) | 0.99x | 11.81x | 1.00x | 108.84x |
| ollama-smollm2-latest | decode_tps | 14.26 (13.99 to 14.39) | 14.11 (14.04 to 14.12) | 7.878 (7.403 to 7.96) | 7.938 (7.887 to 7.964) |  | 134.3 (133.6 to 137.9) | 1.01x | 1.81x | 1.01x | 9.42x |
| ollama-smollm2-latest | load_s | 3.69 (3.69 to 3.71) | 3.68 (3.68 to 3.7) | 8.63 (8.59 to 8.64) | 8.62 (8.61 to 8.63) |  | 1.24 (1.24 to 1.25) | 1.00x | 2.34x | 1.00x | 2.98x |

What was measured about the rows that got worse (from the runs' `host_gpu_*` counters):

* **`moe-cublas`, `moe-cublas-grouped`, `moe-cublas-32`.**
  * `card_before` never starts the driver for the first two: `host_gpu_start: started=0`. 0029's cost rule keeps every product on the host.
  * 0061 starts the driver (0.73 s on its own thread) and warms the first new shape (0.19 s). The RateBook then keeps all 110 / 18 calls on the
    host, so the run pays the host's time while two other threads compete for the same 16 vCPUs.
  * Not done: deciding host-or-card before starting the driver for a call the rule will send to the host anyway.
* **`lib-gemm_bf16_small` (1024x8x1024).**
  * Each call is 0.04 ms on the card. The 400 calls finish before the warm thread has loaded the library's kernel (0.15 s), so every call took
    0029's path (`warm_calls=398`).
  * The run also pays the namespace load (0.06 s) and the warm itself. Per call, it is 0.053 ms against 0.040 ms.
  * An earlier version that ran such calls on the host while the driver started was worse still: 0.41 ms per call, the host's time.
* **`lib-grouped_bf16`, `torch-linear_bf16_32` whole runs.** The steady state is the same or better (1.08x, 0.99x). The loss is the cold start: the
  first calls go to 0029 or the host while the library warms.
* **Ollama granite3.1-moe:1b, second prefill (0.55x).**
  * With logging on, one run's 78 library calls on the card took 4.6 ms in all (3.2 ms in the library). 8 calls took 0029's path while warming
    and 6 stayed on the host by the rule. That does not add up to the 0.18 s lost.
  * The cause was not found. Granite's decode and smollm2:1.7b were back to 0.94x to 1.02x in this run (0.82x to 0.90x in the first run, before
    the last two fixes).
* **mini-A, h1024/h2048 prefill (0.92x to 0.94x).** These are small models whose products 0029 already did. The difference is the driver start
  and the library warm, as above. Not measured further.

## 4. Error vs the simulator

`VGPU_HOST_GPU_LIBS_VERIFY=1` makes the card compute every call it can take while the simulator computes it too. The simulator's result is kept,
and the two are compared element by element.

* Library, torch, mini and moe rows: `scripts/r26/verify_runs.sh`, data in `card-libs-r26-data/verify4`.
* Ollama: `scripts/r26/verify_ollama.sh`, data in `verify-ollama2`.

| workload | calls compared | calls differing | elements differing / compared | worst relative | worst absolute | wrong |
|---|---:|---:|---:|---:|---:|---:|
| lib-batched_bf16 | 4 | 4 | 52 / 1048576 | 0.00641026 | 0.00390625 | 0 |
| lib-gemm_bf16_256 | 4 | 4 | 1884220 / 4194304 | 1.48537 | 0.125 | 0 |
| lib-gemm_bf16_32 | 4 | 4 | 1112 / 524288 | 0.00769231 | 0.125 | 0 |
| lib-gemm_bf16_small | 4 | 4 | 8 / 32768 | 0.00558659 | 0.03125 | 0 |
| lib-gemm_f16_32 | 4 | 4 | 10936 / 524288 | 0.00242866 | 0.015625 | 0 |
| lib-gemv_bf16 | 4 | 0 | 0 / 16384 | 0 | 0 | 0 |
| lib-grouped_bf16 | 4 | 4 | 92 / 262144 | 0.00714286 | 0.0078125 | 0 |
| lib-lt_bias_bf16 | 4 | 4 | 1048 / 524288 | 0.00775194 | 0.0625 | 0 |
| lib-lt_fp8 | 4 | 4 | 29156 / 524288 | 0.0646766 | 0.0625 | 0 |
| lib-lt_gelu_f16 | 4 | 4 | 180600 / 524288 | 0.00563041 | 0.015625 | 0 |
| lib-sbatched_bf16 | 4 | 4 | 52 / 1048576 | 0.00641026 | 0.00390625 | 0 |
| lib-sgemm_512 | 4 | 4 | 973868 / 1048576 | 0.000232185 | 8.58307e-06 | 0 |
| mini-A | 3995 | 1899 | 30395 / 6751232 | 0.119473 | 0.00195312 | 0 |
| mini-B | 3599 | 2861 | 3811548 / 36813568 | 0.314795 | 0.0078125 | 0 |
| mini-h1024-decode | 1920 | 259 | 82748 / 2491392 | 2.19932 | 0.015625 | 0 |
| mini-h1024-p256 | 711 | 377 | 822757 / 15319008 | 2.04673 | 0.0625 | 0 |
| mini-h2048-decode | 2168 | 512 | 193030 / 5076480 | 1.6333 | 0.015625 | 0 |
| mini-h2048-p256 | 813 | 581 | 3265222 / 30576192 | 1.90896 | 0.125 | 0 |
| mini-h4096-decode | 2273 | 1099 | 155683 / 10074112 | 1.4195 | 0.125 | 0 |
| mini-h4096-p256 | 840 | 705 | 6940748 / 61090560 | 2.34659 | 0.25 | 0 |
| mini-larger | 929 | 564 | 154632 / 7512064 | 1.4195 | 0.125 | 0 |
| moe-cublas-32 | 56 | 55 | 17828 / 7078400 | 0.0078125 | 0.25 | 0 |
| moe-cublas-grouped | 20 | 11 | 29 / 443392 | 0.00775194 | 1 | 0 |
| moe-cublas | 112 | 58 | 71 / 443392 | 0.00746269 | 4096 | 0 |
| torch-bmm_bf16 | 4 | 4 | 84 / 1048576 | 0.00775194 | 0.03125 | 0 |
| torch-linear_bf16_1 | 4 | 4 | 8 / 16384 | 0.005 | 0.00390625 | 0 |
| torch-linear_bf16_32 | 4 | 4 | 1240 / 524288 | 0.00775194 | 0.0078125 | 0 |
| torch-linear_bias_bf16_32 | 4 | 4 | 1452 / 524288 | 0.0078125 | 0.0078125 | 0 |
| torch-mm_f32 | 4 | 4 | 972916 / 1048576 | 0.000230797 | 2.28882e-05 | 0 |
| torch-mm_tf32 | 4 | 4 | 1038172 / 1048576 | 0.000657604 | 6.48499e-05 | 0 |
| torch-scaled_mm_fp8 | 4 | 4 | 28192 / 524288 | 0.0588235 | 0.00390625 | 0 |
| ollama-granite3-1-moe-1b | 92 | 92 | 392545 / 412896 | 0.126 | 0.000809 | 0 |
| ollama-smollm2-latest | 0 | 0 | 0 / 0 | 0 | 0 | 0 |
| ollama-smollm2-135m | 828 | 828 | 53054648 / 65456832 | 1.11 | 16 | 0 |


How to read the table:

* **Worst relative error over 1.** These cases (`lib-gemm_bf16_256`, the mini models) are on elements whose value is near 0. The worst absolute
  error there is 0.125 to 0.25 on bf16 outputs, from products over k = 4096.
* **`moe-cublas`.** Its worst absolute error of 4096 is on outputs around 5e5: relative 0.0075, one bf16 step.
* **`ollama-smollm2-latest`.** It had no library call the verify path could compare. Its cuBLAS products are f16 with `CUBLAS_COMPUTE_16F` and
  went to the host by the rule during this run. Its text was still the same as the host's and native's.
* **Ollama text.** In the verify runs, granite and smollm2:1.7b gave the same text as the host and native. smollm2:135m's continuation follows
  the card's f16 rounding.
* **Verify waits.** Verify mode, `VGPU_HOST_GPU_LIBS_FORCE` and any call the host would take over 0.1 s on wait for the driver to start rather
  than running on the host. The FP8 rows depend on this: before the change, their first call ran 12.4 s on the host while the driver started.

## 5. Proofs

`scripts/r26/prove61.sh` was run on the head's build (`card-libs-r26-data/prove3`):

* **Programs.** scripts/r6prove/prove.sh ran on 16 whole programs and the 19 bench_turbo kernels, in simple and turbo. Base against fin:
  `files=140 different=0 empty_hash_files=0`, and no non-zero exit codes.
* **Library rows.** Every row of section 2 ran in simple mode and in card-less turbo, base against fin, comparing result hashes: `runs=38
  different=0`.
* **Unit test.** The test `test_turbo_r26_libs` (10 tests) is wired into the turbo CI workflow and passes on the rig.

Older data in `card-libs-r26-data` comes from builds before the last fixes and is kept for reference:

* `table`, `table2`, `verify`, `verify2`, `verify-ollama`: before the start and wait changes;
* `prove`: the first proof.

## 6. Not tested

* **cuDNN attention (0034's sdpa).** Not done; it was skipped by the coordinator's instruction. It stays on 0034's hand-written path.
* **r23 `ops_bench` rows.** Not run. Only the moe_ergo proxies were run.
* **Full test suite.** No full ctest / e2e suite and no clean `build.sh` from scratch. The rig was built incrementally, and the patch was
  checked with `apply.sh` against the r25 fold.
* **Other hardware.** No card other than the L4 (sm_89). Hopper/Blackwell FP8 and the cuBLASLt kernels picked there are untested.
* **Card-homed memory.** Part B's card-homed memory itself was not tested: `lib_deliver` pulls results into the simulator's memory, which is the
  only home today.
* **`lib-gemv_bf16` crash in `card_before`.** One round crashed (rc -11, round 4 of table2) on the base build. It was not investigated, and
  0061's build did not crash in any run.

## 7. Files shared with other patches

Patch 0061 (`turbo/patches/0061-card-libs.patch`) edits these engine files, which other turbo patches also edit:

* `include/vgpu/host_gpu_rt.hpp`
* `include/vgpu/runtime/runtime.hpp`
* `nvidia/src/cublas_api.cpp`
* `nvidia/src/cublaslt_api.cpp`
* `nvidia/src/runtime_api.cpp`
* `src/runtime/host_gpu.cpp`
* `src/runtime/host_gpu_cardops.inc`
* `src/runtime/runtime.cpp`

Its new files are under `turbo/files`:

* `host_gpu_r26_libs*.inc`
* `vgpu/host_gpu_r26_libs.hpp`
* the shims' `cublas_r26_libs.inc` and `cublaslt_r26_libs.inc`
* the unit test

It also touches:

* `.github/workflows/turbo.yml` (the test)
* `turbo/README.md` (the 0061 row)
* `turbo/docs/upstream-sync.md`

