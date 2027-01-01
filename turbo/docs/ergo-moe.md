# Ergo-shaped MoE decode: grouped expert products, router fusion, and the turbo matrix-vector path (round 13, part A)

Branch `r13-moe`, patch `turbo/patches/0021-cublas-gemv.patch`, kernel `turbo/files/include/vgpu/simd/turbo_gemv.hpp`, test `turbo/files/tests/unit/test_turbo_gemv.cpp`.
Program: `scripts/bench-programs/moe_ergo.cu`. Drivers: `scripts/r13/moe_ab.py` (alternating-pair timing), `scripts/r13/moe_prove.sh` (same-bits check). Raw data: `docs/data/r13-moe/`.
Context: Ergo (`turbo/docs/ergo-proxy.md` on branch `r9-ergo-proxy`): 64 layers, hidden 8192, 256 routed experts with sigmoid top-8 and one shared expert, SwiGLU experts.

## What was asked, what was found

The round asked for a turbo fast path for "grouped expert matmul + router fusion". Measured first, then built what the measurement pointed at:

1. **Grouping the 8 per-expert products into one launch, and fusing the router with the shared expert's product, changes nothing in the simulator** when the products are
   hand-written kernels (21 launches per layer against 5: 0.3% apart, inside the 0.4% noise), in simple and in turbo. Time is the instructions the kernels execute,
   not the launches. So there is no grouped-kernel fast path to build for hand-written kernels; this is a result, not a skipped step.
2. **When the products are cuBLAS calls** (what a framework's MoE layer does: `cublasGemmEx` per expert, or `cublasGemmGroupedBatchedEx`), the simulator runs them on the host
   through the shim's strict-chain host GEMM after copying the whole matrix out of device memory. A decode product (n = 1) is the worst shape for that path. Turbo now streams the
   matrix in 256 KiB row blocks and runs a widening FMA / `vdpbf16ps` pass: **the layer loop is 6.8x faster in turbo** (2.77 s to 0.41 s for 4 layers), and the process 2.3x
   faster (the rest is the program's own setup and host check). Simple mode is untouched (same bits, same counters).
3. Turbo as it was (before the patch) gave **1.10x on the kernel-written layers and 1.00x on the cuBLAS-written layers**; the kernel-written layers' gain comes from turbo's
   existing CPU-native paths (which of them was not profiled here), and it does not depend on grouping or fusing.

## The test program (`moe_ergo.cu`): what it is and is not

One decode token (one activation row) through L identical MoE layers. Per layer: router logits (256 rows of hidden), sigmoid, top-8 (ties to the lower index), gates
renormalised to sum 1, eight routed experts (gate, up, SwiGLU, down) plus the shared expert, weighted sum, residual add, back to the input dtype. Hidden 4096 or 8192, expert
ff 4096, bf16 or fp16.

* Memory: `nmat` distinct expert weight sets are materialised (8 by default; 4 at hidden 8192) and expert `e` uses set `e % nmat`, so a 256-expert router runs in under 2 GB.
  The weights are a fixed pseudo-random pattern of period 65521, not trained weights. **Not Ergo**: no real weights, no 64 layers per run (L = 4 here), MXFP4 is part C, not here.
* `impl=kernels`: warp-per-row GEMV kernels with 16-byte loads (the way a decode path is written by hand). `grouped=0`: 8 gate/up launches and 8 down launches per layer;
  `grouped=1`: one gate/up launch and one down launch with the expert slot on the grid's y (the shared expert is a ninth slot). `fused=1`: router logits and the shared expert's
  gate/up in one launch (they read the same activation row); `fused=0`: separate launches.
* `impl=cublas`: every product is a `cublasGemmEx` with n = 1 (bf16 or fp16 operands, f32 compute, T results). `grouped=0`: the host reads the routing back and loops over
  the 8 experts (3 products each); `grouped=1`: `cublasGemmGroupedBatchedEx` (gate and up as two groups of 8, down as one group of 9 with the shared expert, from device pointer
  tables built by a kernel); `fused=1`: router and shared gate/up as one grouped call of three groups with different m.
* Check (every run, before PASS): layer 0 against a double-precision host computation, expert choice included (a tie within 1e-6 accepted); `worst_err_over_bound` printed (0 = exact,
  1 = at the bound). The cuBLAS variant checks stage by stage from the device's own previous stage with the bound of f32 accumulation plus one ulp of the result type.
* `kernel_loop_s` is the program's own wall time around the layer loop; "process CPU" is wait4 user + system of the whole process (setup, host check and all).

## Setup

Rig `i-0xxxxxxxxxxxxxxxx` (us-west-1), 16 vCPU Xeon Platinum 8488C (Sapphire Rapids: AVX-512, AVX512-BF16, AMX), 30 GB, kernel 7.0.0-1018-aws, no GPU. Engine built from this branch
(`cmake -B build -DVGPU_LTO=OFF`, g++ 13.3, CUDA 13.0.88 from NVIDIA's apt repository, the packages of the CI toolchain image, native on the rig). A = tree without patch 0021
(`build/`), B = with it (`build_p/`). Program built `nvcc -O2 -arch=sm_90 -cudart shared -lcublas`, simulated GPU `nvidia/h100`, `VGPU_THREADS=1`, pinned to vCPU 2 (sibling 10 idle),
the JIT switches of `scripts/r6prove/ab.py`, no license wrapper (`VGPU_ENTERPRISE_MODE=turbo VGPU_TC_EXACT=0` as the existing harnesses set). 5 pairs, alternating A B / B A, medians.
Default shape: hidden 4096, ff 4096, 256 experts, nmat 8, 4 layers.

## Step 1: baseline (patch absent; A/A control, `docs/data/r13-moe/step1/`)

Noise (the same build against itself): at most 0.4%. The step 1 runs overlapped a `nice -n 19` compile on the other vCPUs from the third configuration on; the step 3 A columns
(run alone) reproduce these numbers within 0.3%.

| shape | impl, grouped, fused | simple loop s / process CPU s | turbo loop s / process CPU s | turbo / simple (loop; CPU) |
| --- | --- | --- | --- | --- |
| 4096 x 4096 bf16 | kernels, 0, 0 (21 launches) | 6.189 / 6.969 | 5.629 / 6.461 | 1.10x; 1.08x |
| 4096 x 4096 bf16 | kernels, 1, 1 (5 launches) | 6.169 / 6.958 | 5.611 / 6.459 | 1.10x; 1.08x |
| 4096 x 4096 bf16 | kernels, 1, 0 (6 launches) | 6.198 / 6.975 | 5.633 / 6.466 | 1.10x; 1.08x |
| 4096 x 4096 bf16 | cublas, 0, 0 (39 calls) | 2.788 / 4.243 | 2.780 / 4.235 | 1.00x; 1.00x |
| 4096 x 4096 bf16 | cublas, 1, 1 (7 calls) | 2.780 / 4.237 | 2.800 / 4.268 | 0.99x; 0.99x |
| 4096 x 4096 bf16 | cublas, 1, 0 | 2.799 / 4.261 | 2.774 / 4.238 | 1.01x; 1.01x |

Grouped against per-expert, and fused against separate router: 0.2% to 0.5% apart in every row, both modes: no effect. Where the time goes (`perf`, turbo, before the patch, in
`docs/data/r13-moe/perf/`): kernels are the SASS tier (`h_global`, `PRMT`, `FFMA`, `IMAD`, `SHF` handlers; no interpreter fallback for this program); the cuBLAS shape is the host
GEMM's panel pack and block kernel (26% of the whole process) plus the copy of each 33 MB matrix into a fresh buffer (page faults, `cpu_sys` 1.45 s of 4.2 s).

## Step 2: patch 0021

In `gemm_mixed` (`nvidia/src/cublas_api.cpp`), under `vgpu::simd::turbo::cpu_turbo_enabled()` only: a product with half or bfloat16 operands, n = 1, `op(A) = A^T` (a row of the
operator is contiguous in device memory), beta = 0, dense C, runs `turbo_gemv::gemv_rows`:

* the vector is read once (k elements) and widened to float once;
* the matrix is copied out of device memory in blocks of about 256 KiB of rows into one reused buffer (stays in L2; no whole-matrix allocation, no page faults);
* each row is a pass with four accumulators: **AVX512-BF16 `vdpbf16ps`** for bf16 where the CPU has it (32 products per instruction), **AVX-512F** widening and FMA otherwise
  (bf16 by a shift, f16 by `vcvtph2ps`), **AVX2 + FMA + F16C** on 256 bits as the sibling; the target is picked once from `turbo::detect()`; a host below AVX2/FMA/F16C keeps the exact path;
* the result is rounded to the output type by the shim's own `c_put` (the same rounding as before).

Anything else (n > 1, beta != 0, padded C, a failed copy, other types) takes the path that was there. Grouped and batched calls reach it through the `cublasGemmEx_64` they
already make per entry; `cublasGemmGroupedBatchedEx` itself was not changed (it already reads its pointer arrays once).

Differences from the exact path, all allowed in turbo (`docs/modes.md`): fused multiply-add instead of round-product-then-round-sum, a different summation order, and
`vdpbf16ps` reading denormal bf16 inputs as zero. Classes are kept (NaN, infinities, zeros: tested). `test_turbo_gemv` runs 568 cases per target (avx2, avx512, bf16; both formats,
k from 1 to 4100 around every vector width, several row blocks, `lda > k`, NaN / infinity / zero rows) against a double sum within `4 k 2^-24 sum|terms|`; it passes on the rig at all three targets.

## Step 3: A/B and same bits (`docs/data/r13-moe/step3/`)

Process CPU includes setup (host-side weight fill, host copy in, the double-precision check), which the patch does not touch; the loop column is the thing the patch changes.

| shape | impl, grouped, fused | mode | A loop s | B loop s | B / A loop | A CPU s | B CPU s | B / A CPU | program hash A / B |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4096 x 4096 bf16 | kernels, 1, 1 | simple | 6.173 | 6.150 | 0.996 | 6.972 | 6.948 | 0.997 | same |
| 4096 x 4096 bf16 | kernels, 1, 1 | turbo | 5.607 | 5.594 | 0.998 | 6.451 | 6.444 | 0.999 | same |
| 4096 x 4096 bf16 | cublas, 0, 0 | simple | 2.777 | 2.779 | 1.001 | 4.230 | 4.231 | 1.000 | same |
| 4096 x 4096 bf16 | cublas, 0, 0 | **turbo** | 2.765 | **0.406** | **0.147** | 4.219 | 1.859 | 0.441 | differ (last bits) |
| 4096 x 4096 bf16 | cublas, 1, 1 | simple | 2.775 | 2.776 | 1.000 | 4.229 | 4.229 | 1.000 | same |
| 4096 x 4096 bf16 | cublas, 1, 1 | **turbo** | 2.763 | **0.423** | **0.153** | 4.216 | 1.875 | 0.445 | differ (last bits) |
| 4096 x 4096 bf16 | cublas, 1, 0 | simple | 2.774 | 2.775 | 1.000 | 4.226 | 4.226 | 1.000 | same |
| 4096 x 4096 bf16 | cublas, 1, 0 | **turbo** | 2.765 | **0.424** | **0.153** | 4.218 | 1.876 | 0.445 | differ (last bits) |
| 4096 x 4096 fp16 | cublas, 0, 0 | simple | 2.925 | 2.925 | 1.000 | 5.225 | 5.227 | 1.000 | same |
| 4096 x 4096 fp16 | cublas, 0, 0 | **turbo** | 2.912 | **0.426** | **0.146** | 5.214 | 2.727 | 0.523 | same |
| 4096 x 4096 fp16 | kernels, 1, 1 | simple | 10.106 | 10.098 | 0.999 | 11.108 | 11.105 | 1.000 | same |
| 4096 x 4096 fp16 | kernels, 1, 1 | turbo | 9.527 | 9.544 | 1.002 | 10.588 | 10.606 | 1.002 | same |
| 8192 x 4096 bf16, nmat 4 | cublas, 1, 1 | simple | 5.716 | 5.751 | 1.006 | 7.870 | 7.906 | 1.005 | same |
| 8192 x 4096 bf16, nmat 4 | cublas, 1, 1 | **turbo** | 5.715 | **0.842** | **0.147** | 7.869 | 2.995 | 0.381 | differ (last bits) |
| 4096 x 4096 bf16, 8 threads (vCPU 0-7, 3 pairs) | cublas, 1, 1 | turbo | 1.876 | 0.422 | 0.225 | 4.542 | 1.900 | 0.418 | differ (last bits) |

Speed-up of the loop, turbo, B over A: **6.8x** (hidden 4096, bf16), 6.8x (fp16), 6.8x (hidden 8192), 4.4x at 8 host threads (the exact path scales with threads, the new path does not).

Same bits (`moe_prove.sh`, 8 configurations, 2 layers): simple, A against B: program hash, D2H byte hash and counters identical in all eight. Turbo, A against B: counters identical
(8 of 8), final activation hash identical in 3 of 8 (the two small shapes and the hash of kernels) and different in the five full-size cuBLAS shapes, every run PASS against the
double-precision reference with the same `worst_err_over_bound` (0.94 bf16, 0.76 fp16; those values are the rounding of the 16-bit results, not the sum).

What is left in the loop after the patch (`perf`): the kernel is 3% of the process; the 0.41 s is mostly the copy out of simulated device memory (`memcpy`, 0.9 GB of matrices per layer
at about 9 GB/s) and the program's own host work.

## Limits and untested

* Only n = 1. A tokens-per-expert batch (n = 2 to 16) is not taken (the tensor-core sum model owns n >= 2 on cards that have one); prefill-shaped MoE is not covered.
* Single host thread inside the new path (the exact path used up to `VGPU_THREADS` threads per call): at 8 threads the gain is 4.4x, not 6.8x. Beyond about 12 threads the exact path
  may win; not measured. The device-to-host copy holds the runtime's one lock, so threads would only split the arithmetic, which is already 3% of the time.
* `cublasLt` (what PyTorch's `addmm` uses for a linear layer with bias) is not changed: `cublaslt_api.cpp` has its own host GEMM. mini-Ergo under PyTorch and Ollama's granite were **not
  run** in this round. Ollama's `libggml-cuda.so` carries PTX only and its quantised matrix products are hand-written kernels, so patch 0021 does not apply to it (round 10 profile).
* Hand-written kernel products (the first half of the table) gain nothing from this patch; their remaining cost is the number of SASS instructions the kernels execute (not counted in this round).
* Weights are a pattern, not trained values; 4 layers per run, not 64; one rig, one CPU model (Sapphire Rapids: `vdpbf16ps` path measured; the AVX-512F and AVX2 siblings are
  tested for correctness at every target but were not timed).
