# Library matrix products in turbo: cuBLASLt with a bias, token batches per expert, block-scaled FP4 (round 15, part lt)

Branch `r15-lt`, patch `turbo/patches/0027-lt-gemm.patch`, kernels `turbo/files/include/vgpu/simd/turbo_gemm16.hpp`, unit test
`turbo/files/tests/unit/test_turbo_gemm16.cpp`, shim-path test `scripts/r15/ci_lt.sh` (the `lt-shim-paths` job of the `turbo` workflow).
Programs and drivers: `scripts/r15/` (`lt_bench.cu`, `linear_bench.py`, `ab.py`, `run_ab.sh`, `prove_lt.sh`, `gate_grid.sh`, `blas_trace.c`),
`scripts/bench-programs/moe_ergo.cu` (new `tokens=N`). Raw data: `docs/ergo-lt-data/`.

Measured 2026-12-06 on rig `i-0xxxxxxxxxxxxxxxx` (us-east-1, Xeon Platinum 8488C, 8 vCPU = 4 cores, AVX-512 with BF16 and FP16), CUDA 13.0 toolkit,
PyTorch 2.14.1+cu130. No GPU: every "exact" number here is the simulator's simple mode, not a card.

## What round 13 left

`turbo/docs/ergo-moe.md` (patch 0021) gave `cublasGemmEx` a turbo path for one shape: half or bfloat16 operands, one column (a decode token), the operator's
rows contiguous, `beta = 0`. Its limits section listed what a framework's layers still ran on the exact host path:

1. `cublasLtMatmul`: what PyTorch's `addmm` calls for `nn.Linear` with a bias. `cublaslt_api.cpp` has its own host product.
2. More than one column: a batch of token rows through an expert (prefill-shaped MoE). The tensor-core sum model owns n >= 2 in the exact path.
3. Block-scaled FP4 in cuBLASLt (`turbo/docs/ergo-fp4.md`, "Only the hand-written conversion path is faster").

## What a framework really calls (measured first)

`scripts/r15/blas_trace.c` is an `LD_PRELOAD` library that prints one line per cuBLAS / cuBLASLt product. PyTorch 2.14.1+cu130 on the `nvidia/rtx5090`
profile (`docs/ergo-lt-data/calls/`):

| program | calls |
| --- | --- |
| `nn.Linear(512, 512)` bf16 with a bias, one row | `cublasLtMatmul`, TRANSA = T, A 512 x 512, D 512 x 1, `EPILOGUE_BIAS`. **One row goes to cuBLASLt too.** |
| the same, 16 rows | `cublasLtMatmul`, D 512 x 16, `EPILOGUE_BIAS` |
| `nn.Linear` without a bias, 16 rows | `cublasGemmEx` T, N, m = 512, n = 16, k = 512, f32 compute |
| mini-Ergo (`x @ W`, W stored [in, out]) | `cublasGemmEx` **N, N** for every weight product (m = ff, n = tokens, k = hidden: the columns of the operator are contiguous, not its rows), n = 1 in decode and 31 to 64 in prefill; attention through `cublasGemmStridedBatchedEx` (which calls `GemmEx` per head) |

So patch 0021 never ran for mini-Ergo (its operator is stored the other way round) and never for a linear layer with a bias.

## The patch

Three products, one header (`turbo_gemm16.hpp`). In every one the operator (the big matrix) is streamed out of simulated device memory in pieces of
about 256 KiB that stay in cache, never copied or converted whole; the small operand (the token rows) is read once.

* **`gemm_tn`** (rows of the operator contiguous: `nn.Linear`). Each output is a dot product. On AVX-512 four token columns go over a row at a time (the
  row is loaded once for four products; bf16 by AVX512-BF16 `vdpbf16ps`, f16 and plain AVX-512 by widening and FMA); left-over columns and AVX2 hosts
  use the row kernels of patch 0021.
* **`gemm_nn`** (columns of the operator contiguous: `x @ W`). Each output column is built as `y += A[:, p] * b[p]`, four columns of A to a pass, widening A on the fly.
  Every output adds its terms in the order of p.
* **`gemm_tn_f32d`** (block-scaled operands). A row of FP4 or FP8 values times its block scales is dequantised to floats (exact: E2M1 times UE4M3 is six
  significant bits) 16 values to an AVX-512 table permute, and the sums are FMA in double. A product of two such floats is exact in double.

Where they are called, all behind `cpu_turbo_enabled()` (simple mode takes the code that was there):

1. `gemm_mixed` in `nvidia/src/cublas_api.cpp`, a second block after the one of 0021: half / bfloat16 operands with beta, a padded C, an operator
   stored either way, B transposed or not, one column or a token batch up to the widths of the dispatch rule below. (n = 1, T, beta 0 still takes 0021's block.)
2. `matmul_run` in `nvidia/src/cublaslt_api.cpp`: the sums of a strip of columns come from the turbo kernels when both operands are half or bfloat16 with
   no scale (kinds 1 and 2), or FP4 x FP4 / FP8 x FP8 with VEC16_UE4M3 / VEC32_UE8M0 block scales and both operands contiguous along K (kind 3). **The epilogue
   is not touched**: bias, RELU, GELU, the auxiliary outputs, the backward epilogues, `beta * C`, alpha vectors, batches and D's own block quantisation are
   the same code for every path, fed from the turbo sums. Only the two epilogues that sum an operand (BGRADA, BGRADB) keep the exact path.
3. Host threads: a product with at least four columns and 2^25 multiply-adds is shared out over `VGPU_THREADS` threads (the shim's `hostpar` pool, as the
   exact path does). The result does not depend on the thread count (unit test, and `ci_lt.sh` on one against three threads).

MXFP4 itself (E2M1 with one UE8M0 scale per 32) has **no entry point** in cuBLASLt: the card refuses FP4 operands with any scale mode but VEC16_UE4M3
(measured on an RTX PRO 6000 by the engine's `lowprec_lt` test; the shim returns the same `INVALID_VALUE`). The block-scaled forms the library has are
NVFP4 (E2M1, UE4M3 per 16) and MXFP8 (E4M3 / E5M2, UE8M0 per 32); both got the path.

## Where the path stops (the dispatch rule, measured)

The first build took every half / bfloat16 `cublasGemmEx`. The five-pair A/B of that build (`docs/ergo-lt-data/ab-ungated/`) showed mini-Ergo's **prefill at the
default thread count 11% slower** (hidden 1024: 2.158 s to 2.399 s, control 2.185 s) while everything pinned to one thread was faster or equal. A
grid over shapes and widths (`docs/ergo-lt-data/gate/ungated_gemmex_grid.txt`, one run per cell) explains it: the exact path for n >= 2 converts the
whole operator to floats once (about 2 ns an element) and then multiplies with the tensor-core sum model's blocked kernel on every host thread. Its
cost is the conversion when the batch is narrow and almost nothing but a fast multiply when it is wide and the operator fits in cache; there the
streaming kernels lose. Ungated, turbo-with / turbo-without (below 1 is faster):

| `cublasGemmEx` shape | n = 2 | n = 8 | n = 16 | n = 32 | n = 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| rows contiguous (T), 4096 x 4096, all vCPUs / 1 thread | 0.21 / 0.13 | 0.37 / 0.18 | 0.43 / 0.25 | 0.47 / 0.33 | 0.59 / 0.43 |
| rows contiguous, 1024 x 1024 | 0.25 / 0.25 | 0.42 / 0.42 | 0.71 / 0.53 | 0.94 / 0.59 | 1.03 / 0.68 |
| rows contiguous, m 128, k 64 (an attention head) | 0.46 / 0.45 | 0.96 / 1.01 | 1.19 / 1.20 | 1.13 / 1.15 | 1.13 / 1.14 |
| columns contiguous (N), 4096 x 4096 | 0.27 / 0.14 | 0.41 / 0.30 | 0.47 / 0.43 | 0.63 / 0.59 | 0.85 / 0.83 |
| columns contiguous, 1024 x 1024 | 0.30 / 0.30 | 0.57 / 0.55 | 1.08 / 0.69 | 1.10 / 0.82 | 1.28 / 0.90 |
| columns contiguous, m 64, k 1024 | 0.45 / 0.47 | 1.00 / 0.99 | 1.14 / 1.12 | 1.15 / 1.14 | 1.18 / 1.19 |
| columns contiguous, m 16, k 512 (a router) | 0.77 / 0.75 | 1.53 / 1.53 | 1.70 / 1.71 | 1.89 / 1.91 | 2.10 / 2.17 |

The rule that went into `gemm_mixed` (a product outside it takes the exact path, as without the patch):

* rows contiguous (dot kernels): up to 8 columns always; up to 32 when a row has 256 elements or more; any number over an operator of 2^22 elements or more;
* columns contiguous (axpy kernels): 1 or 2 columns always; up to 8 when a column has 256 elements or more; up to 64 over an operator of 2^22 elements or more.

`cublasLtMatmul` is different: its exact host product is slower than `GemmEx`'s, so the same grid (`ungated_lt_grid.txt`) is faster with the patch at
every point (0.14 to 0.86) but two: columns contiguous with fewer than 64 rows and more than 8 columns (1.10 to 1.21), which now keeps the exact path, and one cell left as it is (512 x 1024, 32 columns, columns contiguous: 1.06 on every vCPU, 0.59 on one thread).
Lowering the thread threshold instead (2^22 to 2^24, from 2 columns) did not recover the prefill (`gate/mini_B_threshold.txt`: 2.32 to 2.40 s against 2.19 to 2.23 s)
and sharing one column out over the threads doubled its time (0.124 s to 0.24 s for `lt_tn_bias_n1`, `gate/` run of 2026-12-06, not kept as a file); the threshold stayed.

The grid with the rule in (`docs/ergo-lt-data/final/gate_grid.txt`, one run per cell): 168 cells (two calls, six shapes, two storage orders, seven widths), each on every vCPU and on one thread. 117 cells are at 0.90 or below in both; the worst are 1.07 (`lt m=512 k=1024 n=32 reps=64 form=nn`), 1.07 (`gemm m=16 k=512 n=8 reps=4096 form=nn`), 1.04 (`gemm m=128 k=64 n=8 reps=4096 form=tn`). A cell on the exact path reads 0.93 to 1.07 with one run, so that is the noise of the screen; the one cell above 1.05 that does take the turbo path is `lt m=512 k=1024 n=32 form=nn` on every vCPU (1.07; 0.61 on one thread).

## Differences from the exact path

* 16-bit operands: fused multiply-add, f32 partial sums in another order (`gemm_tn`), `vdpbf16ps` reading denormal bf16 inputs as zero. Classes are kept
  (NaN, infinities, zeros: unit test). Allowed in turbo (`docs/modes.md`); every run is inside its program's error bound. `gemm_nn` keeps the order of p and
  gave the exact path's bits in every `GemmEx` run here (not claimed in general: the exact path's tensor-core sum for n >= 2 is chunked, and FMA can differ).
* Block-scaled operands: each term is the exact path's term (exact in double); only the order of the additions differs, so the bits are the exact path's
  whenever the partial sums are exact in double, which holds while the terms of a row span fewer than 53 bits. That is every tested input (checksums equal to
  simple mode's), not a guarantee: a row that mixes the largest and the smallest scales can round differently in the last bit of the double sum.
  A UE8M0 scale outside 2^-32 .. 2^32 keeps the exact path (value times scale would not be exact in float).
* Simple mode: untouched (below).

## Same bits (`scripts/r15/prove_lt.sh`, `docs/ergo-lt-data/final/prove*`)

19 configurations (cuBLASLt and `GemmEx`, both storage orders, fp16 and bf16, epilogues, moe_ergo with token batches; NVFP4 and MXFP8 on `rtx5090`, NVFP4 on
`b200`), each run in simple and in turbo on a build without the patch (A) and with it (B), with `VGPU_COUNTERS=1` and the D2H byte hash of `scripts/r6prove`:

* **Simple mode: 19 of 19 identical** with and without the patch (program checksum, D2H bytes, counters).
* Turbo with the patch: 19 of 19 PASS their double-precision check.
* Block-scaled (5 configurations): turbo with the patch gives **simple mode's bits** and the counters of turbo without it.
* 16-bit operands: 5 configurations give the bits of simple mode and of turbo without the patch (output rounded to 16 bits hides the order, or the axpy order is the exact one); 8 differ from turbo without the patch in the last bits (allowed, inside the bound); one keeps turbo-without's bits but not simple's (0021's shape, untouched).
* Counters equal turbo-without's in 18 of 19. The other (moe_ergo grouped, 3 tokens, fp16) differs by one divergent branch in a later activation kernel: its input differs in the last bits, so a data-dependent branch goes the other way. Counters of a kernel that reads turbo's last bits are data-dependent; simple mode's are not affected.

## A/B (`scripts/r15/run_ab.sh`, `docs/ergo-lt-data/final/ab/`)

Five rounds; in each round every program runs once on every build, in an order rotated per round. Builds: the tree without 0027 in simple and in turbo, the
tree with it in turbo and in simple, and a byte copy of the first build's libraries in turbo (the A/A control). One vCPU (2, its sibling idle),
`VGPU_THREADS=1`, unless a table says otherwise. Medians of five; the per-run ranges are in the `.md` files next to the raw `.jsonl`. "simple with / without"
is the patched tree's simple mode over the unpatched tree's (the patch must not move it); "control / without" is the noise floor of the same comparison.
Times are the program's own wall time around its calls (`kernel_s`), not process time: start-up, compiling and the D2H copies of the checks are outside.

### cuBLASLt and `GemmEx`, 16-bit operands (`lt_bench`, 4096 x 4096 operator, `nvidia/h100`)

`n1` is 32 calls with one column, `n16` 4 calls with 16, `n128` one call with 128. `tn`: rows contiguous (the `nn.Linear` layout); `nn`: columns contiguous.

| program | kernel_s turbo without | with 0027 | speed-up | simple with / without | control / without | turbo output |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `lt_tn_bias_n1` | 1.147 | 0.1255 | 9.14x | 0.979 | 1.021 | same bits, = simple |
| `lt_tn_bias_n16` | 0.208 | 0.04331 | 4.80x | 0.991 | 1.014 | last bits differ |
| `lt_tn_bias_n128` | 0.1916 | 0.06586 | 2.91x | 0.994 | 1.001 | last bits differ |
| `lt_tn_gelu_bias_n16` | 0.2213 | 0.05111 | 4.33x | 0.997 | 0.998 | last bits differ |
| `lt_tn_bias_n16_fp16` | 0.2269 | 0.07414 | 3.06x | 0.994 | 0.999 | last bits differ |
| `lt_nn_bias_n1` | 1.406 | 0.1281 | 10.98x | 1.008 | 1.024 | last bits differ |
| `lt_nn_bias_n16` | 0.2443 | 0.06393 | 3.82x | 0.990 | 1.002 | last bits differ |
| `gemm_tn_n16` | 0.1671 | 0.04437 | 3.77x | 0.998 | 1.001 | last bits differ |
| `gemm_tn_n1_beta1` | 1.061 | 0.1249 | 8.49x | 0.986 | 0.992 | last bits differ |
| `gemm_nn_n1` | 1.123 | 0.1337 | 8.40x | 1.052 | 1.030 | same bits, = simple |
| `gemm_nn_n16` | 0.1799 | 0.07374 | 2.44x | 0.998 | 0.984 | same bits, = simple |
| `gemm_nn_n16_fp16` | 0.2333 | 0.06728 | 3.47x | 0.964 | 0.991 | same bits, = simple |

### Block-scaled operands (`lt_bench120`, 1024 x 4096, `nvidia/rtx5090`)

| program | kernel_s turbo without | with 0027 | speed-up | simple with / without | control / without | turbo output |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `nvfp4_n1` | 1.106 | 0.01714 | 64.53x | 0.968 | 1.001 | same bits, = simple |
| `nvfp4_n16` | 2.206 | 0.01148 | 192.16x | 0.969 | 1.000 | same bits, = simple |
| `nvfp4_n16_bf16` | 2.207 | 0.01137 | 194.11x | 0.968 | 0.997 | same bits, = simple |
| `mxfp8_n1` | 1.282 | 0.03188 | 40.21x | 1.023 | 0.999 | same bits, = simple |
| `mxfp8_n16` | 2.545 | 0.01435 | 177.35x | 1.024 | 1.000 | same bits, = simple |

Simple mode's times differ by 3% between the two trees here in both directions (0.968 for NVFP4, 1.024 for MXFP8, the same in every round) with identical checksums, D2H bytes and counters: the patch adds code to `matmul_run` and the compiler lays the function out differently. Not chased.

The exact path dequantises element by element through the strict chain; the ratio is large because that path was never tuned, not because the new one
is remarkable (it runs at about 5.8 billion multiply-adds a second on one thread).

### moe_ergo through cuBLAS, n tokens per expert (hidden 4096, ff 4096, 2 layers, `nvidia/h100`)

| program | kernel_loop_s turbo without | with 0027 | speed-up | simple with / without | control / without | turbo output |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `moe_tokens1` | 0.2224 | 0.2209 | 1.01x | 0.978 | 1.030 | same bits |
| `moe_tokens2` | 1.781 | 0.2738 | 6.50x | 0.990 | 0.953 | last bits differ |
| `moe_tokens4` | 1.757 | 0.3136 | 5.60x | 1.022 | 1.011 | last bits differ |
| `moe_tokens8` | 1.954 | 0.4424 | 4.42x | 0.991 | 1.006 | last bits differ |
| `moe_tokens16` | 2.322 | 0.675 | 3.44x | 0.995 | 0.994 | last bits differ |
| `moe_tokens8_grouped` | 1.974 | 0.4348 | 4.54x | 0.998 | 0.994 | last bits differ |
| `moe_tokens8_fp16` | 1.878 | 0.6019 | 3.12x | 0.996 | 1.061 | last bits differ |

`moe_tokens1` is patch 0021's shape and is not touched. Per token the loop gets cheaper as the batch grows (the operator is streamed once for all columns).

### PyTorch `nn.Linear`, bf16 (`linear_bench.py`, 4 layers of 4096 x 4096, `nvidia/rtx5090`)

Decode: 16 steps of one token row. Prefill: one step of 128 rows (16 rows, 4 steps for the GELU variant).

| program | kernel_s turbo without | with 0027 | speed-up | simple with / without | control / without | turbo output |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `linear_bias_decode` | 2.371 | 0.2585 | 9.17x | 1.018 | 0.973 | same bits, = simple |
| `linear_bias_prefill128` | 0.7563 | 0.2505 | 3.02x | 1.003 | 0.993 | last bits differ |
| `linear_nobias_decode` | 0.2583 | 0.2571 | 1.00x | 0.998 | 0.991 | same bits |
| `linear_nobias_prefill128` | 0.4643 | 0.2579 | 1.80x | 0.999 | 0.995 | last bits differ |
| `linear_gelu_bias_prefill16` | 0.8667 | 0.1982 | 4.37x | 1.004 | 0.993 | last bits differ |

`linear_nobias_decode` already had 0021 (`GemmEx` T, one column, beta 0); with a bias the same layer went to cuBLASLt and had nothing. `linear_nobias_prefill128` is 128 columns over an operator of 2^24 elements: inside the rule.

### mini-Ergo (`mini_ergo.py`; A: its defaults, hidden 512; B: hidden 1024, 12 layers, prompt 128)

One vCPU:

| program | decode_s turbo without | with 0027 | speed-up | prefill_s turbo without | with 0027 | speed-up | simple with / without | control / without | turbo output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `mini_A` | 0.926 | 0.764 | 1.21x | 1.191 | 1.212 | 0.98x | 1.006 | 0.997 | same bits |
| `mini_B` | 3.182 | 2.233 | 1.42x | 4.461 | 4.432 | 1.01x | 1.001 | 1.007 | same bits |

Default thread count, not pinned (as rounds 9 and 10 ran it):

| program | decode_s turbo without | with 0027 | speed-up | prefill_s turbo without | with 0027 | speed-up | simple with / without | control / without | turbo output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `mini_A` | 0.789 | 0.622 | 1.27x | 1.037 | 1.022 | 1.01x | 0.991 | 0.994 | same bits |
| `mini_B` | 2.552 | 1.6 | 1.59x | 2.162 | 2.141 | 1.01x | 1.001 | 0.989 | same bits |

Decode gains because `x @ W` with one token is the columns-contiguous `GemmEx` that had no path. Prefill does not: its products are 31 to 128 columns over
operators that fit in cache, which the rule leaves on the exact path, and the rest of prefill is kernels, not library products.

### Every vCPU, default thread count (`nvidia/h100`; block-scaled on `nvidia/rtx5090`)

| program | seconds, turbo without | with 0027 | speed-up | control / without | turbo output |
| --- | ---: | ---: | ---: | ---: | --- |
| `lt_tn_bias_n1` | 0.6661 | 0.119 | 5.60x | 1.015 | same bits |
| `lt_tn_bias_n16` | 0.1083 | 0.04244 | 2.55x | 0.984 | last bits differ |
| `lt_tn_bias_n128` | 0.06803 | 0.03329 | 2.04x | 1.011 | last bits differ |
| `gemm_tn_n16` | 0.09823 | 0.04098 | 2.40x | 1.005 | last bits differ |
| `gemm_nn_n16` | 0.08885 | 0.04611 | 1.93x | 1.139 | same bits |
| `gemm_nn_n128` | 0.04448 | 0.04538 | 0.98x | 1.007 | same bits |
| `moe_tokens8` | 1.192 | 0.4659 | 2.56x | 0.972 | last bits differ |

| program | kernel_s turbo without | with 0027 | speed-up | simple with / without | control / without | turbo output |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `nvfp4_n16` | 2.183 | 0.005151 | 423.80x | n/a | 1.000 | same bits |
| `nvfp4_n128` | 17.46 | 0.02481 | 703.75x | n/a | 0.999 | same bits |

`gemm_nn_n128` (128 columns, columns contiguous) is outside the rule and takes the exact path: 0.98. The control of `gemm_nn_n16` read 1.14 in this set (0.98 in the earlier one), so its 1.93x carries that much noise; the threaded sets are noisier than the pinned ones throughout. Block-scaled products scale with the threads (the exact path's strict chain does not thread), hence the ratios in the hundreds.

## Tests

* `test_turbo_gemm16` (unit, in the `turbo` workflow's target list and ctest pattern): the three products against a scalar reference in double over
  shapes, both formats, every ISA level the host has (`VGPU_TURBO_CPU_LEVEL`), thread counts 1 and 3 (identical results), NaN / infinity / zero classes,
  every FP4 and FP8 code times every block scale against the exact rule. On the rig: 4 of 4 tests pass in simple and in turbo environments and with the level forced to avx2 and to avx512 (4,624 product cases per level, 10,856 dequantised values, 14,592 double sums).
* `scripts/r15/ci_lt.sh` (job `lt-shim-paths`): 14 products through the real shim entry points in simple and turbo; every run inside its bound, block-scaled
  checksums equal in both modes, one thread equal to three, `VGPU_TURBO_CPU=0` equal to simple. On the rig: 14 products, every run PASS (`docs/ergo-lt-data/final/ci_lt.txt`).
* `test_turbo_gemv` (0021's test) still passes on the patched tree.

The workflow itself has not run: this branch has no PR and nothing was dispatched.

## Limits and what was not measured

* **MXFP4 in cuBLASLt does not exist** (no entry point on the card or in the shim), so that item of the plan is closed by NVFP4 and MXFP8.
* **Wide batches over operators that fit in cache are not faster** (the rule): `GemmEx` prefill of mini-Ergo, attention products. A blocked kernel (packing,
  k-blocking) would be the way to beat the tensor-core model's host product there; not attempted.
* The rule's thresholds come from one host (Sapphire Rapids, 4 cores) and one run per grid cell. On a host with more cores the exact path's threaded multiply
  gains more and the right widths are probably lower; on an AVX2 host (no four-column kernel) probably lower too. Not measured.
* fp16 with the four-column dot kernel is no faster than one column at a time (the widening dominates); bf16 gains 1.3x from it.
* One column is never threaded (memory-bound: sharing it out took twice as long), and a product below 2^25 multiply-adds is not threaded.
* No AMD host, no AVX2-only host timed (the AVX2 kernels run in the unit test through `VGPU_TURBO_CPU_LEVEL=avx2` on this host only).
* No card: the bounds the programs check are the simulator's documented ones; nothing here says how close turbo's last bits are to a real card's.
* `cublasLtMatmul` with BGRADA / BGRADB epilogues, complex or integer operands, FP4 x FP8 mixes, block-scaled operands not contiguous along K, a non-unit
  scalar operand scale: exact path, as before.
* `GemmEx` with B transposed, or A with a padded leading dimension, takes the path through a gather (covered by the unit and shim tests for value, not timed).
* `cublasGemmStridedBatchedEx` and the grouped call reach the path one product at a time; a batch is not shared out over threads.
* mini-Ergo is the round 13 script, not the model: its shapes are small. The 4096-wide numbers are the microbenchmarks'.
