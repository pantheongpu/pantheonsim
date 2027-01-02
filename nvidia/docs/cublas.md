# cuBLAS on VirtualGPU

`build/shim/libcublas.so.13` implements the cuBLAS API so programs that call
it — which is most numerical and ML code — run on VirtualGPU.

```bash
nvcc -cudart shared app.cu -o app -lcublas
LD_LIBRARY_PATH=build/shim ./app
```

## Why the math runs on the host

cuBLAS is a *library*, not user code. Nothing requires its internals to run on
the simulated device, so these entry points read their operands out of virtual
device memory, do the arithmetic on the host CPU, and write the result back.

That is deliberate, and it is the same boundary a real system draws:
**application kernels are simulated, vendor library calls are implemented.**
It also makes the difference between usable and not. The SIMT interpreter
retires ~10⁸ lane-ops/s; the host CPU does real FLOPs about two orders of
magnitude faster. A model whose matmuls go through cuBLAS therefore spends
almost no time in the interpreter — only its own custom kernels do.

Operands live in, and results return to, the same virtual device memory that
kernels see, so mixing cuBLAS calls with simulated kernels works normally, and
allocation still fails with `cudaErrorMemoryAllocation` when the device is
full.

## Verified against real cuBLAS

`nvidia/tests/conformance/cublas_gemm.cu` runs the same calls against real cuBLAS on
a physical GPU and against this implementation, then diffs:

| case | result |
| --- | --- |
| `sgemm` NN | bit-identical |
| `sgemm` TT (both transposed) | bit-identical |
| `sgemm` with `beta = 0` (write-only C) | bit-identical |
| `sgemm` with padded leading dimensions | bit-identical |
| `sgemmStridedBatched` | bit-identical |
| `dgemm` | bit-identical |
| `sgemv`, `saxpy`, `sscal`, `sdot`, `snrm2` | agree to ~1e-7 relative |
| `?axpy`, `?scal`, `?dot`, `?nrm2`, `i?amax`, `?tbmv` in single and double, negative increments included (`cublas_level1`) | agree to the harness's tolerance; every index identical |

Every GEMM path is bit-identical to hardware in the default math mode (the TF32 and FP16/BF16 fast paths are the next
section). The level-1 and level-2 routines
differ in the last digit because reductions do not associate the same way on a
GPU as on a CPU — a real GPU does not reproduce its own results bit-for-bit
across architectures either, so the harness compares those with a tolerance
(`nvidia/tests/conformance/compare_numeric.py`).

## TF32, FP16 and BF16 inputs (tensor-core math modes)

A GEMM on a tensor core converts each FP32 element of A and B to a narrower format before the multiply (the
products are exact, the sums FP32). The host-computed routines do the same, to A and B only, never to C, and then
run their usual FP32 sum. `nvidia/src/gemm_input_rounding.hpp` holds the rules and the measurements behind them
(RTX 3060, cuBLAS 13.0); `nvidia/tests/e2e/blas_tf32_rounding.cu` checks every one of them and passes on the card
and on the simulator.

| asked for | conversion of each FP32 input |
| --- | --- |
| `cublasSetMathMode(CUBLAS_TF32_TENSOR_OP_MATH)` on `Sgemm`, `SgemmEx`, `Cgemm`, the batched forms, `GemmEx` with `CUBLAS_COMPUTE_32F` | TF32: 10 mantissa bits, nearest, **ties away from zero** (`1 + 2^-11` becomes `1 + 2^-10`; round-to-even would give 1) |
| compute type `CUBLAS_COMPUTE_32F_FAST_TF32` on `GemmEx`, its batched forms and `cublasLtMatmul`, in any math mode | TF32, as above |
| `CUBLAS_COMPUTE_32F_FAST_16F`, or the deprecated `CUBLAS_TENSOR_OP_MATH` on `Sgemm` / `GemmEx(32F)` | FP16, nearest even (overflow to infinity) |
| `CUBLAS_COMPUTE_32F_FAST_16BF` | BF16, nearest even |
| default or pedantic math mode, `CUBLAS_COMPUTE_32F`, `CUBLAS_COMPUTE_32F_PEDANTIC` | none |

`cublasLtMatmul` never reads the handle's math mode, only its descriptor's compute type. `Ssyrk`, `Ssymm`, `Strmm` and
the other non-GEMM routines do not convert in any mode. `NVIDIA_TF32_OVERRIDE=0` in the environment turns TF32 off
everywhere, explicit `FAST_TF32` included (read once, on first use).

One thing is a model rather than a measurement: **which sizes get the tensor-core kernel**. On the card a small product
runs a plain FP32 kernel whatever the mode says (a 16x16x16 `Sgemm` in TF32 mode is bit-identical to the default one;
so is any `n = 1` or `m < 4` shape), and cuBLAS's own heuristic switches over at about `m * n * k = 2^21`. The
simulator converts when `m >= 4`, `n >= 2` and `m * n * k >= 2^21`, per matrix of a batch. That matches the card for
the shapes real programs use (a 128x128x128 product converts on both, which is what cuTAGI's TF32 test needs) and was
measured over `m, n, k` in 1..1024 for `Sgemm`, `GemmEx` and `Lt`, all four transposes; it differs from the card for a few
`(m, n, k)` where the card keeps the FP32 kernel up to `2^22`-`2^24` (large `m` and `n` with a small `k`), for batches
(the card counts the batch, a batched `m = 3` product converts there and not here), and for FP16/BF16 kernels at `m = 3`.
Other GPUs may switch at other sizes (an H100's heuristic was not measured). An L4 and an L40S (2026-12-15) do: their `GemmEx` with `FAST_TF32` ran the tensor-core kernel at 128x128xK from K = 16 (`m n k = 2^18`, measured: `class tf32` on the first line of each sweep), where an RTX 3060 prints plain FP32. The boundary is therefore a profile value, `numerics.cublas_tf32_min_mnk` (default `2^21`; `nvidia/profiles/{l4,l40s}.yaml` name `2^18`, **inferred**: it is the smallest size run, so the card's true boundary is at most that and nothing lower or of another shape was measured). FP16 and BF16 keep `2^21` on every profile. `e2e_sm89_card_data` compares all eleven K-sweep TF32 lines of each card (128x128 NN, K = 16 to 1024), reproduced bit for bit. The K = 64 difference was cuBLAS's cut, not the sum: K = 64 is two slices of 32 products (L4 and L40S), K = 16 and 48 are slices of 4, K = 96 slices of 32, K = 256, 384 and 512 slices of 64, K = 1024 slices of 96 (L4) or 128 (L40S); K = 32, 128 and 192 are one chain. `tools/cublas_splitk/tf32_sweep.cu` (run on the L4, `nvidia/tests/data/card/sm89-l4/tf32/`) fitted 26 L4 products against the model of `gemm_tensor_sum.hpp` and every one is the profile's own rule (chunk 4, grid 25, slices of L added in f32), none needs another chunk, grid or input rounding; the 16 L4 products with a cut are table rows, and the L40S's five rows below the survey's grid come from fitting its recorded checksums (`--check`, no L40S card). What the boundary really is, on the L4 (about 1,000 FAST_TF32 products): not an `m n k` threshold. With `m` and `k` multiples of 4 the card runs TF32 at every size run, down to 4x2x4; `k = 1` is plain FP32 everywhere; with `m` or `k` not a multiple of 4, TF32 only for larger `m n`; `m < 4` or `n < 2` only at `k >= 256`. The profile still has the single `2^18` threshold, so aligned products below it and unaligned products above it are **unverified**, as is every other TF32 product with `m n k` in `[2^18, 2^21)` that is not a table row, and the L40S's boundary (not run).

**The sum of a tensor-core product is the architecture's.** A FP16 or BF16 `GemmEx` (and a FP32 one taken to FP16, BF16 or TF32 by the
math mode or a `FAST_*` compute type) is a chain of tensor-core steps on a card, each adding a chunk of products and the accumulator
at once (`docs/matrix-numerics.md`), so its bits are neither the host's sequential FP32 sum nor the same on every architecture. On a
profile whose model is the Ampere rule (`numerics.tensor_sum: ampere`; Turing, Ampere, Ada) these products are computed with it, K in
chunks of 8 (TF32: 4), starting at zero, the `alpha` and `beta` epilogue in FP32 after
(`nvidia/src/gemm_tensor_sum.hpp`). It needs a tensor core of that format: FP16 from compute capability 7.0, BF16 and TF32 from 8.0, so
on a T4 profile a BF16 product is the sequential FP32 sum (a Turing card does it in its FP32 units) and a TF32 request is the plain
FP32 product (it has no TF32 tensor core; before 2026-11-23 the inputs were rounded to TF32 there, which no Turing card does). Held by
`e2e_cublas_tc_gemm` against a Tesla T4 and an A10G, bit for bit over the 16 cases of the first group (shapes 32x40x48 to 128x96x256, transposes, `alpha`
and `beta`, FP16 and BF16 into FP16 and FP32).

**Products cuBLAS cuts over K (issue #734).** A tensor-core GEMM with a small output and a long K is cut into slices: each is a chain of
chunks from a zero accumulator, and the slices are added one after the other in f32 (`(((P0 + P1) + P2) + ...)`). Found with a
summation-tree probe (`tools/cublas_splitk/split_probe.cu`, the FPRev idea: the big products +2^30 at k = a and -2^30 at k = b, every
other product 2^-8; the ones that survive say which sub-sum holds both), on an A10G and a Tesla T4. The slice length is cuBLAS's
heuristic's: a function of the shape, the transposes, the types and the multiprocessor count (an A10G, 80 multiprocessors, cuts
256x256x4096 f16 into 8 slices of 512; a T4, 40, into slices of 448), and no formula was found. So the rule is a **table of what was
measured** (`nvidia/src/cublas_splitk_{a10g,t4}.inc`, generated by `tools/cublas_splitk/gen_table.py`; a profile names its table in
`numerics.cublas_splitk`): m and n in 32..1024, k in 64..8192, all four transposes, FP16 into FP32 and FP16, BF16 into FP32, and TF32 (A10G;
FAST_TF32 through `GemmEx`). Every row with m n k <= 2^25 was run on random inputs with alpha = 1.3, beta = 0.7 against the model
(`tools/cublas_splitk/classify.cu`) and kept only when it matched bit for bit: 2,071 rows of the A10G's table, 684 of the T4's. Rows of
more than 2^25 products have the probe's evidence (the tree) but not a random-data run, and are kept only with three slices or more
(the epilogue of a two-slice row is not known without the run). `e2e_cublas_tc_gemm` holds 84 such products, each type, transpose and
slice count, to what the two cards printed (`nvidia/tests/data/cublas_tc_gemm.{t4,a10g}.txt`; the model reproduced every line on the
rigs before the pins were written).

The **epilogue** is not `alpha * acc + beta * c` (powers of two for alpha and beta, the only values tried before, cannot tell): the
card fuses. Measured with alpha = 1.3, beta = 0.7, 1.3 / 0 and 1 / 0.7: one chain `fma(alpha, acc, beta * c)`; three slices or more
`fma(beta, c, alpha * sum)`; two slices either that or a *serial* form (FP16 and BF16: `fma(beta, c, alpha * P0) + alpha * P1`; TF32:
`fma(alpha, P1, fma(alpha, P0, beta * c))`), which row it is was measured per product (the serial flag of the table). This changes
the simulator's answer for every tensor-core GemmEx with a non-power-of-two alpha or beta, on Ampere-rule profiles.

**Inferred, or not known:**
* The A10G's table on an RTX 3080 Ti profile (same compute capability and 80 multiprocessors): `inferred` in its `provenance`. Every
  other Ampere or Ada profile (A100, RTX 3060, 3090, 4090 ...), which has other multiprocessor counts, keeps the plain chain:
  cuBLAS cuts those products there too, and the cut is not known (a card of each count is wanted; issue #734 stays open for them).
* The L4 (58 multiprocessors) and L40S (142), both sm_89, were surveyed on 2026-12-15 (5,604 products each, CUDA 13.0.88 cuBLAS, driver 595.112.13;
  `nvidia/tests/data/cublas_splitk_sm89_{l4,l40s}/`) and their tables are `nvidia/src/cublas_splitk_{l4,l40s}.inc` (1,828 and 2,011 rows, each a cut
  product whose slices matched the sum epilogue on random data; the serial two-slice epilogue was not seen on either card). The cuts differ from each
  other and from the A10G's, and the tensor-core sums of the products that are not cut are the A10G's bytes. **Unverified, plain chain:** the survey's
  "odd" products (859 on the L4, 555 on the L40S: not slices of chains, e.g. `f16 -> f16 128x128x1024 NN`), 50 and 46 cut products whose epilogue matched
  neither form or could not be checked (more than 2^25 products with two slices), and everything off the grid. `e2e_sm89_card_data` holds the simulator
  to every line of each card's `cublas_tc_gemm.txt` except the three "odd" products among them, and to the K sweep at the lengths the survey covers;
  `test_sm89_card_data` checks every one of the 5,604 surveyed products of each card against its table.
* Off the grid (a shape not in the table) the chain is used, which is a guess: the table was measured on the grid only.
* About a third of the grid's A10G rows and 40% of the T4's are of another kind and are not in the table: a K-parallel accumulator
  interleaved over 16-wide blocks and reduced pairwise (seen at 128x512x256 f16 on a T4), partial sums rounded to half precision
  (FP16 output with a split), and kernels that are not tensor-core at all (small TF32 products). The chain is used for them.
* The TF32 math-mode route of `Sgemm` and the `FAST_16F` / `FAST_16BF` conversions: not measured, no slices.
* sm_100 profiles keep the host sequential sum (cuBLAS runs `tcgen05` kernels there, whose sums nobody has measured: see issue "Cross-architecture (cuBLAS
  tensor-core GEMM): Hopper and Blackwell"). sm_90 and sm_120 are below.

**sm_90 (H100 PCIe, Lambda gpu_1x_h100_pcie, 2026-12-04; #733).** The card's driver is 570.148.08 (CUDA 12.8): the CUDA 13.0.88 toolkit and cuBLAS 13 ran on it through the
`cuda-compat-13-0` forward-compatibility package (datacenter cards only). Its FP16 and BF16 `cublas_tc_gemm` lines and its whole K sweep are byte for byte the sm_120
card's below (82 of 100 pinned lines and 38 of 44 sweep lines agree outright; the others are the six cut FP16/BF16 products and TF32 products cuBLAS cuts over K), so the
FP16 and BF16 products take the Hopper rule's chain (chunks of 16, grid 26, `Model::takes`: compute capability 9.0 and 12.0). TF32 stays on the host sum. A real
`wgmma` reproduces the Khattak H100 and B200 vectors for f16, f16-into-f16, bf16 and tf32 (5,000 each, no mismatch:
`nvidia/tests/data/card/h100-pcie/native/wgmma_counts.txt`). Files: `nvidia/tests/data/cublas_tc_gemm.h100-pcie{,.sweep}.txt`, held by `e2e_cublas_tc_gemm`.

**sm_90 (H100 SXM5, Lambda gpu_1x_h100_sxm5, 2026-12-15).** Same driver (570.148.08) and toolkit route (CUDA 13.0.88 through cuda-compat-13-0). Its FP16 and BF16 lines, the six cut products among them, and its K sweep are byte for byte the H100 PCIe's (132 multiprocessors against 114 changed no byte of those); its TF32 lines differ from the PCIe's and stay on the host sum. Files: `nvidia/tests/data/cublas_tc_gemm.h100{,.sweep}.txt`, held by `e2e_cublas_tc_gemm` through the `h100` profile.

**sm_120 (RTX PRO 6000 Blackwell Server Edition, 188 multiprocessors; AWS g7e.2xlarge, us-east-2, driver 620.70.06, CUDA 13.0.88 cuBLAS, 2026-11-29; #733).**
cuBLAS does not run Blackwell kernels there: `nsys` names `cutlass_80_wmma_tensorop_s161616gemm_{f16,bf16}_16x16_128x2_*` and
`cutlass_80_tensorop_s1688gemm_64x64_16x6_*` (TF32), i.e. `mma.sync` code, plus `cublasLt::splitKreduce_kernel` for the products it cuts over K. The FP16 and BF16
products are the Hopper rule's chain (chunks of 16, grid 26, `Model::takes`: compute capability 12.0): every FP16 and BF16 line of the card's
`cublas_tc_gemm` run reproduces except six products that cuBLAS cuts (`splitk bf16 f32 64x64x4096 NT`, `64x128x2048 NT`, `128x64x1536 TN`, `splitk f16 f16
64x128x1536 NN`, `splitk f16 f32 64x64x1536 TT`, `64x64x4096 NN`), and the whole K sweep of `--sweep` (K = 16 to 1024 at 128x128, three formats) reproduces for
FP16 and BF16 (`nvidia/tests/data/cublas_tc_gemm.rtx-pro-6000-server{,.sweep}.txt`, held by `e2e_cublas_tc_gemm`; the model was run on the card's host first
and printed the card's lines). **TF32 is not that chain** and stays on the host sum: K = 16 matches slices of 4 (each from zero, added in f32), K = 32 and
64 the chain of chunks of 8 in slices of 32, the rest of the sweep and every pinned TF32 line match neither (cuBLAS's own cuts, no table). The summation-tree
survey of 4,320 products (`nvidia/tests/data/cublas_splitk_sm120/survey.txt`; `split_probe` with `PROBE_CHUNK=16`) says 3,827 are slices of chains ("ok") and
1,050 of those are cut; the epilogue classification of the 349 cut products with m n k <= 2^25 (`classify.txt`) matched the sum form for 25 FP16-into-FP16 rows
and no row with an FP32 output, so no split-K table is carried for this card (#734 stays open: the FP32-output epilogue is another form that needs the card
again). Other sm_120 profiles (rtx5090, 170 multiprocessors; rtx-pro-6000 and max-q, 188) take the same chain, `inferred` from the server edition.

**Products recorded on the card (`numerics.cublas_recorded`, `nvidia/src/cublas_recorded.hpp`).** The split-K tables cover a grid (m and n of
32 and up) and only products that are slices of chains added in f32. A transformer's linear layers at a short prompt are neither: they are `GemmEx`
calls with op(A) the transposed weights and n the number of tokens, and on some cards cuBLAS runs them with split-K partial sums stored in the output's
16-bit type, with a K tile shared by two warps, or, for a one-column product (the output head of the last token), as a GEMV kernel whose sum is a fixed
tree of f32 additions. For one model's calls (Qwen3-0.6B: m = 1024, 2048, 3072 and the tied head's 151,936; K = 1024, 2048, 3072; prompts of 5 and 9
tokens) the order was found per card, and the shim uses it for exactly those calls (16-bit inputs and output of one type, the transposes, m, n, k,
`alpha = 1`, `beta = 0`); every other call is unchanged. Where the shim's own chain is already the card's (the other products), there is no row.

| Card (profile) | Calls | Order | Found by |
|---|---|---|---|
| RTX 3060 (`rtx3060`) | head, 151,936 x 1 x 1024 | `gemv2T_kernel_val`'s tree (`cublas_recorded_tree_sm86.inc`) | probe |
| | MLP down projection, 1024 x 48 x 3072 | 2 slices of 1536, partials in the output type | probe |
| Tesla T4 (`t4`) | head | the sm_75 GEMV kernel's tree (`cublas_recorded_tree_sm75.inc`) | probe |
| | FP16 attention scores, n x n x 128; n = 5 and 9 | 16 interleaved lanes (k mod 16), each in order, then added in order | fit |
| | FP16 attention context, 128 x n x n; n = 5 and 9 | 3 contiguous ranges of ceil(n/3), each in order, then added in order | fit |
| A10G (`a10g`) | head | the RTX 3060's tree | probe |
| | k and v (1024 x n x 1024), o (K 2048), down (K 3072); n = 5 and 9 | slices of 256, 448 and 640, partials in the output type | fit |
| A100 PCIe 40GB (`a100`, on the A100 SXM4 40GB profile: inferred) | q, k, v, gate, up (K 1024) | two warps to a 64-product tile (`sliced1x2`) | fit |
| | down (K 3072); o in BF16 (K 2048) | 24 slices of 128; 7 slices of 320; f32 partials | fit |
| | head | the plain chain (n = 1, which the shim would leave to the host's sum) | probe |
| H100 PCIe and SXM5 (`h100`) | down (K 3072) | 2 slices of 1536, f32 partials | fit |
| | head | the plain chain | probe |

*Probe*: a pairwise summation-tree probe, the idea of `tools/cublas_splitk/split_probe.cu` run through PyTorch on the card: two big products of opposite
sign at k = i and k = j, every other product tiny, for every pair (i, j); the count of tiny terms that survive is the size of the smallest sub-sum that
holds both, and the matrix of those sizes is the tree (`tools/cublas_recorded/tree_inc.py` writes a binary one as table rows; the RTX 3060's and the
A10G's are identical). *Fit*: the card's own outputs of each call were saved with their inputs (all 28 layers, both prompts, FP16 and BF16), and a small
family of layouts (2 to 8, and 24, contiguous slices rounded up to 64 or 128; two warps to a 64-product tile; partials in f32 or in the output type;
chunks of the profile's rule) was evaluated against them. A layout was kept only when it reproduced every element of every layer bit for bit, and
exactly one did for each call; the next best reproduced 51 to 64% of the elements on the A10G and 99.4 to 99.9% on the A100 and the H100s. A fit shows
that the layout reproduces these inputs, not that it is the kernel's in general: running the probe on the card would settle it. The profiler's kernel
names agree with every fit: `cublasLt::splitKreduce_kernel` with a `__half` or `__nv_bfloat16` partial type on the A10G and a `float` one on the A100,
and `ampere_*_s16816gemm_*_sliced1x2` for the A100's K = 1024 products. Records: cuBLAS 13.1.0.3 (the `nvidia-cublas` wheel of PyTorch 2.10.0+cu130),
2026-12-22 (RTX 3060 head 2026-12-07); drivers in each profile's `evidence`.

**How it was checked.** The card's inputs of every operation of the model's first forward pass (537 operations: 28 layers of projections, norms,
attention, MLP, and the head) were fed to the simulator one at a time on each card's profile, for FP16 and BF16 and for prompts 0 and 2. With the
table every projection and head output matches the card bit for bit on all six cards; without it, 424 of 537 operations match on the A10G, 345 to
368 on the A100 and 506 to 508 on the H100s. The T4's FP16 attention rows (added 2027-01-01, from the same saved outputs) take its FP16 replay from
522 and 504 to 537 of 537 on prompts 0 and 2; end to end the T4 in FP16 then matches on the 6 prompts of 5 or 9 tokens, 4 of which were not used to
find the orders (0 of 20 without these rows). The ones left are one or two in BF16 on prompt 2 on the A100, the H100 PCIe and the RTX 3060. Run end to end from the token ids, so that every error
carries forward, the first step's 151,936 logits of 20 prompts match the card bit for bit wherever the prompt's length is one the table holds (6 of
the 20 prompts, on the A10G, the A100 and the H100s, except prompt 2 on the H100 PCIe and prompt 15 on the A100 and the H100 PCIe in BF16), 20 of 20
on the RTX 3060 in FP16 and 18 of 20 in BF16, and 14 of 20 on the T4 in BF16; without the table none of the 240 matches, because the head's order is
different on every card.

**Not known (unchanged, the chain or the split-K table):** the same layers at other prompt lengths (n other than 5 and 9; 48 on the RTX 3060), other
scalars than `alpha = 1, beta = 0`, the attention products other than the T4's FP16 ones at 5 and 9 tokens (at batch 4 and 12 tokens the T4's are the
plain tensor-core chain), FP32 and TF32, other K, and every card not in the table; the A100 SXM4 card
itself (its profile carries the PCIe card's orders, `inferred`).

**How fast the Hopper-rule chain is (sm_90 and sm_120).** When the chain above came in, the Hopper rule (chunks of 16, cut at 2^(top - 26)) had only the
scalar general form of `include/vgpu/exec/tc_ampere.hpp` (`mma_wide`), and every FP16 and BF16 `GemmEx` of those profiles went through it: simple-mode
PyTorch prefill on `nvidia/rtx5090` was 10x slower than on `nvidia/b200` (sm_100, which keeps the host's sum) with the same build on the mini-Ergo
config A below (4.61 against 46.79 tokens/s), and about 24x on configs B' and larger (one b200 run each, not a set) (`perf` on a config A run:
`mma_wide` 64% of all samples). The bits were right; only the speed was lost. Two things made it slow:
* the rule had no vector code (the Ampere rule's kernels, `mma_avx2_chunked_f` and `mma_avx512_chunked_f`, were written for chunks of 8 and the cut at
  2^(top - 25));
* `product()` (`nvidia/src/gemm_tensor_sum.hpp`) cut the output into 16 x 8 tiles and sent an edge tile narrower than 8 columns, or a K block shorter than
  16, to the scalar form. A prefill's MoE experts get a few tokens each, so half the calls of the 64-token mini-Ergo prefill have an `n` that is not a
  multiple of 8, and most of the larger config's are 2 to 8 columns wide (`m512 n5 k4096`, `m4096 n3 k512`, ...): with the Hopper rule those went whole
  to the scalar code. (Decode is not affected: its products are one column, which `GemmEx` computes with the host's own loops on every profile.)

Now the two float-product kernels take the cut as a template argument and do chunks of 16 with an FP32 accumulator. Sixteen terms (each below 2^27) and
the accumulator (below 2^26) can pass 2^31 (`a_hopper_chunk_needs_more_than_32_bits` in `test_tc_ampere`), so the first eight terms with the accumulator
and the last eight are summed apart and added once; a lane whose 32-bit total wrapped is finished by the scalar rule, as are the lanes the vector form
cannot say (an infinity or a NaN, a scale 2^-g past the float range, a sum below the normal range). `tc86::mma` with the Hopper rule sends f16 and bf16
K = 16 tiles with an FP32 accumulator to them (also an H100's HMMA in the SASS engine); everything else is still `mma_wide`. `product()` uses 32 x 32 tiles
and pads the operands with zeros to K a multiple of 16 and N a multiple of 8; an output's chain is its own, so neither the tiles nor the padding move a
bit (the comment in `product_tiles()` says why the zeros cannot). A product with a few columns and many rows (`m512 n5 k4096`) is made the other way
round, P^T = op(B)^T x op(A)^T, so that its rows are the lanes and little is padding: the rule is symmetric in a product's two factors, so that is the
same bits too. Its row bands take their threads from `host_parallel.hpp` (`VGPU_THREADS` and the CPUs the process may use), not from the machine's core
count.

The check is `tests/unit/test_tc_hopper_fast.cpp` (in CI with the unit tests, and again with `VGPU_SIMD=avx2` and `avx512`): both kernels, the dispatcher
and `product()` for both rules against the scalar rule, bit for bit, over random and adversarial operands (zeros, subnormals, infinities and NaNs, the
largest values, sums past 2^31, bf16 operands low enough that whole chunks go to the scalar rule), every transpose, padded leading dimensions, edge
shapes (some made the other way round) and cuBLAS's slices. Each of these changes to the code makes it fail: dropping either wrap check, the Ampere cut
in the kernels or in their scalar fallback, non-zero padding, a wrong transpose flag or store in the turned-round product, a lost accumulator between K
blocks.

Measured on an AWS c7i.4xlarge (Xeon Platinum 8488C, 8 cores, 2 threads each, AVX-512), 2026-12-08: a mini-Ergo model (a small MoE
transformer with random weights in PyTorch 2.14.1, simple mode, run under `vgpu run --preload`; configs A: hidden 512, 8 layers, FP16, prompt 64;
B': hidden 1024, 12 layers, FP16, prompt 128; larger: hidden 4096, 4 layers, 64 experts, BF16, prompt 32), before (`ed70b4e5`) and after, 5 alternating
pairs each, one host thread on vCPU 2 or eight on vCPUs 0-7, tokens/s medians (range):

| profile, config | threads | prefill before | prefill after | | decode before | decode after | output hash, before and after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| rtx5090, A | 1 | 4.61 (4.50 to 4.62) | 36.56 (29.81 to 36.80) | 7.9x | 6.67 | 6.69 | `557a24b0922aee34` both |
| rtx5090, A | 8 | 14.09 (12.96 to 14.14) | 50.73 (38.97 to 51.65) | 3.6x | 8.64 | 8.63 | `557a24b0922aee34` both |
| rtx5090, B' | 1 | 0.88 (0.87 to 0.88) | 13.20 (12.69 to 13.48) | 15.0x | 1.79 | 1.79 | `3aff6268de604b46` both |
| rtx5090, B' | 8 | 5.22 (5.16 to 5.24) | 28.18 (25.87 to 28.35) | 5.4x | 2.48 | 2.48 | `3aff6268de604b46` both |
| rtx5090, larger | 1 | 0.42 (0.42 to 0.42) | 5.17 (4.87 to 5.26) | 12.3x | 1.53 | 1.51 | `befcc1d6fc421c38` both |
| rtx5090, larger | 8 | 1.79 (1.75 to 1.84) | 6.61 (6.11 to 6.69) | 3.7x | 2.01 | 2.03 | `befcc1d6fc421c38` both |
| h100 (cc 9.0), larger | 1 | 0.42 (0.42 to 0.42) | 5.64 (5.30 to 5.71) | 13.4x | 1.65 | 1.70 | `befcc1d6fc421c38` both |
| rtx3060 (Ampere rule), A | 1 | 24.22 (21.76 to 24.75) | 46.94 (37.16 to 47.44) | 1.9x | 11.72 | 11.85 | `a61f84e385dcaa98` both |
| b200 (host sum), A | 1 | 46.79 (33.78 to 48.01) | 46.71 (33.36 to 47.08) | 1.0x | 7.90 | 7.87 | `39b2056f7e636513` both |

The hash is of the generated token ids and the final logits; every run of a set gave the same one. An A/A control (the new build against itself, config
A) read 0.99x to 1.01x in both phases at both thread counts. Decode does not change (its products are one column). The chain is still dearer than the
host's FP32 sum: after the change the rtx5090's prefill is 0.78x the b200's on config A at one thread, and about 0.6x and 0.5x on B' and larger (from
the single b200 runs above). The first pair of each set starts with empty caches, hence the low ends of the prefill ranges. The `ctest` set around these files (the tensor-core, cuBLAS, cuBLASLt, CUTLASS sm_90/sm_120 and
`e2e_cublas_tc_gemm` tests, 40 of them) passes before and after the kernels; after the last change to `product()` its cuBLAS part (15 tests,
`e2e_cublas_tc_gemm` among them) was run again and passes.
The FP32 `Sgemm` without a tensor core is the host's
sequential sum on every profile, and no two architectures' cuBLAS kernels associate it alike (a T4 and an RTX 3060 differ in 999 of 1280
elements of a 32x48x40 product), so it agrees with a card to FP32 rounding, not bit for bit.

## What is implemented

Handles and configuration (`cublasCreate/Destroy`, streams, pointer mode, math
mode, version/properties), `Sgemm`, `Dgemm` and their batched and
strided-batched forms, `Sgemv`, and in both single and double
precision `axpy`, `scal`, `dot`, `nrm2`, `i?amax`, the triangular band
product `tbmv`, and `dgmm` (a matrix times a diagonal one, from either side). A negative increment walks the vector from its far end, as
BLAS defines it; `scal`, `nrm2` and `i?amax` do nothing (or return 0) for an
increment that is not positive, which is what the hardware does too.
The level 1 routines also have their 64-bit-index forms (`cublasDnrm2_64` and
so on, CUDA 12), with `i?amax_64` answering in an `int64_t`; a size or stride
beyond the range of `int` is refused.
A reduction's result pointer follows the pointer mode, with one exception an
RTX 3060 (cuBLAS 13.1) shows and programs rely on (GauXC's `gdot`, #638): in
host mode, a dot product (`?dot`, `?dotu`, `?dotc`, `DotEx`, `DotcEx` and their
`_64` forms) with n > 0 stores its result through a pointer that is device
memory, as in device mode. With n <= 0, and for every other reduction (`?nrm2`,
`?asum`, `i?amax`, `i?amin` and their Ex and `_64` forms), the card writes to
that pointer as host memory and the process crashes; here those calls return
`CUBLAS_STATUS_INVALID_VALUE`, said once on stderr, and leave the device word
alone. A managed result is host memory and is written in host mode, as on the
card (`test_cublas_host_mode_device_result`).
The typed level-1 routines (`DotEx`, `DotcEx`, `Nrm2Ex`, `AsumEx`,
`I?amaxEx`, `AxpyEx`, `ScalEx`, `CopyEx`, `SwapEx` and their `_64` forms)
take half, bfloat16, single, double and complex elements, with the table of
result and execution types an RTX 3060's cuBLAS accepts. `geam` and the
least-squares `gelsBatched` are there in all four precisions.
The host and device copy helpers `cublasSetVector`, `cublasGetVector`,
`cublasSetMatrix` and `cublasGetMatrix`, and their `Async` forms, are there
too, with increments and leading dimensions on both sides.

The complex (C and Z) routines PyTorch's complex tensors reach are in
`cublas_complex.inc`, and the same templates serve the real level-2 and
level-3 routines (`ger`, `symv`, `trmv`, `trsv`, `symm`, `syrk`, `syr2k`,
`trmm`) and the rank updates `syr`, `syr2`, `her`, `her2` and `her2k` in
every type they come in. The plane rotations (`rot`, `rotg`, `rotm`, `rotmg`,
typed and Ex) match an RTX 3060 bit for bit in real arithmetic, the card's
order of fused operations repeated. `GemmEx` takes exactly the card's table
of operand and compute types — complex, and int8 into float, included — as
do `SgemmEx`, the complex Ex GEMMs (`CgemmEx`, `Cgemm3mEx`, `CherkEx`,
`CsyrkEx` and their 3m forms); `geqrfBatched`
is LAPACK's geqrf per matrix. Each routine refuses the arguments the card
refuses, measured: an unknown fill mode, side, operation or diagonal, a
negative size, a zero increment or a short leading dimension in levels 2 and
3, nothing in level 1.

The band and packed level-2 routines (`gbmv`, `sbmv`/`hbmv`, `spmv`/`hpmv`,
`spr`/`hpr`, `spr2`/`hpr2`, `tbmv`, `tbsv`, `tpmv`, `tpsv`, and `tpttr`/
`trttp`) are there in every type each comes in (`cublas_packed.inc`), as are
the batched GEMVs (`gemvBatched` and `gemvStridedBatched` in S, D, C, Z and the
half and bfloat16 forms `HSH`, `HSS`, `TST`, `TSS`), `getriBatched` and
`matinvBatched`, `syrkx` and `herkx`, the complex `dgmm`, the `gemm3m` forms
and the batched `Hgemm`s (`cublas_batched.inc`). The matrix-vector ones
(`gbmv`, `sbmv`/`hbmv`, `spmv`/`hpmv`, `tbmv`, `tpmv`) read the band where it
is stored and sum only over it, holding no full n x n copy, with the bits the
full loops gave (an infinity or NaN in x runs the full loops); `tbsv` and
`tpsv` still solve over the full matrix (#551). Each refuses what an RTX
3060 refuses, measured -- with one exception: the card's batched GEMVs check
only the leading dimension, and run (sometimes hang) with a negative size, an
unknown operation or a zero y increment, which this refuses instead.

Every `_64` (ILP64) form of levels 1, 2 and 3 is there. Those that only widen
`int` to `int64_t` are generated (`nvidia/tools/gen_cublas_wrappers.py`, from
the declarations in NVIDIA's header) onto the 32-bit forms; a size beyond the
range of `int` is NOT_SUPPORTED.

**The legacy API** (`cublas.h`: `cublasInit`, `cublasShutdown`,
`cublasGetError`, `cublasAlloc`, `cublasFree`, `cublasSetKernelStream` and the
handle-less BLAS routines with their `char` options and scalars by value),
which NVIDIA's `libcublas.so.13` still exports. The BLAS routines are
generated by the same tool onto the `_v2` ones, run on one library-wide
handle. As on the card: they run without `cublasInit` (and after
`cublasShutdown`), `cublasGetError` reports the latest call, success
included, and `gemv` reads any `trans` but `N` (or `C`) as `T`.

**cuBLASXt** (`cublas_xt.cpp`): its handle, device selection, block
dimension, pinning mode and CPU-ratio settings, and every routine (`gemm`,
`syrk`, `syr2k`, `syrkx`, `herk`, `her2k`, `herkx`, `symm`, `hemm`, `spmm`,
`trsm`, `trmm`) over host or device memory. GEMM is cut into blockDim tiles
handed round-robin to the selected devices, run one after another; the
other routines run whole on the first device. A handle takes one
`cublasXtDeviceSelect`, as on the card. GEMM also honours the CPU share: with a
Fortran-style routine set by `cublasXtSetCpuRoutine` and a ratio above 0 from
`cublasXtSetCpuRatio`, the last `floor(ratio * d)` rows (columns when n >= m)
of C -- d being the longer of m and n -- are computed by the caller's
routine, handed the caller's own memory, as the card does (found with a probe
routine that records its arguments).

**`cublasUint8gemmBias`** (deprecated, declared without a formula) is
`C = clamp(round((sum (op(A) - A_bias)(op(B) - B_bias) + C_bias) C_mult / 2^C_shift), 0, 255)`,
found by experiment on the card and checked on 10,505 outputs; C is not read.

**Fixed-point emulation of double precision** (`fixed_point_gemm.hpp`): under
strategy `EAGER`, a GemmEx with `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` (or any
double or double-complex GEMM when the handle's math mode has
`CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH`) is computed on integer slices of the
operands as NVIDIA's Ozaki-style algorithm does: each row of A and column of B
shares one exponent, elements become 7 + 8 (s - 1)-bit integers cut into s
balanced base-256 digits (as digits of the signed integer), and the digit products with i + j <= s + 1 are
added exactly and scaled. The strategy, the mantissa control, the maximum
bit count, the offset and the bit count pointer all take effect. The slicing was
found by probing an RTX 3060 (14,000 single-element products and random
matrices for every slice count); see `e2e_blas_emulation_paths`.

The handle settings -- atomics mode and SM count target -- are kept and read
back with the card's defaults and refusals, and `cublasLoggerConfigure`, the
logger callback and `cublasXerbla` are there. What remains is listed in [libraries.md](libraries.md#what-is-not-implemented).

## The rest of the stack

cuBLAS was the first of these; cuBLASLt, cuDNN, cuFFT, cuRAND, cuSPARSE,
cuSOLVER, NCCL and the rest (cuSPARSELt, cuTENSOR, cuDSS, nvCOMP, NVSHMEM, NPP, nvJPEG and others) followed, all drawing the same library-vs-kernel boundary and
all proved the same way. **nvidia/docs/libraries.md** covers the set — what each one
implements, what it deliberately does not, and how each was verified against a
physical GPU.
