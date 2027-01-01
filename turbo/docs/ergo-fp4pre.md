# The MXFP4 prefill kernel on the host (round 19, part 2, patch 0038)

Branch `r19-fp4pre` (off `r15-ergo-fold` `48eb98f2`, patches 0001 to 0035), patch `turbo/patches/0038-fp4-gemm-direct.patch`, files
`turbo/files/include/vgpu/sass/fp4_gemm_direct.hpp` (finding the kernel, the launch) and `turbo/files/include/vgpu/simd/turbo_fp4_gemm.hpp` (the host function),
test `turbo/files/tests/unit/test_turbo_fp4_gemm.cpp`, programs and drivers in `scripts/r19/`. Raw data: `docs/ergo-fp4pre-data/`.
Read first: `turbo/docs/ergo-fp4.md` (the two MXFP4 kernels, patch 0023), `turbo/docs/ergo-fp4mt.md` (patch 0030: the decode kernel on the host, whose method this page repeats)
and `turbo/docs/turbo-cpu.md` ("Known turbo differences", (a) and (b): turbo's tensor-core sum).

**The weights here are synthetic** (pseudo-random nibbles in tensors of the real Ergo sizes) and **the prefill shape sends every token of a batch to the same 8 experts**
(section "The programs"). Nothing here is a measurement of a real model.

## Result in short

Prefill-shaped routed-expert stage (`scripts/r19/fp4_prefill.cu experts=32 layers=1`: a batch of `tokens` tokens through 8 experts, an up product
[tokens x 8192] x [4096 x 8192]^T and a down product [tokens x 4096] x [8192 x 4096]^T per expert, 16 `mxfp4_gemm` launches, plus `relu^2`, RMS norm and the weighted sum),
`nvidia/b200` (`sm_100a` build), turbo, seconds for the batch, median of 5 alternating pairs (range). "Before" is `r15-ergo-fold` (`48eb98f2`); the control is a byte copy
of it. `stage_s` is the second pass of the batch through the layer (the first pass holds the two launches the simulator runs and the patch checks: `first_stage_s`).

| tokens | host threads (vCPUs) | before | control / before | with 0038 | speed-up | of it in the 16 products, before -> after | first pass, before -> after | with 0038 at `avx512` |
| ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| 32 | 1 (vCPU 2) | 6.379 (6.360 to 6.410) | 1.000 | **0.523** (0.523 to 0.545) | **12.2x** | 6.275 -> 0.419 (15.0x) | 6.400 -> 1.320 | 0.467 |
| | 4 (0-3, one per core) | 1.724 (1.702 to 1.767) | 1.001 | **0.164** (0.160 to 0.167) | **10.5x** | 1.681 -> 0.125 (13.4x) | 1.710 -> 0.371 | 0.146 |
| | 8 (0-7, 4 cores x 2) | 1.566 (1.546 to 1.577) | 0.991 | **0.158** (0.155 to 0.165) | **9.9x** | 1.528 -> 0.123 (12.4x) | 1.563 -> 0.358 | 0.144 |
| 128 | 1 | 25.72 (25.66 to 25.89) | 1.000 | **1.940** (1.917 to 1.981) | **13.3x** | 25.31 -> 1.517 (16.7x) | 25.72 -> 5.142 | 1.649 |
| | 4 | 6.734 (6.712 to 6.853) | 1.001 | **0.574** (0.567 to 0.584) | **11.7x** | 6.604 -> 0.448 (14.7x) | 6.790 -> 1.403 | 0.498 |
| | 8 | 6.322 (6.287 to 6.370) | 1.000 | **0.565** (0.560 to 0.579) | **11.2x** | 6.197 -> 0.439 (14.1x) | 6.322 -> 1.355 | 0.492 |
| 512 | 1 | 103.30 (103.09 to 104.55) | 1.006 | **7.723** (7.668 to 7.962) | **13.4x** | 101.64 -> 6.047 (16.8x) | 103.63 -> 20.57 | 6.608 |
| | 4 | 26.81 (26.75 to 26.91) | 0.999 | **2.149** (2.127 to 2.214) | **12.5x** | 26.33 -> 1.681 (15.7x) | 26.79 -> 5.478 | 1.826 |
| | 8 | 24.97 (24.89 to 24.98) | 1.001 | **2.120** (2.052 to 2.169) | **11.8x** | 24.49 -> 1.649 (14.9x) | 25.00 -> 5.232 | 1.838 |

* Same bits as before the patch and the same `VGPU_COUNTERS` as the simulator, at every thread count and at each turbo CPU level (section "Same bits"): the output hash of
  every row above is one value per token count across before, control and after (`505172bb73859c81`, `29d266a188b1b6c2`, `9719a5b943563e17`); the `avx512` column has its
  own (`e86927deac6f401d`, `fdbde45959c68ede`, `4fd546ec4febff6f`), which is turbo's FMA sum and is the same with the path off.
* Simple mode is untouched: `fp4_prefill tokens=32` at 8 threads 27.06 s before, 26.93 after (0.995), `bench_fp4 gemm full` at 1 thread 2.953 and 2.962 s (1.003); same hashes.
* The products themselves: at 512 tokens a batch is 275 G multiply-adds, 6.05 s at one thread (45 G/s) and 1.65 s at 4 or 8 (167 G/s, 3.7x). Before the patch the
  simulator did 2.7 G/s at one thread. The second hardware thread of a core adds nothing (8 threads are 4 cores x 2), before or after.
* At the `avx512` level the stage is 9% to 18% faster than at `bf16` (this rig's default): two FMAs per pair outrun one `vdpbf16ps` on Sapphire Rapids (section "The
  host function"). The level is turbo's choice for the whole process, and the host path follows it.
* What is left of the stage: the small kernels (`relu^2` over tokens x 4096, the RMS norms, the weighted sum), still simulated: 0.10 of 0.52 s at 32 tokens and one
  thread, 1.68 of 7.72 s at 512 (22%); 0.47 of 2.12 s at 512 tokens and 8 threads.
* The first pass of a process pays the simulator's run of the two keys (up and down shape) and the host's computation of the same launch to compare: 20.6 s at 512 tokens
  and one thread against 103.6 before. A program that runs each shape once gains little (`bench_fp4 gemm full 1` below: 7% to 14% slower than before).

`bench_fp4 gemm` (`nvidia/rtx5090`, `sm_120a`; M 128, N 1024, K 4096), kernel-loop seconds, same method:

| program | threads | before | control / before | with 0038 | after / before | with 0038 at `avx512` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemm full 16` (16 launches; the first is the checked one) | 1 | 3.153 (3.140 to 3.187) | 1.003 | 0.384 (0.382 to 0.393) | 0.122 (8.2x) | 0.348 |
| | 4 | 0.828 (0.824 to 0.845) | 1.000 | 0.118 (0.113 to 0.120) | 0.143 (7.0x) | 0.105 |
| | 8 | 0.778 (0.766 to 0.782) | 0.987 | 0.111 (0.109 to 0.117) | 0.143 (7.0x) | 0.102 |
| `gemm full 1` (one launch: the simulator's, checked, plus the host's) | 1 | 0.197 (0.197 to 0.199) | 1.000 | 0.211 (0.209 to 0.215) | 1.071 | 0.208 |
| | 4 | 0.053 (0.052 to 0.056) | 0.981 | 0.059 (0.058 to 0.065) | 1.113 | 0.058 |
| | 8 | 0.049 (0.048 to 0.052) | 1.000 | 0.056 (0.054 to 0.057) | 1.143 | 0.056 |
| simple mode, `gemm full 1` | 1 | 2.953 | | 2.962 | 1.003 | |

A launch of this product costs 197 ms in the simulator and about 11.5 ms on the host at one thread ((0.384 - 0.211) / 15), 4 ms at 4 threads: it is small (16 panels of
64 columns) and the first launch dominates the 16-launch loop.

## The kernel, and the sum turbo makes of it

`mxfp4_gemm` (`turbo/files/tools/bench/kernels/bench_fp4.cu`; the same tokens in `scripts/r19/fp4_gemm_kernel.cuh`) computes Y[m][n] = sum_k X[m][k] W[n][k] for M tokens.
A block of 128 threads takes a 32 x 64 tile of Y. For every 64 k, each thread dequantises one block of 32 weights of one row of W to bfloat16 in shared memory,
`bf16_rn(e2m1(nibble) x 2^(scale - 127))` with the product in f32 (`F2FP.F16.E2M1.UNPACK_B`, `HADD2.F32`, `FMUL`, `F2FP.BF16.F32.PACK_AB`), the activations are copied to
shared memory, and four warps each run `wmma::mma_sync` m16n16k16 bf16 four times into two f32 accumulator fragments. ptxas makes each `mma_sync` two `HMMA.16816.F32.BF16`
(16 per 64 k) and reads the shared tiles with generic `LD`. The accumulators start as zeros and are chained from one HMMA to the next in registers until the final
`store_matrix_sync` (`STG.E.64`).

The arithmetic that decides the bits is the HMMA. In turbo (patch 0004, `turbo/files/src/simd/lanes_turbo_tensor.cpp`) `Kernels::hmma` with the turbo bit
(`tc86::kKindTurbo`, set by `tc86::kernel_kind_bits` whenever CPU turbo is on and the user has not set `VGPU_TC_EXACT` to keep the card's model) is one of three kernels,
chosen once per process by the turbo CPU level (`simd::turbo::detect()`, lowered by `VGPU_TURBO_CPU_LEVEL`):

| level | kernel | the sum of one output element over a 16-k HMMA |
| --- | --- | --- |
| `bf16` (AVX512-BF16 hosts; this rig's default) | `frag512_dp` | per pair of k (2i, 2i + 1), in k order: one `vdpbf16ps`, i.e. acc + x[2i+1] w[2i+1], then + x[2i] w[2i], each rounded to nearest even, with that instruction's own rule for denormals (operands and results flushed) |
| `avx512` | `frag512` | acc = fma(x[k], w[k], acc), k in order |
| `avx2` | `hmma_avx2` | the same FMA sum, eight columns to a vector |

Found in the code, not assumed: `frag512_dp`'s loop is `ch` (8-k chunks) then `tp` (pairs), one `_mm512_dpbf16_ps(acc, A-word, B-word)` per pair; `frag512`'s is `ch`, `tp`, `u`, one
`_mm512_fmadd_ps` per k. Either way an output element's sum depends on its own row of X and column of W only, in k order from +0, across all the HMMAs of the launch: the
tile sizes and the warp split do not enter it. So the host can compute Y[m][n] directly, with the same operations in the same order, whatever the tiling.
Simple mode's sum (the card's model, a chunk summed exactly) is different, and so are the two turbo forms from each other: the checksum of `bench_fp4 gemm full` is
`1c3d01cc774b7b82` in simple mode, `3b0987457b22ad07` in turbo at the `bf16` level and `e3f8ea28e709dedd` at `avx512` and `avx2` (the same before and after the patch).
That is turbo's documented difference (a)/(b) in `turbo/docs/turbo-cpu.md`, not this patch: the host path reproduces whichever of the three the simulator would have run.

## The host function (`turbo_fp4_gemm.hpp`)

* The weights of 64 columns of W (a "panel") are dequantised once per task into bf16 pairs ("words", the layout of an HMMA B register), k-pair major: 64 words for each k pair.
  The value is the kernel's: `bf16_rn(f32(e2m1) x 2^(s - 127))`, NaN as 0x7fff (the engine's `F2FP.PACK_AB`). With AVX-512, 16 columns at a time: 16 bytes of a block become
  16 words by a table permute of the nibbles and an add of the scale to the exponent field (exact for scale bytes 2 to 252, where no value leaves the normal range), then a
  16 x 16 transposition; a block with any other scale byte uses a 256 x 256 table built from the f32 formula. `weight_words_are_the_format` checks all 65,536 entries against
  the format.
* `bf16` level: per k pair, one `vdpbf16ps` of a broadcast activation word against 16 columns' words, 6 rows x 4 vectors of accumulators (24 registers). The same
  instruction on the same pairs as the simulator's turbo kernel, so its rounding and denormal rule are the simulator's by construction.
  `avx512` and `avx2`: two FMAs per pair (low element first) in k order.
* K is walked in slices of 512 pairs per pass (the panel slice stays in L2), accumulators stored as f32 between slices (exact). No sum is reordered.
* Tasks (a panel and a run of rows) go to patch 0024's thread pool, up to `VGPU_THREADS`; rows are split further when there are fewer than two panels per thread.
* What is not reproduced is the bit pattern of a NaN result (the turbo kernel canonicalises it): a result with a NaN goes back to the simulator.

Tried on the way (`scripts/r19/fp4_gemm_bench.cpp`, one vCPU, M 128 x N 4096 x K 8192): the first version kept the accumulator array in memory (GCC at -O2 did not
unroll the row loop: a load and a store around every `vdpbf16ps`) and the scalar dequantisation was 30 ms of the product; with unroll pragmas and the vector dequantisation the
product is 97 ms (44 G multiply-adds/s) at `bf16` and 80 ms (54 G/s) at `avx512` (`gemm_bench.txt`; 127 and 112 ms with the
accumulators in registers but the scalar dequantisation; the first version's 129 ms was one run, not kept). The `vdpbf16ps` form is slower than two FMAs per pair on this CPU (Sapphire Rapids):
about half a `vdpbf16ps` per cycle was measured, against just over one FMA. Slices of 64 to 512 k pairs and 4 or 6 rows per block made no difference above 5%.
The `bf16` level is turbo's default on this host, so that is the sum the host must give; it does not choose.

## Finding the kernel: the simulator's own run is the proof

As in patch 0030 (`turbo/docs/ergo-fp4mt.md`, same section), a launch leaves the simulator only when three things hold:

1. **Shape of the launch**: seven parameters (four pointers, three 32-bit integers M, N, K), grid (N / 64, M / 32, 1), block (128, 1, 1), K a positive multiple of 64,
   no cluster, no dynamic shared memory, static shared memory at most 48 KiB.
2. **Screen of the code**, once per code (128-bit hash of the code bytes): only loads (global, generic, shared), shared stores, barriers, integer and uniform
   arithmetic, the E2M1 unpack, the half-to-float widening, `FMUL`, the bf16 pack (round to nearest, no `.RELU`), `HMMA` and stores; no call, local memory, atomic,
   float comparison or conversion to integer. At least one of each of the kernel's ingredients.
3. **The simulator has run a launch of this code with this key** (M, N, K, grid, block, the low six bits of the four addresses, and the turbo tensor-core form) and the host
   function gave the same bits for all M x N outputs, the launch having written exactly M x N x 4 bytes of global memory with no atomic or local store. Until then a launch
   runs in the simulator and is compared afterwards. One difference and the code is never tried again.

Then a later launch with the key reads W, S and X in place (`MemoryManager::view_run`), stores Y through `MemoryManager::store_run` and returns the `LaunchStats` of the
simulator's run of the key: the kernel's control flow and addresses depend on the key alone, so `VGPU_COUNTERS` are identical with the path on and off (checked).

The launch stays in the simulator when: a NaN result; the user's `VGPU_TC_EXACT` (the simulator then runs the card's model: `tc86::turbo_cpu()` is false); a host rounding
mode other than to nearest; an operand that is not plain device memory or that overlaps Y; fault injection, tracing, the race detector, the result cache (`VGPU_MEMO`),
`VGPU_FASTPATH=0`, `VGPU_EXACT_THREADS`, a part of a launch.

Switches: `VGPU_TURBO_FP4_GEMM_DIRECT=0` off; `VGPU_TURBO_FP4_GEMM_CHECK=<n>|all` (checked launches per key before the host takes over, default 1; `all` checks every
launch); `VGPU_TURBO_FP4_TRACE=1` prints a `vgpu turbo fp4 gemm:` line of counts at exit beside 0030's (`=2` also names the first instruction a screened-out
7-parameter code failed on and the first differing element of a mismatch).

The patch is one include and four lines in `sass::launch` (`src/sass/exec.cpp`), after 0030's. Simple mode constructs the object and does nothing else.

## Same bits

* Unit test `test_turbo_fp4_gemm` (in the `turbo` workflow's unit-test step): the host function against the engine's own turbo HMMA kernel (`Kernels::hmma` with the turbo
  bit, as `install_tensor` sets it up for the level), chained over K 16 at a time exactly as the simulator runs the kernel's HMMAs, at every level the CPU has (`avx2`,
  `avx512`, `bf16`): 47,616 outputs per level over four shapes (M 5 to 48, N 64 to 192, K 64 to 4096) and four input flavours (plain; scale bytes 0 to 2 and zeros of both
  signs and denormals in X; scale bytes up to 255 and huge activations, so infinite weights, overflowing sums and NaN; an infinite activation), all bit-identical (10,321 of
  them NaN in both). The threaded pass and operands cut into pieces against the single-thread one; short operands and bad shapes refused; all 65,536 dequantised words against the
  format. 3 of 3 pass on the rig (`unit-tests.txt`, with `test_turbo_fp4_gemv`, `test_turbo_tensor` and `test_turbo_fp4`, also passing).
* `scripts/r19/fp4pre_check.sh` (added to the `fp4-direct` job): `fp4_gemm_shapes` (9 cases, 3 launches each: shapes from 32 x 64 x 64 to 128 x 512 x 8192, operands at
  other address offsets, a kernel of the same instructions that swaps the two values of a byte, NaN results), `fp4_prefill` (64 tokens, with its check against
  double-precision sums) and `bench_fp4 gemm full 3`, at each of the three levels: path on at 1 and 3 threads, every launch checked (`CHECK=all`) and path off give the same
  checksum (every output and the guard words around it), the same `VGPU_COUNTERS` lines on and off, the swapped kernel found out at its first launch (`mismatched=1`, its
  outputs the simulator's), the NaN case never trusted (`unproven=3`), nothing taken in simple mode. Passed on the rig (`fp4pre_check.txt`, counts in `fp4pre_check_trace.txt`).
* Real sizes, every launch checked: `fp4_prefill experts=16 layers=2 tokens=128 iters=2` with `VGPU_TURBO_FP4_GEMM_CHECK=all`, at 1 and 8 threads and each level:
  64 launches checked per run, `mismatched=0`, `counters_differ=0`; checksum `7c34287eb03c25aa` at `bf16` and `67d0bae4e74785ef` at `avx512` and `avx2`, the same as the
  unpatched build's run of the same arguments (`prefill_base.*`) and as the patched build with the path on (`prefill_direct.*`: 62 launches on the host, 2 checked).
* Against arithmetic, not the simulator: `fp4_prefill experts=16 tokens=64 check=1` compares every 61st output of every product (206,288 values) with a double-precision sum of
  the same dequantisation: all inside (K + 64) x 2^-23 x sum of |terms|, worst 3.6e-4 of the bound (`prefill_hostcheck.txt`; 30 of 32 launches on the host).
* `VGPU_TC_EXACT=1` (the card's tensor-core model kept by the user): no launch is a candidate (all counts 0) and the checksum is the unpatched build's (`a999fa177734fdfb`,
  `prefill_tcexact.*`).
* Every row of the tables above carries the output hash of all its runs: one value per program and level across before, control and after.
* Simple mode: same hashes before and after in its two rows (`8217201b716a070b`, `1c3d01cc774b7b82`). The patch changes no simple-mode code path (the `Attempt` returns at
  once when CPU turbo is off).

## Setup and method

AWS c7i.2xlarge `i-0xxxxxxxxxxxxxxxx` (us-east-1), Xeon Platinum 8488C (Sapphire Rapids: AVX-512, AVX512-BF16, AMX), 8 vCPU = 4 cores x 2 threads (vCPU i and i + 4 share a
core), kernel 7.0.0-1021-aws (`kernel.txt`), nothing else running. Engine built on the rig: g++ 13.3, nvcc 13.0 (`/usr/local/cuda-13.0`), Release, `-DVGPU_LTO=OFF`, the engine
tree with `-j7` and the targets `vgpu_cli`, the four CUDA shims and the tests. Before = `r15-ergo-fold` (`48eb98f2`), after = this branch (the same tree plus patch 0038 and its
files), control = a byte copy of the before shim libraries in another directory. `scripts/r17/fp4_ab.py` (unchanged): 5 rounds, every build once per round in rotating order,
`taskset` to the vCPUs in the table (1 thread: vCPU 2, its sibling 6 idle; 4: 0-3, one per core; 8: all), `VGPU_THREADS` equal to their number, `VGPU_QUIET=1`, turbo with
`VGPU_TC_EXACT=0` as the wrapper sets it; the numbers are the programs' own timers around their launches and synchronises. `scripts/r19/fp4pre_measure.sh` is the whole run.
`avx512` was measured on this host with `VGPU_TURBO_CPU_LEVEL=avx512`, `avx2` only in the same-bits runs (not timed).

## The programs

* `scripts/r19/fp4_prefill.cu`: `scripts/r17/fp4_layer.cu`'s expert stage in the prefill shape. `fp4_layer` runs one token at a time through the decode kernel; here a batch of
  `tokens` (a multiple of 32) goes through each layer at once with `mxfp4_gemm`, and **every token goes to the same 8 experts of a layer**. A real router spreads a batch over
  the 256 experts (at 512 tokens and 8 of 256, about 16 tokens an expert), so a real expert's product has fewer rows than here; the per-row cost here is that of a full
  64-row tile. Same sizes, kernels and synthetic weights as `fp4_layer` otherwise; `experts=32` (1.1 GiB of packed weights) because the prefill stage is bound by arithmetic,
  not by how cold the weights are. The r17 program is not changed (part 1 of this round uses it).
* `scripts/r19/fp4_gemm_shapes.cu`: the launch path's cases for the check script. `scripts/r19/fp4_gemm_kernel.cuh`: `mxfp4_gemm` token for token (and its swapped twin).
* `bench_fp4 gemm` (`turbo/files/tools/bench/kernels/bench_fp4.cu`, unchanged), `-arch=sm_120a`, profile `nvidia/rtx5090`.

## Limits and what was not tested

* Synthetic weights, and a batch that goes to the same experts. Timing does not depend on the values; a real model's NaN-free outputs are assumed (a NaN costs a simulator run).
  How a real MoE prefill groups tokens per expert, and whether its products then have M a multiple of 32 (the kernel's tile), was not tested.
* Only this kernel. The key is its launch shape and a screen; a prefill kernel written differently (another tile, f16 activations, `mma.sync` or `kind::mxf4` block-scaled
  tensor instructions, cuBLASLt's MXFP4 path) fails rule 1 or 2 and runs as before. A kernel with the same 7 parameters and grid whose sums differ is found out at its first
  launch (shown with the swapped kernel). SASS only: a PTX-only binary keeps patch 0023's path. Whether Ergo under PyTorch launches anything of this shape was not tested.
* The first launch of every key runs in the simulator and is also computed on the host: 7% to 14% slower than before for a program that launches each shape once.
* The `bf16` level's sum is `vdpbf16ps`'s, which is slower here than the FMA sum. Turbo picks the level for the whole process (tensor-core sums everywhere), so the host path
  follows it; changing turbo's choice is a different question (its bits differ: `turbo/docs/turbo-cpu.md` (b)).
* The `avx2` level was checked for bits (unit test, check script, every-launch check) but not timed; its dequantisation is the scalar table. An AVX2-only or AMD host was
  not used (the levels were lowered on this host). No other CPU than this Sapphire Rapids. A host that is not x86-64 has no host path (`gemm` returns false).
* Not measured: host-GPU mode (a launch the card takes never reaches this path), several processes sharing the cores, 16 host threads (this rig has 8 vCPUs), other profiles than
  `nvidia/b200` and `nvidia/rtx5090`.
* The engine's full unit and e2e suites were not run; the turbo workflow itself has not run (no PR). The tests named above were built and run on the rig.

## Reproduce

```
cmake -B build -DVGPU_LTO=OFF && cmake --build build/engine-build -j --target vgpucudart vgpucuda test_turbo_fp4_gemm && cmake --build build -j --target vgpu-enterprise
build/engine-build/test_turbo_fp4_gemm
scripts/r19/fp4pre_check.sh build/engine-build                       # same bits on every turbo level, needs nvcc
scripts/r19/fp4pre_measure.sh <root> <out-dir>                       # the tables; see the script's head for the layout of <root>
nvcc -std=c++17 -O2 -gencode arch=compute_100a,code=sm_100a -cudart shared -I scripts/r17 scripts/r19/fp4_prefill.cu -o fp4_prefill
VGPU_ENTERPRISE_MODE=turbo VGPU_TURBO_FP4_TRACE=1 VGPU_GPU=nvidia/b200 VGPU_THREADS=8 ./fp4_prefill experts=32 layers=1 tokens=512 iters=2
```
