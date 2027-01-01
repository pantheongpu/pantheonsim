# Qwen4 generate() decode, round 25 part B: patch 0055 (reductions, integer casts, broadcast mul)

Branch `r25-qgen` (off the fold `1ce482ed`). **Patch 0055 has no patch file.** It is layer files only (`turbo/files/`), like 0048 and
0054. The new kernels ride 0033/0048's recognise-and-verify hook in `Device::launch` (`turbo_copy::consider/run/check`), so no engine hunk
was needed. Rig: r7i.4xlarge (16 vCPUs), us-west-2, model `qwen-fp8` (Qwen4-35B-A3B FP8). All runs are turbo on `nvidia/h100`, pinned to
vCPUs 0-15 with `VGPU_THREADS=16`, unless a line says otherwise.

## What generate() decode still ran in the simulator

`scripts/q4fp8b/gen_prof_decode.py` (7 profiled decode steps after a warm generation, `VGPU_ASYNC_LAUNCH=0`, so each op's self CPU time holds
its kernels' simulation). Round 25 adds `GPD_TOP_OPS=30` (the shapes file gets the top ops, not only cat/copy/mm/mul) and `GPD_MARK=1`
(a marker per token, to cut a `VGPU_TRACE=1` log by step). Base `1ce482ed`, one profile, 1.016-1.064 s a step:

| op, shape | self CPU, 7 steps | per call | where it ran |
|---|---|---|---|
| `sum` [1,32,128,128] dim -2 | 550 ms | 1.31 ms | simulator (`reduce_kernel<128,4,ReduceOp<float,sum>>`) |
| `any` [248320,2] dim -1 | 549 ms | 39 ms (2 a step) | simulator (`reduce_kernel<512,1,ReduceOp<bool,or>>`) |
| `mul` [1,32,128,128] * [1,32,128,1] | 547 ms | 1.30 ms | 0048 host path (a scalar loop) |
| `mul` [1,32,128,128] * [1,32,1,1] | 333 ms | 1.58 ms | 0048 host path |
| `mul` [1,32,128,1] * [1,32,1,128] | 240 ms | 1.14 ms | 0048 host path |
| `add` [1,32,128,128] + same | 158 ms | 0.75 ms | simulator (`vectorized_elementwise_kernel<4, CUDAFunctor_add<float>>`) |

The `sum` and the three `mul`s are `torch_recurrent_gated_delta_rule`'s state update (the linear-attention layers decode in eager torch).
The `any` is `torch.isin(vocab, eos_ids)` in `MinNewTokensLengthLogitsProcessor` (the benchmark sets `min_new_tokens`): a 248320 x 2
compare, then `any(-1)`, twice a step. The whole table is in `docs/qwen4-qgen-data/prof-base.*`.

### Why 0048 declined 7 casting copies

`VGPU_TURBO_COPY_TRACE=2` (new: it prints each declined launch's grid, block and argument bytes) on the base build: every declined
casting copy was **int64 → float** (`ScalarType` 4, 8-byte input), n = 3 or 102, one block: the position-id and cache-position casts of
generate(). 0048's CastCopy plan took only bf16/f16/f32 inputs. 10 declines in the whole process (warm-up included), 7 inside the
profiled window. 0055 takes int64 and int32 → float (`static_cast<float>`, round-to-nearest-even under `HostFpScope`, the same as the
device's `I2F.F32.S64.RN` / `I2F.F32.S32.RN`). Integer → bf16 is still declined. After: `castcopy declined_plan=0`.

### What is still declined (and left alone)

0033's vt=2 direct copies (`elementwise_kernel<128,2,direct_copy lambda>`, float and int64) decline 360 launches a process.
`VGPU_TURBO_COPY_TRACE=3` (all bytes) decoded: all are copies **into a slice of a wider buffer**. The output is not contiguous, e.g.
sizes [4352, 32] with output strides (4, 32768) and input strides (4, 17408); [34, 32] into rows of 64; an 11-element copy with stride
12. 0033's plan takes only a contiguous output by design (one store range to view and to verify). They are about 0.5 MB or smaller
(`docs/qwen4-qgen-data/declined-copies.txt`). Two `reduce_kernel<256,2,or>` launches a process decline (num_outputs 2, `output_vec_size` 2, one input each, block 1x1).
The rule that declines them was not decoded; at 2 launches a process they cost nothing that matters.

## What 0055 does

1. **`turbo_reduce.hpp` (new): PyTorch's `reduce_kernel` on the host, same bits.** The plan reads the `ReduceOp` argument (config at 8,
   input and output `OffsetCalculator`s, pointers, `acc_buf`, `accumulate`, `final_output`, `noutputs`). It takes the launch only when all
   of these hold: the grid and block are what `setReduceConfig` gives, every thread maps to inputs and outputs exactly once,
   `ctas_per_output` is 1 (no global reduction), the dividers are canonical, the output is contiguous, and input and output do not
   overlap.
   - **Float sum** (`sum_functor<float>`, any nt/ovs, vectorized or not). The host emulates the kernel thread by thread, in the
     kernel's order:
     - `thread_reduce` with its `vt0` accumulators (or `input_vectorized_thread_reduce_impl`'s aligned head, `input_vec_size`
       accumulators and tail);
     - `block_x_reduce` (shared-memory halving, then `__shfl_down` from `dim_x/2`);
     - `block_y_reduce`;
     - the stores.

     Float adds are bitwise the device's non-FTZ `FADD` under `HostFpScope`. It declines if any output is NaN (the payload could differ).
   - **Bool any/all** (`or_kernel_cuda`, `and_kernel_cuda`). These are order-free, so the host uses the closed form over each output's
     inputs. It declines a byte other than 0 or 1, and a vectorized input.
2. **`turbo_copy.hpp`**: the CastCopy plan also takes int64/int32 → float, and the reduce family is dispatched. The BinaryMul host path
   goes run by run along dimension 0, with loops for (contig, contig), (contig, broadcast) and (broadcast, contig) plus the general one.
   It checks NaN once per run by OR-ing the product bits, before narrowing to bf16. Decline rules are unchanged.
3. **Debugging**: `VGPU_TURBO_COPY_TRACE=2` prints each plan decline with its argument heads, and `=3` prints all argument bytes.

The first launches of each kernel are checked against the simulator (`VGPU_TURBO_COPY_VERIFY`, default 2), as in 0033. A kernel whose
host result differs is turned off.

## Proof (same bits)

- **Every launch checked on the model.** `VGPU_TURBO_COPY_VERIFY=all VGPU_TURBO_COPY_TRACE=1`: generate() with 8 new tokens. Every
  host-path launch (reduce, mul, castcopy, copy, cat, index) was computed on the host and compared with the simulator's result:
  - reduce: 480 + 40 + 1060 float sums and 36 + 2 bool any/all;
  - mul: 4258 + 2960;
  - castcopy: 5140.

  There were **0** "differs" lines, and the ids were the same as base: [760, 12515, 7701, 6105, 1521, 33470, 303, 8964] ("The sky
  appears blue because molecules in Earth"). See `docs/qwen4-qgen-data/verify-all.txt`. The first attempt of this run died loading the
  model: the out-of-memory errors came from transformers' 4-thread async loader, not from 0055. It was rerun with
  `HF_DEACTIVATE_ASYNC_LOAD=1`.
- **Op bench** (`scripts/r23/ops_bench.py`, new ops `gd_*`, `isin_vocab`, `add_scalar_8192`). The sha256 of every op's result is the same
  before and after: `docs/qwen4-qgen-data/ops-bench.txt`.
- **Unit tests** (`test_turbo_copy`, 12/12 on the rig, plain, `VGPU_ENTERPRISE_MODE=simple` and `turbo`):
  - `the_float_sum_on_the_host_adds_in_the_kernels_order`. It uses a lockstep per-thread reference of the kernel, with shared memory
    and warp shuffles, over the model's shapes, random shapes and misaligned slices. It also checks that 80% or more of sums with 16 or
    more inputs differ from a sequential sum, so order matters. It also checks the declines: global reduction, grid, `accumulate`,
    `final_output`, `acc_buf`, `noutputs`, overlap, wrong size and NaN.
  - `the_bool_any_and_all_on_the_host_leave_the_kernels_bytes`, which includes the model's [248320,2] launch.
  - `the_broadcast_mul_on_generate_shapes_and_integer_casts`, which includes the int → float rounding ties 16777217 → 16777216 and
    2^53+1 → 2^53.

  Three mutants each failed the float-sum test: reversed `block_y` order, `vt0 = 1`, and a descending lane loop. The test is already in
  `turbo.yml`'s CPU turbo step, so no wiring change was needed.
- **Simple mode**: one run each of before and after with `VGPU_ENTERPRISE_MODE=simple`. Both gave the same results. The new
  code runs only behind `cpu_turbo_enabled()` (0033's hook).
  - q4prof, 2 steps: logits sha prefill `f751d2ed3f063172` and last `88732d2c8de57300`, ids [760, 12515, 7701, 6105], in both. Steps
    were 10.79/10.78 s before and 10.76/10.83 s after.
  - generate(), 4 tokens: `ids_sha` `22e72db5f3b12c7a`, first scores `d21dde11eb6abb9b` and last scores `a1e6be015e130b1e`, in both.
    Decode took 67.8 s before and 66.7 s after.

## Results

### Profile (one run each, 7 decode steps)

| | base `1ce482ed` | after (0055) |
|---|---|---|
| decode s/step (7 steps) | 1.016-1.064 | 0.828-0.866 |
| `sum` | 657 ms | 355 ms |
| `any` | 550 ms | 32 ms |
| `mul` | 1385 ms | 889 ms |
| `sub` / `fill_` | 90 / 86 ms | 30 / 25 ms |
| self CPU total | 6.70 s | 5.41 s |

`sub` and `fill_` fell with no change to their kernels. Single profiles drift, so treat those two rows as noise. `add` read 288 ms before
and 451 ms after, also with no change to its kernels. The A/B below is the measurement.

### Op bench (median of 100 calls, one run each, same hashes)

| op | before µs | after µs |
|---|---|---|
| `gd_state_k`: mul [1,32,128,128] * [1,32,128,1] | 1194.7 | 414.4 |
| `gd_state_decay`: mul * [1,32,1,1] | 1176.2 | 414.3 |
| `gd_outer`: mul [1,32,128,1] * [1,32,1,128] | 1054.5 | 226.0 |
| `gd_sum`: sum [1,32,128,128] dim -2 | 1277.3 | 659.3 |
| `isin_vocab`: isin [248320] vs 2 ids | 40890.9 | 4985.3 |
| `mul_bcast_f32` [1,1,4,2048] * [1,1,4,1] | 22.1 | 9.6 |
| `gd_add_state`, `gd_sub`, `add_scalar_8192`, `to_f32_8192` (unchanged kernels) | 679 / 24.1 / 34.8 / 24.1 | 682 / 24.0 / 34.7 / 23.1 |

### A/B (5 alternating rounds, base run twice per round as the A/A control)

Base is `1ce482ed` and after is this branch. All runs are turbo, pinned to vCPUs 0-15 with `VGPU_THREADS=16`, one process per run, and
the order rotates each round.

**generate()** (`scripts/r16/qwen_ab.py` + `qwen_run.py`, `--new 8 --warm 2 --use-kernels off`, `nvidia/h100`). Decode is shown as
median (min-max) tokens/s; prefill is the median.

| | decode tok/s | s/token | prefill s |
|---|---|---|---|
| base-a | 1.072 (1.010-1.091) | 0.933 | 4.81 |
| base-b (A/A) | 1.050 (0.937-1.079) | 0.953 | 4.78 |
| **after** | **1.225 (1.135-1.364)** | **0.816** | **4.40** |

- After vs base-a: **+14.3% decode** and -8.5% prefill. The A/A gap is 2.1%.
- All 15 runs gave the same `ids_sha` `01d6575edd1e50e8` and last-scores sha `6ba3cddbe9b8a1b4`.
- Data: `docs/qwen4-qgen-data/gen-ab.jsonl`.

**q4prof** (`scripts/q4fp8/run1.sh`, 4 steps, `--use-kernels default`). Per-run median step, then the median and range over 5 runs:

| | step s | prefill s |
|---|---|---|
| base-a | 0.643 (0.633-0.657) | 3.90 |
| base-b (A/A) | 0.642 (0.635-0.700) | 3.89 |
| after | 0.647 (0.629-0.700) | 3.73 |

- q4prof decode is unchanged, within the A/A spread. Its decode does not run generate()'s eager `torch_recurrent_gated_delta_rule`
  state update or the min-new-tokens `isin`, which is where the new host paths are.
- q4prof prefill drops about 4% (3.90 → 3.73 s).
- All 15 runs gave the same logits sha: prefill `1865a0adcdb676c6`, last `5dbf8266402c7786`.
- Data: `docs/qwen4-qgen-data/q4prof-ab.jsonl`.

## Not done / not tested

- The same-shape float add (`vectorized_elementwise_kernel<4, CUDAFunctor_add<float>>`, about 20 ms a step) and the other vectorized
  elementwise kernels (sigmoid, silu, rsqrt, `CUDAFunctorOnSelf_add`, fill) are still simulated. So are `MeanOps` reductions (about
  17 ms a step) and the strided-output direct copies above.
- An attempt to read the reduce input in place, chunk by chunk, instead of copying a multi-chunk input out first, was **slower**:
  gd_sum 659 → 1738 µs, isin 4985 → 10963 µs, from a per-load chunk lookup. It was reverted.
- Turbo's other reductions (`max`, `argmax`, bf16 `sum`, `mean`) are declined by name and stay simulated.
- The CI workflow itself was not run on this branch. The unit tests ran on the rig.
