# Qwen4-35B-A3B-FP8 in turbo: load time and the small decode ops (round 23, part A)

Round 23. After 0046, `turbo/docs/qwen4-fp8.md` left the turbo q4prof decode (0.84-0.89 s/token) spread over many ops: aten::mm 17.9%,
aten::mul 14.9%, aten::copy_ 10.3% and fla's linear attention 7.5%. Turbo also loaded the model in 132-145 s, while simple mode took 88-90 s.
This round finds what those costs are and cuts two of them. Everything is in 0033's layer file `turbo/files/include/vgpu/runtime/turbo_copy.hpp`
and its test. No engine hunk was needed, so patch number 0048 has no `.patch` file (see "Files").

Measured 2026-12-08 on branch `r23-qwenops`. "Before" is `origin/main` at `4598a7f6`; "after" is this branch.
Rig: AWS r7i.4xlarge (Xeon 8488C, 16 vCPU, 123 GiB, no GPU), us-east-2. Model `Qwen/Qwen4-35B-A3B-FP8` on the simulated `nvidia/h100`,
with the same environment as `turbo/docs/qwen4-fp8.md`: `scripts/q4fp8/run1.sh`, 16 simulator threads pinned to vCPUs 0-15, `VGPU_ASYNC_LAUNCH=0`,
Hub kernels on. Raw data is in `qwen4-ops-data/`.

## Headline

**q4prof, turbo, Hub kernels on.** Medians of 5 alternating rounds, with the range in brackets. The before build ran twice a round as an
A/A control.

| | before (A) | before (A') | after |
|---|---|---|---|
| decode, s/token | 0.896 (0.877-0.982) | 0.933 (0.899-0.959) | **0.702** (0.700-0.786) |
| prefill, s | 5.05 (5.01-5.69) | 5.09 (4.98-5.67) | **4.72** (4.68-4.77) |
| load, s | 137.2 (136.6-140.6) | 137.4 (136.6-140.8) | **91.3** (90.9-93.0) |

- **Decode** is 1.28-1.33x faster: 1.07-1.12 → 1.43 tok/s. The A/A gap is 4%.
- **Prefill** is 7% faster.
- **Load** drops by 46 s, to simple mode's level (92.4 and 94.2 s in this round's simple runs).
- **Bits.** All 15 turbo runs print the same 6 tokens. They also give the same sha256 of the prefill's last logits and of the last step's
  logits, before and after. Turbo's bits did not change.
- **Simple mode keeps its bits**, with the same ids and logits hashes before and after.

## The load: 41 s of expert stacking on the host

Torch's `torch.cat` stacks each layer's 256 routed experts into one weight tensor at load time. In turbo, 0033's `CatArrayBatchedCopy` path
runs that copy on the host (`qwen4-ops-data/load.txt`, `VGPU_TURBO_COPY_TRACE=1`):
- 238 launches of the 1-D form moved 31.9 GB.
- 38 launches of the 2-D form moved 20.4 GB.

That is 52.3 GB in total.

Measured with `q4_prof.py --load-only`, one run each, before the fix:

| build | load_s |
|---|---|
| turbo, `4598a7f6` | 136.8 |
| turbo, `4598a7f6`, `VGPU_TURBO_COPY=0` (cat in the simulator) | 95.7 |
| simple, `4598a7f6` | 94.9 (128.3 in an earlier run that had a perf recording attached) |

So the host path was about 41 s slower than the simulator's own copy. Two things made it slow:
- **The plan.** It stored the destination slot of every 16-byte vector (8 bytes each), computed per vector with the kernel's divisions, plus a
  byte map that checked each slot was written once. For a 2 GB launch that is a 1 GB table and a 128 MB map, filled one vector at a time.
- **The copy.** It went through a staging buffer of the whole output and then a second copy into device memory.

What the fix does:
- `plan_cat_vector` now plans **runs**. A row along the innermost dimension is one run when that dimension's stride is 1, and adjacent runs
  are merged.
- It checks that every slot is covered exactly once by sorting the runs and tiling `[0, total)`.
- It declines a launch whose offsets could pass 2^32, and one with more than 2^24 runs.
- `run()` views the destination and each input and writes each run straight into device memory, with no staging buffer.
- The verify path (`compute()`) still builds the whole output, so it can be compared with the simulator's.

Turbo load after the fix: 95.0 s, then 92.0 s and 91.4 s in the runs that followed (one each, `qwen4-ops-data/load.txt` and the A/B below).
That is the same as simple mode.

## The decode ops: what a launch costs

### The launch path is not the cost

perf at 999 Hz with dwarf call graphs over four turbo decode steps (`q4_prof.py --perf-dwarf`, `qwen4-ops-data/decode-perf-launch-bucket.txt`)
puts 0.96% of the samples in the launch path. That covers:
- the shim's `launch_kernel_impl`;
- `Device::launch` and `run_kernel`;
- `find_kernel`, `kernel_resources`, `read_launch_env` and `turbo_copy::consider`.

Even removing all of it would save under 10 ms a step, so general launch-path savings were not pursued.

### The work itself, and why 16 threads do not help

`torch.profiler` with input shapes (`q4_prof.py --trace`, `scripts/r23/trace_ops.py`, `qwen4-ops-data/ops-before.txt`) splits the turbo
decode into (op, shapes, dtypes). `scripts/r23/ops_bench.py` then times each hot one alone, at its decode shape, on the simulated GPU
(`qwen4-ops-data/ops-bench.txt`, median of 200 calls).

**aten::copy_ and aten::mul.** Two kernel templates take almost all of their time:
- **The casting copy**, `unrolled_elementwise_kernel<direct_copy_kernel_cuda ... LoadWithCast, StoreWithCast>`. PyTorch uses it for
  `x.to(float32)` of a bf16 tensor: 84 + 84 calls a step at 8192 elements.
- **The broadcast multiply**, `elementwise_kernel<128, 4|2, gpu_kernel_impl_nocast<BinaryFunctor<T,T,T,MulFunctor<float>>>>`. It is used
  whenever one side broadcasts, for example `[1,1,1,2048] * [1,1,4,1]` (80 calls a step) and `[1,1,4,2048] * [1,1,4,1]` f32 (84 calls).

Neither is vectorised, and both index through PyTorch's `OffsetCalculator`. Per 8192 elements (`VGPU_COUNTERS_FILE`,
`qwen4-ops-data/ops-bench-counters.jsonl`):

| kernel | warp instructions | ops_bench median, 16 threads | at 1 thread |
|---|---|---|---|
| casting copy bf16 → f32 (16 blocks) | 13,760 | 297 us | 199 us |
| broadcast mul bf16 (16 blocks) | 14,272 | 306 us | 229 us |
| for scale: vectorised copy f32 → bf16 (8 blocks) | 736 | 37 us | |
| for scale: vectorised same-shape mul bf16 | 928 | 24 us | 24 us |

All of these instructions run in the SASS tier (`VGPU_TIER_STATS`: 100%, `qwen4-ops-data/ops-bench-tier-to_f32.txt`). So the cost is the
simulated work itself, about 14 ns per warp instruction.

With 16 threads it is slower than with 1: 297 us against 199 us, and 4 threads give 270 us. A launch of 16 small blocks cannot repay the
wake-up of the pool's workers. The p10 is 182 us, close to the one-thread time, which is consistent with the workers sometimes being awake
and sometimes not.

A rig-only experiment with a longer pool spin brought one case to 124 us but did not hold up across cases, so it was dropped and not
committed. With JIT off the times are the same (`ob-nojit`).

**What round 23 does.** These two kernels become host paths in 0033's recognise-and-verify style. Both are new kinds in `turbo_copy`.

**CastCopy:**
- Recognised by its exact mangled name.
- Arguments: element count, the two data pointers, and the loader's and storer's dtypes and element sizes.
- In bf16, f16 or f32; out f32 or bf16. Grid `(N + 511) / 512` by 128.
- The host does what `static_cast` does on the device:
  - widening is exact;
  - f32 → bf16 rounds to nearest even.

**BinaryMul:**
- Recognised by the mangled name of the bf16 and f32 instances.
- Reads the lambda's `OffsetCalculator<3>` (output contiguous) and the three data pointers at byte 608.
- Computes `float(a) * float(b)` in f32 and rounds to the output type.
- Runs with the host's MXCSR set to round to nearest with no flush-to-zero (`HostFpScope`). That matches the device's `FMUL` (no `.ftz`)
  and its bf16 conversion.

**Both declines and checks:**
- Both decline overlapping input and output, a launch shape other than PyTorch's, and any NaN in the result (the device's NaN payload is
  not modelled), and leave those launches to the simulator.
- The first launches of each (kernel, shape) are run in both the host and the simulator and compared, as 0033 does:
  `VGPU_TURBO_COPY_VERIFY=<n>|all`.

Each op alone (`ops_bench.py`, median of 200, turbo, 16 threads; the same sha256 of the result before and after):

| op (decode shape) | before | after |
|---|---|---|
| `to(f32)` [1,1,8192] bf16 | 297 us | 24 us |
| `to(f32)` [8192] bf16 | 313 us | 24 us |
| mul [1,1,4,1] * [1,1,1,2048] bf16 | 306 us | 24 us |
| mul [1,1,4,2048] * [1,1,4,1] f32 | 291 us | 21 us |
| mul [8,2048] * [8,1] bf16 | 310 us | 42 us |
| mul [1,1] * [1,2048] bf16 | 54 us | 12 us |
| mul [1,16,1,64] * [1,1,1,64] bf16 | 27 us | 10 us |

In the model, the trace's self time per step (`qwen4-ops-data/byop-before.txt`, `byop-after.txt`; one 2-step traced run each, before =
`4598a7f6` plus the load fix):

| op | before ms/step | after ms/step |
|---|---|---|
| aten::mul | 120.1 | 27.1 |
| aten::copy_ | 89.2 | 30.6 |
| all top-level op time | 864 | 688 |

### What was not cut, and why

**aten::mm (155 ms a step, unchanged).** These are GEMVs (M = 1), already on 0021/0024's host GEMV. In the model each costs about what a
cold-cache call costs alone (`ob-mmc`):
- [1,2048] × [2048,8192] is 640 us in the model and 614 us cold (32 MB of weights, 52 GB/s). That is about the host's memory bandwidth.
- The smaller ones, such as [1,256] × [256,8192] at 307 us for 4 MB, are below bandwidth. They carry the pool's per-launch fixed cost.

A longer GEMV pool spin (`VGPU_TURBO_POOL_SPIN_US=200`) gave 0.742 against 0.752 s/step in one traced run each, which is noise. It was not
adopted. The remaining gain here is small M-1 launches on fewer threads, which this round did not measure.

**fla linear attention (`FusedRecurrentFunction`, 64 ms a step).** These are Triton kernels in the PTX interpreter. Host code for them is
the hybrid translator's job (round 23 part D, `turbo/docs/ptx-hybrid.md`), not this part's.

**aten::cat in generate() and the FP8 batched kernel** belong to the 0047 agent and were not touched. The q4prof decode's own
`aten::cat` (34 ms a step) also runs through 0033's `CatVector`. This round's run-based plan serves it too, but it was not tuned for it.

### What remains, ranked (after, `qwen4-ops-data/ops-after.txt`, 0.688 s/step of op time)

1. **0046's FP8 grouped host kernel, 119 ms (17%).**
   - [8,2048] × [256,1024,2048] takes 1.82 ms a call, for the 8 routed experts' 8 × 1024 × 2048 FP8 weights (16.8 MB).
   - That is about 9 GB/s, against 50-60 GB/s of host bandwidth.
   - The 0046/0047 owners should look at it first.
2. **aten::mm GEMVs, 155 ms (23%).** See above. The big ones are near bandwidth.
3. **FusedRecurrent, 64 ms (9%).** PTX interpreter; part D.
4. Smaller items, each 10-20 ms:
   - topk [1,256] k=8: 20 ms, 472 us a call;
   - LayerNormGated: 16 ms;
   - silu_forward: 18 ms;
   - sigmoid: 15 ms;
   - mean: 19 ms;
   - causal_conv1d_update: 11 ms.

   These are Triton or non-vectorised PyTorch kernels of the same "few blocks, many instructions" shape as the two cut here.

## Proof

- **Turbo, every launch checked.** The proof run `proof23-all` uses the after build with `VGPU_TURBO_COPY_VERIFY=all`, which runs every
  launch of every turbo_copy kind in the simulator too and compares the bytes (`qwen4-ops-data/proof-verify-all.txt`). It covered load, warm
  generation, prefill and 4 decode steps. The launches verified:

  | kind | launches |
  |---|---|
  | mul | 1488 + 2136 |
  | castcopy | 2848 |
  | copy | 1 + 778 |
  | index | 360 |
  | cat | 886, including the load's large ones |

  - No launch differed.
  - The plan declined 7 casting copies and 52 plain copies; those stayed in the simulator.
  - The run printed the same ids and logits hashes as the 15 A/B runs.
- **Turbo, the A/B.** The before and after builds give the same ids and the same logits hashes in all 15 runs (`qwen4-ops-data/ab-table.txt`).
- **Simple mode.** The new code runs only under `cpu_turbo_enabled()`, because 0033's hook in `Device::launch` is behind it. One run each
  of the before and after builds with `VGPU_ENTERPRISE_MODE=simple` and 2 steps gave:
  - the same ids `[760, 12515, 7701, 6105]`;
  - the same logits hashes (prefill `f751d2ed3f063172`, last `88732d2c8de57300`).
- **Unit test.** `test_turbo_copy` passed 9/9 on the rig: plain, with `VGPU_ENTERPRISE_MODE=simple` and with `VGPU_ENTERPRISE_MODE=turbo`.
  - Cat by runs: 1-D and 2-D, against a reference.
  - Broadcast multiply: 800 random broadcasts in bf16 and f32 with subnormals, overflow, ties and signed zeros, against a double-product
    reference.
  - Casting copy: five dtype pairs.
  - Declines: NaN, in-place, a wrong grid, half output, double.
- **ops_bench.** Every op's result hash is the same before and after (`qwen4-ops-data/ops-bench.txt`). A `VERIFY=all` run of it compared
  371 launches, with 0 differences.

## Measurements

Setup:
- Script: `scripts/r23/ab.sh` and `table.py`. Raw data: `qwen4-ops-data/ab-results.jsonl`.
- Before is `4598a7f6` at `~/q4/base`; after is this branch at `~/q4/after`. Both were built with `VGPU_LTO=OFF`.
- 5 rounds with the order rotated: A A' B, then B A' A, then A' A B, and so on.
- One process per run, each with load, a 2-token warm generation, a 34-token prefill, 1 untimed step and 4 timed steps.
- Decode is each run's median step. The table gives the median over rounds and the range.

Per-run steps, from `ab-results.jsonl`:
- **After:** every step was 0.68-0.80 s.
- **Before:** every step was 0.86-1.00 s.
- **Round 5:** both before runs, which ran after the after run, were slower (0.94-0.99 s and 5.7 s prefill). That is visible as the top of
  the before ranges.

| run | load_s | warm_s | prefill_s | decode s/token |
|---|---|---|---|---|
| before A (median of 5) | 137.2 | 45.4 | 5.05 | 0.896 |
| before A' (median of 5) | 137.4 | 44.5 | 5.09 | 0.933 |
| after (median of 5) | 91.3 | 44.2 | 4.72 | 0.702 |
| simple, before (1 run, 2 steps) | 92.4 | 394.5 | 84.0 | 11.14 |
| simple, after (1 run, 2 steps) | 94.2 | 397.0 | 85.2 | 11.20 |

Simple mode is unchanged within run-to-run noise, as expected, since none of the new code runs there. The proof run (`VERIFY=all`) is
slower by design: 1.02-1.05 s a step and 125 s of load.

## Follow-up: the FP8 expert engine, same bits (0048, measured 2026-12-08 17:30-20:10 UTC)

The next cost in the ranked list was 0046's FP8 host engine, at about 9 GB/s. It is shared with 0047, so this follow-up merged
`origin/r22-fp8b` (0047, and the 0053 work in progress) into this branch first. That way both kernels are tested.

- **Before:** that merge, `ff9f7e9c`, with the old engine.
- **After:** the same merge with the new engine.
- **Raw data:** `qwen4-ops-data/fp8/`. The runner is `scripts/r23/fp8_ab.sh`; tables come from `table.py <file> fp8ab-` and `gen_table.py`.

### What was slow

perf over the q4prof decode put 12% of all samples in `item_avx512`, and half of those on the instruction after its `vpgatherdd`.

The old item gathered 4 bytes from each of 16 weight rows 2 KB apart for every 64 weights. Each gather waited on 16 cache misses, and
the 128 row streams defeated the prefetcher.

An opt-in timer in `test_turbo_fp8_grouped` split one decode launch into phases (`VGPU_FP8G_BENCH`, plus a phase-timed copy of the engine
that is not committed). The setup was one row broadcast to 8 experts, gate/up with N 1024 and K 2048, and 16 threads. It showed:
- the items: 3 ms of work at 1 thread;
- a serial quantisation of the same row 8 times;
- the interpreter's `run_parallel` costing up to a few hundred microseconds to wake its workers. That is why quantisation on the workers
  was a loss for decode.

### What changed (`ptx_host_kernels_fp8.inc`)

**`item_avx512`:**
- Each group's 16 weight rows are read as 32 contiguous bytes per step, with a software prefetch 512 bytes ahead.
- The bytes are transposed in registers with four rounds of unpack. `layout_ok()` checks the transpose's layout once at run time and falls
  back to `item_scalar` if it is not as documented.
- Bytes are widened through f16: the E4M3 byte as an f16 is exactly w / 256, subnormals included, and `vcvtph2ps` converts it.
- The broadcast factor is q × 256.

w × q and (w / 256) × (q × 256) are the same exact product, so every fused step rounds the same number. The kChain order, the
per-block scale FMA and the function's signature are unchanged.

**`quantise_rows` (new, used by 0046 and 0047):**
- Rows with the same bf16 values are quantised once. Decode's 8 routed rows are one token's row, read through `stride_am` 0 in q4prof
  and as 8 copies in generate().
- The (row, K block) pieces go to the workers only when there are at least 64 per thread, which happens in prefill.

0047's file changes in one place: its quantisation loop now calls `ptxf8::quantise_rows`, and `rq` maps through `qrow`.

### Kernel alone

`test_turbo_fp8_grouped` with `VGPU_FP8G_BENCH=40` and 16 threads, 5 alternating rounds, median over rounds with the range
(`qwen4-ops-data/fp8/kernel-bench.txt`). "Cold" flushes 512 MB between launches.

| launch | before | after |
|---|---|---|
| gate/up N 1024, K 2048, warm | 1433 us (1400-1578) | **602 us** (506-650) |
| gate/up, cold | 1728 us (1641-1762) | **895 us** (887-899) |
| down N 2048, K 512, warm | 687 us (571-830) | **350 us** (315-531) |
| down, cold | 847 us (831-1072) | **598 us** (590-770) |

Cold gate/up reads 16.8 MB in 0.9 ms, about 19 GB/s. It is still below the host's bandwidth: the remaining cost is the transpose and
widening, at about 42 us per 128-column item on one thread.

### Model, 5 alternating rounds with the A/A control

**q4prof, turbo** (`qwen4-ops-data/fp8/q4prof-table.txt`):

| | before A | before A' | after |
|---|---|---|---|
| decode, s/token | 0.770 (0.760-0.813) | 0.781 (0.773-0.820) | **0.744** (0.722-0.769) |
| prefill, s | 5.52 (5.50-5.55) | 5.53 (5.47-5.55) | **4.51** (4.46-4.52) |
| load, s | 96.1 | 96.3 | 96.1 |

**generate(), turbo** (`scripts/r16/qwen_ab.py` and `qwen_run.py` as in `turbo/docs/qwen4-fp8b.md`: 8 new tokens, 2 warm;
`qwen4-ops-data/fp8/gen-table.txt`):

| | before A | before A' | after |
|---|---|---|---|
| decode, s/token | 1.119 (1.062-1.176) | 1.087 (1.078-1.188) | **1.045** (1.035-1.128) |
| prefill, s | 6.42 (6.36-6.92) | 6.42 (6.41-6.47) | **5.39** (5.37-5.43) |

- **Prefill** is 18% faster in q4prof and 16% faster in generate().
- **Decode** is 3-5% faster in q4prof and 4-7% faster in generate(), against an A/A gap of 1.4% and 2.9%.
- **Why decode gains less than the kernel times suggest:** the decode launches read cold expert weights from 40 layers.
- **All 30 turbo runs:** same ids. The 15 q4prof runs give the same logits hashes, and the 15 generate() runs the same score hashes
  (`23736ddac977ad8a` / `6ba3cddbe9b8a1b4`).

**Rig drift.** The rig was slower in the evening than in the afternoon. Part A's own after tree, run again at 20:00 UTC, gave 0.789-0.798
s/token and a 5.4-5.5 s prefill, against 0.702 and 4.72 at 16:00 (`qwen4-ops-data/fp8/drift-check.jsonl`). Compare numbers within one A/B,
not across the two. The same check ran the after build with `VGPU_TURBO_CAT=0`, at 0.746 against 0.731 s/token (one run each), so 0053's
cat path is not what slowed it.

### Proof

- **Every launch checked**, with `VGPU_TURBO_FP8_GROUPED_CHECK=all` and `VGPU_TURBO_FP8_BATCHED_CHECK=all` on the after build
  (`qwen4-ops-data/fp8/proof.txt`):

  | run | grouped launches | batched launches | differences |
  |---|---|---|---|
  | q4prof, 4 steps | 752 | 272 (its warm-up generate()) | 0 |
  | generate(), 8 tokens | 352 | 832 | 0 |

  Both runs gave the same ids and hashes as the A/B.
- **Unit tests** on the rig, all 9/9, in simple, turbo, and turbo with the scalar path:
  - `test_turbo_fp8_grouped`: 41 cases, 41 taken in turbo. It adds three cases this round: rows that are copies at their own addresses;
    K 2048 with the order test (an exact dot of zero, so any other summation order shows); and copies that fill more than one tile.
  - `test_turbo_fp8_batched` (0047's, unchanged): 32 cases, 32 taken, including its order probe and wrong-order rejections.
  - `test_turbo_copy`: 9/9.
- **Simple mode:** one run each of before and after.
  - q4prof, 2 steps: the same ids and logits hashes (`f751d2ed3f063172` / `88732d2c8de57300`).
  - generate(), 4 tokens: the same ids and score hashes (`d21dde11eb6abb9b` / `a1e6be015e130b1e`).
  - None of this code runs in simple mode.

### Untested in the follow-up

- **Hosts without AVX-512 BW or VL:** these use `item_scalar`, which is only run by the `_on_scalar` tests.
- **The `layout_ok()` fallback:** the layout check passed on this host, so the fallback was never taken.
- **Parallel quantisation:** it runs only when there are at least 64 pieces per thread. The model's prefill has 34 tokens, which is under
  that, so this path was not run in the model. Only the unit test's longer cases reach it.
- **Generate()'s prefill:** its 16% gain was measured, but not split by kernel.

## Untested

- **Other dtypes and functors.**
  - CastCopy with a half output: it is declined, and the test checks the decline.
  - Double, complex and integer types.
  - Any other functor than `MulFunctor<float>` in `BinaryFunctor`.
  - All of these stay in the simulator, but no model run exercised the declines in real use.
- **Non-x86 hosts and other MXCSR states.** `HostFpScope` sets the x86 MXCSR. On another architecture the host arithmetic would rely on the
  default floating-point environment, and that was not run.
- **Trust after the first launches.** As with all of 0033, only the first launches of each (kernel, shape) are compared with the simulator by
  default. The proof run compared all of them, for this model only.
- **CI.** `test_turbo_copy` is already in turbo.yml's "CPU turbo tests" step and passed on the rig (9/9, plain and with
  `VGPU_ENTERPRISE_MODE=simple` or `turbo`). The workflow itself was not run on this branch.
- **Other models, and generate()'s decode.** Only Qwen4-35B-A3B-FP8 q4prof was measured. generate() runs the same casting copy and broadcast
  multiply, but it was not measured.
- **The 5 casting-copy launches the plan declined in the proof run.** They stayed in the simulator; the reason was not looked at.

## Files

All code is in 0033's layer files:
- `turbo/files/include/vgpu/runtime/turbo_copy.hpp`: the run-based cat plan, and the CastCopy and BinaryMul families.
- `turbo/files/tests/unit/test_turbo_copy.cpp`: the cat run plan; 800 random broadcast multiplies in bf16 and f32 against a reference with
  subnormals, overflow, ties and signed zeros; casting copies in five dtype pairs; and the declines.

No engine hunk and no turbo.yml change were needed: `test_turbo_copy` is already in the "CPU turbo tests" targets list and in `ctest -R`.

The follow-up (section "Follow-up: the FP8 expert engine") changes:
- 0046's `turbo/files/include/vgpu/exec/ptx_host_kernels_fp8.inc`;
- `turbo/files/tests/unit/test_turbo_fp8_grouped.cpp`;
- one block of 0047's `ptx_host_kernels_fp8b.inc`. Its quantisation now calls `ptxf8::quantise_rows`, so the 0048 engine change needs 0047
  at fold time. The branch has `origin/r22-fp8b` merged.

These files are shared with other patches:
- **0033** owns them.
- **0047** (r22-fp8b, `aten::cat` in generate()) goes through the same `CatVector` plan. A fold must merge the two branches' edits to
  `turbo_copy.hpp`.
- **`turbo/README.md`** gets one table row from this round.

Scripts:
- `scripts/q4prof/q4_prof.py` gains `--trace`, `--shapes`, `--perf-load`, `--perf-dwarf`, `--load-only`, and logits hashes in `RESULT`.
- `scripts/q4fp8/run1.sh` gains `QARGS`.
- `scripts/r23/` has `ops_bench.py`, `ob.sh`, `trace_ops.py`, `ab.sh` and `table.py`.
