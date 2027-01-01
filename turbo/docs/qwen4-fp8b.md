# Qwen4-35B-A3B-FP8 in turbo: generate()'s decode experts as host code (patch 0047)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Round 22. `turbo/docs/qwen4-fp8.md` (patch 0046) ran Triton's `w8a8_block_dynamic_fp8_matmul_grouped_kernel` as host code and made q4prof's decode
5.7x faster, but `generate()`'s decode did not move (3.24 s/token): it runs a different kernel, `w8a8_block_dynamic_fp8_matmul_batched_kernel`,
80 calls per token at 38 ms each, all in the PTX interpreter. Patch 0047 runs that kernel as host code in turbo, with the simulator's turbo
bits, reusing 0046's arithmetic.

Measured 2026-12-08 on branch `r22-fp8b` (on enterprise `main` at `4598a7f6`; "before" is plain `4598a7f6`, which has 0046, "after" is the
branch). Rig: AWS r7i.4xlarge (Xeon 8488C, 16 vCPU, 123 GiB, no GPU), us-west-2. Model `Qwen/Qwen4-35B-A3B-FP8` on the simulated
`nvidia/h100`, PyTorch 2.14.1+cu130, transformers fbdb715c, triton 3.8.0, the same environment as `turbo/docs/qwen4-fp8.md`. Raw data:
`qwen4-fp8b-data/`. Runners: `scripts/q4fp8b/queue.sh` (proof, `generate()` A/B) and `scripts/q4fp8b/queue53.sh` (the rest, run with patch 0053 in the
build too; 0053 took no launch in these runs, see `turbo/docs/qwen4-cat.md`).

**Result.** In turbo, `generate()`'s decode goes from 0.304 to 0.779 tokens/s (medians of 5 alternated rounds, about 2.6x; the A/A
control's two "before" medians differ by 2.4%). Prefill is unchanged, as expected: it runs the grouped kernel. Output is the same: the same ids
and the same last-step scores hash in every run. In the decode-only profile, the batched kernel goes from 28.3 ms to 1.48 ms a call, and
from 66% to 10% of decode. A `CHECK=all` run compared every batched launch of a `generate()` with the simulator: 832 launches, all
the same bytes, over all twelve builds. q4prof's decode does not change, because it does not run this kernel (next section).

## Why generate() and q4prof run different kernels

transformers switches the experts' implementation for the decode loop of `generate()`, and only there:

- `generation/utils.py`, `GenerationMixin._optimize_model_for_decode` (line 2527 at fbdb715c): on any device but the CPU (and MPS with
  torch 2.15 or later), every experts implementation set to `"grouped_mm"` becomes `"batched_mm"` while the context is open, and is set back
  after. Its comment: "'batched_mm' can trade off a bit of memory (by duplicating selected experts weights) for much better speed during
  decoding, especially for smaller inputs".
- `_sample` opens that context around its decode loop (line 3260). The prompt's forward pass (prefill) runs before the loop, so it keeps
  `grouped_mm`; every later step runs under `batched_mm`. (Assisted decoding does the same per step, line 4130.)
- `integrations/finegrained_fp8.py` maps the two names to the FP8 experts' forwards (line 892): `"grouped_mm"` to
  `fp8_grouped_mm_experts_forward` (tokens sorted by expert, the Hub kernel's `matmul_grouped`, i.e. `w8a8_block_dynamic_fp8_matmul_grouped_kernel`),
  `"batched_mm"` to `fp8_batched_mm_experts_forward` (each token repeated `top_k` times, `expert_ids = top_k_index.reshape(-1)`, the Hub kernel's
  `matmul_batched`, i.e. `w8a8_block_dynamic_fp8_matmul_batched_kernel`), once for gate/up and once for down: 2 per MoE layer, 80 per token.
- `scripts/q4prof/q4_prof.py` times `model(input_ids=..., past_key_values=..., use_cache=True)` directly. That never enters
  `_optimize_model_for_decode`, so its decode steps keep the model's `grouped_mm` and run the grouped kernel. (Its warm-up does call
  `generate()`, so q4prof also runs the batched kernel, during the warm-up only.)

It is not the `use_kernels` switch: q4prof runs with Hub kernels on and `generate()` (as `turbo/docs/real-models.md` measures it) with them off, but
that switch only chooses the linear-attention, causal-convolution and gated-norm code; the FP8 linear and expert layers load
`kernels-community/finegrained-fp8` either way (`integrations/hub_kernels.py`, version 4). Measured, not only read: the trace of the
`generate()` runs shows the grouped kernel only in the prefill and the autotuner (the proof run: 340 grouped launches, all of them prefill
shapes), the batched kernel in every decode step (S = 8 = 1 token x top-8), and the profile run with `TRANSFORMERS_VERBOSITY=info` prints
transformers' own message for the switch (section "Profiles").

## The kernel

`build/torch-cuda/batched.py` of the snapshot the `kernels` package loads for version 4 (`d46ff509`), Triton 3.8.0 for sm_90 (TTGIR and
PTX read from the run's Triton cache):

- Grid S x N / 128, one program per routed row b and 128 columns. The program loads `e = ExpertIds[b]` (int64) and returns at once if
  `e >= num_experts` (the expert-parallel sentinel: C's row is left as it was).
- `BLOCK_SIZE_M` is `DECODE_BLOCK_SIZE_M = 1`: the dot is 1 x 128 by 128 x 128, which Triton pads to the 16 rows of `mma.m16n8k16`
  (`#ttg.nvidia_mma` version 2, the f16 form after `cvt.rn.f16x2.e4m3x2`, as in 0046's kernel). Row 0 is the row.
- Per K block of 128 it does 0046's steps for one row: amax by `max.f32` (shuffles, then across warps through shared memory),
  `a_s = div.full(amax, 448)`, `q = cvt.rn.satfinite.e4m3x2(div.full(a, max(a_s, 1e-12)))`, eight mma per column chained from +0,
  then `acc = fma.rn.f32(mul.f32(a_s, dot), b_s, acc)` (the PTX has 16 `mul.f32` and 16 `fma.rn.f32` per thread, as 0046's), and stores
  `cvt.rn.bf16.f32(acc)`.
- The run specialises the strides that are 1 (`stride_ak`, `stride_bk`, `stride_cn`, `stride_bs_k`, `stride_eid`) away: 17 parameters.
  `Bs` is float32 (the checkpoint's `weight_scale_inv`), so the kernel's `decode_ue8m0_scale` is the identity.
- The autotuner (`key = N, K, S`) tries num_warps 2, 4, 8, 16 by num_stages 2, 3, 4. The run's two shapes (gate/up N 1024, K 2048; down
  N 2048, K 512) make 24 cache entries that are 12 distinct PTX files: twelve builds, whose canonical prints are in
  `ptx_host_kernels_fp8b_prints.inc`.

## What the patch does

`turbo/patches/0047-fp8-batched.patch` adds three lines to `src/exec/interpreter.cpp` next to 0046's (one include,
`ptxf8b::try_launch` in `launch_grid`, `ptxf8b::verify_pending` in `launch`) and two CTest twins. The code is
`turbo/files/include/vgpu/exec/ptx_host_kernels_fp8b.inc` (header comment: the kernel, the argument, the rules).

- **Reuse.** The arithmetic is 0046's, called, not copied: `ptxf8::Engine` (the interpreter's `div.full` and `max` through 0046's friend
  struct), `ptxf8::kChain`, and `ptxf8::item_avx512` / `item_scalar` (a work item's 128 columns: the chain, the scale FMA). 0047 adds the
  launch's reading (the 17 parameters, `ExpertIds`, the sentinel), the rules, the check and its switches. No friend line of its own.
- **Recognition.** The kernel's name plus 0039's canonical print; the twelve builds above. Any other build is left to the simulator.
- **Work.** Rows are sorted by expert, and runs of up to 16 rows of one expert share an item, as 0046's tiles do (decode has 8 rows on 8
  distinct experts, so 1 row per item there). Items (rows of one expert, 128 columns) go to the interpreter's workers (`run_parallel`, up to
  `VGPU_THREADS`), weights read in place through `view_run`.
- **Same bits as the simulator in turbo (`VGPU_TC_EXACT=0`).** 0046's argument holds unchanged, and the one thing not read off the
  interpreter, the order of a block's 128 products, was measured again for this kernel (next section).
- **Check, then trust.** The first launch of each key (build print, S, N, K, grid) runs both ways and the simulator's bytes must equal
  the host's; one difference turns the path off for that build. `VGPU_TURBO_FP8_BATCHED_CHECK=<n>|all` sets how many launches per key.
- **Left to the simulator:** simple mode; a `VGPU_TC_EXACT` the user set; a diagnostic (0040's list); another build or another
  specialisation (not 17 parameters); a negative expert id (the kernel would read before B); a NaN or infinite activation, an E4M3 NaN weight,
  a non-finite block scale or a NaN result; rows of C that overlap (`stride_cm` under 128 x the grid's columns); a 32-bit index that would
  wrap; a stored row of C that overlaps any byte the launch reads; memory that `load_run` cannot serve.
- **The overlap test, after 0046's lesson.** 0046's first version took one hull over two tensors and refused most launches. Here nothing is
  a hull: every stored row of C (sorted, disjoint) is tested against each read range itself, each activation row, each used expert's weight
  span and scale span, and `ExpertIds`. A test case allocates C between `ExpertIds` and `Bs`.
- **Switches.** `VGPU_TURBO_FP8_BATCHED=0` off; `_CHECK=<n>|all`; `_TRACE=1` (a tally at exit and each check), `=2` (also each refused
  launch with its check's source line); `_DUMP=<dir>` (host and simulator bytes of the first 8 checked launches); `_SCALAR=1` (the scalar
  path on an AVX-512 host).

## The summation order: measured, not assumed

0046's first version assumed an order, and its first `CHECK=all` model run caught one value in 557,056 one bf16 ulp off. So nothing was
assumed here:

- **The probe.** `test_turbo_fp8_batched`'s `order_probe` is 0046's probe on this kernel (row r's pair of +-448^2 products at k = 2r, 2r + 1,
  small powers of two elsewhere; each output's bits list the k summed after the pair). In the interpreter (turbo, path off) it gives a
  consistent chain, the same as 0046's kChain: per 32 of k, `0 1 4 5 .. 28 29` then `2 3 6 7 .. 30 31`. The test requires the measured chain to
  equal the host code's, and the host path to give the probe's bytes.
- **On each build.** With `VGPU_FP8B_PTX/_WARPS/_SHARED` the whole test, the probe included, passes on each of the twelve builds from the
  model run's Triton cache, AVX-512 and scalar; the probe gives the same chain on all twelve (`qwen4-fp8b-data/unit-tests-12-builds.txt`).
- **Order cases that fail on a wrong order.** Each test shape has a cancel case (the second 64 of each block are the first 64 with the
  weights negated, so the exact dot is zero and C is the residue of the f32 roundings). `order_cases_reject_wrong_orders` computes those 15
  cases in the test itself, in kChain's order and in five wrong ones, and requires the interpreter's bytes to be kChain's and different
  from every wrong order's. Each wrong order is rejected by all 15 cases:
  - k 0..127 in turn;
  - each pair swapped (k ^ 1; the probe cannot see this one, these cases can);
  - the two mma of each 32 swapped;
  - each mma's 16 reversed;
  - 0046's first guess (one mma per 16 contiguous k, kWidth-4 slots).

  In simple mode the order tests are skipped: simple mode's mma is the device's tensor-core model, which this does not measure.

## Proof

- **Unit test** (`tests/unit/test_turbo_fp8_batched.cpp`, `qwen4-fp8b-data/unit-tests.txt`): 9/9 in simple, turbo and turbo scalar. All
  32 shape cases are taken by the host path and give the interpreter's bytes; NaN inputs, another build and a diagnostic stay in the
  simulator; a deliberately wrong host result (`_TEST_FLIP`) is caught by the check and turns the path off. Over the twelve builds:
  `unit-tests-12-builds.txt`. 0046's grouped test still passes 8/8 in the three modes.
- **The model, every launch checked** (`qwen4-fp8b-data/proof-check-all.log`): `generate()` (8 tokens after a 2-token warm-up) on the
  branch with `VGPU_TURBO_FP8_BATCHED_CHECK=all`, so every batched launch runs in the simulator and on the host and the bytes are compared:
  **832 checked the same, 0 different, 0 refused**, over all twelve builds and both shapes (S 8, N 1024, K 2048, grid 8 x 8; S 8, N 2048,
  K 512, grid 8 x 16). The first 8 dumped launches (`proof-dumps.txt`) have byte-identical host and simulator outputs. The text is the same
  ("The sky appears blue because molecules in Earth"), as are `ids_sha` 01d6575edd1e50e8 and `last_scores_sha` 6ba3cddbe9b8a1b4, round
  21's values. A second `CHECK=all` run the next day, on the build with 0053 too, gave 838 checked the same, 0 different
  (`qwen4-cat-data/proof-verify-all.txt`; the count differs from run to run by the autotuner's repeats).
- An earlier proof attempt failed during weight loading, before any batched launch (simulated-device out-of-memory warnings, then an
  NVML undefined-symbol assert). The rerun passed. It was not investigated: `proof-earlier-attempt.txt`.

## Measurements

Turbo, `VGPU_THREADS=16`, every run pinned to vCPUs 0-15 (the whole rig), nothing else running. Medians of 5 rounds, the order rotating
each round (`scripts/r16/qwen_ab.py`), with the range in brackets.

**`generate()`** (`turbo/docs/real-models.md`'s method: 34 prompt tokens, a 2-token warm-up, then 8 tokens; Hub kernels off;
`qwen4-fp8b-data/gen-ab-0047.jsonl`):

| | decode tok/s | prefill s | wall s |
| --- | ---: | ---: | ---: |
| before (4598a7f6), A | 0.3044 [0.2994-0.3071] | 6.009 [5.930-6.418] | 212.9 |
| before (4598a7f6), B (A/A control) | 0.2971 [0.2919-0.3091] | 6.009 [5.903-6.055] | 214.0 |
| after (0047) | **0.7792** [0.7433-0.8033] | 6.010 [5.979-6.072] | 191.5 |

- Decode is 2.56x faster than before-A and 2.62x faster than before-B; the ranges do not overlap. That is about 3.3 s to 1.28 s a token.
- All 15 runs gave the same ids and scores hashes, rc 0.
- The four-configuration A/B of the next day (`qwen4-cat-data/gen-ab-4cfg.jsonl`, `turbo/docs/qwen4-cat.md`) repeats it: before 0.2811 and
  0.2903, 0047 0.7536 [0.6333-0.7613].

**q4prof** (`scripts/q4fp8/ab.sh`, Hub kernels on, 4 decode steps; "after" is the branch with 0047 and 0053;
`qwen4-fp8b-data/q4prof-ab.jsonl`):

| | decode tok/s | prefill s | warm-up s |
| --- | ---: | ---: | ---: |
| before, A | 1.052 [0.977-1.105] | 5.42 | 47.1 [45.1-113.5] |
| before, B | 1.070 [1.008-1.177] | 5.44 | 47.0 [43.9-48.9] |
| after | 1.112 [0.978-1.149] | 5.40 | 40.1 [36.7-41.0] |

- q4prof's decode runs the grouped kernel, so the change is within the A/A ranges: no change is claimed.
- Its warm-up is a `generate()`, so it runs the batched kernel: 47 s to 40 s.
- The same tokens in every run.

**Simple mode** (one run each, 4 tokens, no warm-up; the patch does nothing in simple mode): before 0.0467 tok/s, after 0.0469, with
the same ids and scores hashes (`qwen4-cat-data/single-runs.jsonl`).

## Profiles

`scripts/q4fp8b/gen_prof_decode.py`: torch.profiler over `generate()`'s decode only. The profiler starts when the first new token
arrives, so load, warm-up and prefill are outside the window. 7 decode steps, synchronous launches (`VGPU_ASYNC_LAUNCH=0`, so an op's CPU
time holds its kernels' simulation), turbo. The CUDA activities came back empty (the simulator's CUPTI gave no kernel records), so the
split is by op. Files: `decode-prof-before.ops.txt`, `decode-prof-0047.ops.txt`.

| op | before: share | before: per call | after: share | after: per call | calls (7 steps) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `w8a8_block_dynamic_fp8_matmul_batched` | **66.0%** | 28.3 ms | **9.8%** | 1.48 ms | 560 |
| `aten::mul` | 10.0% | 0.29 ms | 27.0% | 0.28 ms | 8211 |
| `aten::mm` | 4.7% | 0.25 ms | 12.8% | 0.24 ms | 4515 |
| `aten::copy_` | 3.6% | 0.11 ms | 10.1% | 0.11 ms | 7958 |
| `aten::sum` | 2.7% | 0.43 ms | 7.2% | 0.41 ms | 1477 |
| `aten::any` | 2.3% | 19.7 ms | 6.4% | 19.3 ms | 28 |
| `aten::cat` | 1.4% | 0.30 ms | 3.7% | 0.28 ms | 1127 |
| window (7 steps) | 25.54 s | 3.50-3.56 s/step | 9.86 s | 1.26-1.30 s/step | |

- With `TRANSFORMERS_VERBOSITY=info`, the run prints transformers' own message for the switch: "We will be switching to 'batched_mm'
  for the decoding stage..." (`transformers-switch-message.txt`).
- After the change, decode has no dominant kernel. The next costs are PyTorch's small ops: `aten::mul`, `aten::mm` and `aten::copy_`
  (round 23's qwenops branch works on those), then `aten::sum` and `aten::any` (4 calls a token at 19 ms each).
- `aten::cat` is 3.7% of decode: see `turbo/docs/qwen4-cat.md`.

## Untested

- **Hosts without AVX-512.** There is no AVX2 code. The scalar path was tested only by forcing it (`_SCALAR=1`) on this AVX-512 host.
- **Other GPU profiles and builds.** Only `nvidia/h100` (sm_90) and Triton 3.8.0's twelve builds. Other targets, Triton versions,
  `BLOCK_SIZE_M` or specialisations stay in the simulator.
- **Trust after the check.** With the default `CHECK=1`, only the first launch per key is compared. Two `CHECK=all` runs covered every
  launch of one `generate()` each; the A/B runs relied on `CHECK=1` and gave the same hashes as before.
- **The refusal paths on a model.** Sentinel ids, negative ids, overlapping C rows, 32-bit wraps and `load_run` refusals have unit-test
  cases or code, but no model run produced them (0 refused in both proofs).
- **Expert parallelism.** The sentinel path (`e >= num_experts`) is unit-tested only; the model run has no sentinel rows.
- **CI.** The `turbo.yml` wiring has not run in CI this round. The parent's draft PR will run it.
- **The weight-load failure** of the first proof attempt (above) was not investigated.
- **Simple mode** was one run each, not alternated.
