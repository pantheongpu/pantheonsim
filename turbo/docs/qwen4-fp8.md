# Qwen4-35B-A3B-FP8 in turbo: the routed experts as host code (patch 0046)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Round 21. `turbo/docs/qwen4-profile.md` found one kernel taking 86% of turbo decode: the Triton kernel
`w8a8_block_dynamic_fp8_matmul_grouped_kernel` (Hub `kernels-community/finegrained-fp8`, the model's routed experts), run instruction by
instruction in the PTX interpreter. Patch 0046 runs that kernel as host code in turbo, with the simulator's turbo bits.

Measured 2026-12-08 on branch `r21-fp8` (on `fix-0031-memo` at `560d30a8`; "before" is plain `560d30a8`, "after" is the branch).
Rig: AWS r7i.4xlarge (Xeon 8488C, 16 vCPU, 123 GiB, no GPU), us-west-2. Model `Qwen/Qwen4-35B-A3B-FP8` on the simulated `nvidia/h100`,
PyTorch 2.14.1+cu130, transformers fbdb715c, triton 3.8.0, the same environment as `turbo/docs/qwen4-profile.md`. Raw data: `qwen4-fp8-data/`.

## Headline

**q4prof decode, turbo, Hub kernels on:**
- 5.07 → **0.891 s/token**: 0.197 → **1.12 tok/s**, 5.7x.
- Prefill 32.8 → **5.03 s**, 6.5x.
- The 15 runs print the same 6 tokens before and after.

**`generate()` (measured as `turbo/docs/real-models.md`'s h100 control):**
- Prefill 33.8 → **5.87 s**, 5.8x.
- **Decode does not change**: 3.25 against 3.24 s/token, 0.308 tok/s.
- The reason is that `generate()`'s decode runs a different kernel, `w8a8_block_dynamic_fp8_matmul_batched`, which this patch does not
  cover. It is the next cost there (section "After the change: the next cost").

Simple mode keeps its bits. Every launch in the proof run gave the simulator's bytes.

## What the patch does

`turbo/patches/0046-fp8-grouped.patch` adds five lines to `src/exec/interpreter.cpp`, next to 0040's (a friend declaration, one include,
`ptxf8::try_launch` in `launch_grid`, `ptxf8::verify_pending` in `launch`), and two CTest twins. The code is
`turbo/files/include/vgpu/exec/ptx_host_kernels_fp8.inc`. Its header comment has the kernel, the argument and the rules.

- **Recognition.** The kernel's name plus 0039's canonical print (`ptxk::canonical_print`). The twelve builds the autotuner makes
  (num_warps 2, 4, 8, 16 by num_stages 2, 3, 4; Triton 3.8.0, sm_90, BLOCK_SIZE_M 16, NUM_EXPERTS_BIT_LENGTH 9) are in
  `ptx_host_kernels_fp8_prints.inc`. The run's divisibility specialisations compile to the same PTX per configuration. Any other build is
  left to the simulator.
- **Same bits as the simulator in turbo (`VGPU_TC_EXACT=0`).** Per K block of 128, the host does what the kernel does:
  - amax with the interpreter's `max.f32`;
  - `a_s = div.full(amax, 448)` with the interpreter's own `div_unit32`, through a friend struct like 0039's;
  - `q = cvt.rn.satfinite.e4m3(div.full(a, max(a_s, 1e-12)))` with the interpreter's `double_to_fp8`;
  - the dot product as turbo's `mma.sync` f16 sums it: a sequential f32 fma from +0, every E4M3 x E4M3 product exact in f32;
  - `acc = fma(dot * a_s, b_s, acc)`;
  - a bf16 store.

  The one thing that is not read off the interpreter is the order of the 128 products. It comes from the kernel's register layout, and
  it was measured (next section).
- **Check, then trust.** The first launch of each key (build print, S, N, K, grid) runs both ways: the host computes, then the
  simulator runs, and its bytes must equal the host's. One difference turns the path off for that build for the rest of the process.
  `VGPU_TURBO_FP8_GROUPED_CHECK=<n>|all` sets how many launches per key are checked.
- **Left to the simulator:**
  - simple mode;
  - a `VGPU_TC_EXACT` the user set;
  - a diagnostic (0040's list);
  - another build;
  - a NaN or infinite activation, an E4M3 NaN weight, a non-finite block scale or a NaN result;
  - a row two programs would store;
  - a 32-bit index that would wrap;
  - an output that overlaps an input;
  - memory that `load_run` cannot serve.
- **Threads.** Work items are (tile, 128 columns), spread over the interpreter's own workers (`run_parallel`, up to `VGPU_THREADS`).
  The brief asked for 0024's pool, but `turbo_gemv_mt.hpp` pulls in `turbo_gemv.hpp`, whose `rows_bf16_dp` is not `inline`; a second
  include in `interpreter.cpp` is a duplicate symbol at link time.
- **Vector code.** AVX-512 (16 columns to a vector, weights gathered as words of 4 consecutive k), and a scalar path for other hosts
  (`VGPU_TURBO_FP8_GROUPED_SCALAR=1` forces it). There is no AVX2 code: an AVX2-only host takes the scalar path.
- **Switches.**
  - `VGPU_TURBO_FP8_GROUPED=0` turns it off.
  - `_CHECK=<n>|all` sets how many launches per key are checked.
  - `_TRACE=1` prints a tally at exit and each check.
  - `_TRACE=2` also prints each refused launch with its check's source line.
  - `_DUMP=<dir>` writes the host's and the simulator's bytes for the first 8 checked launches.

## The summation order, and how the first proof run caught it

The first version assumed one `mma.m16n8k16` per 16 contiguous k, with Triton's kWidth-4 slot order inside it. The first
`CHECK=all` run on the model found 1 of 557,056 values one bf16 ulp off (`qwen4-fp8-data/proof-earlier-runs.txt`), and the path turned
itself off as designed. The unit test's random data had passed: E4M3 products have 8 significant bits, so most blocks sum exactly in
f32 and the order rarely shows.

Reading the PTX: per 32 of k, `ldmatrix.x4` gives each thread one word at k = 32p + 4t and one at 32p + 16 + 4t (t = lane % 4).
Bytes 0 and 1 of each word go to the first mma's B operand, bytes 2 and 3 to the second's. So the first mma sums
32p + {0 1 4 5 8 9 .. 28 29} and the second sums 32p + {2 3 6 7 .. 30 31}.

The test now **measures** the order instead of trusting the reading. `VGPU_FP8G_ORDER=1` runs an order probe in the interpreter:
- Row r has products +448², -448² at k = 2r, 2r+1.
- Its columns hold distinct small powers of two (2^-18 .. 2^-11) at the other k.
- A small product summed before the big pair is absorbed and then cancelled; one summed after both survives exactly.
- So each output's bits list the k that come after the pair.

The probe gives the chain above, consistent over all 64 pairs, and identically for all twelve builds (`qwen4-fp8-data/unit-tests.txt`).

Two more fixes came from the proof runs (`_TRACE=2`):
- **The overlap test.** It took one hull over Offsets and TileOffsets, two small tensors that PyTorch's allocator had placed on either
  side of C. That refused most launches. Each input tensor now has its own range, and a test case allocates C between the two.
- **`stride_am`.** Requiring `stride_am >= K` was stricter than the kernel needs. Rows are only read, so any `stride_am >= 0` is
  now accepted, and a broadcast row (stride 0) is tested. This model does not need it: the trace shows its decode launches have
  `stride_am = K`. My first guess at the decode refusals was the broadcast; the trace showed the overlap test instead.

## Proof

**1. The model, every launch checked**
(`qwen4-fp8-data/proof-check-all.log`; `scripts/q4fp8/run1.sh` with `VGPU_TURBO_FP8_GROUPED_CHECK=all _TRACE=2 _DUMP`, q4prof prompt,
2 timed steps)
- **592 launches** of the kernel ran both ways: 592 gave the same bytes, 0 were different and 0 were refused.
- The launches covered all twelve builds (the autotuner benchmarks each one) and both prefill shapes, S=272 with N=1024, K=2048
  (gate/up) and N=2048, K=512 (down).
- They also covered both decode shapes, S=8, 8192 and 16384 values. Tally line:
  `592 checked the same, 0 checked DIFFERENT; left to the simulator: 0 ... 0 turned off`.
- The first 8 checked launches were dumped. The host's and the simulator's 557,056 bytes have the same sha256
  (`qwen4-fp8-data/proof-dumps.txt`). These 8 are the autotuner's repeats of one prefill launch; the other 584 were compared in the
  process by the check itself.
- The generated ids, [760, 12515, 7701, 6105], are those of the "before" build.

**2. Turbo before and after: the same tokens**
- All 15 A/B runs (5 before-a, 5 before-b, 5 after) give ids [760, 12515, 7701, 6105, 1521, 33470],
  "The sky appears blue because molecules".
- In the `generate()` runs, all 6 (3 before, 3 after) give the same 8 tokens. They also have the same hash of the ids
  (01d6575edd1e50e8) and **the same hash of the last step's scores (6ba3cddbe9b8a1b4)**: the logits are bit-identical before and after.
- The before build has no hook to dump the kernel's output, so "same bytes of the kernel's outputs" is shown in the after build
  (host against simulator, item 1). The before build's kernel is that same simulator code.

**3. Simple mode keeps its bits**
- One run each, 2 steps (`qwen4-fp8-data/other-results.jsonl`). Before and after both print ids [760, 12515, 7701, 6105].
- The path does not run in simple mode at all: the unit test's simple registration counts 0 launches taken.

**4. Unit test `tests/unit/test_turbo_fp8_grouped.cpp`** (`qwen4-fp8-data/unit-tests.txt`)
- 8 tests and 38 cases, against the interpreter in the same process:
  - experts with 0, 1 and over 16 rows;
  - 1 and 4 K blocks; 1 to 3 column tiles; C rows wider than N;
  - zeros, signed zeros, subnormal and huge activations; every E4M3 byte; scales of several magnitudes;
  - decode's shape with a broadcast row; C allocated between Offsets and TileOffsets;
  - **an order-sensitive case per shape** (exact dot zero, so the result is pure rounding residue);
  - NaN activations and weights, a changed kernel and a diagnostic, which all stay in the interpreter;
  - `CHECK=all`;
  - a deliberately wrong host result (`_TEST_FLIP`), which the check catches and which turns the path off.
- On the rig it passes 8/8 in simple, turbo and turbo-scalar: 38 of 38 cases are taken by the host code in turbo, 0 in simple.
- With `VGPU_FP8G_PTX/_WARPS/_SHARED` the whole suite and the order probe pass on **each of the twelve builds** (from the model run's
  Triton cache), and the probe gives the same chain for all of them.
- CI: the test is in `turbo.yml`'s "CPU turbo tests" step (targets list and `ctest -R`), as `test_turbo_fp8_grouped`, `_on` and
  `_on_scalar`. That step was not run in CI this round; the rig run is the evidence.

**Where exact bits are impossible.** None found for this kernel in turbo. The cases kept in the simulator are kept to be safe, not
because the bits would differ:
- NaN or infinite inputs (the NaN payloads the mma path canonicalises were not modelled);
- a NaN result;
- any build other than the twelve.

## Measurements

### Turbo before and after (`scripts/q4fp8/ab.sh`, `table.py`; raw `qwen4-fp8-data/ab-results.jsonl`)

**Method**
- `scripts/q4prof/q4_prof.py` with `run.sh`'s environment (`VGPU_JIT=1 _LINK=1 _FUSE=1`, `VGPU_ASYNC_LAUNCH=0`), Hub kernels on,
  `VGPU_TC_EXACT=0`, 16 simulator threads, pinned with `taskset -c 0-15` (all 16 vCPUs of the rig, nothing else running).
- One process per run: load, an uncounted 2-token generation, the 34-token prefill, one uncounted decode step, 4 timed decode steps.
- 5 rounds. Each round runs before-a, after and before-b, with the order rotated each round. before-a and before-b are the same build
  (`560d30a8`), the **A/A control**.
- Per run, decode is the median of its 4 steps. The table shows the median over the 5 rounds, with the range.
- The after runs use the default `CHECK=1`: the first launch of each key also runs in the simulator.

| median of 5 (range) | before-a | before-b (A/A) | after (0046) | after vs before |
| --- | ---: | ---: | ---: | ---: |
| decode, s/token | 5.075 (4.956 to 5.152) | 5.072 (5.059 to 5.122) | **0.891** (0.860 to 0.927) | **5.70x** |
| **decode, tok/s** | 0.197 | 0.197 | **1.12** | |
| prefill, s (34 tokens) | 32.76 (32.46 to 33.23) | 32.85 (32.43 to 33.13) | **5.03** (4.95 to 5.14) | **6.5x** |
| warm (2-token generation incl. compile), s | 170.1 | 170.9 | 45.7 | 3.7x |
| ids | same in all | same in all | same in all | |

The A/A control agrees to 0.06% in decode and 0.3% in prefill, so the 5.7x is far outside the noise.

### Simple mode, for reference (one run each, 2 steps; `qwen4-fp8-data/other-results.jsonl`)

| | decode s/token | prefill s | ids |
| --- | --- | ---: | --- |
| simple, before | 10.522, 10.536 | 78.56 | [760, 12515, 7701, 6105] |
| simple, after | 10.392, 10.385 | 77.76 | [760, 12515, 7701, 6105] |

These are single runs, not alternated. The 1.3% between them is not attributed to anything, since the path does not run in simple mode.
**Turbo after is 11.8x simple in decode and 15.6x in prefill** (before: 2.1x and 2.4x).

### `generate()`, as `turbo/docs/real-models.md` measures it (raw `qwen4-fp8-data/gen.jsonl`)

**Method**
- `scripts/r16/qwen_ab.py` running `scripts/r16/qwen_run.py` on `--gpu nvidia/h100`, `--new 8 --warm 2 --use-kernels off`.
- That script's environment: asynchronous launches, `VGPU_JIT*`, `VGPU_TC_EXACT=0` in turbo, 16 threads by default, all under
  `taskset -c 0-15`.
- 3 alternating pairs, before-turbo (`560d30a8`) against after-turbo (0046).
- Prefill = 34 tokens / time to the first new token. Decode = the mean gap between the 8 new tokens.

| median of 3 (range) | before-turbo | after-turbo | after vs before |
| --- | ---: | ---: | ---: |
| prefill, s | 33.76 (33.64 to 35.02) | **5.87** (5.85 to 6.62) | **5.75x** |
| prefill, tok/s | 1.007 | **5.79** | |
| decode, s/token | 3.249 (3.238 to 3.512) | 3.240 (3.227 to 3.628) | 1.00x |
| **decode, tok/s** | 0.308 | **0.309** | |
| text, ids hash, last scores hash | "The sky appears blue because molecules in Earth", 01d6575edd1e50e8, 6ba3cddbe9b8a1b4 | same | |

The headline decode rate of this method does not move.

**Why decode doesn't move.** Profiling one after-turbo run with `scripts/q4fp8/gen_prof.py` (torch.profiler around `qwen_run.py`,
synchronous launches; `qwen4-fp8-data/genprof-fp8.ops.txt`):
- `generate()`'s decode steps run **`w8a8_block_dynamic_fp8_matmul_batched`**: 640 calls, which is 80 per token for the 8 decoded
  tokens, 38 ms each.
- The grouped kernel runs only in the two prefills: 160 calls, which is 2 × 80, and the trace counts 340 grouped launches taken
  including the autotuner's.
- So in `generate()`, 0046 speeds up prefill and not decode.
- The q4prof steps (`model(...)` one token at a time with the cache, Hub kernels on) use the grouped kernel in decode: 320 calls in 4
  steps, 80 per token. That is why the two methods disagree.
- Not measured: why transformers picks the batched kernel in one path and the grouped one in the other.

These `generate()` numbers are not comparable with `turbo/docs/real-models.md`'s 0.219 tok/s: that was a different build and engine, and
"before" here is already 0.308.

### After the change: the next cost

**q4prof, turbo, Hub kernels on, 4 decode steps** (`qwen4-fp8-data/prof-fp8.ops.txt`). Total self CPU 3.351 s, 0.84 s/token.

| op | share | per call | calls per token |
| --- | ---: | ---: | ---: |
| `aten::mm` (dense BF16 products, turbo host GEMV) | 17.9% | 0.23 ms | 645 |
| `aten::mul` | 14.9% | 0.15 ms | 811 |
| `finegrained_fp8::w8a8_block_dynamic_fp8_matmul_grouped` (0046's host code) | **13.9%** (0.116 s/token) | 1.45 ms self, 1.65 ms total | 80 |
| `aten::copy_` | 10.3% | 0.08 ms | 1065 |
| fla `FusedRecurrentFunction` (Triton linear attention) | 7.5% | 2.1 ms | 30 |
| `aten::cat` | 4.0% | 0.26 ms | 129 |
| everything else | about 31% | | |

- The expert kernel went from 58.1 ms per call (86% of decode, `turbo/docs/qwen4-profile.md`) to 1.65 ms (14%).
- The decode token is now spread over PyTorch's many small ops. Derived from the table, not measured separately: the 0.84 s/token
  minus the expert kernel's 0.13 leaves about 0.7 s/token over some 3,000 launches per token, with no single kernel among them.
- The next single item is `aten::mm`'s 645 dense products per token.

**`generate()` path** (`genprof-fp8.ops.txt`, the whole process; load, warm and prefill included). The next costs are:
- `aten::cat`: 45% of self CPU, 63.7 s over 1,929 calls;
- the batched FP8 kernel: 17%, all in the interpreter;
- the grouped kernel's prefill and autotune launches.

A host path for `w8a8_block_dynamic_fp8_matmul_batched` is the same kind of work as 0046 and would be patch 0047.

## Untested

- **Hosts without AVX-512.** There is no AVX2 code. Such a host takes the scalar path, which was tested only by forcing it on this
  AVX-512 host (`VGPU_TURBO_FP8_GROUPED_SCALAR=1`). Non-x86 hosts were not built.
- **Other GPU profiles.** Only `nvidia/h100` (sm_90) was run, both in the unit test and on the model. The prints cover Triton 3.8.0's
  sm_90 builds; other targets compile to other PTX and stay in the simulator.
- **Other kernel builds.** BLOCK_SIZE_M other than 16, NUM_EXPERTS_BIT_LENGTH other than 9, and other Triton versions are not
  registered, so they stay in the simulator. Not tested on a model.
- **The batched kernel** (`w8a8_block_dynamic_fp8_matmul_batched`, `generate()`'s decode) is not covered.
- **Trust after the check.** With the default `CHECK=1`, only the first launch of each key is compared, and later launches of that key
  are trusted. The `CHECK=all` proof run covered every launch of one q4prof run; the A/B and `generate()` runs relied on `CHECK=1`.
  `generate()` gave scores identical to before.
- **The refusal paths.** An output that overlaps an input, a row stored twice, a 32-bit wrap and memory that `load_run` cannot serve
  are refused by code, and no test makes them happen. Only NaN inputs, another build and a diagnostic have tests.
- **The q4prof A/B with asynchronous launches.** The A/B used `VGPU_ASYNC_LAUNCH=0` (as `run.sh`). Asynchronous launches were
  exercised only by the `generate()` runs.
- **CI.** The `turbo.yml` wiring was not run in CI this round.
- **The simple runs.** These are one run each, not alternated.
