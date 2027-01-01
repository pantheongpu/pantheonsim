# Flash attention as host code in turbo (round 23, patch 0049)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Why: after patches 0031 and 0040 (`turbo/docs/ergo-ptxjit.md`, `turbo/docs/ergo-ptxpre.md`) the largest kernels left in the interpreter on Ollama
are llama.cpp's flash-attention kernels: in prefill `flash_attn_ext_f16` and `flash_attn_stream_k_fixup` are 44.5% (granite3.1-moe:1b),
51.0% (smollm2:latest) and 60.2% (smollm2:135m) of the warp instructions still interpreted (`turbo/docs/ergo-ptxpre.md`, "What is left"), and in
decode the one-column `flash_attn_ext_vec` runs on every layer of every token of the two smollm2 models. This page takes them out of the
interpreter in two parts on one branch: first the decode kernel and its combine step, then the stream-k fixup and the 64-column mma
kernel of the prefill. Patch `turbo/patches/0049-flash-attn.patch`, code `turbo/files/include/vgpu/exec/ptx_host_kernels_flash.inc`, test
`turbo/files/tests/unit/test_turbo_flash.cpp` (kernels in `ggml_flash_kernels.ptx.inc`, `ggml_flash_fixup.ptx.inc`,
`ggml_flash_mma.ptx.inc`), driver `scripts/r23/flash_run.sh`. Raw data: `docs/ergo-flash-data/` (the first part's runs as `*-part1.*`). It
also finds the cause of "smollm2:135m stops after one token" (round 17), which is not a flash-attention bug and not the simulator's.

**Result in one line (both parts, turbo, 8 vCPUs, A/A control within 0.3%): Ollama prefill is 1.27x faster on granite3.1-moe:1b (48.9 to
61.9 tokens/s), 1.34x on smollm2:latest (28.6 to 38.3) and 1.52x on smollm2:135m (61.5 to 93.5); decode is 1.23x on smollm2:latest (3.89
to 4.78), unchanged on granite (6.17: its decode attention is `flash_attn_ext_f16<64,64,4,2>`, not covered) and 2% on smollm2:135m (0.434 to
0.441). Same bits: simple mode is unchanged, turbo gives the same text and log-probabilities with the path on and off, and every launch
checked in turbo (2,034 at 8 threads, 738 at 1 thread, vec, combine, fixup and mma) gave the interpreter's bytes. Turbo's mma summation
order was measured per instance, not assumed. smollm2:135m's early stop is llama.cpp launching its fused gate/up kernel with the output on
its input, not flash attention and not the simulator.**

## Setup

AWS rig `i-0xxxxxxxxxxxxxxxx` (us-east-1, c7i.2xlarge), Xeon Platinum 8488C, 8 vCPU, 15 GB. "Before" is `origin/main` at `4598a7f6`, "after"
is the same tree plus patch 0049 (branch `r23-flash`; the runs below with the code of `7d6884cb`: vec, combine, fixup and mma), both built on the rig (g++ 13.3, CUDA 13 headers, `-DVGPU_LTO=OFF`; targets
`vgpu-enterprise`, `sign-license` and the shims), a test license from `tests/keys`. Ollama v0.21.0 (`cuda_v13` backend), simulated card
`nvidia/a10g`, the server started by `vgpu-enterprise --mode <mode> run` (wrapper defaults, so `VGPU_MEMO=1`; 0040's rule keeps the host
paths on under it because llama.cpp's pool is virtual memory). Requests as in rounds 15 to 19: one-token warm-up, a prefill request, a
decode request of 16 tokens (4 in the one-thread proof), greedy, Ollama's own rates. smollm2:135m runs with `GGML_CUDA_DISABLE_FUSION=1`
everywhere on this page (last section: without it the model stops after one token, so there is no decode to measure). Driver:
`scripts/r23/flash_run.sh <root> proof|check|ab`; tables by `scripts/r23/flash_table.py`.

## What patch 0049 does (turbo only)

Kernels of Ollama v0.21.0's `cuda_v13` `libggml-cuda.so`, as its sm_86 PTX has them (the simulated card is an A10G). The first two came in
the first part of the round, the fixup and the mma kernel in the second (same branch, same patch number):

| Kernel | What it is | Used by |
| --- | --- | --- |
| `flash_attn_ext_vec<64, 1, GGML_TYPE_F16, GGML_TYPE_F16, false>` | `fattn-vec.cuh`: attention for one query column, head size 64, K and V cache in F16; block 32 x 4, grid (tiles, parallel_blocks, heads), K/V in tiles of 128 rows | the decode step of smollm2:135m and smollm2:latest |
| `flash_attn_combine_results<64>` | `fattn-common.cuh`: combines the `parallel_blocks` partial results of the one above (block 64, dynamic shared memory 8 x parallel_blocks bytes) | the same, when parallel_blocks > 1 |
| `flash_attn_stream_k_fixup<64, ncols1, ncols2>`, 21 instances | `fattn-common.cuh`: after a stream-k launch of the mma kernel, merges the partial tiles of blocks that ended inside a tile (block 64, plain f32). 0039 already takes `<64, 4, 2>` (granite's decode); these are every other head-size-64 instance of the library | every prefill (`<64, 64, 1>`, `<64, 32, 1>` on smollm2, `<64, 32, 2>` on granite) |
| `flash_attn_ext_f16<64, 64, 64, 1, false, false>` and `<64, 64, 32, 2, false, false>` | `fattn-mma-f16.cuh`: the tensor-core attention, 64 query columns a block (4 warps of 16), KV tiles of 64 rows, `mma.sync.m16n8k16` for K Q^T (f32 accumulators) and for V P (f16 accumulators), stream-k over the blocks | the prefill of smollm2 (`<64,64,64,1>`) and of granite (`<64,64,32,2>`) |

How it is recognised, run and trusted is 0031's and 0039's method, unchanged:

* **Recognised** by the mangled name and 0039's canonical print of the entry (a rebuild that renames registers or labels is the same
  kernel; a changed instruction is not). The prints are `0x593bd324b5873ccf` (vec), `0xdc62410cb3aac777` (combine), 21 for the fixup instances
  and `0x12fa182eb12b2b0c` / `0x0bf7451961b329ce` (mma `<64,64,64,1>` / `<64,64,32,2>`), read from the library's PTX.
* **Same bits.** The vec and combine kernels are written from their PTX (the fixup and mma kernels below), in its order of operations, with the interpreter's own float functions:
  `fma.rn.ftz`, `mul.ftz`, `add.ftz`, `sub.ftz` are 0031's helpers (IEEE with the engine's flush and canonical NaN); `ex2.approx.ftz`,
  `div.approx.ftz` and `max.ftz` are the interpreter's functions (`ptxk::Engine`); `cvt.f32.f16` is the engine's table. The kernel computes
  in f32 (no `half2` arithmetic in this build). Every warp shuffle the kernel makes is a butterfly of an operation whose result does not
  depend on the order of its operands (`add.ftz` with canonical NaN; the engine's `max`), so all lanes hold one value and the host computes
  it once. The file's header gives the per-block formula (scores, the running maximum with the kernel's `ln 2` offset, `ex2` of the
  scaled difference, the V accumulation chain, the sink, the block maximum, the row sum and the final `div.approx`).
* **Refused** (the launch is handed back to the interpreter untouched): another print; a diagnostic (0040's list, `ptxkp::diagnostic_on`:
  counters, the result cache while it can record, trace, strict, race, a step limit, faults, lockstep); a launch that is not plain; a block
  shape that is not the kernel's; ALiBi (`max_bias > 0`, which takes `lg2.approx`, not written here); the MUFU model off
  (`VGPU_MUFU_EXACT=0`); an address `load_run`/`store_run` does not serve; two blocks storing one byte, or a store inside something the
  launch reads. Nothing is written before the whole launch is computed. Simple mode never takes it.
* **Checked.** The first launch of every key (kernel print, grid, KV length, and which of mask, sinks and `KV_max` are present) also runs
  in the interpreter, and the bytes must be equal (`VGPU_TURBO_FLASH_CHECK=<n>|all`, default 1); one difference turns the path off for
  that kernel for the rest of the process. `VGPU_TURBO_PTX_KERNELS=check` checks every launch, `=force` ignores diagnostics, `=0` is off
  (0031's switch); `VGPU_TURBO_FLASH=0` turns off only this patch; `VGPU_TURBO_FLASH_TRACE=1` prints a tally at exit, `=2` also why each
  refused launch was refused. Checks are logged to `VGPU_TURBO_PTX_KERNELS_LOG` (`check-same`, `CHECK-DIFFERENT`).
* **Not reproduced:** the launch's counters (only blocks and warps), as for 0031's kernels; a run that reads counters is a diagnostic
  and stays in the interpreter.

### The fixup and the mma kernel

**Fixup.** Written once from the CUDA source for all 21 instances (each instance's PTX is the same sequence with other constants): the
stream-k block arithmetic in 64-bit, refused where the kernel's 32-bit arithmetic would wrap; per output row `max.ftz`, `sub.ftz`,
`setp.ltu.ftz` against -20, `ex2.approx.ftz` of x log2 e, `val = fma.ftz(val, scale_val, mul.ftz(add, scale_add))` for the value and the
row sum, `div.approx.ftz` at the end. The 64 threads of a block differ only in their address, so a block is 64 lanes in step. It was the
interpreter's bytes in every case at the first run of the test.

**mma kernel.** With 64 columns a warp owns 16 query columns whole (no combine between warps). Per column (row `jt*ncols1 + j`, head
`head0 + c`) and KV tile of 64 rows, in the PTX's operations:

* `Q = mul.f16x2(half(scale), cvt.rn.f16(Q))`, zeros for a row past `ne01`;
* `KQ[i]` = the f32 `mma.sync` chain of the 64 products `Q[k] K[i][k]` from +0, then `add.ftz` of the mask (the `<64,64,64,1>` instance has
  `fma.ftz(slope, m, KQ)` with slope 1: the same bits); with `ncols2 = 1` the rows past the KV length in the last tile are left out;
* lane t of the four that share a column keeps its own maximum, `max.ftz(old, KQ[i] + 0.6931)` over `i = 16b + {2t, 2t+1, 8+2t, 9+2t}`
  (b = 0..3, in that order), then the butterfly 2, 1; `P = ex2.approx.ftz((KQ - M) log2 e)`; lane t's own row-sum part
  `add.ftz(P, .)` from +0 over its 16 rows; `scale = ex2((old - M) log2 e)`, 0 unless the difference is >= -20; lane t's row sum
  `fma.ftz(rowsum, scale, its part)`;
* the f16 accumulator `VKQ[d] = mul.f16x2(VKQ[d], half(scale))`, then per 16 rows the f16 `mma.sync`: from the accumulator, the f32 chain of
  `half(P[i]) V[i][d]`, rounded to f16 once (canonical NaN);
* at the end the row sum `(r0 + r2) + (r1 + r3)` (`add.ftz`), `out[d] = add.ftz(float(VKQ[d]), 0)`, divided (`div.approx.ftz`) by the row
  sum when the block has the whole tile; otherwise stored undivided with `(max, rowsum)` for the fixup (`needs_fixup`: to `dst` and the meta
  at `blockIdx.x`; `is_fixup`: to the fixup data and the meta at `gridDim.x + blockIdx.x`).

The two dot products run as AVX2 FMA over 8 rows or 8 output columns at a time (the sum of each entry stays one sequential chain); the
blocks run on the interpreter's workers. Refused: sinks, ALiBi (`ncols2 = 1` with `max_bias > 0`), no mask with `ncols2 > 1`, `gridDim.y`
or `.z` above 1, a host without AVX2/FMA/F16C, and everything the list above refuses.

**Turbo's mma order, measured per instance.** The bits of the two `mma.sync` sums depend on the order in which the interpreter adds the
products. Under turbo it is `files/src/simd/lanes_turbo_tensor.cpp` (fma from the accumulator in k order, an f16 accumulator rounded once),
but that was not assumed: the test's `mma_order_probe` recovers both chains from the interpreter running each instance, with 0046's method.
A pair of products +-L cancels exactly; small probe products are absorbed when added while the pair's first is in the sum and survive
exactly when added after both, so a probe's presence says whether its k comes after both of the pair's. KQ: K row 0 is 2^13 everywhere,
the mask hides rows 2 to 63, a column has `Q = 2^12, -2^12` at k = 2r, 2r+1 (products +-2^25) and `2^(b-17)` at four other k (products
2^(b-4)); its score (0 to 15/16) is read through the softmax output, decoded by 16 calibration columns whose score is n/16. VKQ: Q zero (every
P is 0.5 in f16), two KV tiles split between two blocks so the first block's raw f16 accumulator lands in the fixup buffer; V has +-2^10 at
rows 2r, 2r+1 and f16 subnormals `2^(b-23)` at eight other rows (exact in the f16 accumulator). 512 probe columns give the 32 x 62 "after"
relations of each chain. Result, both instances: **KQ sums k = 0, 1, ..., 63 in order from +0; VKQ sums rows 0, 1, ..., 63 in order (four
f16-rounded steps of 16), both consistent** (every pair is two neighbours and every column agrees with the chain). These are the
`kKqChain`/`kVkqChain` the host code uses, and the test checks them in CI. As a control, the same probe under the card's model
(`VGPU_TC_EXACT=1`, chunked truncating sums) finds no consistent chain, so it does tell orders apart. The path is taken only when the
interpreter's mma is turbo's (`tc86::turbo_cpu()`): a `VGPU_TC_EXACT` the user set keeps the card's model and the launch in the
interpreter, even with `=force`.

Engine files touched (hunks of a few lines, `turbo/docs/upstream-sync.md`): `src/exec/interpreter.cpp` (one include after 0046's, `ptxfa::try_launch`
after `ptxf8::try_launch` in `launch_grid`, `ptxfa::verify_pending` after `ptxf8::verify_pending` in `launch`) and `CMakeLists.txt` (the
`test_turbo_flash_on` twin). CI: `.github/workflows/turbo.yml`, "CPU turbo tests" (target and `ctest -R`).

### The unit test

`test_turbo_flash` (simple) and `test_turbo_flash_on` (turbo, the "CPU turbo tests" step of `turbo.yml`) run every kernel from the
library's PTX (`ggml_flash_kernels.ptx.inc`, `ggml_flash_fixup.ptx.inc`, `ggml_flash_mma.ptx.inc`, the entries unchanged):

* 48 vec cases (heads / KV heads 9/3, 4/4, 32/32 and 8/2; KV cache sizes 256, 512 and 1,280 with a used length that ends inside a tile;
  parallel_blocks 1 to 4; with and without mask, sinks and `KV_max`; some buffers at odd offsets; small and large score spreads) and 21
  combine cases (parallel_blocks 1 to 17, one shape with every position masked);
* 63 fixup cases: the 21 instances in three llama.cpp shapes each (prompts of a few and of a hundred-odd tokens, one token, KV lengths that
  end inside a tile, grids of 13 to 80 blocks that do not divide the tiles); all 63 fix rows up (26,736 rows of 64);
* 12 mma cases: both instances in six prefill shapes (a prompt that ends inside a column tile, several column tiles, KV lengths 64 to 512
  ending inside a KV tile, grids of 1 to 80 blocks so that tiles are split between blocks (fixup data and meta written) or a block does
  several, `KV_max`, two sequences, Q head-major, no mask with `ncols2 = 1`, scale 1 with large scores so that the -20 flush happens);

with data that includes NaN, infinities, signed zeros and subnormals and masks with -inf. Each case runs in the interpreter
(`VGPU_TURBO_PTX_KERNELS=0`) and with the path on; the stored bytes (outputs, fixup data and meta) must be equal, and in turbo every case
must be taken. Then: the order probe above (turbo); one host thread gives the same bytes; a build with renamed registers and labels is
taken (vec, fixup, both mma instances), a changed instruction is not (vec, combine, a fixup instance, each mma instance); an output inside
an input is refused (vec, fixup, mma); a diagnostic keeps the interpreter and `force` overrides it; the card's model kept by
`VGPU_TC_EXACT=1` keeps the mma kernel in the interpreter; the first launch of a key is checked and `VGPU_TURBO_PTX_KERNELS=check` checks
every launch (combine, fixup, mma cases); and a host result made wrong on purpose (`VGPU_TURBO_FLASH_TEST_FLIP`) is caught and turns the path
off. The test prints one `CHECK-DIFFERENT` line on stderr: that is the deliberate flip. Rig result (`~/fl/newbuild`, the applied tree with
0049): 16 of 16 test functions pass in both registrations, every turbo case taken (48 vec, 63 fixup, 12 mma), about 4 s in turbo.

## Same bits on Ollama

`scripts/r17/ptxjit_same_bits.py` through `flash_run.sh proof`, one simulator thread on vCPU 0: the text, a SHA-256 of every token's
log-probabilities and top-5 alternatives, and a SHA-256 of every launch's counters (`docs/ergo-flash-data/proof.jsonl`, `proof.log`;
check lines per kernel in `ab-table.md`):

| Model | simple: after vs before | turbo, path refused (counters on): after vs before | turbo, path on (`NOCOUNTERS`), every flash launch checked | turbo, path on, default check |
| --- | --- | --- | --- | --- |
| granite3.1-moe:1b (144 + 4 tokens) | same text, log-probs, counters (4,776 launches) | same text, log-probs, counters | same text and log-probs; 144 `check-same` (72 fixup, 72 mma) | same; 6 checked (one per key) |
| smollm2:latest (105 + 4) | same (3,618 launches) | same | same; 264 `check-same` (72 vec, 72 combine, 72 fixup, 48 mma) | same; 7 checked |
| smollm2:135m (106 + 4) | same (4,257 launches) | same | same; 330 `check-same` (90, 90, 90, 60) | same; 7 checked |

With counters on, a launch is refused as a diagnostic, so the counters column shows the path changes nothing else. `VGPU_TURBO_FLASH=0`
(path off) gave the same as before too. No `CHECK-DIFFERENT` anywhere.

At the timed runs' 8 threads, `flash_run.sh check` (every launch both ways, 16 decode tokens, `docs/ergo-flash-data/check.jsonl`): 144
launches on granite3.1-moe:1b (72 fixup, 72 mma), 840 on smollm2:latest (360 vec, 360 combine, 72 fixup, 48 mma) and 1,050 on
smollm2:135m (450, 450, 90, 60), all `check-same`, the same texts as the timed runs. The mma launches are `<64,64,64,1>` (smollm2, 108 in
the proof) and `<64,64,32,2>` (granite, 72); the fixup launches `<64,64,1>`, `<64,32,1>` and `<64,32,2>`.

## Results

`flash_run.sh ab`: 5 runs of each variant in rotation, server pinned to vCPUs 0-7, `VGPU_THREADS=8`, turbo; `turbo-after-control` is the
A/A control (the same build and settings as `turbo-after`); `turbo-after-off` is the new build with `VGPU_TURBO_FLASH=0`. Median and range
(`docs/ergo-flash-data/ab.jsonl`, `ab-table.md`):

| model | variant | runs | prefill tok/s median (range) | decode tok/s median (range) | decode tokens | distinct texts / logprob lists |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| granite3.1-moe:1b | turbo-before | 5 | 48.9 (48.8-48.9) | 6.17 (6.06-6.22) | 16 | 2 / - |
| granite3.1-moe:1b | turbo-after | 5 | 61.9 (61.5-61.9) | 6.17 (6.13-6.2) | 16 | 2 / - |
| granite3.1-moe:1b | turbo-after-control | 5 | 61.9 (61.8-62) | 6.17 (6.01-6.2) | 16 | 2 / - |
| granite3.1-moe:1b | turbo-after-off | 5 | 48.8 (48.5-48.9) | 6.15 (6.08-6.24) | 16 | 2 / - |
| smollm2:latest | turbo-before | 5 | 28.6 (28.5-28.6) | 3.89 (3.88-3.9) | 16 | 1 / - |
| smollm2:latest | turbo-after | 5 | 38.3 (37.9-38.4) | 4.78 (4.78-4.79) | 16 | 1 / - |
| smollm2:latest | turbo-after-control | 5 | 38.2 (38.2-38.3) | 4.76 (4.74-4.76) | 16 | 1 / - |
| smollm2:latest | turbo-after-off | 5 | 28.5 (28.5-28.5) | 3.9 (3.87-3.91) | 16 | 1 / - |
| smollm2:135m | turbo-before | 5 | 61.5 (61.3-61.8) | 0.434 (0.434-0.435) | 16 | 1 / - |
| smollm2:135m | turbo-after | 5 | 93.5 (93.3-93.6) | 0.441 (0.441-0.442) | 16 | 1 / - |
| smollm2:135m | turbo-after-control | 5 | 93.5 (93.2-93.7) | 0.441 (0.441-0.442) | 16 | 1 / - |
| smollm2:135m | turbo-after-off | 5 | 61.4 (61.2-61.5) | 0.434 (0.433-0.435) | 16 | 1 / - |

* **Prefill: 1.27x on granite3.1-moe:1b, 1.34x on smollm2:latest, 1.52x on smollm2:135m.** This is the fixup and the mma kernel (the vec
  kernel does not run in prefill). The control agrees with the run it controls within 0.3% and the path turned off gives back the old rate.
  smollm2:135m gains most because its prefill had the largest attention share (fixup 16.7% of its instructions, below).
* **Decode: smollm2:latest 3.89 to 4.78 tokens/s (1.23x)**, the vec kernel from the first part (the first part's own A/B, a different day
  on the same rig, measured 3.39 to 4.21: `ab-part1.jsonl`; absolute rates moved between the two sessions, the ratios agree). **granite:
  no change** (6.17): its decode attention is `flash_attn_ext_f16<64, 64, 4, 2>` with 0039's fixup, not covered. **smollm2:135m: 0.434 to
  0.441 (2%)**: its decode is dominated by `mul_mat_vec_f<half, half, 1, 160>` (F16 feed-forward products, no host path).
* granite's turbo text at 8 threads differs between runs in every variant, before and after alike (2 distinct texts in 5 runs): the thread
  dependence of Ollama's `topk_moe` launch (`turbo/docs/simple-thread-determinism.md`), fixed in the public engine on branch `topk-moe-order`,
  not yet in this tree's `engine/`.

Flash attention's share of the warp instructions of a whole proof request set (the one-thread base-turbo run with counters on, so every
launch interpreted: warm-up, a prefill of 105 to 144 tokens and 4 decode tokens; top kernels per model in
`docs/ergo-flash-data/kernel-share.txt`):

| Kernel | granite3.1-moe:1b | smollm2:latest | smollm2:135m |
| --- | ---: | ---: | ---: |
| `flash_attn_ext_f16` (all tile sizes; the 64-column ones are now host code) | 1.8% | 3.2% | 4.8% |
| `flash_attn_stream_k_fixup` (now host code but for 0039's `<64,4,2>`) | 4.3% | 4.1% | 16.7% |
| `flash_attn_ext_vec` + `flash_attn_combine_results` | - | 0.6% | 0.8% |

## What is still in the interpreter

* **Other `flash_attn_ext_f16` instances.** `<64, 64, 32, 1>` (smollm2's prefill launches it too, 1.1% of 135m's instructions above) has 32
  columns over 4 warps, so two warps share a column and combine their maxima and sums through shared memory (`np = 2`): another order of
  operations, not written. `<64, 64, 4, 2>` (granite's decode) uses the 8-column tile layout (`T_C_KQ` row-major, maxima over 8 lanes):
  also another formula. `<64, 64, 16, 4>` and `<64, 64, 8, 8>` are the same code as the two covered instances (64 columns) with other
  constants; they are not used by these three models, so they are not in the test and not taken (adding them is their PTX entries and
  prints in the test and the table). Head sizes other than 64 and the logit-softcap instances are other kernels.
* **The mma order is turbo's by construction.** The path exists only under CPU turbo; in simple mode, or with `VGPU_TC_EXACT` set, the
  card's chunked tensor-core sums apply and the interpreter runs the kernel.

## smollm2:135m stops after one token: the cause

Round 17 found that under the simulator smollm2:135m writes "Once" and stops (both modes), that with `OLLAMA_FLASH_ATTENTION=0` it writes
the CPU's 12 tokens, and suspected the flash-attention kernels. They are not the cause.

1. **The flash-attention kernels are right.** A dump of every launch's inputs and outputs (a debugging change to the interpreter, not kept)
   and a float64 reference of `flash_attn_ext_vec` and `flash_attn_combine_results` agree to 5e-7 on layers 0 to 6 of the first decode
   step. On layer 7 the kernel's Q input is already all NaN.
2. **The first non-finite value** comes from launch 809 of the step, `mul_mat_vec_f<half, float, 1, 160, true>` (grid 1536, block 160:
   the fused gate/up product of the feed-forward block with its GLU, `has_fusion = true`), whose input vector `y` (argument 1) and output
   `dst` (argument 4) are **the same address** (`docs/ergo-flash-data/trace135.txt`: `a1@12ec4e00 ... a4@12ec4e00`; 86 non-finite values
   after it, then 576 after the next products).
3. **Why that is wrong for any block order.** The kernel (`mmvf.cu`) has every block read all of `y` and write `dst[row]` for its own row.
   With `dst == y`, a block that runs after another reads the other's output as its input. CUDA promises no order of blocks; the simulator's
   one-thread order runs block 0 first, so blocks 1 to 575 read a `y` whose first elements are already GLU outputs. The aliasing most likely comes
   from ggml's graph allocator (read from the source, not traced): in the unfused graph the GLU node runs after both products, so its
   output may reuse the buffer of the products' input, which is free by then; ggml-cuda's fusion (the gate/up/GLU fusion in `ggml-cuda.cu`'s
   graph evaluation, Ollama v0.21.0's vendored llama.cpp) then runs the products and the GLU as one kernel, and nothing there checks that the
   output does not overlap `src1`.
4. **Confirmed both ways.** With `GGML_CUDA_DISABLE_FUSION=1` and flash attention on, the simulator writes the CPU's text, "Once upon a time
   in the land of Eldoria, there", 12 tokens, log-probabilities within 1e-3 of the unfused flash-attention-off run
   (`docs/ergo-flash-data/nofuse135.jsonl`, `repro135.jsonl`). Flash attention off changes the graph and so the allocation, which is why it
   hid the bug.

So this belongs upstream (llama.cpp: refuse the fusion when `dst` overlaps `src1`, or give the fused node a fresh buffer), not in the
simulator: the simulator ran a legal block order, and the public engine's parallel runs would only make the result depend on timing. What
was not tested: the same model on a real card (a card's blocks mostly read `y` before any block writes, so it usually gets the intended
answer; not measured). Until then, `GGML_CUDA_DISABLE_FUSION=1` is the workaround, and this page's smollm2:135m runs use it so that its
decode is a decode.

## Limits and what was not tested

- **One build, one head size.** Only the kernels in the table above, of Ollama v0.21.0's `cuda_v13` library, sm_86 PTX. Other head sizes,
  quantised K/V caches (`Q8_0`, `Q4_0`), other llama.cpp versions and the `cuda_v12` backend have other prints and stay in the
  interpreter (recognised by print, so a different build is never run wrongly; it is just not faster). Untested on other simulated cards.
- **mma kernel:** only the 64-column instances `<64,64,64,1>` and `<64,64,32,2>`; `<64,64,32,1>`, `<64,64,4,2>` and the unused 64-column
  `<16,4>`, `<8,8>` stay in the interpreter (section above). Sinks are refused for it (the vec kernel takes them). The mma sum order is
  turbo's as measured on this rig's host (AVX-512, Sapphire Rapids); the AVX2 turbo kernel has the same order by its code, but the probe
  was not run on an AVX2-only host. The host path needs AVX2, FMA and F16C.
- **ALiBi** (`max_bias > 0`; for the mma kernel only where it matters, `ncols2 = 1`) is refused, not written. Logit softcap is another template instance (another print), not covered.
- **Batched decode** (several sequences) uses other kernels; not tested.
- **smollm2:135m** was measured only with `GGML_CUDA_DISABLE_FUSION=1`. Its root cause was not checked on a real card.
- **Counters** are not reproduced by a taken launch (diagnostics keep the interpreter).
- **The unit test** was run on the rig's applied engine tree (`test_turbo_flash`, both registrations, 16 of 16); CI (`turbo.yml`) has not run it yet.
- **Long prompts** were not timed: the A/B prefills are 144 to 181 tokens. The unit test covers KV lengths up to 512 and up to 130 query rows.
- Simple mode: proved unchanged at one thread on the three models (counters included); not re-measured for time (0049 does nothing there).
