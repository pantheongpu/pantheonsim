# PTX kernels as host code in turbo: Ollama prefill (round 19, patch 0040)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Why: patch 0031 (`turbo/docs/ergo-ptxjit.md`) took the decode step's matrix-vector kernel out of the interpreter and left prefill alone. In a
prefill request the interpreter runs llama.cpp's `mul_mat_q` (the matrix product over Q8_0 weights, 62% of granite3.1-moe:1b's prefill
warp instructions and 75% of smollm2:latest's), `quantize_mmq_q8_1` (4 to 9%) and a set of small element-wise kernels. This page
applies 0031's method to those kernels: patch `turbo/patches/0040-ptx-prefill-kernels.patch`, code
`turbo/files/include/vgpu/exec/ptx_host_kernels_prefill.inc` and `ptx_host_kernels_elem.inc`, tests `turbo/files/tests/unit/test_turbo_ptx_prefill.cpp`
and `test_turbo_ptx_elem.cpp`, drivers in `scripts/r19/` (`llamapre_run.sh`, `llamapre_table.py`, `llamapre_profile.py`, `llamapre_ptx.py`,
`llamapre_fingerprint.cpp`). Raw data: `docs/ergo-ptxpre-data/`.

**Result in one line: Ollama prefill in turbo at 8 vCPUs is 5.76x faster on granite3.1-moe:1b (6.90 to 39.9 tokens/s), 6.89x on
smollm2:latest (3.36 to 23.4) and 1.28x on smollm2:135m (42.6 to 54.4), with the interpreter's bytes (17,500 launches in check mode, none
different); decode and simple mode do not change.**

## Setup

AWS rig `i-0xxxxxxxxxxxxxxxx` (us-east-2, c7i.2xlarge), Xeon Platinum 8488C (Sapphire Rapids, AVX-512 VNNI), 8 vCPU = 4 cores x 2 threads, 15 GB,
nothing else running during the timed runs. "Before" is `origin/r15-ergo-fold` at `48eb98f2` (turbo patches 0001 to 0035), "after" is the same
tree plus patch 0040 (branch `r19-llamapre`), both built on the rig (g++ 13, CUDA 13.0 headers, Release, `-DVGPU_LTO=OFF`). Ollama v0.21.0 with
its bundled CUDA 13 backend, the simulator's shims preloaded as `engine/tests/e2e/run_ollama.sh` does, simulated card `nvidia/a10g`, every layer
on the simulated card, the server started by `vgpu-enterprise --mode <mode> run` with the wrapper's defaults (so `VGPU_MEMO=1`, `VGPU_JIT=1`;
see "The result cache" below). Requests as in rounds 15 and 17: a one-token warm-up that loads the model, a prefill request (a long prompt,
`num_predict=1`), a decode request (a short prompt, 16 tokens), greedy (temperature 0, top_k 1, seed 1); rates are Ollama's own. Server pinned to
vCPUs 0-7, `VGPU_THREADS=8`.

Models: `granite3.1-moe:1b` and `smollm2:latest` (1.7B; both Q8_0 weights, so their prefill products are `mul_mat_q`), and `smollm2:135m`
(F16 weights: its products go through cuBLAS, which turbo already runs on the host; what it interprets in prefill is the conversions,
norms and adds).

## What the interpreter ran in prefill, before

Warp instructions per kernel of one prefill request, base tree in turbo at 8 threads (`scripts/r19/llamapre_profile.py`, the counters file;
`docs/ergo-ptxpre-data/prof-before-*.txt`):

| Kernel | granite3.1-moe:1b (244 tokens, 1,674 M) | smollm2:latest (180 tokens, 2,279 M) | smollm2:135m (181 tokens, 308 M) |
| --- | ---: | ---: | ---: |
| `mul_mat_q<Q8_0, mmq_x, false>` | 62.3% | 74.7% | - |
| `quantize_mmq_q8_1<D4>` | 8.6% | 3.8% | - |
| `mul_mat_q_stream_k_fixup` | 1.9% | 1.8% | - |
| `k_bin_bcast` mul and add (one src1) | 7.7% | 1.7% | 4.4% |
| `rms_norm_f32<1024 or 256, true, false>` | 4.6% | 2.8% | 6.9% |
| `scale_f32` | 1.2% | - | - |
| `convert_unary` half to float and float to half | - | - | 28.6% |
| `flash_attn_ext_f16` and `flash_attn_stream_k_fixup` (part 3's) | 5.2% | 6.7% | 36.2% |
| the rest (silu, rope, `mul_mat_vec_*`, `set_rows`, ...) | 8.5% | 8.5% | 23.9% |

Patch 0040 takes the first seven rows. The flash-attention kernels belong to round 19's decode part (llamadec) and are not touched here.

## What patch 0040 does (turbo only)

`Interpreter::launch_grid` asks `ptxkp::try_launch` right after 0031's `ptxk::try_launch`; `launch` calls `ptxkp::verify_pending` after 0031's.
Those three lines are the patch's only hunks in engine code; everything else is new files of the layer. A launch is taken when, as in 0031:

1. **The kernel is that kernel to the instruction**: its mangled name, then the FNV-1a fingerprint of its whole body (0031's `ptxk::fingerprint`)
   equal to the one of Ollama v0.21.0's `cuda_v13` sm_86 PTX (`scripts/r19/llamapre_fingerprint.cpp` prints them). Known: `mul_mat_q` and
   `mul_mat_q_stream_k_fixup` for Q8_0 at every `mmq_x` the library has code for (8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128; the other multiples
   of 8 are empty bodies there), with and without the row check, `quantize_mmq_q8_1<D4>`, `k_bin_bcast<op_mul>` and `<op_add>` with one src1,
   `rms_norm_f32<1024>` and `<256>` with the multiply and no add, `scale_f32`, `convert_unary<half, float>` and `<float, half>`. 52 fingerprints.
2. **The launch is the one llama.cpp makes**: the block shape the kernel is written for (`mul_mat_q`: (32, 8, 1) and a stream-k grid of (n, 1, 1);
   `rms_norm`: (B, 1, 1)), a 32-lane warp, no cooperative launch, no clusters, index arithmetic that does not wrap where the kernel's would not.
3. **No diagnostic is on** (0031's list; the result cache is handled differently, below).
4. **Every address is served** as the kernel's loads and stores would be: `load_run` / `store_run`, split in halves until each piece lies in one
   allocation (llama.cpp's pool maps its physical buffers side by side, so one buffer can cross from one allocation to the next; without the
   split 211 of granite's fixup launches went back to the interpreter). No two blocks store one element, and no output lies over an input,
   except element for element in place (dst = src0 in `k_bin_bcast`, dst = x in `rms_norm` and `scale_f32`, which ggml does), where each element
   is read and then written by one thread.

Otherwise the launch goes to the interpreter untouched. Nothing is written until every result of the launch is in hand.

What the host code computes:

- **`mul_mat_q<Q8_0, mmq_x, need_check>`**. The kernel's grid is `nsm` blocks (80 on the A10G); block b takes the k-block range
  `[b*T/nsm, (b+1)*T/nsm)` of the whole product, cut back to a multiple of 8 blocks (T = tiles x k-blocks per row). The host code walks that
  partition with the kernel's integer arithmetic (tiles of an expert with no columns skipped, as the kernel skips them), so every output tile is
  split into the same segments. Per segment and output element, over the Q8_0 blocks of the segment in rising order,
  `sum = fma.rn.ftz(mul.ftz(cvt.f32.f16(d_x), cvt.rn.f32.s32(C)), d_y, sum)` from +0, C the exact int8 dot product of the 32 pairs (the kernel's
  `mma.sync.m16n8k32.s8`: exact). The integer part is AVX-512 VNNI (`vpdpbusd`, 4 rows x 16 columns at a time) or scalar
  (`VGPU_TURBO_PTX_KERNELS_SCALAR=1`); the float part is the kernel's operations in the kernel's order. A segment that ends its tile stores
  to dst; a block's last, partial segment stores its 128 x mmq_x sums to the fixup buffer. With the row check (`need_check`) the rows past the
  matrix's end are clamped to its last row on load and their shared-memory slot keeps what the block's previous tile left there (zero in a
  fresh block): the host code keeps that state per block too, and the fixup kernel then adds those rows' partial sums exactly as the card would.
- **`mul_mat_q_stream_k_fixup`**: per split tile, `sum = +0 + t[b-1] + t[b-2] ...` over the earlier blocks (add.ftz, the kernel's order), then
  `dst = add.ftz(sum, dst)`.
- **`quantize_mmq_q8_1<D4>`**: per 32 values, amax (max.ftz of abs.ftz), `d_inv = div.approx.ftz(127, amax)`, `q = round half away from zero of
  mul.ftz(x, d_inv)` (the kernel's `add.rz` with a signed 0.5 and two truncations), 0 for a NaN product, saturated, the low byte stored; the scale
  `d = rcp.approx.ftz(d_inv)`. A NaN or infinity in the input keeps the interpreter.
- **`k_bin_bcast`**: `dst = mul.ftz(a, b)` or `add.ftz(a, b)`, a = 0 when src0 is null, b = src1 at `i0 mod ne10` plus the broadcast offset, with
  the kernel's fastdiv and its 32-bit offsets.
- **`rms_norm_f32<B, true, false>`**: per thread t, `s = fma.rn.ftz(x, x, s)` over `x[t], x[t+B], ...` from +0; the warp's five butterfly steps
  (add.ftz), lane 0 into `s_sum[warp]`, then every warp reads `s_sum[lane]` (B = 256: lanes 8 to 31 read 0) and does the butterfly again;
  `dst = mul.ftz(mul.ftz(scale, x), mul[t mod ncols_mul + offset])`.
- **`scale_f32`**: `fma.rn.ftz(x, scale, bias)`. **`convert_unary`**: `cvt.f32.f16` (0031's table) and `cvt.rn.f16.f32` (nearest even,
  subnormal halves kept, 65520 and above to infinity, NaN to 0x7FFF: the interpreter's `double_to_f16` of the float).

**The approximate operations are not rewritten.** `div.approx.ftz`, `rcp.approx.ftz` and `rsqrt.approx.ftz` are the engine's model of the
card's unit. The kernels' own instructions for them (quantize: `div.approx` then `rcp.approx`; rms_norm: `cvt.rn.f32.s32`, `div.approx`,
`add.ftz`, `rsqrt.approx`) are copied into a small synthetic kernel that the interpreter runs over the launch's block maxima or row sums, on a
private memory manager, as 0031 does for its activation.

Work is spread over the simulator's worker pool (segments for `mul_mat_q`, rows for the others).

Switches (turbo; all off by default except the feature): 0031's `VGPU_TURBO_PTX_KERNELS=0` (all host kernels off), `=force` (on under the
diagnostics), `=check` (every launch both ways, compared at the end of the launch; `CHECK-DIFFERENT` on stderr and in the log),
`VGPU_TURBO_PTX_KERNELS_TRACE=1` (a tally at exit), `VGPU_TURBO_PTX_KERNELS_LOG=<file>` (a line per launch). New: `VGPU_TURBO_PTX_PREFILL=0`
turns off this patch's kernels only, `VGPU_TURBO_PTX_PREFILL_ELEM=0` only its element-wise ones.

## The result cache (VGPU_MEMO)

The `vgpu-enterprise` wrapper sets `VGPU_MEMO=1` in both modes (`src/mode.cpp`), and since commit `6ada653b` 0031's list of diagnostics
counts `VGPU_MEMO`. So on `48eb98f2`, under the wrapper, **0031's kernel never runs**: every `mul_mat_vec_q` launch is logged
`interpreter-diagnostic`, and granite decode stays at 0.43 tokens/s on this rig at 8 threads (the table below; 0031's page measured 4.15 at 14 threads
before that commit). The reason for the rule is sound: a cache entry stores the launch's counters with its bytes, and the counters
switch is not part of the cache key, so an entry made by a taken launch (no counters) could later answer a run that reads counters.
But the cache refuses every launch on memory it cannot track (`MemoryManager::memo_untrackable()`: virtual-memory reservations and
mappings, handles, shared or peer memory), and llama.cpp's pool is virtual-memory mappings, so on Ollama it never records anything. 0040
therefore keeps the interpreter under `VGPU_MEMO` only while `memo_untrackable()` is false (`ptxkp::diagnostic_on`); the unit test checks both
sides (ordinary memory: interpreter; with a reservation: taken). 0031's own file is not changed here (round 19's decode part was told, and
changes it there); in the "after" tree below 0031's kernel is therefore still off, as in the "before" tree.

A small race is left: a mapping made by another thread between the cache's look at a launch and this check. llama.cpp makes its mappings on
the stream's thread before the launches that use them; not seen, not tested.

## Same bits

**Simple mode: untouched.** `try_launch` returns at once outside turbo; the patch adds nothing else to the simple path. Proof below.

**Turbo: the same result bytes as the interpreter, for every input.** Every float operation is the IEEE operation the interpreter performs with
the engine's two rules on the bits (a NaN result is `0x7FFFFFFF`; `.ftz` flushes a subnormal operand or result to the zero of its sign), in the
kernel's order and association; integer parts are exact; approximate operations are the interpreter's own. **The launch's counters are not
produced** (a taken launch reports its blocks and warps and no instructions or memory operations), which is why the counter switches keep the
interpreter.

How it was checked:

1. **Unit tests** (in CI: `test_turbo_ptx_prefill` simple, turbo and turbo scalar; `test_turbo_ptx_elem` simple and turbo). They carry the
   kernels' PTX as shipped and run each kernel in the interpreter and through the host path, requiring equal bytes. `mul_mat_q` with its fixup:
   13 shapes at mmq_x 128, 24 (row check) and 8, grids of 80, 13, 11, 9, 7, 6, 5, 3 and 1 blocks, rows that are and are not a multiple of 128,
   columns ending inside a tile, channels and samples, the expert table (one id in two row tiles), scales that are NaN, infinite, zero and
   subnormal. `quantize_mmq_q8_1`: 6 shapes with ids, channels, zero groups and subnormals. The element-wise kernels: 9 `k_bin_bcast` shapes
   (broadcast rows, scalars, channels, the strided loop, in place, no src0), 7 `rms_norm` (both block sizes, tails, fewer columns than threads,
   channels and samples, in place, specials), 4 `scale_f32`, 5 `convert_unary` (all 65,536 halves; 2^20 floats spread over all bit patterns and
   2^20 over the half range and its edges). Also: one host thread, a changed build of the kernel (stays in the interpreter), an output inside
   an input (stays), each diagnostic and the result cache (stay; `force` overrides), and check mode on both files.
2. **Check mode on the real models, 8 threads** (`llamapre_run.sh check`: every known launch of a warm-up, a prefill request of 120 and of 24
   words and a 16-token decode request, run both ways): granite3.1-moe:1b 4,563 launches per run
   (495 each of `mul_mat_q`, its fixup and the quantizer, 1,296 `k_bin_bcast`, 882 `rms_norm`, 900 `scale_f32`), smollm2:latest 2,523,
   smollm2:135m 1,664 (621 conversions each way, 244 `rms_norm<256>`, 178 adds); two runs per model: **17,500 launches, every one `check-same`,
   none different** (`check.jsonl`, `hostkernels-summary.txt`; 0031's `mul_mat_vec_q` launches are in the same logs, also all `check-same`:
   check mode runs it even under the result cache). `mmq_x` seen: 32, 40, 48, 80 and 112.
3. **One-thread proof on the real models** (`llamapre_run.sh proof`, `VGPU_THREADS=1`, where the base tree repeats its own bits; text, top-5
   log-probabilities of every token, and per-launch counters where they are produced; prefill of 144, 105 and 106 tokens, 4, 4 and 2 decode
   tokens; `proof.jsonl`, `proof.log`). **Every comparison SAME, on all three models:**

   | Comparison | granite3.1-moe:1b | smollm2:latest | smollm2:135m |
   | --- | --- | --- | --- |
   | simple: after against before | same text, log-probabilities, per-launch counters | same | same |
   | turbo, counters file on (host kernels stay out: "diagnostic") against before | same, all three | same | same |
   | turbo, `VGPU_TURBO_PTX_PREFILL=0`, against before | same, all three | same | same |
   | turbo, check mode (both ways, compared), against before | same, all three; 2,955 launches `check-same` | same; 2,367 | same; 1,664 |
   | turbo, host kernels taken (no counters file), against before | same text and log-probabilities; 2,511 launches taken | same; 1,923 taken | same; 1,664 taken |

   The 444 launches per Q8_0 model that are not taken in the last row are 0031's `mul_mat_vec_q`, which stays in the interpreter under
   `VGPU_MEMO` (above); check mode runs them both ways too, so the check-mode counts include them.

## Results

5 runs of each variant in rotation, server pinned to vCPUs 0-7, `VGPU_THREADS=8`; tokens/s, median (lowest to highest). Each turbo variant ran
twice: the second is the A/A control. "after, off" is the patched tree with `VGPU_TURBO_PTX_PREFILL=0`, "after, no elem" with
`VGPU_TURBO_PTX_PREFILL_ELEM=0` (the matrix kernels and the quantizer only). `docs/ergo-ptxpre-data/ab.jsonl`, `ab-table.md`.

| Model, phase | simple, before | simple, after | turbo, before (and control) | turbo, after, off | turbo, after, no elem | turbo, after (and control) | after / before (turbo) | turbo after / simple after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| granite3.1-moe:1b prefill (244 tokens) | 4.24 (3.93 to 4.62) | 4.56 (4.20 to 4.62) | 6.90, 6.89 to 7.28 (6.95) | 7.08 (6.99 to 7.42) | 32.4 (31.2 to 33.6) | **39.9**, 39.7 to 42.6 (40.2) | **5.76x** | 8.75x |
| granite3.1-moe:1b decode (16 tokens) | 0.175 (0.150 to 0.198) | 0.197 (0.175 to 0.199) | 0.432, 0.426 to 0.436 (0.432) | 0.439 (0.431 to 0.458) | 0.442 (0.430 to 0.460) | 0.439, 0.436 to 0.471 (0.448) | 1.02x | 2.23x |
| smollm2:latest (1.7B) prefill (180 tokens) | 2.24 (2.08 to 2.32) | 2.26 (2.19 to 2.30) | 3.36, 3.35 to 3.41 (3.44) | 3.48 (3.40 to 3.56) | 21.3 (21.1 to 22.0) | **23.4**, 22.9 to 23.7 (23.4) | **6.89x** | 10.38x |
| smollm2:latest (1.7B) decode (16 tokens) | 0.063 (0.050 to 0.064) | 0.063 (0.060 to 0.066) | 0.194, 0.192 to 0.196 (0.194) | 0.196 (0.195 to 0.205) | 0.197 (0.196 to 0.202) | 0.198, 0.195 to 0.199 (0.198) | 1.02x | 3.12x |
| smollm2:135m prefill (181 tokens) | 18.66 (17.94 to 19.93) | 19.47 (18.76 to 19.66) | 42.6, 42.5 to 43.4 (42.6) | 42.9 (42.1 to 43.3) | 42.7 (41.8 to 42.9) | **54.4**, 53.7 to 54.5 (54.2) | **1.28x** | 2.79x |
| smollm2:135m decode (2 tokens) | 0.757 (0.756 to 0.768) | 0.771 (0.763 to 0.787) | 0.948, 0.943 to 0.973 (0.954) | 0.963 (0.946 to 0.978) | 0.959 (0.944 to 0.971) | 0.961, 0.951 to 0.964 (0.961) | 1.01x | 1.25x |

How to read it:

- **Prefill in turbo: 5.76x on granite3.1-moe:1b, 6.89x on smollm2:latest, 1.28x on smollm2:135m.** Each A/A control is within the
  other run's range (granite 39.9 and 40.2, smollm2 23.4 and 23.4, 135m 54.4 and 54.2; before: 6.90 and 6.95, 3.36 and 3.44, 42.6 and 42.6).
- **The switch puts it back**: with `VGPU_TURBO_PTX_PREFILL=0` the patched tree is the base tree's speed (7.08 against 6.90, 3.48 against
  3.36, 42.9 against 42.6; each inside the before runs' range or the control's, the 1 to 4% was not chased).
- **The matrix kernels give most of it on the Q8_0 models** (no elem: granite 32.4, smollm2 21.3); the element-wise kernels add the rest
  (granite 32.4 to 39.9, smollm2 21.3 to 23.4). On smollm2:135m, whose products are cuBLAS's and already on the host, the element-wise kernels
  are the whole gain (42.7 to 54.4).
- **Decode does not move** (1.01x to 1.02x): a decode step has no `mul_mat_q`, and 0031's `mul_mat_vec_q` is off under the wrapper's
  `VGPU_MEMO` in both trees (above). The decode numbers are the interpreter's.
- **Simple mode does not move** (before against after: 4.24 and 4.56, 2.24 and 2.26, 18.66 and 19.47, each inside the other's range or
  touching it); the proof below is the bit-level statement.
- **Texts**: smollm2:latest wrote the same 16 tokens in all 40 runs and smollm2:135m the same in all 40 (its decode request ends after 2
  tokens). granite3.1-moe:1b at 8 threads wrote 4 different texts across the 40 runs, in the base tree's variants as much as in the patched
  tree's (simple-before 2, turbo-before 2, turbo-before-control 4): the base tree does not repeat its own bits at 8 threads on this model,
  as on 0031's page at 14. That is why the text proof is at one thread, and the 8-thread proof is check mode.

## What is left

The same profile on the patched tree with `VGPU_TURBO_PTX_KERNELS=force` (so the host kernels run while the counters file is written; a taken
launch counts no instructions), 7 threads on vCPUs 1-7 while the one-thread proof ran on vCPU 0 (instruction counts do not depend on the thread
count or on timing; `prof-after-*.txt`). `force` also turns 0031's `mul_mat_vec_q` on, which takes 33 M of granite's and 44 M of smollm2:latest's off the "after" counts below (smollm2:135m has none);
without it the after counts would be 230 M and 347 M.

| | granite3.1-moe:1b | smollm2:latest | smollm2:135m |
| --- | ---: | ---: | ---: |
| warp instructions interpreted per prefill request, before | 1,674 M | 2,279 M | 308 M |
| after | 197 M (11.7%) | 303 M (13.3%) | 185 M (60.1%) |
| `flash_attn_ext_f16` + `flash_attn_stream_k_fixup` (round 19's decode part) | 44.5% | 51.0% | 60.2% |
| `unary_gated_op_kernel<silu>` | 18.3% | 17.5% | 6.8% |
| `rope_norm` (float and half out) | 17.5% | 22.5% | 8.6% |
| `k_bin_bcast<op_add>` with seven src1 (granite's expert sum) | 8.8% | - | - |
| `k_set_rows` | 4.7% | 9.0% | 1.7% |
| `mul_mat_vec_f` (135m's one-column products: the output row) | - | - | 22.6% |
| the rest (`mm_ids_helper`, `topk_moe`, ...) | 6.2% | 0.0% | 0.0% |

Every launch of the kernels this patch knows ran on the host (0 instructions in all 165 `mul_mat_q`, 165 fixups, 165 quantizers and every
`rms_norm`, `scale_f32`, `k_bin_bcast` with one src1 and conversion). Next by size: the two flash-attention kernels (half or more of what is
left on all three models), then silu and rope. With prefill at 40 and 23 tokens/s the request is now dominated by these kernels in the
interpreter plus per-launch cost; not measured separately here.

## Limits and what was not tested

- **One build.** Only Ollama v0.21.0's `cuda_v13` library (sm_86 PTX, the A10G's). Another Ollama or llama.cpp version, the `cuda_v12` backend,
  another card's PTX (a different `nsm` is fine: the partition is read from the grid; a different architecture's PTX has other fingerprints),
  other quantisations (Q4_K, Q4_0, ... have other `mul_mat_q` instantiations) get nothing. A new Ollama release needs the fingerprints read
  again (`scripts/r19/llamapre_fingerprint.cpp`) and the code checked against its kernels.
- **Counters are not produced** for a taken launch; any counter, trace or digest switch keeps the interpreter for the whole run.
- **0031 under the wrapper** is still off in this tree (above); the decode numbers here are therefore the interpreter's. Not measured: this
  patch together with 0031 turned on.
- **Host-GPU mode (0029, `VGPU_HOST_GPU`)** was not run with this patch.
- The AVX-512 path is what ran on this rig; the scalar path was run only by the unit test (`VGPU_TURBO_PTX_KERNELS_SCALAR=1`). No AVX2-only host,
  no Arm host.
- The row-check (`need_check`) forms of `mul_mat_q` never occurred in these three models (their row counts are multiples of 128); they are covered
  by the unit test only.
- `mmq_x` values that occurred on the models: 32, 40, 48, 80 and 112 (check mode) and 96 and 128 (the profiles before). The others are covered by the unit test (128, 24, 8) or by nothing but their fingerprints
  and the shared code.
- At 8 threads the base tree does not repeat its own bits between runs on granite (`turbo/docs/ergo-ptx.md`), so the full-text proof is at one
  thread; at 8 threads the proof is check mode (per launch).
- Other cards than `nvidia/a10g`, other models and longer prompts: not run. Timings are from one rig.
