# PTX kernels run as host code in turbo: Ollama decode (round 17, patch 0031)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Why: after patch 0028 (`turbo/docs/ergo-ptx.md`) the PTX interpreter was 76% of an Ollama `granite3.1-moe:1b` decode step, with a flat profile: there was nothing
left to remove around the instructions, only the instructions themselves, at about 5.5 ns per warp instruction. 96% of a decode step's 238 million warp
instructions were one kernel, llama.cpp's `mul_mat_vec_q` for Q8_0 weights. This page removes the interpretation of that kernel. Patch
`turbo/patches/0031-ptx-host-kernels.patch`, code `turbo/files/include/vgpu/exec/ptx_host_kernels.inc`, test `turbo/files/tests/unit/test_turbo_ptx_kernels.cpp`,
drivers `scripts/r17/ptxjit_run.sh`, `ptxjit_same_bits.py` and `ptxjit_table.py`. Raw data: `docs/ergo-ptxjit-data/`.

**Result in one line: turbo decode goes from 0.79 to 4.15 tokens/s on granite3.1-moe:1b (5.2x) and from 0.37 to 3.87 on smollm2:latest (10.5x) on 14 vCPUs,
with the same result bytes as the interpreter (checked per launch on both models) and the same text and log-probabilities at one thread; prefill and
smollm2:135m do not move; simple mode is untouched.** A launch that is taken does not produce counters; see "Same bits" and "Limits".

## Setup

AWS rig `i-0xxxxxxxxxxxxxxxx` (us-west-1, c7i.4xlarge), Xeon Platinum 8488C (Sapphire Rapids), 16 vCPU = 8 cores x 2 threads, nothing else running during the
timed runs. "Before" is `origin/r15-ergo-fold` at `bffc61fc` (turbo patches 0001 to 0029), "after" is the same tree plus patch 0031 (branch `r17-ptxjit` at
`91a25a6`; the later commit `6ada653b` only adds `VGPU_MEMO` to the switches that keep the interpreter, and the timed runs were not repeated on it); both built in the CI toolchain image (`ghcr.io/pantheongpu/pantheonsim-ci:cuda13.0-30b119500e5a`, Release, `-DVGPU_LTO=OFF`). The stacked r15 tree
had not been built before this round: it built without changes, and the 37 tests of `.github/workflows/turbo.yml` pass on it with the patch
(`docs/ergo-ptxjit-data/ctest-new.txt`: 36 pass and `test_turbo_bf16` is "Not Run" because it had not been built; built and run at the end of the file, it passes.
`ctest-6ada653b-ptx-kernels.txt` is the kernel test again at the last commit). Ollama v0.21.0 with its bundled CUDA 13 backend, the simulator's shims preloaded as
`engine/tests/e2e/run_ollama.sh` does, simulated card `nvidia/a10g`, every layer on the simulated card. Requests as in round 15: a one-token warm-up that
loads the model, a prefill request (long prompt, `num_predict=1`), a decode request (short prompt, 16 tokens), greedy (temperature 0, top_k 1, seed 1); rates
are Ollama's own. Server pinned to 14 vCPUs (`0-6,8-14`), `VGPU_THREADS=14`.

Models: `granite3.1-moe:1b` (Q8_0 weights; round 15's model), `smollm2:latest` (1.7B, Q8_0, added this round because
it is a second model whose decode step is this kernel) and `smollm2:135m` (F16 weights: its products are `mul_mat_vec_f`, which this patch does not know; it is
in the table as the model the patch does nothing for).

## The two ways, and the one taken

The brief gave two ways: translate PTX kernels in general (to the tier, or to pre-decoded superblocks), or recognise the hot kernels whole and run host
code with the same bits.

A general translator has to keep the interpreter's per-lane model (32 lanes, divergence, `shfl.sync` across lanes, barriers between warps) and so keeps a
cost per warp instruction; pre-decoding more (0028 already pre-decodes the kernel's hot operations) removes dispatch, which the flat profile says is a small part
of the 5.5 ns. Its ceiling on this kernel is a small multiple. The kernel as a whole is something much simpler than its instructions: 128 threads each take an
8-byte slice of a 32-byte block, the integer dot products of a row are independent of the lane model, and the reduction is a fixed tree. Written as host code
it is two `vpmaddwd` and one `vfmadd` per block for 8 lanes at a time. So this patch takes the second way: **a kernel the layer knows whole is not
interpreted at all.**

What that costs is generality: one kernel (two forms) of one build is known today. The frame (identify by fingerprint, check, compute, prove with check
mode) is there for the next kernels; "What is left" lists them in order of what they would buy.

## What patch 0031 does (turbo only)

`Interpreter::launch_grid` asks `ptxk::try_launch` before it makes an interpreter. A launch is taken when all of this holds:

1. **The kernel is that kernel to the instruction.** Its name must be `mul_mat_vec_q<GGML_TYPE_Q8_0, 1, false>` or `<..., 1, true>` (the mangled names), and
   an FNV-1a fingerprint of its whole body (every instruction's text, guard and branch target, every parameter's size) must be the one of the build the code
   was written against: Ollama v0.21.0 `cuda_v13`, `0x2270f63e5f3de260` (plain) and `0x1cbf859b07b3daf7` (fused). Any other build of llama.cpp has another
   fingerprint and runs in the interpreter as before (the unit test changes one instruction and requires that).
2. **The launch is the ordinary one.** Block (32,4,1), a 32-lane warp, the default block order, no cooperative launch, no clusters, at most 2^28 rows.
3. **No diagnostic is on that reads what the host code does not produce** (the launch's counters) or that only the interpreter gives: `VGPU_COUNTERS`,
   `VGPU_COUNTERS_FILE` (`vgpu ncu`), `VGPU_MEMO`, `VGPU_TRACE`, `VGPU_KERNEL_DIGEST`, `VGPU_KERNEL_DIGEST_DUMP`, `VGPU_HOSTGPU_CAPTURE`, `VGPU_SASS_TRACE`,
   `VGPU_STRICT`, `VGPU_RACE`, `VGPU_MAX_STEPS`, the fault switches, lockstep.
4. **Every address is one the kernel's own loads and stores would be served from**: `MemoryManager::load_run` / `store_run` must give the whole of each
   input and output range (a fault armed, a host mapping, a range outside its allocation or a misaligned pointer does not). Index arithmetic must not wrap,
   the output must not overlap an input, and no two blocks may store to one element (the order of the blocks would show).

Otherwise the launch goes to the interpreter untouched, which then reports whatever the kernel meets where it meets it. Nothing is written to device memory
until every result of the launch is in hand.

What the host code computes, in the kernel's order:

- per thread (128 per block = row), `sum = fma.rn.ftz(mul.ftz(cvt.f32.f16(d_x), d_y), cvt.rn.f32.s32(dp4a(dp4a(0, v0, u0), v1, u1)), sum)` over the thread's
  blocks in rising order (thread `t` owns bytes `8*(t%4) .. +8` of blocks `t/4`, `t/4 + 32`, ...);
- per lane of warp 0, `((s0 + s1) + s2) + s3` over the four warps, then the five butterfly steps of `warp_reduce_sum`, all `add.ftz`;
- in the fused form: the bias (`add.ftz`), a second accumulation for the gate matrix, the gate's bias, and the activation. The activation (`ex2.approx`,
  `tanh.approx`, `div.approx`: the engine's model of the card's unit) is **not rewritten**: the kernel's own instructions for it, copied into a small
  synthetic kernel, are run by the interpreter over the rows' two sums on a private memory manager.

Rows are computed in parallel on the simulator's worker pool (chunks of 32 rows); AVX2 + FMA when the host has them (8 lanes at a time), a scalar path
otherwise (`VGPU_TURBO_PTX_KERNELS_SCALAR=1` forces it; CI runs the test both ways).

Switches (turbo; all default off except the feature itself): `VGPU_TURBO_PTX_KERNELS=0` turns the host kernels off; `=force` keeps them on under the
diagnostics of point 3; `=check` runs every launch both ways and compares, at the end of the launch, the bytes the interpreter stored with what the host code
computed (`CHECK-DIFFERENT` on stderr and in the log, and a count at exit); `VGPU_TURBO_PTX_KERNELS_TRACE=1` prints a tally at exit;
`VGPU_TURBO_PTX_KERNELS_LOG=<file>` writes a line per launch (a server that is killed prints no tally).

## Same bits

**Simple mode: untouched.** `try_launch` returns at once outside turbo, and the patch changes nothing else. Proof: unit tests in simple mode, and Ollama text,
log-probabilities and per-launch counters equal between the two trees (below).

**Turbo: the same result bytes as the interpreter, for every input. The launch's counters are not produced** (a taken launch reports its blocks and warps and
zero instructions and memory operations; the interpreter's counts depend on how it schedules the diverged lanes of the loop's tail). That is why any
switch that reads counters keeps the interpreter: with `VGPU_COUNTERS=1` or `vgpu ncu` a turbo run gives exactly the counters it gave before the patch.

Why the bytes are equal: every float operation in the host code is the IEEE operation the interpreter performs, with the engine's two rules applied on the
bits (a NaN result is `0x7FFFFFFF`; `.ftz` makes a subnormal operand or result the zero of its sign), in the same order and association; the integer part is
exact; the activation is the interpreter's own. There is no reassociation and no approximation, so there is no input for which a bit can differ.

How it was checked:

1. **Unit test** (`test_turbo_ptx_kernels`, in CI three ways: simple, turbo, turbo with the scalar path). It carries the two kernels' PTX as shipped, runs them
   in the interpreter and through the host path over many shapes and data (rows, columns not a multiple of the block size, `ids` indirection, channels,
   every fusion combination and activation, NaN, infinite and subnormal scales) and requires equal bytes; also one host thread, a changed build of the kernel
   (stays in the interpreter), an output inside an input (stays), each diagnostic (stays; `force` overrides), and check mode.
2. **Check mode on the real models, 14 threads** (`ptxjit_run.sh check`; every `mul_mat_vec_q` launch of a warm-up, a 120-word prefill and a 16-token decode
   request run both ways): granite 1,821 plain and 363 fused launches (with a gate), smollm2:latest 1,113 plain, 708 fused without
   a gate and 363 fused with one: **4,368 launches, every one `check-same`, none different** (`check.jsonl`, `hostkernels-summary.txt`). smollm2:135m has no
   such launch.
3. **One-thread proof on the real models** (`ptxjit_run.sh proof`, `VGPU_THREADS=1`, where the base tree repeats its own bits; text, top-5 log-probabilities
   of every token, and per-launch counters where they are produced): for each of the three models, the patched tree in simple mode equals the base tree in simple mode
   (text, log-probabilities, per-launch counters); in turbo the patched tree with counters on (444 launches kept in the interpreter by the diagnostic), with
   the host kernels off, and in check mode (444 `check-same`) equals the base tree in turbo in text, log-probabilities and per-launch counters; and with the
   host kernels really on (444 launches taken, no counters file) it equals the base tree in text and log-probabilities. 15 comparisons, all `SAME`
   (`proof.log`, `proof.jsonl`, `proof/`). For smollm2:135m the turbo comparisons hold with no launch taken.

`VGPU_KERNEL_DIGEST` cannot serve as the proof here: it does not cover memory mapped with `cuMemMap`, which is where llama.cpp keeps everything.

## Results

5 runs of each variant in rotation, server pinned to 14 vCPUs; tokens/s, median (lowest to highest). Each turbo variant was run twice: the second is the
A/A control. "after, off" is the patched tree with `VGPU_TURBO_PTX_KERNELS=0`. `docs/ergo-ptxjit-data/ab.jsonl`, `ab-table.md`.

| Model, phase | simple, before | simple, after | turbo, before | control | turbo, after, off | turbo, after | control | after / before | turbo after / simple |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| granite3.1-moe:1b prefill (244 tokens) | 7.94 (7.88 to 8.56) | 7.86 (7.12 to 8.34) | 13.19 (13.16 to 13.23) | 13.22 (13.15 to 13.24) | 13.14 (13.07 to 13.17) | 13.21 (13.19 to 13.28) | 13.25 (13.21 to 13.32) | 1.00x | 1.68x |
| granite3.1-moe:1b decode (16 tokens) | 0.332 (0.330 to 0.373) | 0.329 (0.278 to 0.357) | 0.794 (0.791 to 0.796) | 0.791 (0.789 to 0.793) | 0.786 (0.778 to 0.787) | **4.15** (3.93 to 4.20) | 4.16 (4.13 to 4.17) | **5.24x** | 12.6x |
| smollm2:latest prefill (180 tokens) | 4.31 (4.08 to 4.37) | 4.18 (4.06 to 4.24) | 6.48 (6.46 to 6.48) | 6.46 (6.46 to 6.47) | 6.43 (6.42 to 6.44) | 6.50 (6.48 to 6.51) | 6.50 (6.49 to 6.51) | 1.00x | 1.56x |
| smollm2:latest decode (16 tokens) | 0.115 (0.103 to 0.122) | 0.109 (0.101 to 0.114) | 0.368 (0.368 to 0.370) | 0.369 (0.367 to 0.370) | 0.367 (0.365 to 0.368) | **3.87** (3.85 to 3.89) | 3.85 (3.84 to 3.89) | **10.5x** | 35.6x |
| smollm2:135m prefill (181 tokens) | 32.7 (30.5 to 32.8) | 31.2 (30.7 to 32.8) | 80.2 (80.1 to 80.5) | 80.3 (80.1 to 80.5) | 79.9 (79.8 to 80.3) | 80.2 (80.0 to 80.3) | 80.2 (80.0 to 80.5) | 1.00x | 2.57x |
| smollm2:135m decode (2 tokens) | 1.430 (1.416 to 1.437) | 1.417 (1.403 to 1.436) | 1.745 (1.738 to 1.763) | 1.748 (1.743 to 1.757) | 1.748 (1.737 to 1.750) | 1.748 (1.743 to 1.760) | 1.752 (1.750 to 1.756) | 1.00x | 1.23x |

Reading it:

- The controls sit within 1% of their variants everywhere, so the two decode gains are far outside the noise. Prefill and smollm2:135m are unchanged to
  within that noise, as expected: none of their time is in this kernel.
- With the switch off the patched tree is 0.5 to 1% below the base tree in turbo (0.786 against 0.794 and 0.791 on granite decode, 13.14 against 13.19 and 13.22
  on prefill). That is at the edge of the control spread and was not investigated; it is not the path that runs by default.
- Simple mode, before against after, differs by 1 to 5% with ranges that overlap (simple mode's runs spread several percent on this rig); the patch has no code
  on that path beyond one test of the kernel's name length per launch.
- Texts: smollm2:latest and smollm2:135m wrote the same text in all 35 runs each. granite at 14 threads wrote 7 different 16-token texts across the 35 runs,
  in the base tree's variants as much as in the patched tree's (simple-before wrote 2, turbo-before 4): the base tree does not repeat its own bits at 14
  threads on this model (`turbo/docs/ergo-ptx.md`), which is why the text proof is at one thread.
- The decode request of smollm2:135m ends after 2 tokens ("Side task"), so its decode rate is a rate of two tokens.

## What is left (granite decode, turbo, after)

`perf record` of the server during one 16-token decode request with the patch (`docs/ergo-ptxjit-data/prof-hk-buckets.txt`, `scripts/r10/bucket.py`, single run,
about 4.2 tokens/s):

| Bucket | Share |
| --- | ---: |
| PTX interpreter (the kernels still interpreted) | 51% |
| launch path, of which the host kernel's rows 7.7% and its reduction 2.1% | 15% |
| libc (memcpy, malloc) | 12.7% |
| simulated memory | 7.6% |
| other engine code | 6.3% |
| Linux kernel | 4.1% |

The host kernel itself is now a tenth of the step. Per decoded token (`decode-kernels.txt`: counters of a 12-token request less those of a 4-token request,
over 8) the model makes 656 launches and 239 million warp instructions, of which `mul_mat_vec_q` was 229 million (95.8%) in 145 launches. What the interpreter
still runs is 10 million warp instructions in 511 launches:

| Kernel still interpreted | Share of the interpreter's instructions |
| --- | ---: |
| `flash_attn_stream_k_fixup<64, 4, 2>` (24 launches) | 39% |
| `flash_attn_ext_f16<64, 64, 4, 2>` (24) | 23% |
| `mul_mat_vec_f<float, float, 1, 256>` (24) | 8.7% |
| `quantize_q8_1` (145) | 8.5% |
| the rest (broadcast multiplies and adds, norms, scales, rope; about 290 small launches; and about 7% that is the difference between the two requests' prompts, not decode) | about 21% |

So the next steps for decode, in order: the two flash-attention kernels (62% of the instructions the interpreter still runs, which is half of the step's time), then
the per-launch cost of the hundreds of small launches (where the libc and memory shares above were not broken down further). Prefill is a different kernel family (`mul_mat_q<Q8_0, ...>`, 45 to 62% of
prefill instructions, and `quantize_mmq_q8_1`), not touched here, which is why prefill does not move.

## Side task: smollm2:135m stops after one token

On the simulator `smollm2:135m` writes "Once" and stops, in both modes, before and after this patch; the host CPU writes 12 tokens. Found, not fixed:
**with `OLLAMA_FLASH_ATTENTION=0` the simulator writes the CPU's text** ("Once upon a time in the land of Eldoria, there", 12 tokens, the same top alternatives
at each step; `docs/ergo-ptxjit-data/probe135.txt`, `scripts/r17/ptxjit_probe135.py`). With flash attention on (the default) it stops after "Once". `smollm2:latest` and granite write the CPU's text with flash attention on. So the
wrong second token comes from the flash-attention kernels in the shapes 135m gives them (`flash_attn_ext_f16<64,64,64,1>` / `<64,64,32,1>` and
`flash_attn_stream_k_fixup<64,64,1>` / `<64,32,1>`, 9 heads), in the interpreter, in simple mode too: an engine fidelity bug, not a turbo one. Not root-caused:
which instruction is wrong is not known, and no card was used to compare the kernel's output.

**Root-caused in round 23 (`turbo/docs/ergo-flash.md`, "smollm2:135m stops after one token: the cause"):** not flash attention. llama.cpp's fused
gate/up kernel `mul_mat_vec_f<half, float, 1, 160, true>` is launched with its output on its input; `GGML_CUDA_DISABLE_FUSION=1` gives the CPU's text.

## Limits and what was not tested

- **One kernel, one build.** Only `mul_mat_vec_q` for Q8_0 with one destination column, as compiled in Ollama v0.21.0's `cuda_v13` backend. Another Ollama
  or llama.cpp version, the `cuda_v12` backend, other quantisations (Q4_K and the others) and batched decode (`ncols_dst` above 1) have other fingerprints and
  get nothing; not tested which of them occur in practice. A new Ollama release needs the fingerprints (and the code, if the kernel changed) redone.
- **Counters are not produced** for a taken launch, so `vgpu ncu`, `VGPU_COUNTERS` and the other diagnostics turn the feature off for the run; the result
  cache (`VGPU_MEMO`) does so only while it can record launches: the `vgpu-enterprise` wrapper sets `VGPU_MEMO=1` in both modes, and on
  llama.cpp's virtual-memory pool the cache refuses every launch (`memo_untrackable`), so under the wrapper the host kernels are taken. Commit
  `6ada653b` had put `VGPU_MEMO` on the plain list, after the timed runs above, and from then until this rule (branch `r19-memo-0031`) no launch
  was taken under the wrapper (`turbo/docs/ergo-llamadec.md`, "The result cache").
- **Prefill is unchanged**, and so is any model whose decode products are not this kernel (`smollm2:135m`).
- **Host-GPU mode (0029, `VGPU_HOST_GPU`) was not run** with this patch; the launch is taken before the interpreter is made, and how that meets a part that
  sends PTX kernels to the card (round 17's part 4) is for the fold to check.
- AVX-512 is not used (the AVX2 path is what runs on this rig); a host without AVX2 was tested only through the forced scalar path of the unit test.
  Arm hosts take the scalar path; not built or run there.
- At 14 threads the base tree does not repeat its own bits between runs (`turbo/docs/ergo-ptx.md`), so the full-text proof is at one thread; at 14 threads the proof
  is check mode (per launch) and the equal texts of the timed runs.
- Other cards than `nvidia/a10g`, other models and longer generations: not run.
- Timings are from one rig.
