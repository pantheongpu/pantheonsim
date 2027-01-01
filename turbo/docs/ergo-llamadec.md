# More of llama.cpp's decode kernels as host code in turbo (round 19, part 3, patch 0039)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Why: after patch 0031 (`turbo/docs/ergo-ptxjit.md`) the kernels the PTX interpreter still ran in an Ollama `granite3.1-moe:1b` decode step were, by warp
instructions, `flash_attn_stream_k_fixup<64, 4, 2>` 39%, `flash_attn_ext_f16<64, 64, 4, 2>` 23%, `mul_mat_vec_f<float, float, 1, 256>` 8.7% and
`quantize_q8_1` 8.5%. This page runs three of them as host code with the interpreter's result bytes, makes recognising a kernel tolerant of the names a
rebuild changes (and nothing else), and finds and fixes why 0031 did nothing under the `vgpu-enterprise` wrapper. Patch
`turbo/patches/0039-ptx-host-kernels-dec.patch`, code `turbo/files/include/vgpu/exec/ptx_host_kernels_dec.inc` and `ptx_kernel_match.inc`, test
`turbo/files/tests/unit/test_turbo_ptx_dec.cpp`, driver `scripts/r19/llamadec_run.sh` (it calls `scripts/r17/ptxjit_same_bits.py` and
`scripts/r15/ptx_ollama_ab.py` unchanged). Raw data: `docs/ergo-llamadec-data/`.

**Result in one line: through the `vgpu-enterprise` wrapper with its defaults, turbo decode goes from 0.773 to 5.84 tokens/s on granite3.1-moe:1b
(7.6x; 1.41x over 0031 alone once 0031 is let run) and from 0.357 to 4.40 on smollm2:latest (12.3x; 1.20x over 0031 alone), on 14 vCPUs, with the
interpreter's result bytes (9,459 launches checked one by one on the two models) and the same text and log-probabilities at one thread; prefill,
smollm2:135m and simple mode do not move.** Most of the step from "before" is the result-cache fix: on `48eb98f2` no host kernel ran under the
wrapper. `flash_attn_ext_f16` is not done.

## Setup

AWS rig (us-west-1, c7i.4xlarge, `203.0.113.1`), Xeon Platinum 8488C (Sapphire Rapids), 16 vCPU = 8 cores x 2 threads, nothing else running during the
timed runs. "Before" is `origin/r15-ergo-fold` at `48eb98f2` (patches 0001 to 0035, 0031 included), "after" is branch `r19-llamadec` (0031's result-cache rule,
commit `83f83719`, and patch 0039). Both built on the rig (gcc 13, CUDA 13.0 headers, Release, `-DVGPU_LTO=OFF`). Ollama v0.21.0 with its bundled CUDA 13
backend, the simulator's shims preloaded, simulated card `nvidia/a10g`, every layer on the card, **every run through `vgpu-enterprise --mode simple|turbo` with
its defaults** (that includes `VGPU_MEMO=1`, see "The result cache"). Requests as in round 17: a one-token warm-up, a prefill request (long prompt,
`num_predict=1`), a decode request (short prompt, 16 tokens), greedy; rates are Ollama's own. Server pinned to 14 vCPUs (`0-6,8-14`), `VGPU_THREADS=14`.
Models: `granite3.1-moe:1b` and `smollm2:latest` (Q8_0) and `smollm2:135m` (F16).

## The result cache kept 0031 out (fixed)

`vgpu-enterprise` sets `VGPU_MEMO=1` in both modes (`src/mode.cpp`). The last commit of round 17 (`6ada653b`) put `VGPU_MEMO` on 0031's list of
diagnostics that keep the interpreter, after 0031's timed runs. So on `48eb98f2`, under the wrapper, **no host kernel was ever taken**: every
`mul_mat_vec_q` launch is logged `interpreter-diagnostic` and granite decode runs at the interpreter's rate. Measured through the wrapper, one run each, 8
decode tokens (`confirm.txt`):

| Tree | `mul_mat_vec_q` launches | decode tokens/s |
| --- | --- | ---: |
| `48eb98f2` (before) | 1,024 interpreter-diagnostic, 0 taken | 0.82 |
| `r19-memo-0031` (0031 with the rule below, nothing else) | all taken, none kept back | 4.41 |
| `r19-llamadec` (the rule and 0039) | all taken, and 1,024 `quantize_q8_1`, 171 `mul_mat_vec_f`, 168 fixup launches taken, none kept back | 5.99 |

The rule (the same as part 4's, `r19-llamapre`): `VGPU_MEMO` keeps the interpreter only while the cache can record launches. On memory it cannot track
(virtual-memory reservations and mappings, which llama.cpp's pool uses; handles, shared or peer memory: `MemoryManager::memo_untrackable`) it refuses every
launch and stores nothing (`memo.cpp`: "vmm-or-shared-memory"), so no cache entry can carry a taken launch's missing counters into a later run. It is a
separate commit on branch `r19-memo-0031` (`aeee56d2`, off `48eb98f2`: `ptx_host_kernels.inc`, a test in `test_turbo_ptx_kernels.cpp` that runs the kernel with
`VGPU_MEMO=1` on ordinary memory, where it stays, and with a device reservation, where it is taken with the same bytes, and the limits line of
`turbo/docs/ergo-ptxjit.md`), carried into this branch as `83f83719`. 0039's diagnostics are 0031's (`test_turbo_ptx_dec` checks the same two cases).

## What patch 0039 does (turbo only)

Three kernels, as Ollama v0.21.0's `cuda_v13` library has them, each written from its PTX instruction for instruction in the kernel's order:

| Kernel | What it is | How the host code runs it |
| --- | --- | --- |
| `flash_attn_stream_k_fixup<64, 4, 2>` | combines the partial results of a stream-k split of the attention | per block, 64 lanes, the PTX's loop over earlier blocks' partial maxima and sums; `ex2.approx` and `div.approx` through the engine's own unit model |
| `mul_mat_vec_f<float, float, 1, 256, false>` | an f32 matrix-vector product (granite's router) | 256 per-lane chains (AVX2, or scalar), then the kernel's butterfly over 8 warps and 24 zero slots |
| `quantize_q8_1` | f32 to q8_1 blocks of 32, one warp a block | per warp, the kernel's 32-lane max and sum butterflies, `div.approx`, the `add.rz` round-half-away and `cvt.rzi`, the half stores |

The engine's helpers the interpreter uses for `max`, `abs`, `ex2.approx`, `div.approx`, rounding and float-to-integer conversion are called, not copied:
patch 0039's only engine hunk makes a `ptxk::Engine` struct a friend of `Interpreter` (`src/exec/interpreter.cpp`, two lines), plus the two `add_test`
twins in `CMakeLists.txt`. A launch is taken only when every lane of a working warp is active, no divisor is zero, every address is one `load_run` /
`store_run` serves, no two blocks write one byte and no block reads what another writes; nothing is stored before the whole launch is computed.
`quantize_q8_1` is taken when `ne0 % 32 == 0` and the grid's x is a multiple of 32. Switches are 0031's (`VGPU_TURBO_PTX_KERNELS=0|force|check`,
`_TRACE`, `_LOG`); `VGPU_TURBO_PTX_KERNELS_DEC=0` turns off only 0039's three. The log now says which diagnostic kept a launch back.

**`flash_attn_ext_f16` is not done.** Its PTX for this instance is 4,783 lines: 48 `mma.sync` of each of two forms, 48 `ldmatrix` of each of two forms,
48 `movmatrix`, 102 `cp.async`, 33 barriers. The interpreter's `mma` is reusable (`simd::kernels().hmma`), but a literal translation of the rest with
the interpreter's bytes did not fit this round next to the proof and the A/B. It is the next step for granite (about half of what the interpreter still
runs per token, see "What is left"); for `smollm2:latest` the next step is `flash_attn_ext_vec<64, 1, F16, F16>` (2,319 lines, no `mma`).

## Recognising a kernel across builds

0031 knew a kernel by its mangled name and an FNV-1a hash of its instructions' text. That text carries names a compiler makes up per build. The two
copies of the fixup kernel in one `libggml-cuda.so` (two translation units) already differ in their label numbers. `ptx_kernel_match.inc` hashes what decides
behaviour and nothing else (the canonical print):
- every parameter's size in order, and the number of instructions;
- each instruction's text with registers of nvcc's classes (`%r %rd %rs %f %fd %p %h %hh %rq`) renamed by order of first appearance, branch labels
  replaced by the target's index, parameter names by their position, and `_INTERNAL_<8 hex>_` / `_cu_<8 hex>` translation-unit hashes removed;
- everything else verbatim: opcodes, types, immediates, offsets, special registers, shared variable names, the instruction order.

So renaming is tolerated, and any change to code makes another print: the kernel then stays in the interpreter. 0031's two kernels use the same
identity now; their canonical prints replace the raw ones.

**Measured across real builds** (`identity.txt`). Each library's sm_86 PTX was pulled with `cuobjdump`, and the canonical print of each of the five
kernels was read with the test's print mode. Ollama v0.20.7 and v0.21.1 were downloaded from GitHub releases (binaries only, tarballs' sha256 equal to the
release's `sha256sum.txt`). The libraries all differ as files.

| Library | fixup | `mul_mat_vec_f` | `quantize_q8_1` | `mul_mat_vec_q` (2 forms, 0031) | `flash_attn_ext_vec` (not taken) |
| --- | --- | --- | --- | --- | --- |
| v0.21.0 `cuda_v13` (the reference) | known | known | known | known | (print 0x593bd324b5873ccf) |
| v0.21.1 `cuda_v13`, v0.20.7 `cuda_v13` | same text: taken | same text: taken | same text: taken | same text: taken | same text |
| v0.21.0 `cuda_v12`, v0.21.1 `cuda_v12` (nvcc 12, PTX ISA 8.7) | same text: taken | same text: taken | **other code: falls back** | **text differs, same canonical print: taken** | text differs, same canonical print |

- Across three Ollama releases built with CUDA 13 these kernels' text did not change at all, so there the tolerance was not needed.
- The CUDA 12 backend is a real test. `mul_mat_vec_q` (both forms) and `flash_attn_ext_vec` differ in register numbering and in comment lines. 0031's raw
  hash would have refused them; the canonical print takes them.
- `quantize_q8_1` under CUDA 12 is different code: the round-half-away is `and.b32`/`or.b32` on the bits plus `add.rz`, where CUDA 13 writes `copysign.f32`.
  Possibly the same value for every input, but it is not the same instructions, so it falls back. That is the intended line.
- **A real run with the second build** (v0.21.1's `ollama` and its `cuda_v13` library, granite, 6 threads, through the wrapper; `build2.jsonl`,
  `build2-summary.txt`): with the host kernels on, every launch of the five kernels was taken (360 fixup, 363 `mul_mat_vec_f`, 1,821 + 363
  `mul_mat_vec_q`, 2,184 `quantize_q8_1`), and in check mode all 5,091 were `check-same`. The same counts as v0.21.0, as expected from identical text.
- **The `cuda_v12` backend could not be run**: the simulator's shims on this rig are built for CUDA 13 (`libcudart.so.13`, `libcublas.so.13`), and with
  `OLLAMA_LLM_LIBRARY=cuda_v12` Ollama found no GPU and ran on its CPU backend (those three runs are kept in the data as such and say nothing about
  0039). So for CUDA 12 the evidence is the print comparison above, not a run.

In the unit test, `renamed_registers_and_labels_are_the_same_kernel` renumbers the registers and labels of the module and checks the three prints are
unchanged and that the fixup and quantize launches are taken with the same bytes. `a_changed_kernel_stays_in_the_interpreter` changes one immediate in
each kernel (quantize's 127 to 126, `mul_mat_vec_f`'s first butterfly step 16 to 8, the fixup's -20 threshold to -21) and checks each makes another
print and runs in the interpreter.

Not tested: a newer nvcc that schedules the same source differently (expected: another print, falls back); llama.cpp builds outside Ollama.

## Same bits

**Simple mode: untouched.** `try_launch` returns at once outside turbo.

**Turbo: the same result bytes as the interpreter; a taken launch does not produce counters** (as in 0031). Any switch that reads counters keeps the
interpreter.

How it was checked:

1. **Unit test** `test_turbo_ptx_dec`, in CI three ways (simple, turbo, turbo with the scalar path; `.github/workflows/turbo.yml`). It carries the three
   kernels' PTX as shipped, runs them in the interpreter and through the host path, and requires equal bytes: 48 fixup cases (35 of which do fixups), the
   `mul_mat_vec_f` and `quantize_q8_1` shapes with NaN, infinite, subnormal and all-zero inputs. It also covers one host thread, renamed registers and
   labels (taken), changed code (falls back), an output inside an input (falls back), each diagnostic including `VGPU_MEMO` on ordinary memory (falls back;
   `force` overrides), `VGPU_MEMO` with a device reservation (taken), and check mode. On the rig, the 37 tests of the workflow's CPU turbo step pass on
   the patched tree before the cache rule (`ctest-new.txt`; `test_turbo_bf16` built and run separately at the end, as the workflow adds it only when
   present). On the final tree (`ctest-final.txt`), 36 pass and `test_turbo_ptx_card` (0032's, which this branch does not touch) failed once. Run 6
   times by hand it fails 2 of 6 on this branch and 2 of 6 on `48eb98f2`, so it is a flaky check (`out[0] == out[1]`) that the base tree has too.
2. **Check mode on the real models, 14 threads** (`llamadec_run.sh check`): every launch of the known kernels in a warm-up, a 120-word prefill and a
   16-token decode request, run both ways and compared (`check.jsonl`, `check-summary.txt`). granite: 360 fixup, 363 `mul_mat_vec_f`, 2,184
   `quantize_q8_1`, 1,821 + 363 `mul_mat_vec_q`. smollm2:latest: 2,184 `quantize_q8_1`, 1,113 + 1,071 `mul_mat_vec_q` (this model has no fixup or
   `mul_mat_vec_f` launch). **9,459 launches, every one `check-same`, none different.** smollm2:135m has no launch of these kernels.
3. **One-thread proof** (`llamadec_run.sh proof`, `VGPU_THREADS=1`, where the base tree repeats its own bits; text, top-5 log-probabilities of every
   token of a prefill and a 4-token decode request, and per-launch counters where they are produced; `proof.log`, `proof.jsonl`). For each of the
   three models:
   - the patched tree in simple mode equals the base tree in simple mode (text, log-probabilities, per-launch counters);
   - in turbo, the patched tree with counters on (the launches kept in the interpreter by the diagnostic: 1,035 on granite, 888 on smollm2:latest),
     with the host kernels off, and in check mode (1,035 and 888 `check-same`) equals the base tree in turbo in text, log-probabilities and
     per-launch counters;
   - with the host kernels really on (1,035 and 888 launches taken, no counters file) it equals the base tree in text and log-probabilities, and so
     it does with `VGPU_MEMO_VERIFY=1` (the result cache's hits run again and compared).

   18 comparisons, all `SAME`. smollm2:135m has no launch of these kernels, so its turbo comparisons hold with nothing taken.

## Results

5 runs of each variant in rotation, server pinned to 14 vCPUs, every variant through `vgpu-enterprise` with its defaults; tokens/s, median (lowest to
highest). "before" is `48eb98f2` and was run twice (the second is the A/A control), and once with `VGPU_MEMO=0` ("before, no memo": what 0031 gave
before the cache kept it out). "after, 0031 only" is the patched tree with `VGPU_TURBO_PTX_KERNELS_DEC=0` (0031's kernels and the cache rule, not
0039's three). "after" was run twice. `ab.jsonl`, `ab-table.md` (`scripts/r19/llamadec_table.py`).

| Model, phase | simple, before | simple, after | turbo, before | control | before, no memo | after, 0031 only | turbo, after | control | after / before | after / 0031 only | turbo after / simple |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| granite3.1-moe:1b prefill (244 tokens) | 7.99 (6.95 to 8.58) | 7.83 (7.05 to 7.84) | 13.16 (12.94 to 13.18) | 13.18 (13.03 to 13.23) | 13.29 (12.87 to 13.33) | 13.27 (12.89 to 13.31) | 13.23 (12.81 to 13.30) | 13.29 (12.92 to 13.32) | 1.00x | 1.00x | 1.69x |
| granite3.1-moe:1b decode (16 tokens) | 0.335 (0.278 to 0.372) | 0.333 (0.273 to 0.334) | 0.773 (0.771 to 0.791) | 0.788 (0.772 to 0.791) | 4.25 (3.97 to 4.29) | 4.15 (3.94 to 4.21) | **5.84** (5.65 to 5.86) | 5.83 (5.65 to 5.87) | **7.56x** | **1.41x** | 17.5x |
| smollm2:latest prefill (180 tokens) | 4.16 (3.85 to 4.23) | 4.15 (4.06 to 4.20) | 6.28 (6.23 to 6.29) | 6.28 (6.23 to 6.29) | 6.34 (6.31 to 6.37) | 6.37 (6.32 to 6.37) | 6.36 (6.33 to 6.38) | 6.36 (6.35 to 6.37) | 1.01x | 1.00x | 1.53x |
| smollm2:latest decode (16 tokens) | 0.106 (0.091 to 0.117) | 0.112 (0.106 to 0.118) | 0.357 (0.354 to 0.358) | 0.357 (0.354 to 0.359) | 3.72 (3.70 to 3.76) | 3.68 (3.66 to 3.70) | **4.40** (4.37 to 4.44) | 4.42 (4.40 to 4.45) | **12.3x** | **1.20x** | 39.2x |
| smollm2:135m prefill (181 tokens) | 31.2 (30.0 to 31.5) | 30.5 (28.7 to 31.2) | 76.9 (75.6 to 77.1) | 76.9 (76.7 to 77.0) | 77.0 (76.7 to 77.1) | 76.6 (75.7 to 77.0) | 76.7 (76.4 to 76.9) | 76.4 (76.1 to 76.8) | 1.00x | 1.00x | 2.52x |
| smollm2:135m decode (2 tokens) | 1.384 (1.377 to 1.395) | 1.386 (1.369 to 1.391) | 1.699 (1.684 to 1.711) | 1.699 (1.681 to 1.706) | 1.703 (1.693 to 1.709) | 1.694 (1.691 to 1.700) | 1.693 (1.686 to 1.707) | 1.684 (1.680 to 1.707) | 1.00x | 1.00x | 1.22x |

Reading it:

- The controls sit within 2% of their variants (decode: 0.773 against 0.788, 5.84 against 5.83, 0.357 against 0.357, 4.40 against 4.42), so every decode
  gain here is far outside the noise. Prefill and smollm2:135m stay within it.
- The step from 0.77 to 4.15 on granite (0.357 to 3.68 on smollm2:latest) is 0031 being allowed to run (the cache rule). "Before, no memo" (4.25 and
  3.72) shows that 0031 gave the same before the cache kept it out; the patched tree with 0039 off is within 1 to 3% of it (4.15 against 4.25, 3.68 against 3.72).
- 0039's own share: 4.15 to 5.84 on granite (1.41x: the fixup, `mul_mat_vec_f` and `quantize_q8_1`), 3.68 to 4.40 on smollm2:latest (1.20x: only
  `quantize_q8_1`, as this model has neither of the other two).
- Simple mode, before against after, differs by 0.1 to 6% with overlapping ranges (simple mode spreads several percent on this rig); the patch has
  no code on that path beyond `try_launch`'s first test, and the one-thread proof shows its bits are unchanged.
- Texts: smollm2:latest and smollm2:135m wrote the same text in all 40 runs each. granite at 14 threads wrote 6 different 16-token texts across the
  40 runs, in the base tree's variants as much as in the patched tree's (simple-before 2, turbo-before-control 3); as in round 17, the base tree does not
  repeat its own bits at 14 threads on this model, which is why the text proof is at one thread.
- smollm2:135m's decode request ends after 2 tokens (round 17's "Side task"), so its decode rate is a rate of two tokens.

## What is left (granite decode, turbo, after)

From 0031's per-token count (`docs/ergo-ptxjit-data/decode-kernels.txt`, same build and kernels): the interpreter ran 10.02 million warp instructions per
token outside `mul_mat_vec_q`. The fixup (3.93 M), `mul_mat_vec_f` (0.87 M) and `quantize_q8_1` (0.85 M) are now host code. That leaves about 4.4 M:
`flash_attn_ext_f16` 2.27 M (about half), then the broadcast multiplies and adds, norms, scales and rope (about 290 small launches a token). This is
derived from round 17's counts, not counted again.

## Limits and what was not tested

- **`flash_attn_ext_f16` (the brief's second kernel) is not done**, and neither is `flash_attn_ext_vec` (smollm2:latest's attention). They are the
  largest part of what the interpreter still runs in decode on these two models.
- **Three kernels of one build family.** The prints are of Ollama v0.21.0's `cuda_v13` library; v0.20.7 and v0.21.1 (`cuda_v13`) have the same text
  and were taken in a real run (v0.21.1). The `cuda_v12` backend was compared by print only (shims for CUDA 12 not built here): `quantize_q8_1` is
  different code there and would stay in the interpreter, the other kernels would be taken. llama.cpp builds outside Ollama, other nvcc versions,
  other head sizes or GQA ratios (other template instances: `flash_attn_stream_k_fixup<64, 4, 2>` only, `mul_mat_vec_f` only for f32 with one column):
  not tested; they get another name or print and stay in the interpreter.
- **Counters are not produced** for a taken launch (as in 0031), so `vgpu ncu`, `VGPU_COUNTERS` and the other diagnostics keep the interpreter. The
  result cache keeps it only on memory it can track; on llama.cpp's VMM pool it records nothing either way. The cache with a taken launch on ordinary
  memory is not something any run here did (the rule keeps the interpreter there).
- **Host-GPU mode** (0029, `VGPU_HOST_GPU`) was not run with this patch.
- AVX-512 is not used; the AVX2 path ran on this rig, the scalar path only in the unit test (`_on_scalar`). Arm hosts: not built.
- Only the simulated `nvidia/a10g`, three models and short requests. Timings are from one rig.
- At more than one thread the base tree does not repeat its own bits (`turbo/docs/ergo-ptx.md`), so the text proof is at one thread and the 14-thread proof
  is check mode.
