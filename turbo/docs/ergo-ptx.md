# PTX-only binaries in turbo: Ollama (round 15, patch 0028)

Why: Ollama's `libggml-cuda.so` (llama.cpp's CUDA backend) ships PTX only, so every one of its kernels runs in the PTX interpreter. Rounds 9 and 10
(`turbo/docs/ergo-proxy.md`, sections 1 and 5) measured that turbo gave `granite3.1-moe:1b` nothing (prefill 8.2 tokens/s, decode 0.34 in both modes) and
profiled the decode step as about 48% PTX interpreter and about 40% simulated-memory look-ups. This page finds what the two halves really were on the
current tree, and gives turbo a fast path for both. Patch `turbo/patches/0028-ptx-fast-path.patch`, tests `turbo/files/tests/unit/test_turbo_mapped_lookup.cpp`
and `test_turbo_ptx_ops.cpp`, drivers `scripts/r15/ptx_ollama_ab.py` and `scripts/r15/ptx_same_bits.py`. Raw data: `docs/ergo-ptx-data/`.

**Result in one line: with the patch, turbo runs granite3.1-moe:1b 1.65x faster in prefill (7.0 to 11.6 tokens/s) and 2.4x faster in decode (0.29 to 0.69 tokens/s) on 14 vCPUs, and smollm2:135m
prefill 1.6x faster (42 to 68), with the same bits and counters as without it; simple mode is untouched.** It does not make the PTX interpreter itself faster than it was. See "Limits".

## Setup

AWS rig `i-0xxxxxxxxxxxxxxxx` (us-west-1), Xeon Platinum 8488C (Sapphire Rapids), 16 vCPU = 8 cores x 2 threads, nothing else running during the timed runs.
"Before" is `origin/r14-ergo-fold` at `a1144b51` (turbo patches 0001 to 0023), "after" is the same tree plus patch 0028; both built in the CI toolchain image
(`ghcr.io/pantheongpu/pantheonsim-ci:cuda13.0-30b119500e5a`, Release, `-DVGPU_LTO=OFF`). The folded r14 tree built without changes. Ollama v0.21.0 with its bundled CUDA 13 backend, the simulator's
`libcuda`, `libcudart`, `libcublas` and `libcublasLt` shims preloaded as `engine/tests/e2e/run_ollama.sh` does, simulated card `nvidia/a10g`, every layer on the simulated card
(`size == size_vram`). Requests as in rounds 9 to 12: a one-token warm-up that loads the model, a prefill request (long prompt, `num_predict=1`), a decode request (short prompt, 16 tokens),
greedy (temperature 0, top_k 1, seed 1); rates are Ollama's own (`prompt_eval_count / prompt_eval_duration`, `eval_count / eval_duration`).

## Where the time went (granite decode, turbo, before)

`perf record` of the whole server during one 8-token decode request, `scripts/r10/bucket.py` (`docs/ergo-ptx-data/prof-base-granite/`): 0.348 tokens/s,
**memory 45.6%, PTX interpreter 44.8%**, everything else under 3% each. Per decoded token the model runs 238 million warp instructions, 96% of them in one kernel,
ggml's `mul_mat_vec_q` for Q8_0 weights (about 119 warp instructions per warp: 16-bit and 32-bit global loads, `mov.b32` packing and unpacking of 16-bit halves,
`cvt.f32.f16` of the block scale, `dp4a`, `fma`).

1. **Memory.** llama.cpp's CUDA backend with Ollama allocates its buffers through the virtual-memory calls: `cuMemAddressReserve`, `cuMemCreate`, `cuMemMap`. The engine's
   per-thread memory of recent look-ups (`LookupMemory`, 8 entries, voided by any change to the tables) only ever remembered ordinary allocations. An access to a mapped address
   missed it every time, took the table lock (`BigReaderLock`) to find that it was not an ordinary allocation, and took it again in `resolve_mapped`. With 16 host threads
   that is two shared-lock round trips per load on one contended counter line. This, not the translation arithmetic, was the 45%.
2. **Interpreter.** The engine pre-decodes the common PTX instructions into `MicroOp`s (`src/ptx/ast.cpp`, `build_micro`) and runs them from a table; an instruction with no
   pre-decoded form goes through the general `step`/`dispatch` path, which costs several times more per instruction. In `mul_mat_vec_q` four instruction shapes had no
   pre-decoded form: `dp4a`, `mov.b32 %r, {%lo, %hi}` (pack), `mov.b32 {%lo, %hi}, %r` (unpack) and `cvt.f32.f16`. Together they were 11.5% of the decode samples in `dispatch` alone.
3. **False sharing.** After 1, `perf annotate` of `run_warp_until_yield` showed the time on the increments of the per-launch counters. The host threads' counter blocks (`LaunchStats`)
   sit next to each other in one `std::vector`, so neighbouring threads wrote the same cache lines.

## What patch 0028 does (turbo only)

| Part | Where | What |
| --- | --- | --- |
| Mapped look-ups | `src/core/memory.cpp` `find_ordinary_miss`, `include/vgpu/memory.hpp` | After the ordinary tables miss, a `cuMemMap` mapping is remembered in the per-thread look-up memory exactly like an ordinary allocation, if the access is wholly inside it and the mapping is the simple kind: the whole handle mapped from offset 0, readable and writable, host-backed (not imported, no file descriptor), no card copy valid. The entry carries the table epoch, so `cuMemUnmap`, `cuMemSetAccess`, `cuMemRelease`, a free or a new allocation voids it as it voids every other entry. Every other mapped access (partial mappings, offsets, read-only, card-resident) still takes `resolve()` as before. `VGPU_TURBO_MAPPED_LOOKUP=0` turns the part off. |
| Counter spacing | `src/exec/interpreter.cpp` `stats_stride` | The host threads' `LaunchStats` of one launch are placed at least 128 bytes apart (a stride in the same vector; the sum over threads is unchanged). |
| Four pre-decoded instructions | `include/vgpu/ptx/ast.hpp`, `src/ptx/ast.cpp` `build_micro`, `src/exec/interpreter.cpp` `micro_dp4a`, `micro_pack32`, `micro_unpack32`, `micro_cvt_f16` | `dp4a` (all four signedness forms), the two-way 32-bit `mov.b32` pack and unpack, `cvt.f32.f16`. Each writes the bits the general path writes (dp4a sums in 32 bits what the general path sums in 64 and truncates; the conversion uses the engine's own half table and the general path's NaN answer). |

All three are gated on `vgpu::simd::turbo::cpu_turbo_enabled()`: in simple mode `mapped_lookups_` is false, the stride is 1 and the four kinds are never decoded, so simple mode runs the
code it ran before. None of them is a numeric trade: the results and the per-launch counters are the same as without the patch (next section). They are in turbo because the layer's
rule is that the exact engine changes only upstream; the mapping part and the counter spacing would be equally valid in the public engine (`turbo/docs/upstream-sync.md`).

## Same bits

1. Unit tests (run on the rig in both modes, wired into the `turbo` workflow's "CPU turbo tests" step, each also with `VGPU_ENTERPRISE_MODE=turbo`):
   * `test_turbo_mapped_lookup`: two memory managers, one with the part on and one with it off, driven through the same random sequence of map (whole handle, part of a handle, read-only,
     no access), unmap, set-access and ordinary alloc/free over 8 slots of a reserved range, with scalar and batch loads and stores inside a mapping, across the line between two mappings,
     in reserved space with nothing mapped and beside ordinary allocations; every access must give the same value, the same error code and the same error text in both. Also: with a fault armed,
     a remembered mapping is never served after it changes, the default follows the mode, and worker threads using mapped memory while another thread churns the tables.
   * `test_turbo_ptx_ops`: one kernel of the four instructions (every signedness of dp4a, guarded and unguarded, a destination that is its own source, an immediate operand, a register nothing
     has written, `_` halves, `cvt.f32.f16` of all 65,536 halves) run with the fast paths and with `VGPU_FASTPATH=0`: same stored bytes and same counters (per-opcode counts included); the
     results against a host computation; and that the four kinds are decoded in turbo and not in simple.
2. Ollama, `scripts/r15/ptx_same_bits.py`: text, the log-probabilities of every produced token with its top 5 alternatives exactly as Ollama prints them, and a hash over every
   per-launch counter line (kernel, grid, instructions, loads, stores, bytes, sectors, requests), with `VGPU_THREADS=1`.

   | Model (prefill tokens, decode tokens) | Variant | Text | Log-probabilities (hash) | Launches | Warp instructions | Per-launch counters (hash) |
   | --- | --- | --- | --- | ---: | ---: | --- |
   | smollm2:135m (76, 1) | before, simple | "Once" | `c8081caafc42` | 2,553 | 600,858,462 | `e6d06b21eb1b` |
   | | before, simple, again | same | `c8081caafc42` | 2,553 | 600,858,462 | `e6d06b21eb1b` |
   | | **after, simple** | same | `c8081caafc42` | 2,553 | 600,858,462 | `e6d06b21eb1b` |
   | | before, turbo | same | `54e55adeec33` | 2,553 | 600,858,462 | `e6d06b21eb1b` |
   | | **after, turbo** | same | `54e55adeec33` | 2,553 | 600,858,462 | `e6d06b21eb1b` |
   | | after, turbo, `VGPU_FASTPATH=0` | same | `54e55adeec33` | 2,553 | 600,858,462 | `e6d06b21eb1b` |
   | granite3.1-moe:1b (104, 4) | before, simple | "Once upon a time" | `5373aa52935e` | 4,776 | 2,856,910,140 | `ed7cbc081407` |
   | | before, simple, again | same | `5373aa52935e` | 4,776 | 2,856,910,140 | `ed7cbc081407` |
   | | **after, simple** | same | `5373aa52935e` | 4,776 | 2,856,910,140 | `ed7cbc081407` |
   | | before, turbo | same | `5af6f5147eed` | 4,776 | 2,854,783,139 | `e1a4d35d57c4` |
   | | **after, turbo** | same | `5af6f5147eed` | 4,776 | 2,854,783,139 | `e1a4d35d57c4` |
   | | after, turbo, `VGPU_FASTPATH=0` | same | `5af6f5147eed` | 4,776 | 2,854,783,139 | `e1a4d35d57c4` |

   **After equals before in each mode, for both models: simple mode is untouched, and turbo with the patch gives the bits turbo gave without it** (and the bits of the general
   path, last row). Data: `docs/ergo-ptx-data/proof/same-bits.jsonl`, the log-probabilities themselves in `proof/work/logprobs-*.json`.

   `VGPU_THREADS=1` is needed for this comparison and is not a property of the patch: with several host threads the base tree does not repeat its own log-probabilities from run to run
   (round 9 saw the text differ between two simple-mode runs; here the first token's log-probability at 16 threads was -0.296, -0.277 and -0.373 in three runs of three variants,
   `docs/ergo-ptx-data/proof-threads16/`), the documented behaviour of blocks that meet on an atomic. With one thread the base tree repeats itself bit for bit (the `base-simple-again` row).
   Simple and turbo differ from each other in the log-probabilities before and after the patch alike (turbo's existing kernels, here the tensor-core path of prefill's `mul_mat_q`;
   for granite the instruction counts then differ too, the routing being data-dependent); the patch adds nothing to that difference.
3. The engine's own tests on a clean build of this branch (layer applied by `apply.sh` from the committed tree): the whole tree (engine, every shim, every test) builds from the committed layer.
   * The four new registrations (`test_turbo_mapped_lookup`, `test_turbo_ptx_ops` and their `_on` twins) pass, as do `test_memfast`, `test_fastpath`, `test_ptx_mem_runs`, the other `test_ptx*`,
     `e2e_vmm` and `e2e_vmm_granularity`.
   * `ctest` as registered (simple mode unless a test sets its own): of the 1,027 tests that finished, 949 passed, 69 were skipped by their own rules and 9 failed: `config_cli`, four `lint_*`
     and four `e2e_host_gpu_*stub`. The same 9 fail on the tree without the patch in this container (they need a git checkout or `--mode turbo`; none touches this patch). The run was stopped
     there: the last 70 were long CUTLASS and JIT end-to-end programs (one had run 20 minutes) and **did not run**.
   * As a stress of the turbo paths, the 304 unit-level tests (everything but `e2e_`, `amd_`, `lint_`, `bench_`) were also run with `VGPU_ENTERPRISE_MODE=turbo` forced on all of them, on the
     tree with and without the patch: 279 pass and the same 25 fail on both (tests of the exact engine's bits, `test_mma_fast`, `test_simd`, `test_fastpath`'s half-precision NaN case and the like,
     which are not meant to run under turbo and are not registered that way). Under turbo `e2e_host_gpu_vmm_stub` and `e2e_host_gpu_alt_stub` pass on both trees and
     `e2e_host_gpu_multi_stub` fails on both. Lists: `docs/ergo-ptx-data/ctest/`.

## Results

`scripts/r15/ptx_ollama_ab.py`, 5 runs of each variant in rotation (the order shifts by one every run, so no variant always follows the same one), a fresh server per run, the server
and so the simulator's threads pinned to 14 vCPUs (`taskset -c 0-6,8-14`, `VGPU_THREADS=14`; core 7/15 left to the driver and the system). The two turbo variants are each listed
twice: the second copy is the A/A control. Tokens/s, median (lowest to highest). Raw: `docs/ergo-ptx-data/ab/ab.jsonl`.

| Model | Phase | simple, before | simple, after | turbo, before | turbo, before (control) | turbo, after | turbo, after (control) | turbo after / before | turbo after / simple |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| granite3.1-moe:1b | prefill (244 tokens) | 6.87 (6.28 to 7.10) | 7.28 (6.60 to 7.42) | 6.92 (6.77 to 7.37) | 7.14 (6.34 to 7.42) | **11.59** (11.57 to 11.64) | 11.58 (11.53 to 11.62) | **1.65x** | 1.59x |
| granite3.1-moe:1b | decode (16 tokens) | 0.291 (0.248 to 0.305) | 0.313 (0.270 to 0.319) | 0.278 (0.270 to 0.307) | 0.293 (0.244 to 0.314) | **0.689** (0.687 to 0.689) | 0.687 (0.679 to 0.689) | **2.41x** | 2.20x |
| smollm2:135m | prefill (181 tokens) | 26.8 (26.2 to 27.3) | 26.3 (25.9 to 26.9) | 42.6 (40.3 to 45.3) | 41.7 (41.2 to 43.3) | **68.4** (68.4 to 68.9) | 68.3 (67.9 to 68.7) | **1.62x** | 2.60x |
| smollm2:135m | decode (1 token, see Limits) | 1.249 (1.239 to 1.261) | 1.244 (1.236 to 1.260) | 1.251 (1.242 to 1.253) | 1.252 (1.246 to 1.264) | **1.513** (1.498 to 1.525) | 1.512 (1.506 to 1.529) | **1.21x** | 1.22x |

"turbo after / before" divides by the mean of the two "before" medians (the control and its twin); "turbo after / simple" divides by the simple-after median.

Reading:

* **Turbo now moves the MoE model: prefill 7.0 to 11.6 tokens/s, decode 0.29 to 0.69.** Before the patch turbo and simple were the same speed on granite (as rounds 9 and 10 found).
* The A/A controls: the two "after" copies agree within 0.3%. The two "before" copies differ by up to 5% in the median and spread up to 29% from lowest to highest (granite decode); that is
  consistent with the contended table lock, and it is gone after the patch (lowest to highest under 2%).
* Simple mode is not changed by the patch: smollm2 is inside 2%, and granite's 6% to 8% sits inside the before-side spread just described (same code path, see "Same bits";
  the binaries differ only in layout).
* Rates here are a little below round 9's (8.2 and 0.34 for granite) because the server has 14 vCPUs, not 16. An unpinned single run on all 16 gave 7.90 / 0.323 before and
  13.02 / 0.775 after (`docs/ergo-ptx-data/quick3.jsonl`).
* Model load (the uncounted first request) fell from about 20 s to 13 s for granite in turbo.
* Text. smollm2: "Once" in all 30 runs. granite: every variant, before and after, simple and turbo, wrote one of the same few 16-token openings from run to run ("Once upon a time, in the
  vast and mystical realm of Eldoria" 17 of 30, "... realm of Draconia" 6, "In the vast expanse of the ancient world, there lived a" 2, and four others once or twice;
  `docs/ergo-ptx-data/ab/summary.txt`). Simple mode before the patch gave four different texts in five runs. That is the several-host-threads behaviour described under "Same bits",
  not something the patch adds; all are fluent text on the prompt.

## What is left (granite decode, turbo, after)

`docs/ergo-ptx-data/prof-step3-granite/`: PTX interpreter 75.8%, memory 6.5%, lane bookkeeping 6.0%, libc 5.0%, launch 4.4%. Inside the interpreter the profile is now flat:
`run_warp_until_yield` 18.8% (the loop over pre-decoded instructions and its counters), `exec_micro` 10%, `exec_ld` 6.9%, `load_batch` 4.7%, and no single instruction handler above 5%;
`dispatch` fell from 11.5% to 0.5%. The steps, one 8-token decode request each under `perf` (not the timed runs):

| Step | decode tokens/s | memory | PTX interpreter |
| --- | ---: | ---: | ---: |
| before | 0.348 | 45.6% | 44.8% |
| + mapped look-ups | 0.631 | 5.4% | 79.9% |
| + counter spacing | 0.677 | 5.8% | 78.3% |
| + four pre-decoded instructions | 0.793 | 6.5% | 75.8% |

Prefill (granite, 244 tokens, turbo, after; `prof-step3-granite-prefill/`): 62% of the warp instructions are `mul_mat_q` (the tensor-core `mma` kernel), 9% `quantize_mmq_q8_1`;
PTX interpreter 69% (flat: `run_warp_until_yield` 10.8%, lane flushes 8.2%, `exec_ld` 7.0%, `ldmatrix` 3.5%, `mma` tiles 1.5%), lanes 9.8%, launch 9.5%, memory 4.0%.

## Limits and what was not done

* **This does not make the PTX interpreter fast, it removes what was wasted around it.** After the patch three quarters of a decode step is the interpreter running about 119 pre-decoded
  warp instructions per warp of `mul_mat_vec_q`, at roughly 5 to 6 ns per warp instruction per thread. The next step of that size would be to recognise the whole kernel (or its inner loop) and run it as one
  host loop, or to translate PTX to the SASS tier's forms; neither is in this patch.
* The remembered mapping is the whole-handle read-write host-backed kind only (what llama.cpp makes). Partial or offset mappings, read-only mappings, imported handles and anything with a
  valid card copy still take the locked path. With a host GPU attached (`--host-gpu`), a mapping whose handle has a card copy is never remembered; that combination was not run here (no card on this rig; part 6 of the round covers the card).
* Only the four instructions `mul_mat_vec_q` needed were added. Other ggml kernels (prefill's `mul_mat_q`, the quantiser, flash attention) were profiled but have no single missing instruction of that weight.
* smollm2:135m on the simulator ends its answer after one token ("Once", `done_reason` stop) in both modes, with and without the patch, with the fast path off and with one thread; the same
  Ollama build on the host CPU writes "Once upon a time in the land of Eldoria, there" for the same request. So that is a wrong second token in the exact engine (a correctness bug outside this patch, not looked into
  here), and it makes the smollm2 decode row a one-token measurement. granite's 16 tokens read as before.
* Several host threads: the patch's own unit tests cover concurrent look-ups, but whole-model bit equality can only be shown at one thread (above).
* AMD (HIP) programs and SASS binaries do not go through any of this; they are unchanged.
