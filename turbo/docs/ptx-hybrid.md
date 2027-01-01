# The PTX hybrid: translated host code for the long tail (round 23, patch 0051)

Round 19's prototype (`origin/r19-ptxtr`, `docs/ptx-translator.md`, patch 0045, not folded) translated a whole PTX kernel to C++ and ran
it instead of the interpreter. It kept the bits and was 3.2x to 5.0x faster than the interpreter, but 12x to 27x slower than 0031's
hand-written host code, and it refused any kernel with one instruction outside its set. Its recommendation was a hybrid: translate what
the translator handles, hand everything else back to the interpreter, and keep hand-written code for the few kernels that carry the time.
This page is the hybrid's first milestone. Patch `turbo/patches/0051-ptx-hybrid.patch`, code `turbo/files/include/vgpu/exec/ptx_hybrid.inc`,
test `turbo/files/tests/unit/test_turbo_ptx_hybrid.cpp`, drivers in `scripts/r23/`, data in `docs/ptx-hybrid-data/`.

Measured on the round 23 rig (us-west-2 g5.2xlarge, 8 vCPUs, 32 GiB; the A10G not used, `VGPU_HOST_GPU=off`), Ollama v0.21.0's cuda_v13
sm_86 PTX, a pack of the 22 kernels the three models launch:

* **Synthetic kernels** (the test's ggml and Inductor kernels, 5 alternating rounds, A/A within 1.7% except one at 6%, the same bits in
  every run): translated code is 1.29x to 6.40x faster than the interpreter on one host thread and 1.26x to 2.87x on eight. 0031/0040's
  hand-written host code, where it exists, is still 7.4x to 36x faster than translated code.
* **Coverage on Ollama** (the launches the interpreter runs after the hand-written kernels): translated code is available for 90% to
  100% of those launches, covering 67% to 100% of the interpreter's time in that tail, with 70% to 87% of their warp instructions
  inline (translation on every launch). The only kernels refused are `flash_attn_ext_f16`'s two largest instantiations (over the
  6000-instruction limit). Over the whole sm_86 PTX of the library, 88.4% of 3.57 M static instructions have inline code.
* **Ollama tokens/s, final build** (5 runs, 8 threads, medians, ranges within 1%), against turbo before 0051:

  | Model | Prefill | Decode |
  | --- | ---: | ---: |
  | granite3.1-moe:1b | +1.8% | +0.2% |
  | smollm2:latest | +1.6% | +1.6% |
  | smollm2:135m | +15.3% | +18.9% |

  The measured rule keeps the interpreter where translated code is slower (`flash_attn_ext_f16`, `flash_attn_ext_vec`, `topk_moe` in
  some launch sizes). The long tail's interpreter seconds fell 9% (granite), 11% (smollm2:latest) and 17% (135m) in one prompt.
* **Qwen4's Triton long tail** (the Hub's fla kernels at Qwen4-35B-A3B's shapes, synthetic tensors, developer JIT): every launch
  translated, 72% of warp instructions inline, same bits; ops 1.02x to 1.25x faster with the translation always on, 1.00x to 1.06x with the
measured rule in these 6-launch processes (they spend their time in `tl.dot`'s `mma`, a call-out).
* **Same bits**: simple mode keeps its tokens, logprobs and per-launch counters; turbo with translated code on every launch keeps turbo's
  tokens and logprobs (one host thread, three models). Checking every launch found one difference in 23 runs, which turned out to be
  memory written by another block during the launch (below).

The long tail is a small part of an Ollama run here: the interpreter's whole share in the profile runs was 8.0 s to 12.1 s per prompt
(prefill of 105 to 244 tokens plus 16 decode tokens), so a large speed-up of that tail moves tokens/s by a few percent, except for the
135m model, whose time is mostly long-tail `mul_mat_vec_f` and `flash_attn_stream_k_fixup`.

## Design

### The interpreter stays the driver

The prototype had its own scheduler, barrier and divergence code beside the interpreter's. The hybrid has none. The interpreter's warp loop
(`run_warp_until_yield`) asks `ptxhyb_enter()` where it would ask `run_micro_batch()`. When the warp is on one path and the instruction at
its pc has inline code, the kernel's translated `run()` starts at that pc. It works on the interpreter's own `Warp` in place: the 32-bit and
64-bit register files, the predicate masks and the written flags. Scheduling, divergence, reconvergence, barriers, the store gate, turns,
exits and errors stay the interpreter's code.

* **Every instruction is covered.** An instruction with no inline code is a **call-out**. The translated code hands that one instruction to
  the interpreter, using the loop's own dispatch (`exec_micro`, then `step_mem`, then the fast paths, then `step`), and goes on at the next
  pc if the warp is still on one path, ready, at pc + 1, with the same lanes, not yielding and not retrying. Otherwise (a branch that split
  the warp, a barrier, an exit, a yield) the region ends and the loop carries on from the state the interpreter left. No kernel is refused
  because of one instruction. The inline set decides only the speed.
* **Bookkeeping is `run_micro_batch`'s.** The region's length is bounded by the step budget, the slice and the next progress report. Steps,
  the clock, `instructions` and `thread_instructions` are counted as the loop counts them. A backward branch yields after `kLongTurn`
  instructions as the loop does. A global store while the store gate is armed ends the region before the store, where the loop would end
  the turn.
* **Registers.** A source register or guard predicate that nothing has written makes the instruction a call-out (the interpreter reads
  zeros or reports it). A first write that leaves lanes out zero-fills the register first, `dst32`'s rule.
* **Memory.** A global or generic access reads or writes one 64 KiB chunk of an ordinary allocation directly
  (`MemoryManager::view_window`, new in this patch: what `load_batch` and `store_batch` do there) when every active lane is inside it,
  aligned. Each memory instruction keeps one window per warp slot (32 slots, by the warp's first thread), because the warps of a block
  interleave and one shared window was refilled at every turn. Anything else is a call-out: another chunk on the first miss refills the
  window, and faults, host mappings,
  external, uniform, untouched and card-resident memory all go through the engine's own path and errors. Shared memory is the block's buffer
  when every lane is inside it; a shadowed buffer or an armed shared fault is a call-out.

### Same bits

Each inline instruction is the interpreter's rule for it: the prototype's per-instruction rules (canonical NaN results, `.ftz`, PTX
`min`/`max` NaN rules, shift clamps, integer-to-float through double, exact `cvt.f32.f16`, `dp4a` byte products, the shuffle of
`micro_shfl32`'s fast form). It is compiled with `-ffp-contract=off` and without `-ffast-math`. Inline today: the pre-decoded micro forms
(32-bit and 64-bit integer arithmetic except division, `mad.lo`, moves, `selp`, `setp` except f64, f32 `fma` and arithmetic, funnel shifts,
`mul.wide`/`mul.hi`, `cvt` integer and f32 forms, sign, popc/clz, `dp4a`, the 16-bit forms, pack/unpack, `cvt.f32.f16`, special registers,
`ld.param`, predicate logic, `shfl.sync` with a full mask), uniform branches, global/generic/shared loads and stores (one to four elements),
`mov` of a shared symbol, `cvta.to.global`, f32 `add`/`sub`/`mul`/`min`/`max`/`div.rn` from the AST.

**The first launch of every translated kernel is checked.** Each inline instruction runs translated; its results are put aside, the warp
is put back, and the interpreter runs the instruction. The two must agree on every destination lane and written flag, every stored byte
and the next pc. The interpreter's result is the one kept. Any difference turns the kernel's translation off for the process, with one
line on stderr (`[vgpu][turbo] ptx hybrid CHECK: ...`). `VGPU_TURBO_PTXHYB_CHECK=<n>|all|0` sets how many launches are checked (default 1).
A checked instruction costs roughly ten times an interpreted one, so a checked launch checks its first 64 blocks and its last 8
(`VGPU_TURBO_PTXHYB_CHECK_BLOCKS=<n>|all`); the other blocks of that launch run translated unchecked. Before this limit, the first
Ollama prompt with checks spent most of its time in checks of a few large launches.

A load that differs is read again by the translated code after the interpreter's read. If the second read agrees with the interpreter,
or differs from the first translated read, the memory changed under the reads (blocks of one launch run on several host threads in turbo
and may talk through global memory): a race, not the translation, which would read the same wrong bytes twice. It is counted and the
check goes on. A difference that survives turns the kernel off. Ollama hit this (below).

### The measured rule: translated code only where it is faster

Translated code is not faster for every kernel. On Ollama, `flash_attn_ext_f16`, `flash_attn_ext_vec` and `topk_moe` ran 0.73x to 0.92x of
the interpreter with it (the table below): kernels dominated by call-outs (`mma`, `ldmatrix`, f16x2 arithmetic) pay the region entry and
exit for every few instructions. So by default (`VGPU_TURBO_PTXHYB_RULE=measure`), after the checked launches a kernel's launches
alternate, translated first, between its translated code and the interpreter, until each side has 3 launches and 60,000 warp
instructions (or 32 launches). Then the side with fewer seconds per warp instruction (sum over sum) keeps it for the process; keeping the
interpreter is logged. The decision is per size class of launch (the thread count by powers of four): a first version decided once per
kernel, on prefill's large launches, and then ran decode's small launches of `rope_norm` or `k_bin_bcast` translated, where they were
slower. `VGPU_TURBO_PTXHYB_RULE=always` keeps the translation. Both sides keep the bits, so
the rule changes only speed. Its cost is the slower side's share of the sampled launches (6 to 64 per kernel and class).

### Not reproduced, so diagnostics keep the interpreter

The per-class and per-opcode instruction counts and the memory counters are not kept by translated code; `instructions` and
`thread_instructions` are exact. So a launch with a diagnostic that reads them (`VGPU_COUNTERS`, MEMO on trackable memory, trace, strict,
race, `max_steps`, faults, lockstep: `ptxk::diagnostic_on`, as for 0031) keeps the interpreter, as do cooperative launches, clusters,
ordered launches, device functions and warp widths other than 32. Simple mode never enters it.

### Where the code comes from: a pack, no compiler at run time

The translation of a kernel is a pure function of its PTX and of the emitter's version. Its key is a hash of `kGenVersion`, the generated
header and the generated body. The product would ship a **pack**: a shared object built at build time from a corpus of known kernels
(Ollama's ggml-cuda kernels, Triton builds), with `ptxhyb_abi()` and `ptxhyb_find(key)`. It is looked up at `VGPU_TURBO_PTXHYB_PACK`, or
`libvgpu_ptxhyb_pack.so` next to the library (found with `dladdr`). It is built for x86-64-v3 and loaded only on CPUs with AVX2 and FMA.
A kernel not in the pack stays in the interpreter. Nothing is compiled at run time unless a developer asks: `VGPU_TURBO_PTXHYB_JIT=1`
(background thread) or `=sync` runs a C++ compiler on the machine (`VGPU_TURBO_PTXHYB_CXX`, default `c++`) and caches the result in
`$HOME/.cache/pantheonsim-ptxhyb`. The pack tool is `test_turbo_ptx_hybrid pack <out.cpp> <file.ptx>...`
(`PTXHYB_PACK_NAMES=<file>` keeps only the kernels named in it); compile it with
`-std=c++20 -O2 -march=x86-64-v3 -ffp-contract=off -fno-math-errno -fno-tree-loop-distribute-patterns -fPIC -shared`.

Switches (turbo): `VGPU_TURBO_PTXHYB=0` off, `=profile` logs launches only (the coverage baseline); `_CHECK`, `_CHECK_BLOCKS`, `_RULE`,
`_ONLY=<text>`,
`_MAX=<instructions>` (largest kernel translated, default 6000), `_TRACE=1` (a tally at exit), `_LOG=<file>` (a JSON line per launch:
kernel, translated or not, the rule's sample side, seconds, warp instructions, inline, call-outs, blocks), `_JIT`, `_CXX`, `_OPT`, `_CACHE`, `_KEEP`.

### Hooks in shared files

`src/exec/interpreter.cpp`: one include at the top (system headers), a forward declaration of the engine and the `g_on` switch, a
forward declaration of `ptxhyb_enter`, the friend line, two members (`hyb_owner_`, `hyb_`), the one-line hook before `run_micro_batch`, the
`.inc` include, the `Scope` in `launch_grid` after the host-kernel calls and `launch_done` in `launch`. `memory.hpp/.cpp`:
`view_window`. `CMakeLists.txt`: the test pack (`ptxhyb_test_pack`, built from the test's own kernels by the test binary at build time)
and the `_on` and `_jit` twins. `turbo.yml`: the targets and the `ctest -R` list.

## Measurements

All on the round 23 rig: us-west-2 g5.2xlarge (8 vCPUs, 32 GiB), `VGPU_HOST_GPU=off` (the card not used), turbo, vCPUs pinned with
`taskset`. Raw data in `docs/ptx-hybrid-data/`, tables from `scripts/r23/ptxhyb_table.py`, the sequences `scripts/r23/ptxhyb_all.sh` (first build),
`ptxhyb_rule.sh`, `ptxhyb_rule2.sh`, `ptxhyb_rule3.sh` (the rule's steps) and `ptxhyb_final.sh` (final build).

### Synthetic kernels: translated, interpreter and hand-written

`scripts/r23/ptxhyb_ab.py` (`final/synth-ab.jsonl`, the final build; `synth-ab.jsonl` is the same run before the last two fixes,
within 4% of it): the test binary's `bench` mode, a process per (case, variant), 5 alternating rounds, 20 launches timed per
process after a warm-up launch, median of the process medians (range of the 5). Variants: the interpreter (translation and hand-written
paths off), translated code (hand-written paths off), the same again (A/A), and the hand-written paths of 0031/0040 (translation off;
"none" where no hand-written path takes the kernel). One thread on vCPU 2, or eight on vCPUs 0-7.

| Kernel | Threads | Interpreter ms | Translated ms | A/A ms | Hand-written ms | Translated / interpreter | Hand-written / translated | Same bits | Inline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| bin | 1 | 35.33 (35.22 to 35.48) | 21.43 (21.34 to 22.00) | 21.40 (21.28 to 21.45) | 0.83 (0.81 to 0.83) | 1.65x | 25.8x | yes | 98.3% |
| rms | 1 | 132.29 (131.47 to 132.62) | 20.67 (20.20 to 22.01) | 20.44 (20.25 to 20.83) | 2.74 (2.72 to 2.76) | 6.40x | 7.5x | yes | 96.1% |
| cvt | 1 | 27.24 (27.11 to 27.65) | 19.40 (19.35 to 19.50) | 19.46 (19.25 to 19.49) | 1.43 (1.41 to 1.44) | 1.40x | 13.6x | yes | 92.3% |
| scale | 1 | 25.10 (24.90 to 25.56) | 16.16 (16.03 to 16.24) | 16.16 (16.05 to 16.29) | 0.90 (0.89 to 0.90) | 1.55x | 18.0x | yes | 92.6% |
| inductor | 1 | 47.12 (47.11 to 47.29) | 15.54 (15.49 to 15.66) | 15.56 (15.53 to 15.65) | - (none) | 3.03x | - | yes | 99.1% |
| mmvq | 1 | 73.18 (73.04 to 73.62) | 34.87 (33.84 to 35.02) | 34.92 (33.74 to 35.11) | 0.96 (0.95 to 0.98) | 2.10x | 36.2x | yes | 98.5% |
| simt | 1 | 6.37 (6.34 to 6.38) | 4.94 (4.87 to 4.95) | 4.94 (4.91 to 4.95) | - (none) | 1.29x | - | yes | 45.2% |
| bin | 8 | 8.45 (8.15 to 8.59) | 5.12 (5.10 to 5.23) | 5.09 (5.07 to 5.26) | 0.40 (0.36 to 0.43) | 1.65x | 12.9x | yes | 98.3% |
| rms | 8 | 8.87 (8.71 to 9.01) | 7.05 (6.88 to 7.06) | 6.93 (6.86 to 7.14) | 0.95 (0.91 to 1.09) | 1.26x | 7.4x | yes | 96.1% |
| cvt | 8 | 6.38 (6.35 to 6.53) | 4.62 (4.55 to 4.70) | 4.60 (4.44 to 4.64) | 0.45 (0.45 to 0.48) | 1.38x | 10.3x | yes | 92.3% |
| scale | 8 | 5.70 (5.36 to 5.79) | 3.79 (3.75 to 3.83) | 3.79 (3.67 to 3.84) | 0.52 (0.50 to 0.52) | 1.50x | 7.4x | yes | 92.6% |
| inductor | 8 | 10.20 (10.18 to 10.48) | 3.55 (3.50 to 3.59) | 3.51 (3.44 to 3.74) | - (none) | 2.87x | - | yes | 99.1% |
| mmvq | 8 | 16.53 (15.43 to 16.98) | 7.80 (7.72 to 8.47) | 8.28 (7.81 to 8.39) | 0.34 (0.33 to 0.36) | 2.12x | 23.2x | yes | 98.5% |
| simt | 8 | 1.56 (1.54 to 1.59) | 1.18 (1.15 to 1.20) | 1.20 (1.18 to 1.22) | - (none) | 1.32x | - | yes | 45.2% |

The 8-thread figures are lower because the block-parallel interpreter already uses the 8 vCPUs; `rms` (1024 threads a block, a
reduction with `bar.sync` call-outs) gains least there.

### Coverage on Ollama

`ptxhyb_ollama.sh profile`: one prompt per model (prefill, then 16 decode tokens), turbo, 8 threads, `VGPU_TURBO_PTXHYB=profile` (every
launch the interpreter runs, timed). Then `check`: the same prompt with the pack (the logged run, `on-*.jsonl`, whose first launch of each
kernel is checked). "Interpreter s": the profile run's seconds in those launches. Kernels that got translated code cover the share in
the next column.

| Model | Launches | Translated launches | Interpreter s (profile) | of it in kernels with translated code | Warp instructions inline | Kernels refused |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| granite3.1-moe-1b | 2994 | 2994 (100.0%) | 8.00 | 8.00 (100.0%) | 87.1% | - |
| smollm2-135m | 889 | 799 (89.9%) | 9.97 | 8.26 (82.8%) | 78.2% | _Z18flash_attn_ext_f16ILi64ELi64ELi32ELi, _Z18flash_attn_ext_f16ILi64ELi64ELi64ELi |
| smollm2-latest | 2283 | 2211 (96.8%) | 12.10 | 8.17 (67.5%) | 70.0% | _Z18flash_attn_ext_f16ILi64ELi64ELi32ELi, _Z18flash_attn_ext_f16ILi64ELi64ELi64ELi |

With the final build's measured rule (`final/rule-*.jsonl`, one logged prompt each, its checks and samples included), fewer launches run
translated code, by design, and the tail's interpreter time falls:

| Model | Launches | Translated (rule) | of them rule samples | Warp instructions inline | Tail seconds, profile run | Tail seconds, rule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| granite3.1-moe:1b | 2994 | 1963 (65.6%) | 462 | 59.8% | 8.00 | 7.25 (-9.4%) |
| smollm2:latest | 2283 | 1761 (77.1%) | 197 | 47.1% | 12.10 | 10.78 (-10.9%) |
| smollm2:135m | 889 | 648 (72.9%) | 261 | 66.5% | 9.97 | 8.28 (-17.0%) |

(The decisions, kernel by kernel and launch size by launch size, are in `final/rule-decisions.txt`.)

Per kernel, the ten kernels with the most interpreter time (profile run against the logged run; the logged run includes each kernel's
checked first launch):

| Model | Kernel | Launches | Interpreter s | Hybrid s | Speed-up | Inline |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| granite3.1-moe-1b | `18flash_attn_ext_f16` (_Z18flash_attn_ext_f16ILi64ELi64ELi32ELi2ELb0ELb0EEvPKcS1_S1) | 72 | 2.314 | 2.579 | 0.90x | 83.5% |
| granite3.1-moe-1b | `25flash_attn_stream_k_fixup` (_Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iii) | 72 | 1.690 | 1.231 | 1.37x | 84.2% |
| granite3.1-moe-1b | `18flash_attn_ext_f16` (_Z18flash_attn_ext_f16ILi64ELi64ELi4ELi2ELb0ELb0EEvPKcS1_S1_) | 360 | 1.278 | 1.388 | 0.92x | 84.7% |
| granite3.1-moe-1b | `21unary_gated_op_kernel` (_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_67d3b8fe_8_unar) | 69 | 1.009 | 0.737 | 1.37x | 88.0% |
| granite3.1-moe-1b | `9rope_norm` (_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dim) | 432 | 0.576 | 0.486 | 1.19x | 93.8% |
| granite3.1-moe-1b | `9rope_norm` (_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_co) | 432 | 0.336 | 0.291 | 1.15x | 93.2% |
| granite3.1-moe-1b | `11k_bin_bcast` (_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6) | 432 | 0.336 | 0.254 | 1.32x | 99.0% |
| granite3.1-moe-1b | `10k_set_rows` (_Z10k_set_rowsIfl6__halfEvPKT_PKT0_PT1_llllllllllllll5uint3S) | 432 | 0.184 | 0.162 | 1.14x | 98.0% |
| granite3.1-moe-1b | `13mm_ids_helper` (_Z13mm_ids_helperILi8EEvPKiPiS2_S2_iiiii) | 207 | 0.142 | 0.146 | 0.98x | 89.3% |
| granite3.1-moe-1b | `13topk_moe_cuda` (_Z13topk_moe_cudaILi32ELb1ELb0EEvPKfPfPiiif) | 432 | 0.124 | 0.170 | 0.73x | 66.7% |
| smollm2-135m | `13mul_mat_vec_f` (_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml) | 95 | 3.489 | 2.653 | 1.32x | 90.1% |
| smollm2-135m | `25flash_attn_stream_k_fixup` (_Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iii) | 60 | 1.784 | 1.323 | 1.35x | 82.5% |
| smollm2-135m | `18flash_attn_ext_f16` (_Z18flash_attn_ext_f16ILi64ELi64ELi64ELi1ELb0ELb0EEvPKcS1_S1) | 60 | 1.426 | 1.489 | 0.96x | 0.0% |
| smollm2-135m | `13mul_mat_vec_f` (_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml) | 33 | 0.658 | 0.561 | 1.17x | 86.4% |
| smollm2-135m | `13mul_mat_vec_f` (_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_c) | 33 | 0.632 | 0.449 | 1.41x | 93.8% |
| smollm2-135m | `25flash_attn_stream_k_fixup` (_Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iii) | 30 | 0.508 | 0.382 | 1.33x | 81.8% |
| smollm2-135m | `21unary_gated_op_kernel` (_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_67d3b8fe_8_unar) | 87 | 0.375 | 0.279 | 1.34x | 87.9% |
| smollm2-135m | `13mul_mat_vec_f` (_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml) | 29 | 0.293 | 0.245 | 1.20x | 86.9% |
| smollm2-135m | `18flash_attn_ext_f16` (_Z18flash_attn_ext_f16ILi64ELi64ELi32ELi1ELb0ELb0EEvPKcS1_S1) | 30 | 0.284 | 0.304 | 0.93x | 0.0% |
| smollm2-135m | `9rope_norm` (_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dim) | 120 | 0.283 | 0.239 | 1.18x | 93.8% |
| smollm2-latest | `18flash_attn_ext_f16` (_Z18flash_attn_ext_f16ILi64ELi64ELi64ELi1ELb0ELb0EEvPKcS1_S1) | 48 | 3.298 | 3.341 | 0.99x | 0.0% |
| smollm2-latest | `18flash_attn_ext_vec` (_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKc) | 360 | 2.056 | 2.369 | 0.87x | 95.3% |
| smollm2-latest | `25flash_attn_stream_k_fixup` (_Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iii) | 48 | 1.813 | 1.334 | 1.36x | 83.9% |
| smollm2-latest | `21unary_gated_op_kernel` (_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_67d3b8fe_8_unar) | 69 | 1.499 | 1.086 | 1.38x | 88.0% |
| smollm2-latest | `9rope_norm` (_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_co) | 432 | 0.899 | 0.735 | 1.22x | 93.2% |
| smollm2-latest | `9rope_norm` (_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dim) | 432 | 0.833 | 0.688 | 1.21x | 93.8% |
| smollm2-latest | `18flash_attn_ext_f16` (_Z18flash_attn_ext_f16ILi64ELi64ELi32ELi1ELb0ELb0EEvPKcS1_S1) | 24 | 0.641 | 0.658 | 0.97x | 0.0% |
| smollm2-latest | `25flash_attn_stream_k_fixup` (_Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iii) | 24 | 0.480 | 0.356 | 1.35x | 82.6% |
| smollm2-latest | `10k_set_rows` (_Z10k_set_rowsIfl6__halfEvPKT_PKT0_PT1_llllllllllllll5uint3S) | 432 | 0.479 | 0.371 | 1.29x | 98.0% |
| smollm2-latest | `26flash_attn_combine_results` (_Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi) | 360 | 0.098 | 0.096 | 1.02x | 84.3% |

Static, over all 4530 kernels of the library's sm_86 PTX (`static-coverage-ollama-cuda_v13-sm_86.tsv`, `test_turbo_ptx_hybrid
coverage`): 3,573,756 instructions, 3,160,618 inline (88.4%); 303 kernels over the size limit. The most frequent call-outs:
`mul.f16x2` (86,727), `add.f16x2` (36,392), `prmt.b32` (27,457), `ldmatrix` (37,315 over three forms), `cvt.rn.f16.f32` (21,745),
`mma` (about 55,000 over six forms), `and.b64` (14,193), `bar.sync` (13,580), `ex2.approx` (11,192), `div`/`rem` integer (about 33,000).

### Ollama A/B, first build (before the measured rule)

`ptxhyb_ollama.sh ab` (`scripts/r15/ptx_ollama_ab.py`): 5 runs of each variant in rotation, turbo, 8 threads on vCPUs 0-7, prefill of the
prompt then 16 decode tokens. `turbo-before`: origin/main without 0051. `turbo-after`: with 0051 and the pack, `VGPU_TURBO_PTXHYB_RULE`
not yet in (translated code on every launch after the check). `turbo-after-control`: the same again (A/A). `turbo-after-off`:
`VGPU_TURBO_PTXHYB=0`. The warm-up request uses another context size, so the runner reloads and every timed prompt pays its checks.
Decode text: turbo at 8 threads is not deterministic for Ollama (block order), with or without 0051.

| Model | Variant | Prefill | Decode | Decode text |
| --- | --- | ---: | ---: | --- |
| granite3.1-moe:1b | turbo-before | 7.86 (7.84 to 7.86) | 5.34 (5.31 to 5.36) | 1 distinct |
| granite3.1-moe:1b | turbo-after | 7.98 (7.95 to 7.99) | 5.12 (5.09 to 5.13) | 1 distinct |
| granite3.1-moe:1b | turbo-after-control | 7.98 (7.96 to 7.99) | 5.09 (5.08 to 5.10) | 2 distinct |
| granite3.1-moe:1b | turbo-after-off | 7.86 (7.85 to 7.91) | 5.34 (5.29 to 5.37) | 2 distinct |
| smollm2:latest | turbo-before | 3.66 (3.65 to 3.66) | 3.08 (3.07 to 3.09) | 1 distinct |
| smollm2:latest | turbo-after | 3.72 (3.72 to 3.72) | 2.92 (2.91 to 2.92) | 1 distinct |
| smollm2:latest | turbo-after-control | 3.72 (3.71 to 3.72) | 2.91 (2.90 to 2.91) | 1 distinct |
| smollm2:latest | turbo-after-off | 3.66 (3.65 to 3.66) | 3.12 (3.11 to 3.13) | 1 distinct |
| smollm2:135m | turbo-before | 43.21 (43.02 to 43.33) | 0.75 (0.74 to 0.75) | 1 distinct |
| smollm2:135m | turbo-after | 49.55 (49.41 to 49.60) | 0.95 (0.95 to 0.96) | 1 distinct |
| smollm2:135m | turbo-after-control | 49.48 (49.38 to 49.62) | 0.95 (0.95 to 0.96) | 1 distinct |
| smollm2:135m | turbo-after-off | 43.72 (43.56 to 43.74) | 0.76 (0.76 to 0.76) | 1 distinct |

### Ollama A/B, final build

`ptxhyb_ollama.sh rule` (`final/ab-rule.jsonl`): the same method. `turbo-after-rule`: the default (the measured rule).
`turbo-after-always`: `VGPU_TURBO_PTXHYB_RULE=always`. `turbo-after-off`: `VGPU_TURBO_PTXHYB=0`.

| Model | Variant | Prefill | Decode | Decode text |
| --- | --- | ---: | ---: | --- |
| granite3.1-moe:1b | turbo-before | 7.86 (7.84 to 7.87) | 5.34 (5.33 to 5.34) | 2 distinct |
| granite3.1-moe:1b | turbo-after-rule | 8.00 (7.97 to 8.01) | 5.35 (5.33 to 5.36) | 1 distinct |
| granite3.1-moe:1b | turbo-after-always | 7.99 (7.98 to 8.00) | 5.32 (5.30 to 5.34) | 1 distinct |
| granite3.1-moe:1b | turbo-after-off | 7.88 (7.86 to 7.90) | 5.37 (5.36 to 5.39) | 2 distinct |
| smollm2:latest | turbo-before | 3.66 (3.65 to 3.66) | 3.07 (3.07 to 3.09) | 1 distinct |
| smollm2:latest | turbo-after-rule | 3.72 (3.71 to 3.72) | 3.12 (3.12 to 3.13) | 1 distinct |
| smollm2:latest | turbo-after-always | 3.73 (3.72 to 3.73) | 2.95 (2.94 to 2.96) | 1 distinct |
| smollm2:latest | turbo-after-off | 3.66 (3.66 to 3.66) | 3.12 (3.11 to 3.13) | 1 distinct |
| smollm2:135m | turbo-before | 43.15 (43.04 to 43.26) | 0.74 (0.74 to 0.75) | 1 distinct |
| smollm2:135m | turbo-after-rule | 49.75 (49.60 to 49.91) | 0.88 (0.87 to 0.88) | 1 distinct |
| smollm2:135m | turbo-after-always | 50.18 (50.14 to 50.33) | 0.97 (0.97 to 0.98) | 1 distinct |
| smollm2:135m | turbo-after-off | 43.58 (43.53 to 43.76) | 0.75 (0.75 to 0.76) | 1 distinct |

The rule's cost shows on smollm2:135m's decode, whose 2 decode tokens fall inside the rule's sampling of decode's launch sizes
(0.88 against 0.97 tokens/s with the translation always on); on 16 decode tokens it is gone.

How the decode loss of the first A/B above went away, each step measured on granite3.1-moe:1b's decode (5 runs, tokens/s; `before`
5.34-5.35 in each A/B):

| Build | after | always | off | Data |
| --- | ---: | ---: | ---: | --- |
| no rule (the first A/B) | 5.12 | - | 5.34 | `ab.jsonl` |
| the rule, per kernel | 5.11 | 5.09 | 5.33 | `ab-rule.jsonl` |
| the hook skips kernels with no translated code | 5.08 | 5.08 | 5.30 | `ab-rule-hook.jsonl` |
| the rule per launch size class | 5.10 | 5.07 | 5.31 | `ab-rule-class.jsonl` |
| no full fingerprint per launch | **5.35** | 5.32 | 5.37 | `final/ab-rule.jsonl` |

The checks were not it either: the rule with and without them (`VGPU_TURBO_PTXHYB_CHECK=0`, `ab-nocheck.jsonl`) gave 5.11 and 5.12.

The last step found the cause. Logged runs (`perk/`) showed `flash_attn_ext_f16`'s decode launches 7% slower in the interpreter with the
hybrid on, even with only that kernel eligible (`VGPU_TURBO_PTXHYB_ONLY`), so neither translated code nor its cache effects were the
cause. `entry_for` computed `ptxk::fingerprint` (an FNV hash of every instruction's text) on every launch it saw: about 0.3 ms for a
kernel of that size, 360 times in 16 decode tokens. It now keys on the body's storage, size and name, and hashes the text only when
those change. The rule's per-class decisions and the hook change are kept: both are right in principle, though neither moved granite's
decode on its own.

### Qwen4's Triton long tail (fla at Qwen4 shapes)

`scripts/r23/ptxhyb_fla.sh`: `scripts/r19/fla_qwen4.py` (the Hub's flash-linear-attention kernels, Triton, Qwen4-35B-A3B's head shapes,
T=34 prefill and T=1 decode, synthetic tensors: the model does not fit in 32 GiB) under `vgpu run --gpu nvidia/rtx-pro-6000`, turbo,
8 threads. These kernels are not in a pack, so translated code comes from the developer JIT (`VGPU_TURBO_PTXHYB_JIT=sync`, cached by a
warm-up process). 5 alternating rounds of off, on and on again (A/A); each process times 5 reps of each op; the figure is the median of the
process medians (the timer's step is 0.1 ms).

| Op | off | on | A/A | on / off speed-up | Same bits |
| --- | ---: | ---: | ---: | ---: | --- |
| l2norm T=34 | 1.00 (0.90 to 1.00) | 0.80 (0.80 to 0.80) | 0.80 (0.80 to 0.80) | 1.25x | yes |
| chunk_gated_delta_rule T=34 | 50.20 (48.10 to 50.50) | 49.30 (49.10 to 51.30) | 49.30 (49.10 to 50.40) | 1.02x | yes |
| fused_recurrent_gated_delta_rule T=1 | 9.40 (9.40 to 9.40) | 9.00 (8.90 to 9.20) | 9.00 (8.60 to 9.30) | 1.04x | yes |
| rms_norm_gated T=34 | 3.80 (3.80 to 3.90) | 3.70 (3.60 to 3.70) | 3.60 (3.60 to 3.60) | 1.03x | yes |

That was the first build (translation on every launch, the full fingerprint per launch). The final build (`final/fla/`,
`final/fla-always/`), same method:

| Op | off | on, the rule (default) | on, `VGPU_TURBO_PTXHYB_RULE=always` | Same bits |
| --- | ---: | ---: | ---: | --- |
| l2norm T=34 | 1.00 | 1.00 (1.00x) | 0.80 (1.25x) | yes |
| chunk_gated_delta_rule T=34 | 49.20 / 49.70 | 48.60 (1.01x) | 48.70 (1.02x) | yes |
| fused_recurrent_gated_delta_rule T=1 | 9.50 / 9.70 | 9.00 (1.06x) | 9.00 (1.08x) | yes |
| rms_norm_gated T=34 | 3.90 | 3.80 (1.03x) | 3.60 (1.08x) | yes |

(off from each run's own off processes.) The script's processes run each op 6 times, inside the rule's sampling, so the default gives
back part of the gain here; a serving process past its first launches would see the `always` column where translated code wins.

All 60 launches of the logged run ran translated code: 8 kernels, 72.0% of warp instructions inline (49% in `recompute_w_u_fwd_kernel`
to 93% in `chunk_local_cumsum`). Their call-outs are `mma` (from `tl.dot`), `ldmatrix`, `cvt` to bf16/f16 and barriers. Every launch
checked (`check-all`) agreed: 381,854 instructions checked, no difference. The JIT's compile time grows faster than linearly with
kernel size: 8 s for 304 instructions, 113 s for 2,294, 467 s for 4,665 (one g++ -O2 process each).

### Same bits

`ptxhyb_ollama.sh proof` (`scripts/r17/ptxjit_same_bits.py`): one host thread, vCPU 0, a prompt and 4 decode tokens, each variant in a
fresh `ollama serve` with `VGPU_COUNTERS_FILE` (a per-launch record of every counter). The decode text, the logprobs' SHA-256 and the
per-launch counters' SHA-256 are compared.

Simple mode on the final build again (`final/proof-simple.*`): the same text, logprobs and per-launch counters for all three models.

| Model | simple before / after | turbo before / after / after with 0051 off | Launches |
| --- | --- | --- | ---: |
| granite3.1-moe:1b | same | same | 4776 |
| smollm2:latest | same | same | 3618 |
| smollm2:135m | same | same | 2553 |

The counters file is itself a diagnostic: with it, every launch keeps the interpreter (neither 0031/0040's hand-written kernels,
`interpreter-diagnostic` above, nor translated code run), so the turbo line proves only that the patch changes nothing when it steps
aside. The turbo proof was therefore repeated without the counters file and with `VGPU_TURBO_PTXHYB_RULE=always`, so every launch the
interpreter would run after the check runs translated code (`ptxhyb_ollama.sh proof-nc`; `proof-nc-*.jsonl` logs every launch):

| Model | turbo before / after / after with 0051 off: text and logprobs | Hand-written launches | Interpreter launches | of them translated | Warp instructions inline |
| --- | --- | ---: | ---: | ---: | ---: |
| granite3.1-moe:1b | same (`51343e7b...`) | 3546 | 1230 | 1230 (100%) | 86.5% |
| smollm2:latest | same (`2735ef36...`) | 2811 | 807 | 735 (91.1%) | 62.9% |
| smollm2:135m | same (`ff430188...`) | 1664 | 889 | 799 (89.9%) | 79.3% |

(The untranslated launches are the two `flash_attn_ext_f16` instantiations over the size limit.) The final build gave the same table
(`final/proof-nc*`). The logprob hashes are also the
counters-file run's, so turbo with translated code on every launch gives turbo's logprobs before 0051 to the bit, on one host thread.

turbo.yml's "CPU turbo tests" (54 tests) and "Simple-mode regression of the patched paths" (20 tests) steps pass on the final build on
the rig (`final/ci-ctest-*.log`).

The unit test (`test_turbo_ptx_hybrid`, and its `_on` and `_jit` twins in `turbo.yml`) checks the interpreter's bytes on every case, the
negative case (`VGPU_TURBO_PTXHYB_FAULT=1`: the check must catch a flipped bit and turn the kernel off), and the measured rule
(alternation, then one side kept, same bytes on every launch).

### The `mul_mat_vec_f` difference

Every launch checked (`VGPU_TURBO_PTXHYB_CHECK=all`), 8 threads: in 2 of 23 runs of smollm2:135m (and none of the other models'
runs) one load differed, always the same: `mul_mat_vec_f<half, float, 1, 160, fusion>` at pc 119 (`ld.global.nc.v2.f32 {%f90, %f91},
[%rd134]`, the input vector), one lane. Never at one thread. The trace's lane dump (`debug/check-and-race-lines.txt`) showed the
engine's read and a fresh window read of that address agreeing with the interpreter after the fact, so the window was not stale and the
address was right. With the trace extended to print the translated code's two reads, 12 more runs showed the same load 4 times, and each
time the translated code's own two reads of the vector differed: words where the second read caught up with the interpreter's value
(translated 0x3cc06620, interpreter 0x3f2d781d, translated again 0x3f2d781d) and a word that moved after both (0x3ea9d612 twice, then
0xc0357aea). So that memory changes while the launch runs: another
block on another host thread writes the vector this block reads. The translation reads it correctly; the kernel's input races in turbo's
block-parallel run, which is also why turbo's Ollama text at 8 threads is not deterministic with or without 0051. The check now counts a
load as a race when the second translated read agrees with the interpreter or differs from the first translated read (a translation
that reads the wrong bytes reads the same wrong bytes twice); before that rule, such a run turned that kernel's translation off, safely.

## Not tested

* Other Ollama models, longer prompts or contexts, and multi-prompt sessions (the rule and the checks are per process).
* Qwen4 itself (does not fit in 32 GiB here); its Triton kernels only as the fla ops at its shapes, from the JIT rather than a pack.
* PyTorch eager kernels (`turbo/docs/ergo-ptxpre.md`'s elementwise and reduction kernels other than the Inductor one in the test).
* A full-corpus pack: the pack here holds the 22 kernels the three models launched; the build-time packaging (CMake, a pinned PTX
  corpus) is not written.
* AMD (the hybrid is NVIDIA PTX only), other CPUs than this rig's (the pack is x86-64-v3), ARM hosts.
* Turbo with the card in use (`VGPU_HOST_GPU` on): kernels the card takes never reach the interpreter, so the long tail changes.

## Effort for the rest (estimates, not measured)

| Item | What | Estimate |
| --- | --- | --- |
| f16x2, bf16 and `prmt` inline | `add/mul/fma.f16x2`, `cvt.rn.f16/bf16.f32`, `prmt`: the interpreter's rules exist (micro forms), the emitter needs their C++ | 2-3 days |
| SFU forms | `ex2/rcp/rsqrt/tanh.approx`, `div.approx`: call the engine's own helpers from generated code so the bits cannot drift | 1-2 days |
| Integer `div`/`rem`, `and.b64`, `mov.pred` | plain rules plus the divide-by-zero behaviour | 1 day |
| `bar.sync` inside a region | today it ends the region; keeping warps of a block inside translated code needs the scheduler's cooperation | 1 week, uncertain gain |
| `mma`, `ldmatrix` | stay call-outs; kernels made of them (`flash_attn_ext_*`, Triton `tl.dot`) belong to hand-written paths (0031/0040 style) | per kernel family, 1-2 weeks each |
| Build-time pack | one translation unit per kernel, built in parallel by CMake from a pinned Ollama PTX corpus, installed next to the library; 22 kernels took 16 min and 2.8 GB in one g++ process, so a full corpus needs per-kernel units and caching | 1 week |
| Speed of translated code | registers kept in locals across a region instead of the `Warp` arrays, fewer region entries per call-out, larger regions across uniform branches | 2-3 weeks, the main lever (hand-written code is still 7x-35x faster) |
| Size limit and compile time | compile time grows faster than linearly (467 s for a 4,665-instruction kernel); splitting large kernels into several functions would lift the 6000 limit | 3-5 days |
| The rule | per (kernel, launch shape) rather than per kernel; shared across processes through the cache | 2 days |

