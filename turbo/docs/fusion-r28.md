# llama.cpp's fused CUDA kernels on turbo: the race, the guard and the gain (round 28 part T, patch 0076)

The Ollama runs of this project's earlier rounds set `GGML_CUDA_DISABLE_FUSION=1`, because with ggml-cuda's fusion on smollm2:135m
gave broken text. This part answers: where is the race, can the stack run the fused path safely, and what does it gain.

Rig: g6.2xlarge, NVIDIA L4, 8 vCPUs (AMD EPYC 7R13), driver 620.70.10, libc6 2.39-0ubuntu8.12. Ollama v0.21.0 (cuda_v13 library) unless a
row says otherwise. Build: branch `r28-fusion` at 4a3bb775 (r28-base ad88f02f merged). All numbers are measured; the one estimate is
labelled.

## 1. The answer

- **The race is llama.cpp's, not ours.** It shows on the real card with no simulator: smollm2:135m with fusion on gave broken text,
  different in every one of 5 runs; with fusion off the text is the same in every run.
- **With the guard (`VGPU_HOST_GPU_FUSION=1`) the stack runs the fused path safely** on CPU-only turbo, on the card path and with
  `VGPU_HOST_GPU_ALL=1`: one text per row, the right one.
- **The gain, fusion on with the guard against fusion off, warm decode tok/s:**

| model | CPU-only turbo | card path (default) | card path, `VGPU_HOST_GPU_ALL=1` | the card alone, no simulator (no guard there) |
| --- | ---: | ---: | ---: | ---: |
| smollm2:135m | 12.53 -> 16.00 (+28%) | 301.2 -> 377.3 (+25%) | 301.4 -> 382.2 (+27%) | 478.2 -> 525.3 (+10%), **text broken** |
| granite3.1-moe:1b | 9.32 -> 11.64 (+25%) | 161.5 -> 235.8 (+46%) | 161.9 -> 233.9 (+44%) | 301.2 -> 350.1 (+16%) |
| smollm2:latest | 5.06 -> 5.42 (+7%) | 106.4 -> 115.7 (+9%) | 107.3 -> 116.3 (+8%) | 123.9 -> 128.6 (+4%) |

- **Recommended default: on.** Every row is faster or equal with fusion on and the guard, and the guard costs nothing measurable when the
  program does not fuse (section 6). In this patch the switch is still OFF unless `VGPU_HOST_GPU_FUSION=1` (the round's rule for a new
  path); section 8 says what turning it on by default takes.
- **With the guard the result is, by design, not the real card's** for the launches that race: a real card gives an answer that depends on
  timing (for smollm2:135m, broken text); the guard gives the one answer the kernel was written to give. Section 4.
- Nothing was filed upstream and Ollama is not patched. Section 9 describes the upstream fix.

## 2. Where the race is

ggml-cuda's graph compute (Ollama v0.21.0, `ml/backend/ggml/ggml/src/ggml-cuda/ggml-cuda.cu`, the block that starts at line 3503,
"start of fusion operations", skipped when `GGML_CUDA_DISABLE_FUSION` is set) recognises runs of graph nodes and launches one fused
kernel for them. The graph allocator planned the buffers for the unfused nodes: it may give the last node's output the memory of an
earlier node's input, since unfused that input is dead by then. The fused kernel reads that input and writes that output in the same
launch, from many blocks. v0.21.0 has no check for this.

Two launches overlap in the three models (found by reading every launch's arguments, `VGPU_HOST_GPU_FUSION=report`):

| kernel | model | the overlap | overlapping launches in one run of the A/B | bytes of input |
| --- | --- | --- | ---: | ---: |
| `mul_mat_vec_f<half, float, 1, 160, true>` (`mmvf.cu`; the up and gate products of a feed-forward block with their SwiGLU) | smollm2:135m | `dst` is `y`: each block reads the whole vector `y` (576 floats) and block `row` stores `dst[row]` (`mmvf.cu` line 345), 1536 blocks | 1288 | 2304 |
| `topk_moe_cuda<32, true, false>` (`topk-moe.cu`; the expert router) | granite3.1-moe:1b | `weights` is `logits + 0x800`: the warp of row r loads logits row r (32 floats) and stores 8 weights at `weights[8 r]`, so rows 16 and up read memory that other rows' warps store | 92 | 17952 |

CUDA does not define the order of a launch's blocks. A block that runs late reads what an earlier block stored. smollm2:latest has no
overlapping launch (its fused products are the quantised `mul_mat_vec_q`, whose vector is a private quantised copy).

What each stack did with these launches, fusion on and no guard:

- the real card: smollm2:135m 5 different broken texts in 5 runs; granite one sensible text in 5 runs (its overlap exists but did not show);
- CPU-only turbo: smollm2:135m stops after one token (the simulator runs the blocks in order: every block after the first reads stored
  outputs); granite 3 different texts in 5 runs (host threads);
- the card path: smollm2:135m 5 different broken texts in 5 runs.

**smollm2:135m with fusion OFF is stable on this rig** (asked by part O, who saw 15 texts in 15 runs on another L4): 25 runs on the card
alone and 25 on the card path (the 5 + 5 of the A/B and 15 + 15 more), CPU-only 10, `ALL=1` 5: one text, the same in all 65. With fusion
off the detector saw 9726 `mul_mat_vec_f` launches in a CPU-only run (231 on the card path) and none with its output on its input. The
detector reads only `mul_mat_vec_f` and `topk_moe_cuda` launches, so it does not rule out an overlap in another kernel; this rig's libc6
is 2.39-0ubuntu8.12 (not the 8.13 part O's rig was upgraded to).

## 3. The newest Ollama

Ollama 0.40.22 (newest release on 2026-12-11; `OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`, device `library=CUDA name=CUDA0 "NVIDIA L4"`,
cuda_v13), on the card alone, 5 alternating rounds, warm decode tok/s:

| model | fusion off | off again (A/A) | fusion on | texts with fusion on |
| --- | ---: | ---: | ---: | --- |
| smollm2:135m | 390.0 (389.7-392.7) | 391.1 (390.1-392.4) | 516.2 (515.6-519.1), +32% | 1, the fusion-off text in 5 of 5 |
| granite3.1-moe:1b | 252.5 (252.3-252.7) | 252.2 (251.0-253.2) | 313.2 (312.7-314.3), +24% | 1, sensible, differs from fusion-off after the first words |
| smollm2:latest | 117.9 (117.7-118.0) | 117.8 (117.8-118.0) | 128.1 (128.1-128.5), +9% | 1, the fusion-off text in 5 of 5 |

So the race no longer reproduces natively on the newest Ollama, and the library still has the switch (`GGML_CUDA_DISABLE_FUSION` is in
its `libggml-cuda.so`). The newest Ollama was not run on the simulator in this part (not tested). The guard is for the versions in
between and costs nothing where no launch overlaps.

## 4. The guard (`VGPU_HOST_GPU_FUSION`)

`VGPU_HOST_GPU_FUSION=1`, turbo mode only: a launch of one of the two kernels whose output range lies on its input range is given a
private copy of the input, made before the launch, and the kernel reads the copy. `=report` copies nothing and prints one line per
overlapping launch. Unset or `0`: nothing changes.

"Every load before any store" is one of the orders a real card may produce, it is the only one that does not depend on timing, and it is
what the kernel's author meant (the unfused nodes compute exactly that). So the guard stays inside what a real card may legitimately do.
But it is **not what a real card does in practice** on these launches: there the answer depends on timing. With the guard the stack
gives the right text where the card alone gives broken text. That difference is the purpose of the switch.

- **Simple and exact mode are never touched**: the switch is read on turbo's paths only. Their bits are the public engine's (section 7).
- CPU paths: the copy is `in_bytes` of simulator memory read and written once per overlapping launch into a scratch buffer the mode
  keeps (grown when needed, remade after a memory reset), then the launch runs again with the pointer replaced.
- Card path: one queued device-to-device copy (`cuMemcpyDtoDAsync`) into card scratch memory ahead of the kernel on the same stream, and
  the kernel is given the scratch pointer. In a card graph (patch 0062) the copy is a node of the graph, so a replay costs no extra call:
  smollm2:135m's card graph holds 28 copy nodes (its overlapping launches come about 26 a decoded token).
- A verify run (`VGPU_HOST_GPU_VERIFY=1`) makes the copy on the CPU side before the card is offered the launch, and gives the card the
  copy's address, so both sides read the same bytes.
- A copy larger than 16 MiB is not made (counted as kept; none seen).

What the copy costs: 2304 bytes per overlapping launch for smollm2:135m (about 26 a decoded token: about 60 KiB a token), 17952 bytes for
granite (the router; 92 launches, 1.6 MiB a run). In time it is below what these runs can measure: fusion on with the guard against fusion on
without it is 382.2 against 380.4 tok/s (smollm2:135m, `ALL=1`), 233.9 against 237.3 (granite, `ALL=1`), 11.64 against 11.66 (granite,
CPU-only), all inside the rows' ranges.

## 5. The fused product as host code (CPU-only turbo)

The first A/B (data in `fusion-r28-data/decide-before-host/`) had one losing row: CPU-only smollm2:135m, 12.21 tok/s with fusion off and
0.787 with fusion on and the guard. A profile showed why: with fusion on the model launches three kernels the CPU host paths did not
know, and they ran in the interpreter:

| kernel | launches a token | time in an 8-token decode, before | after |
| --- | ---: | ---: | ---: |
| `mul_mat_vec_f<half, half, 1, 256, true>` | 26 | 3.887 s | 0.054 s |
| `mul_mat_vec_f<half, half, 1, 160, true>` | 25 | 1.838 s | 0.045 s |
| `mul_mat_vec_f<half, float, 1, 160, true>` (the one that overlaps) | 26 | 0.089 s (already host code in that profile) | 0.091 s |

Neither is patch 0057's `mul_mat_vec_f<half, half, 1, B, false>` with something added. `<half, float>` has f32 sums by `fma.rn.ftz`;
`<half, half>` has 0057's f16x2 sums; both compute two products (up and gate), add the optional biases and end with
`up * gate / (1 + ex2(-gate log2 e))` by the approximate `ex2` and `div`. Patch 0076 adds both
(`turbo/files/include/vgpu/exec/ptx_host_kernels_r28_fusion.inc`, all eight block sizes each, recognised by name and canonical print)
under 0057's rules: the first launch of a key is checked against the interpreter, a difference turns the build's host path off, any
doubt is the interpreter's. GEGLU and SWIGLU_OAI are not written (left to the interpreter). The host code refuses a launch whose output
lies on an input, so the overlapping launch is taken only once the guard has made the copy.

After: CPU-only smollm2:135m 12.53 -> 16.00 tok/s, whole run 15.03 s -> 13.76 s.

## 6. Numbers

`scripts/r28-fusion/decide.sh fin`: 5 alternating rounds, all 8 vCPUs given to each run (`taskset -c 0-7`), medians with ranges in
`fusion-r28-data/tables.md` (load, first prefill, first decode, warm prefill, warm decode, whole-run wall time, texts). Each simulator
variant has its own route table directory (`~/r28/route/<model>-<variant>`), empty at its first round: in the default-route rows round 1
runs on the CPU while the table fills, which is the low end of those rows' ranges; the `ALL=1` rows have no such round. `*_again` rows
are the A/A controls. Warm decode tok/s, median (range), and the whole run's wall time:

| model | path | fusion off | off again (A/A) | on, no guard | on + guard | wall s: off -> on + guard |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| smollm2:135m | card alone | 478.2 (474.8-480.2) | 477.4 (466.1-477.9) | 525.3 (516.4-530.1) broken text | - | 3.79 -> 3.78 (no guard) |
| | CPU-only | 12.53 (12.47-12.63) | 12.55 (12.38-12.56) | stops after 1 token | 16.00 (15.84-16.09) | 15.03 -> 13.76 |
| | card default | 301.2 (12.0-304.4) | 303.0 (12.1-304.2) | 377.8 (4.0-388.2) broken text | 377.3 (15.6-381.4) | 8.38 -> 8.34 |
| | card `ALL=1` | 301.4 (299.7-312.3) | - | 380.4 (374.2-383.5) broken text | 382.2 (368.9-384.0) | 8.32 -> 8.29 |
| granite3.1-moe:1b | card alone | 301.2 (298.6-301.7) | 294.5 (293.5-301.6) | 350.1 (345.7-354.7) | - | 4.35 -> 4.32 (no guard) |
| | CPU-only | 9.32 (9.29-9.33) | 9.32 (9.30-9.36) | 11.66 (11.63-11.76), 3 texts | 11.64 (11.60-11.79) | 93.20 -> 90.05 |
| | card default | 161.5 (8.8-166.0) | 160.1 (8.7-166.4) | 238.5 (11.3-243.9) | 235.8 (11.3-238.1) | 10.71 -> 10.44 |
| | card `ALL=1` | 161.9 (161.2-165.6) | - | 237.3 (233.4-241.3) | 233.9 (229.8-238.8) | 10.67 -> 10.43 |
| smollm2:latest | card alone | 123.9 (123.5-124.4) | 124.0 (123.5-124.6) | 128.6 (128.2-128.9) | - | 4.61 -> 4.58 (no guard) |
| | CPU-only | 5.06 (5.04-5.10) | 5.06 (5.02-5.08) | 5.41 (5.41-5.44) | 5.42 (5.39-5.46) | 148.4 -> 146.1 |
| | card default | 106.4 (5.0-107.2) | 106.6 (5.0-107.0) | 116.3 (5.3-116.6) | 115.7 (5.3-116.2) | 12.14 -> 12.05 |
| | card `ALL=1` | 107.3 (106.6-107.8) | - | 116.1 (115.5-116.9) | 116.3 (115.6-116.8) | 10.81 -> 10.76 |

The whole run barely moves on the card path: load and the first prefill dominate it. First prefill, first decode and warm prefill are in
`tables.md`: with the guard every one is equal or better than fusion off within the A/A ranges (granite's warm prefill has a wide A/A
range, 1392 to 1548 between the two fusion-off rows; the guard rows are inside it).

Program launches per decoded token (counted in `Device::launch` on the CPU-only row; on the card path a card graph's replay is one
call and is not counted there):

| model | fusion off | fusion on |
| --- | ---: | ---: |
| smollm2:135m | 606 | 401 |
| granite3.1-moe:1b | 1075 | 669 |
| smollm2:latest | 655 | 468 |

Text, fusion on with the guard: one text in 5 runs in every CPU-only and `ALL=1` row of the three models. smollm2:135m: the first
text is the fusion-off text; the second differs in its last words ("taste buds" for "palate"), the same on CPU-only, card default and
`ALL=1` (the fused kernels sum in another order than the unfused nodes). granite and smollm2:latest on the default route show 2 or 3
texts in 5 runs, with fusion off as well as on: their round 1 runs on the CPU while the route table fills, and CPU and card differ in
one word of the first text ("magnificent" / "majestic"); every text is sensible (`tables.md` lists each one).

The guard with fusion off (`offcost.jsonl`, smollm2:135m, 5 alternating rounds): CPU-only 12.47 (12.39-12.55) without and 12.45
(12.41-12.58) with `VGPU_HOST_GPU_FUSION=1`; `ALL=1` 302.2 (299.7-307.3) without and 302.1 (297.2-309.1) with. Same text.

Verify, one run per model and variant (`fusion-r28-data/verify/`):

- `VGPU_HOST_GPU_GRAPH_VERIFY=4` (every 4th card graph replay, the whole simulated memory, card against simulator), default route and
  `ALL=1` (the same figures on both):

| model | variant | checks | words compared | words different, most in a check | worst relative |
| --- | --- | ---: | ---: | ---: | ---: |
| smollm2:135m | fusion off | 7 | 118,042,277 | 68,819 | 371 |
| | on + guard | 7 | 118,058,661 | 64,689 | 1432 |
| granite3.1-moe:1b | fusion off | 5 to 7 | 411,897,553 | 101,368 | 2.0e82 |
| | on + guard | 5 to 7 | 411,877,419 | 93,049 | 1.9e78 |
| smollm2:latest | fusion off | 5 to 7 | 590,032,318 | 0 | 0 |
| | on + guard | 5 to 7 | 590,032,318 | 0 | 0 |

  The differing words are there with fusion off too, in about the same number: they are the F16 models' f16 sums, which the card and
  the simulator round apart, and the relative figure is large where the value is near zero. The guard adds none.
- `VGPU_HOST_GPU_VERIFY=1` (every card launch against the simulator), smollm2:135m, the default route's table: fusion off, 16 kernel
  lines, at most 49,142 words different in a launch, worst relative 35; on + guard, 17 lines, at most 49,143, worst relative 697
  (both from the unfused `mul_mat_vec_f<half, half, 1, 160, false>`, the output layer: near-zero logits). The fused `<half, half>`
  kernels are listed with 575 to 576 words different and worst relative 1.84; the fused `<half, float>` kernel, the one given the copy,
  is not listed (inside tolerance). Text right in both runs. The per-launch verify takes 18 to 26 minutes a run for this model and
  ran past the 30 minute request timeout for granite: not done for granite and smollm2:latest.

## 7. Proofs

- 140 program files (`scripts/r27/prove65.sh`: 16 programs and the 19 bench_turbo kernels, simple and turbo with no card), base ad88f02f
  against 4a3bb775: `files=140 different=0` (`fusion-r28-data/tests/prove140.txt`).
- Unit tests on the rig: turbo list 84 of 85; the one not run is `test_turbo_bf16`, not built on this CPU (no AVX512-BF16), as on the
  base. host_gpu list 11 of 11.
  - `test_turbo_fusion_r28` (names, ranges, the overlap test, the CPU side's copy; also with the switch off and in a verify run's order);
  - `test_turbo_fusion_host_r28` (simple and turbo): 112 cases of the two fused products, every block size, gate and biases, ids,
    NaN / infinities / subnormals: the same bytes as the interpreter, 112 taken in turbo; the forms left to the interpreter; the check
    and mismatch rules.
- Stand-in driver: `run_host_gpu_fusion_stub.sh` (new: the premise, the CPU copy at 1 and 4 threads, a refusing card, a card that takes
  the launch with the copy queued right ahead of the kernel, a verify run, a card graph with the copy as a node),
  `run_host_gpu_stub.sh`, `run_host_gpu_multi_stub.sh`, `run_host_gpu_graph_stub.sh`, `run_host_gpu_warm_exit_stub.sh`: all pass.
- `turbo/tools/check.sh engine`: passes (615 files). `turbo/tools/apply.sh` applies 0076 on top of 0067 (every build here starts from it).
- CI: both unit tests are in `turbo.yml`'s target list and `-R` regex; the stub script is a line of the fp4-direct job.

## 8. Recommended default and what it takes

Recommended: `VGPU_HOST_GPU_FUSION` on by default in turbo mode, and `GGML_CUDA_DISABLE_FUSION=1` dropped from the Ollama recipes and
scripts (it is set by this repository's scripts, not by the engine). Reasons: every measured row is faster or equal with fusion on and
the guard; the guard with fusion off costs nothing measurable; without the guard fusion on is wrong on Ollama v0.21.0.

Not done in this patch (the round's rule keeps a new path off until its A/B is in): the default is one line, `mode_of()` in
`turbo/files/include/vgpu/host_gpu_r28_fusion.hpp` (unset would mean guard); `test_turbo_fusion_r28` (`names_and_modes`) and steps 1 of
`run_host_gpu_fusion_stub.sh` (`turbo_unset`) state today's default and change with it; the 140 files should be run again (no program
of that set launches these kernels).

## 9. The upstream fix (described, not filed)

Before fusing, compare the memory range the fused kernel will write (the last node's data) with every range it reads (the first node's
sources) and do not fuse when they intersect; the launch then falls back to the unfused nodes, which are correct. The newest Ollama
behaves as if it has this check (section 3). For v0.21.0 the two places are the `mul_mat_vec_f` fusion (ggml-cuda.cu lines 3583 to
3760: `dst` against `y`) and the three `topk_moe` fusions (lines 3507 to 3535: `weights` and `ids` against `logits`). Nothing was
filed, commented or patched: the user has not approved that.

## 10. Not tested

- The newest Ollama (0.40.22) on the simulator; only natively.
- The per-launch verify for granite3.1-moe:1b and smollm2:latest (too slow); they have the graph verify only.
- Other models, other cards than the L4, several cards, and a program that launches a fused kernel with an input over 16 MiB.
- GEGLU and SWIGLU_OAI fused products on the CPU host path (left to the interpreter; no model here uses them).
- Whether part O's unstable fusion-off text comes from an overlap outside the two kernels the detector reads.
- The guard's cost alone is an upper bound from A/B rows, not a direct timing of the copy.

## Files

- `turbo/patches/0076-fusion.patch`: the engine hunks (runtime.cpp, host_gpu.cpp, the card graph's note and capture, CMake test
  registrations, the stand-in driver's queued copy).
- `turbo/files/include/vgpu/host_gpu_r28_fusion.hpp` (the kernels' argument lists and the overlap test),
  `include/vgpu/runtime/host_gpu_r28_fusion_cpu.hpp` (the CPU side), `src/runtime/host_gpu_r28_fusion_members.inc` (the card side),
  `include/vgpu/exec/ptx_host_kernels_r28_fusion.inc` (the fused products as host code; asked from `ptx_host_kernels_oll.inc`).
- Tests: `tests/unit/test_turbo_fusion_r28.cpp`, `tests/unit/test_turbo_fusion_host_r28.cpp` with `ggml_mmvf_half_fused.ptx.inc`
  (the library's PTX, MIT), `nvidia/tests/e2e/host_gpu_fusion.cu`, `run_host_gpu_fusion_stub.sh`.
- `scripts/r28-fusion/`: `oll_fusion.py` (the runner), `decide.sh`, `post.sh`, `post2.sh`, `chain.sh`, `table.py`, `build.sh`,
  `tests.sh`, `mkpatch_edits.py` and `sync_px.sh` (how the patch is made).
- Switches: `VGPU_HOST_GPU_FUSION=1|report|0`, `VGPU_HOST_GPU_FUSION_COUNTS=<file>` (live counters for a process that ends without
  its summary lines, as Ollama's runner does).
