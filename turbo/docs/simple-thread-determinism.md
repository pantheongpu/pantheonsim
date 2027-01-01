# Why simple mode's Ollama output depends on the number of simulator threads

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Status: investigation on the round 17 ptxjit rig (`i-0xxxxxxxxxxxxxxxx`), 2026-12-07, tree `r17-ptxjit` (r15-ergo-fold plus patch 0031; simple mode, which no
turbo patch changes). The cause is found and confirmed; no patch was made (see "What a fix would be").

**In one line: llama.cpp's fused `topk_moe` kernel is launched with its `weights` output inside its `logits` input, so its result depends on the order in
which blocks run, which CUDA leaves undefined; the simulator runs blocks one after another at one thread and concurrently at N. It is the only source: with that
kernel given a private copy of its input, 1 and 14 threads agree at every one of 12,648 launches.**
Raw data: `docs/simple-thread-determinism-data/`.

## Symptom

Ollama v0.21.0, `granite3.1-moe:1b`, simulated `nvidia/a10g`, simple mode, greedy decoding, same request:

| Run | Text (16 tokens) | log-probability of the first token |
| --- | --- | ---: |
| `VGPU_THREADS=1`, twice | "Once upon a time, in the vast and mystical realm of Draconia" (both) | -0.8018 (both) |
| `VGPU_THREADS=14`, run a | "Once upon a time, in the vast and mystical land of Eldoria" | -0.2535 |
| `VGPU_THREADS=14`, run b | "In the vast expanse of the ancient world, nestled between the" | -0.6839 |
| `VGPU_THREADS=14`, run c | "Once upon a time, in the vast and mystical realm of Eldoria" | -0.5560 |
| Ollama on the host CPU (no simulator; 12 tokens) | "Once upon a time, in the vast and mystical realm" | -0.487 |

One thread repeats itself bit for bit (every per-launch hash below equal over 12,648 launches); 14 threads gives a different result every run.

## Method

A rig-only change to the engine copy (not in git): after every launch, a hash of an 8 MiB window at each device pointer among the launch's arguments, one line
per launch (`VGPU_DIGEST2`; the engine's own `VGPU_KERNEL_DIGEST` does not see `cuMemMap` memory, which is where llama.cpp keeps everything). Runs:
`det.sh` (the same three requests as `scripts/r17/ptxjit_same_bits.py`: one-token warm-up, prefill, 16-token decode). Then the first line that differs.

## The first launch that differs

**Launch 23 of the process, in the warm-up request: `topk_moe_cuda<32, true, false>`** (`_Z13topk_moe_cudaILi32ELb1ELb0EEvPKfPfPiiif`, llama.cpp
`ggml-cuda/topk-moe.cu`), grid (17,1,1), block (32,4,1): the fused "softmax, top-k, normalise" of the mixture-of-experts router, one warp per token row (66 rows),
32 experts, k = 8. Launches 0 to 22 have equal hashes in all five runs; at launch 23 all three 14-thread runs differ from the 1-thread runs and from each other
(`*.head` in the data directory: lines 20 to 26 of each run).

The launch's three pointer arguments:

| Argument | Address | What the kernel does with it |
| --- | --- | --- |
| `logits` (param 0) | `0x20005aab1e00` | each warp loads its row, 32 floats, at `logits + row*128`: 66 rows = bytes `0x0 .. 0x2100` |
| `weights` (param 1) | `0x20005aab2600` = `logits + 0x800` | each warp stores k = 8 floats at `weights + row*32`: bytes `0x800 .. 0x1040` of the logits buffer |
| `ids` (param 2) | `0x20005aac1e00` = `logits + 0x10000` | each warp stores 8 ints at `ids + row*128` |

**The output `weights` lies inside the input `logits`.** The weights of all 66 rows are written over the logits of rows 16 to 32. A warp loads its logits in
its first instructions and stores its weights in its last, so what a warp of rows 16 to 32 reads depends on whether the warps of other blocks have already
stored. That is an ordering between blocks, which CUDA does not define.

- With one simulator thread the blocks run one after another: blocks 4 to 8 (rows 16 to 32) read logits that blocks 0, 1, ... have already overwritten
  with weights. Deterministic, and repeatable, but it is the "every earlier block has finished" order.
- With N threads the blocks run at once on host threads and the order of those loads and stores is whatever the host scheduler gives: a different result
  each run. (Pinned to one core with 16 threads the blocks again finish one after another, which is why that gives the 1-thread text.)

So the cause is **not a data race inside the simulator and not an order-dependent reduction or atomic: it is an input/output overlap in the program**, i.e.
llama.cpp's graph allocator gave the fused kernel's `weights` output a buffer that the un-fused graph would have been free to reuse (the logits are dead
after the softmax node when the nodes run one by one), and the fused kernel reads the logits while it writes the weights. The simulator's statement that
"blocks are independent, so which thread runs one changes nothing it computes" (`src/exec/interpreter.cpp`, `launch_grid`) does not hold for this launch.

Upstream: llama.cpp PR #21566, "CUDA: check for buffer overlap before fusing" (found by web search; it adds `ggml_cuda_check_fusion_memory_ranges`, which is
called before the fused top-k MoE kernel) looks like the fix for exactly this. Ollama v0.21.0's bundled `ggml-cuda` evidently does not have it (the
overlap is in the launch's arguments). Not verified by reading the PR's diff or by running a newer Ollama.

## Would a real card be deterministic here?

Not guaranteed by CUDA, but in practice very likely yes, and with a result that neither simulator setting reproduces reliably: on a card the 17 blocks
(68 warps) all fit on the SMs at once and start together; each warp's only load is within its first dozen instructions and its stores come some hundreds of
instructions later (after two warp reductions, an `ex2`, and 8 rounds of a 5-step arg-max). Every warp has loaded before any warp stores, so the card computes
every row from the original logits: the "read everything first" result. The simulator at one thread computes rows 16 to 32 from overwritten logits (wrong
with respect to that); at N threads it computes some mixture. **Not tested on a card** (none was used in this investigation).

The host-CPU text above is the CPU backend's (no fusion, no overlap); it agrees with the 14-thread runs a and c for the first 11 tokens and with the 1-thread
run too, so the text alone does not say which is right; the log-probabilities differ in all of them.

## What a fix would be, and where

- In llama.cpp / Ollama: do not fuse when the output overlaps a live input (upstream PR #21566). A newer Ollama should not show this; not tested.
- In the simulator (the public engine, not the turbo layer): the engine cannot make an unordered program ordered in general, but it can (a) choose the
  order a card would most plausibly give, and the same one for every thread count, when a launch's stores can land in memory other blocks of the same launch
  load, and (b) report such a launch (a `--race` style diagnostic for global memory between blocks; today `VGPU_RACE` covers shared memory within a block).
  For this kernel "all blocks advance together" (every warp's load before any warp's store) is what a card does. `VGPU_LOCKSTEP=all` was tried as a
  stand-in and does **not** do it: two 14-thread runs under it still differ from each other and from the 1-thread run (`run2.log`).
  This changes simple mode's semantics and scheduling for every program, so it belongs in the public engine with its own design and tests; no patch 0037
  was written.

## Confirmation, byte for byte

The launch's memory right before it (`pre.bin`, the same bytes in all four runs) and right after it (`post-*.bin`), one 1-thread run and three 14-thread
runs, and two models of the kernel computed from `pre.bin` in Python (`analyse_topk.py`, output in `analysis.txt`; ids must be equal and weights within 2e-4):
"read everything first" (every row from the original logits) and "blocks one after another" (block b reads its four rows after blocks 0 .. b-1 have stored).

- The launch changes only bytes `0x800 .. 0x103f` (the weights, inside the logits) and the ids. The two models differ in rows 16 to 20.
- Rows 0 to 15 and 33 to 65 (logits not under the weights): equal to both models in every run.
- **1 thread: equal to "blocks one after another" in 65 of 66 rows**, including rows 16 to 20 where it differs from "read everything first". (Row 21 matches
  neither model within the tolerance; not looked into, probably a near tie in the Python model.)
- **14 threads: a mixture that changes run to run.** Of rows 16 to 28, run d14 matches "read everything first" in rows 16, 20, 24, 28; d14b in 20, 24, 25, 28;
  d14c in 20, 24, 25, 28, 29; the other rows there match neither model (their logits were partly overwritten when they were read).

## It is the only source

With this one kernel forced onto one simulator thread and everything else on 14 (a rig-only switch), two runs at `VGPU_THREADS=14` give **the same hash at
every one of the 12,648 launches as the 1-thread run** (`dig-md5.txt`: `hs14a`, `hs14b`, `t1a`, `t1b` have one checksum) and the 1-thread text. So for this
model and request there is no other thread-dependence in simple mode: no race in the simulator's own memory or interpreter state showed up.

## The kernel with a private copy of its input

A second rig-only switch gives this kernel a private copy of its logits (so every row is computed from the original logits: the "read everything first"
result, whatever the order of the blocks). Then **one run at 1 thread and two at 14 threads have equal hashes at all 12,648 launches** (`cp1`, `cp14a`,
`cp14b` in `dig-md5.txt`), the text is "Once upon a time, in the vast and mystical realm of Eldoria" in all three, and the first token's log-probability is
-0.4686 (the host CPU backend: -0.487; the 1-thread simulator without the switch: -0.8018).

The 1-thread run under `VGPU_LOCKSTEP=all` (`ls1`) has the same checksum as these three: with one thread, lockstep advances all blocks together and so gives
the read-everything-first result. With 14 threads lockstep does not (`ls14a`, `ls14b` differ).

So there are three results: (1) read everything first: what a card most plausibly gives, what the CPU backend's log-probability is nearest to, and what the
simulator gives only with the copy switch or with lockstep at one thread; (2) blocks one after another: the simulator's default at one thread, repeatable but
computed from overwritten logits for rows 16 to 20; (3) a mixture: the simulator at N threads.

## Recommendation

1. Engine (public repo, its own change with tests): comparing a launch's pointer arguments is not enough in general (the engine does not know the
   extents a kernel reads and writes), so do it by observation: when a block's store lands on bytes that another block of the same launch loads, report it
   under `--race`, and run such launches the way lockstep does at one thread (all blocks advancing together) at every thread count. That gives result (1)
   deterministically here. Cost and design not evaluated.
2. Until then, for bit-repeatable Ollama MoE runs in simple mode: `VGPU_THREADS=1` is repeatable (result 2); `VGPU_THREADS=1 VGPU_LOCKSTEP=all` is repeatable
   and gives result (1). Speed of the latter was not measured.
3. Ollama side: a release whose llama.cpp has the overlap check should not launch the kernel this way. Not tested.

`rig-only-hacks.diff` is the instrumentation used (hash per launch, dumps, the two switches, and an unrelated PTX dump from round 17), as a diff of the rig's
engine copy; it is not proposed as a patch.

## Not finished / not tested

- No fix was made (see "What a fix would be"): it is a change to the public engine's scheduling or a diagnostic, not a small turbo-layer patch.
- A real card was not used; "a card computes read-everything-first" is an argument from the kernel's instruction order, not a measurement.
- A newer Ollama (with upstream's overlap check) was not run; the upstream PR was found by search and not read.
- Turbo mode and other models were not run through the per-launch hashes. granite3.1-moe is the only MoE model of the set; `smollm2` has no
  `topk_moe` launch and wrote one text in all 35 runs of the round 17 A/B (`turbo/docs/ergo-ptxjit.md`).
