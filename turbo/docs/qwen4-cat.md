# Qwen4-35B-A3B-FP8 in turbo: aten::cat in generate()'s decode (patch 0053)

Round 22, the second patch of branch `r22-fp8b` (the first is 0047, `turbo/docs/qwen4-fp8b.md`). The task: `turbo/docs/qwen4-fp8.md` found
`aten::cat` at 45% of a `generate()` profile, probably the KV-cache concatenation of each token. Give its kernels a host path in 0033's
recognise-and-verify style, and measure `generate()`'s decode with both patches.

**Result.**
- The 45% was not decode. It came from a whole-process profile, with model load included. In a decode-only profile, `aten::cat` is
  **3.7%** of decode (0.31 s over 7 steps, 45 ms a token).
- Every cat kernel the process launches is `CatArrayBatchedCopy_vectorized`, which 0033 already runs on the host.
- Patch 0053 adds host paths for torch.cat's other three kernels. It is correct against those kernels written out from PyTorch's source
  (unit test, 5/5). In Qwen4 it took **no launch**, so it changes nothing there: the decode numbers with and without it are the same
  within noise.

Measured 2026-12-08 on the rig and in the environment of `turbo/docs/qwen4-fp8b.md` (AWS r7i.4xlarge, simulated `nvidia/h100`, PyTorch
2.14.1+cu130, transformers fbdb715c). Runner `scripts/q4fp8b/queue53.sh`; raw data in `qwen4-cat-data/`.

## Where the 45% was

| profile | window | `aten::cat` self CPU | calls | share |
| --- | --- | ---: | ---: | ---: |
| round 21, `genprof-fp8.ops.txt` | the whole process: load, warm-up, prefill, decode | 63.7 s | 1,929 | 45% |
| this round, `decode-prof-cat-off.ops.txt` (0047, cat path off) | decode only, 7 steps | 0.31 s | 1,127 | 3.7% |
| this round, `qwen4-fp8b-data/decode-prof-before.ops.txt` (4598a7f6) | decode only, 7 steps | 0.34 s | 1,127 | 1.4% |

- Decode makes 161 cats a token at 0.28 ms each. In round 21's whole process, the 1,929 calls took 63.7 s, an average of 33 ms.
- **Inferred, not measured by a profile of the load alone:** almost all of the 63.7 s lies outside decode, and the load is where it comes
  from.
  - 0033's trace (`proof-verify-all.txt`) shows two cat kernels with 1-byte elements (`OpaqueType<1>`, Dims 1 and 2). They moved
    **52.3 GB in 276 launches**, about 190 MB a launch. That is weight-sized: Qwen4's FP8 weights are 1-byte, and decode activations
    are kilobytes.
  - Round 23's qwenops branch measured 0033's cat plan at about 41 s of Qwen4's load (its `turbo/docs/qwen4-ops.md`) and rewrote that plan.
    Model load is qwenops' area, so this branch does not touch it.
- The "KV cache" guess: the KV cat of the full-attention layers is among the vectorized cats 0033 takes. No cat of this model reaches
  the three kernels 0053 covers (next section). The profiler recorded no shapes for `aten::cat`'s tensor-list argument, so the split by
  call site was not measured.

## What runs: every cat is the vectorized kernel

- With `VGPU_TURBO_COPY_TRACE=1`, every run lists the same nine `CatArrayBatchedCopy_vectorized` kernels (element sizes 1, 2, 4 and 8;
  Dims 1 to 4). All their launches were taken on the host by 0033, with 0 declined and 2 verified each.
- With `VGPU_TURBO_CAT_TRACE=1` (the proof run, the cat-on profile, and the five "both" runs of the A/B), 0053 printed **no line**.
  `turbo_cat::consider` was never called with a name it recognises: not one launch of `CatArrayBatchedCopy`, `_contig` or
  `_alignedK_contig` in the process.
- PyTorch's `parallel_cat` picks the vectorized kernel whenever the output and every input are 16-byte aligned and every slice is a
  multiple of 16 bytes (`Shape.cu`, `isInOutAligned`). In this run that held for every cat of the model.

## What the patch does

`turbo/patches/0053-turbo-cat.patch`: one include and two places in `Device::launch` (`src/runtime/runtime.cpp`), each directly after
0041's. It has the same conditions as 0041: turbo, no card in the loop, not while launches are captured, off with counters. The code is
`turbo/files/include/vgpu/runtime/turbo_cat.hpp`:

- **Kernels.** The three other kernels of `parallel_cat` in PyTorch 2.14.1's `aten/src/ATen/native/cuda/Shape.cu`, taken by mangled name.
  The names were checked against `libtorch_cuda.so` on the rig.
  - `CatArrayBatchedCopy`: an input is read through its own sizes and strides when its `isContiguous` flag is false (the non-contiguous
    cat, batch 64, stride records 64).
  - `CatArrayBatchedCopy_contig`.
  - `CatArrayBatchedCopy_alignedK_contig`: kILP elements a thread through one vector load, then the tail; the element map is the same.
  - 0033 keeps `_vectorized`.
- **Closed form.** Every element's place is computed with the kernel's own `CatArrIndexToOffset` in unsigned 32-bit arithmetic, and
  `output[dataOffset + elementOffset]` with the 32-bit index sum.
- **Admitted only when** the order of the stores cannot matter and the simulator would not fault:
  - every element of the written run is written exactly once;
  - no input overlaps the output;
  - no thread index can wrap;
  - the output and inputs are aligned as the kernel's loads and stores need (for `alignedK`, the input to kILP x es);
  - the `isContiguous` flag is 0 or 1;
  - no size the kernel divides by is 0;
  - the grid and block are the kernel's shape.

  Anything else is left to the simulator.
- **Check, then trust.** As 0033: the first two launches of each kernel run in the simulator too, and the host result must be the same
  bytes. One difference turns that kernel off for the process.
- **Switches.** `VGPU_TURBO_CAT=0` turns it off, `VGPU_TURBO_CAT_VERIFY=<n>|all`, `VGPU_TURBO_CAT_TRACE=1`.
- **Reuse.** It includes `turbo_copy.hpp` and uses its `view_bytes`, `rd32`/`rd64`, `parse_li` and `kMaxSpan`. It does not edit that file.

## Proof and tests

- **Unit test** (`tests/unit/test_turbo_cat.cpp`, `qwen4-cat-data/unit-tests.txt`): 5/5 on the rig. The test writes the three kernels
  out thread by thread from `Shape.cu`, including `alignedK`'s vector loop and tail and the plain kernel's strided read. It requires the
  host path to leave their bytes, or to decline.
  - 600 random cats: every element size, Dims 1 to 4, every cat dimension, empty inputs, and strided views (slices and transposes) for
    the plain kernel. None declined; all the same bytes.
  - Qwen4's decode shapes as one would guess them: a conv-state cat `[1, 8192, 3] ++ [1, 8192, 1]` on `alignedK` and `_contig`, and a
    rotary cat with a sliced input on the plain kernel.
  - Refusals: an input over the output, misaligned output and input pointers, more inputs than the batch, a 2-D block, wrong metadata
    size, two inputs to one place, a zero divisor, an index that would wrap, a non-bool flag.
  - The check turns a kernel off on a one-byte difference.
  - Wired into `turbo.yml`'s CPU turbo step. 0033's `test_turbo_copy` still passes 6/6, and 0047's three tests pass.
- **Not proven against real kernels.** Because the model never launched these kernels, no first-launch check compared 0053 with the
  simulator running PyTorch's machine code. The unit test compares it with the source. The first-launch check is what would catch a
  wheel whose machine code differs.
- **The model with everything checked** (`proof-verify-all.txt`): `generate()` with `VGPU_TURBO_CAT_VERIFY=all` and
  `VGPU_TURBO_FP8_BATCHED_CHECK=all` gave the usual text and hashes (`ids_sha` 01d6575edd1e50e8, `last_scores_sha` 6ba3cddbe9b8a1b4),
  with 838 batched launches checked the same and 0 turbo_cat lines.

## Measurements: generate() decode with both patches

Turbo, 5 rounds with the order rotating, pinned to vCPUs 0-15 with 16 threads, nothing else running. Medians with ranges
(`gen-ab-4cfg.jsonl`). "0047" is the branch build with `VGPU_TURBO_CAT=0`; "0047 + 0053" is the same build with it on.

| | decode tok/s | prefill s | load s | wall s |
| --- | ---: | ---: | ---: | ---: |
| before (4598a7f6), A | 0.2811 [0.2747-0.3020] | 6.444 | 134.3 | 222.3 |
| before (4598a7f6), B (A/A control) | 0.2903 [0.2835-0.2972] | 6.383 | 134.1 | 220.7 |
| 0047 | 0.7536 [0.6333-0.7613] | 6.411 | 134.9 | 198.3 |
| 0047 + 0053 | 0.7288 [0.6485-0.8109] | 6.453 | 134.4 | 199.0 |

- 0047 + 0053 against 0047 alone: the ranges overlap, and the difference is about the size of the A/A pair's (3%). No change is claimed,
  as expected for a patch that took no launch.
- Both patches against before: about 2.5x in decode.
- All 20 runs gave the same ids and scores hashes, rc 0.
- Decode-only profiles: `aten::cat` takes 313.5 ms with the path off and 316.7 ms with it on, over 1,127 calls
  (`decode-prof-cat-off.ops.txt`, `decode-prof-cat-on.ops.txt`); the steps are 1.26-1.30 s and 1.26-1.31 s.

## What would make the remaining cat faster (not done)

The 0.28 ms per decode cat is already 0033's host path. What is left is per call: planning, view lookups and the launch path, for cats of
a few kilobytes. Round 23's rewrite of 0033's cat plan (merged runs, a coverage check by sorting, direct writes) may also lower the
per-call cost. Not measured here: at 3.7% of decode, `aten::mul` (27%), `aten::mm` (13%) and `aten::copy_` (10%) come first, and
qwenops owns them.

## Overlap with round 23's qwenops branch

`r23-qwenops` rewrites 0033's `CatArrayBatchedCopy_vectorized` plan in `turbo_copy.hpp` and adds casting-copy and broadcast-mul
families. Read at 9e16e6fe:
- Its cat family is still only `_vectorized`, and its test still requires the plain `CatArrayBatchedCopy` to be left alone. So 0033 and
  0053 take disjoint kernels, and no kernel has two owners.
- The helpers 0053 uses keep their signatures there, and neither branch touches the other's patch lines. 0053's hooks come after
  0041's in `runtime.cpp`; qwenops changes no patch.
- The fold should be a text merge of `turbo/README.md`'s rows and "next number" line.

**Keep or drop 0053.** It is correct against the source, tested, CI-wired, and guarded by the first-launch check. It is idle on Qwen4.
It would serve a model whose cats are not 16-byte multiples. The parent decides whether to fold it now or hold it until a workload
needs it.

## Untested

- 0053 on any real launch: no model run produced one, so its first-launch check has never run against PyTorch's machine code.
- The call-site split of decode's cats: `record_shapes` gave no shapes for the tensor-list argument, and the CUDA activities were empty.
- The load-time attribution of the 63.7 s is inferred from 0033's byte counts and qwenops' load measurement, not from a load-only profile.
- CI: `turbo.yml` has not run with `test_turbo_cat` yet. The parent's draft PR runs it.
- PyTorch versions other than 2.14.1: other `Shape.cu` templates give other names, which are not taken.
