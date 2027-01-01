# The global attention layer of an Ergo-shaped decode, in single precision (round 15, part 4, patch 0026)

After patch 0022 (`turbo/docs/ergo-swa.md`) a local layer of the Ergo-shaped layer group costs what its window costs, and the global layer, which reads the
whole context, was 97% of the group at 32k keys: the cuDNN host path copies K and V out of device memory, turns every element into a double and computes
the scores and the product with V as double chains. `turbo/patches/0026-sdpa-gattn.patch` gives turbo a path of its own for such an operation:
blocked, single precision, AVX-512 (or AVX2), over the host's threads. **The workload is the hand-written program of `turbo/docs/ergo-swa.md`, shaped like one
Ergo layer group, not Ergo.** Raw data: `docs/ergo-gattn-data/`.

## Result

`scripts/ergo-swa/swa_decode`: cuDNN graph-API scaled-dot-product attention, one query token, fp16, 64 q / 8 kv heads, head dimension 128, window 512,
one group of four layers (three local, one global). Seconds, median of five alternating runs (the order rotates), nvidia/h100 profile, no card.
A = `origin/r14-ergo-fold` (patches up to 0023), B = A plus patch 0026.

### One simulator thread, one pinned vCPU (`ab-decode-1thread.txt`)

| context | | A, simple | A, turbo | B, simple | B, turbo, path off | **B, turbo** | B turbo vs A turbo | B turbo vs simple |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | global layer | 0.1811 | 0.1802 | 0.1799 | 0.1779 | **0.0086** | 21x | 21x |
| 4096 | four layers | 0.7275 | 0.2237 | 0.7266 | 0.2208 | **0.0502** | 4.5x | 14.5x |
| 32768 | global layer | 1.5511 | 1.5712 | 1.5507 | 1.5717 | **0.0678** | 23x | 23x |
| 32768 | four layers | 6.2251 | 1.6156 | 6.2034 | 1.6162 | **0.1108** | 14.6x | 56x |
| 131072 | global layer | 7.0614 | 7.0332 | 7.0604 | 7.0364 | **0.2896** | 24x | 24x |
| 131072 | four layers | 28.4895 | 7.0768 | 28.4453 | 7.0788 | **0.3316** | 21.3x | 86x |

* A/A control (A-simple a second time in the same alternation): 0.7272, 6.2065 and 28.4779 s for the four layers, within 0.3% of A-simple. Spreads
  (max minus min over the median) are 0.2% to 3.4%.
* **Simple mode is untouched**: B-simple is A-simple in time (within 0.4%) and in output hash at every context; "B, turbo, path off" (`VGPU_TURBO_GATTN=0`) is
  A-turbo in time and hash. The hash of B-turbo differs, as expected (below).
* The three local layers are 0.042 to 0.044 s in every turbo column (patch 0022's path, not this patch: a decode step of a local layer is 32,768
  scores, under the size threshold). At 4096 they are now 83% of the group, and nearly all of that is the graph executor's fixed cost.
* Peak resident memory at 131072: 1.13 GB with the path, 5.67 GB without (`rss-131072.txt`): K and V are no longer held as doubles.
* The numbers of A are about 15% slower than in `turbo/docs/ergo-swa.md` (another, smaller instance); compare within this page.

### Simulator threads (`threads-decode.txt`, vCPUs 0 to 7 allowed, 4 cores x 2 threads), global layer

| context | A turbo, 1 thread | A turbo, 8 | B turbo, 1 | B turbo, 2 | B turbo, 4 | B turbo, 8 | B at 8 vs A at 8 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 0.1792 | 0.1678 | 0.0084 | 0.0068 | 0.0056 | 0.0054 | 31x |
| 32768 | 1.5593 | 1.4719 | 0.0678 | 0.0444 | 0.0311 | 0.0309 | 48x |
| 131072 | 7.0317 | 4.2446 | 0.2897 | 0.1878 | 0.1370 | 0.1337 | 32x |

The output hash is the same at 1, 2, 4 and 8 threads. Threads give 2.2x at best and nothing past the four cores: the copies of K and V out of device
memory are on the calling thread (a library call on another thread would not have the caller's device), and they and the thread start-up are what is left
(`perf`, one thread, 32k: the copy 18%, the scores 16%, the product with V 15%, widening 9%, `exp` 5%, the rest is the test program's own set-up).

### A prefill chunk: 16 query rows per layer (`prefill-rows16.txt`, three alternating runs)

`swa_decode <context> 4 cudnn 512 1 16`: each layer gets 16 query tokens at the end of the context, causal (and the window in a local layer).

| context | | A turbo, 1 thread | A turbo, 8 | B simple, 1 | **B turbo, 1** | **B turbo, 8** | B vs A (1 thread) | B vs A (8) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | global layer | 0.4614 | 0.3907 | 0.4633 | 0.0932 | 0.0257 | 5.0x | 15x |
| 4096 | 3 local layers | 0.1030 | 0.0971 | 1.5781 | 0.0406 | 0.0175 | 2.5x | 5.5x |
| 32768 | global layer | 4.0288 | 2.5370 | 4.0749 | 0.7904 | 0.2202 | 5.1x | 11.5x |
| 32768 | 3 local layers | 0.1028 | 0.0955 | 12.9668 | 0.0408 | 0.0177 | 2.5x | 5.4x |

A chunk's local layer is 64 heads x 16 rows x 527 keys, over the threshold, so it takes the new path too. The global layer of a chunk gains less than a
decode step: most of the exact path's time is reading and converting K and V, which does not grow with the rows, while the new path's time is the two
products, which do (16 times the decode step's). That work is spread over the threads (3.6x at 8).

## What the patch does

`Runner::try_gattn` (`nvidia/src/cudnn_backend.cpp`, first thing in `run_op`) takes a forward SDPA operation when

* turbo is on (`vgpu-enterprise --mode turbo`; the CPU-turbo gate) and the host has AVX2, FMA and F16C;
* Q, K and V are all half or all bfloat16, K and V are dense device tensors (not paged, ragged, strided or by value);
* the operation is plain attention: no sequence lengths or padding, sink, dropout, FP8, dropout-mask or amax outputs;
* the score subgraph is absent, or is nothing but minus-infinity band masks (causal, sliding window): patch 0022's planner gives each query row's range of
  kept keys and checks it against the mask's own predicate. A bias or any other score modifier is declined;
* the work is at least 65,536 scores (batch x query heads x query rows x keys kept; `VGPU_TURBO_GATTN_MIN`). Below it the exact path costs a few
  milliseconds and keeps its bits: the decode step of a local layer stays on patch 0022's bit-exact path.

Anything else runs exactly as before. The arithmetic is `vgpu::turbo_sdpa::attention` (`turbo/files/include/vgpu/simd/turbo_sdpa.hpp`):

1. **Scores.** K comes off the device in chunks of about 16 MiB (one copy per head and chunk, on the calling thread) and is never held whole. A block of
   256 keys is widened to float once (128 KiB at head dimension 128, which stays in the second-level cache) and dotted with every query row of every
   query head of its key head (8 of them in Ergo's 64/8 grouping). A dot product is a 16-lane sum with four accumulators.
2. **Softmax.** The exact path's: double maximum, double `exp`, a double sum in key order, a double division, the probability rounded to the I/O type
   through float. A key outside its row's range has the probability 0 and is not computed.
3. **Product with V.** V is streamed like K. Per query row and block of 256 keys, a float chain `acc = acc + p * v` in key order; the blocks' results are
   summed in double in key order (so the sum over 131,072 keys does not lose bits to float).

The threads split the blocks (scores), the rows (softmax) and the key/value heads and query rows (product). `VGPU_TURBO_GATTN=0` turns the path off in a
turbo run, `VGPU_TURBO_GATTN_TRACE=1` prints one line per use.

## What changes in the result

**Not the same bits as the exact path, and none claimed.** The scores differ in the last bits of a float (a 16-lane float sum against a double chain
rounded to float); that moves a probability across a rounding boundary of the I/O type now and then (one unit in the last place of that probability);
the product with V is a blocked float/double sum against a double chain. Measured through cuDNN on 17 graphs (`gattn-check-run.txt`, against simple mode):
238 of 139,392 output elements differ (0.17%; per graph 0% to 0.98%), 216 of them by one unit in the last place of the output, 22 by more (up to 15
units) where the element is small because its terms cancel; the largest absolute difference is 3.05e-05 on values in [-1, 1). `swa_decode`'s own check
against a double-precision reference has the same worst error with and without the path (0.013 to 0.019 of its bound).

**The result is a fixed function of the shapes.** Every product is exact in float (two operands of at most 11 significant bits), so fused and unfused
multiply-adds agree, and the order of every sum is fixed by the header (lanes, accumulators, blocks at multiples of 256 keys). The bits therefore do not
depend on the thread count, the instruction set (AVX-512 or AVX2), or the chunk size: the unit test holds every target to the scalar definition bit for bit,
and the cuDNN-level test requires equal hashes at 1 and 8 threads and at `VGPU_TURBO_CPU_LEVEL=avx2`.

**Values do not change class.** A NaN or infinity anywhere in Q, or in the keys read of K or V, makes the path hand the operation back before anything is
written, and the exact path runs (it treats a non-finite V under a zero probability specially).

**Simple mode and the rest of turbo are untouched**: the tables above (B-simple, path off), `same_bits.sh` (patch 0022's proof, now run with
`VGPU_TURBO_GATTN=0`; 17 cases pass), and `scripts/r6prove/prove.sh` with `KERNELS_ONLY=1` on both builds: the 19 `bench_turbo` kernels in both modes,
76 files of copied-byte hashes and counters, none differ (`prove-kernels-diff.txt`). The whole-program half of r6prove was not run: no program in it
calls cuDNN, and the patch changes only `cudnn_backend.cpp`.

## Tests

* `turbo/files/tests/unit/test_turbo_sdpa.cpp` (`test_turbo_sdpa`, in the CPU turbo step of the `turbo` workflow; `unit-test-run.txt`): every kernel at
  every target against the scalar definition, bit for bit (512 cases); 126 whole operations (targets x 1, 3, 8 threads x three chunk sizes) against the
  definition, bit for bit; seven operations (decode, prefill with a causal mask, a window that starts off a block, an empty row, bfloat16, head dimensions
  that are not multiples of 16) against the exact path's arithmetic within a quarter of what the exact path's own rounding of the probabilities can move
  an output (worst seen: 0.13 of that bound); refusals (non-finite operands, a failing copy, no AVX2, bad shapes).
* `scripts/ergo-swa/gattn_check.sh <engine-build-dir>` (the `swa-same-bits` job): the 17 graphs of `swa_same_bits.cu` in simple mode, turbo with the path
  off, and turbo with the path on at 1 thread, 8 threads and AVX2, and at the default threshold; requires that the path runs exactly where it should (16
  of 17 with the threshold at 1, the bias case never; 5 of 17 at the default threshold; never in simple mode or when off), equal hashes across threads and
  instruction sets, the exact bits where it does not run, and every element within one unit in the last place or 2^-13 of the value range (2^-10 for
  bfloat16).

## Setup

| | |
| --- | --- |
| Host | AWS i-0xxxxxxxxxxxxxxxx (us-east-1), Xeon Platinum 8488C (Sapphire Rapids), 8 vCPU (4 cores), 15 GB, Ubuntu 24.04.5, kernel 7.0.0-1021-aws, no GPU |
| Build | CI toolchain image (`cuda13.0`, g++ 13.3), `-DVGPU_LTO=OFF`; A = `origin/r14-ergo-fold` `a1144b51` (it built without change), B = this branch |
| Program | `swa_decode`, nvcc 13.0 `-O2 -arch=sm_90`, cudnn-frontend 1.30.0, the shim's cuDNN; run on the host |
| Run | `scripts/ergo-swa/sweep.py`: `VGPU_GPU=nvidia/h100 VGPU_QUIET=1 VGPU_JIT=1 VGPU_JIT_LINK=1 VGPU_JIT_FUSE=1`; turbo adds `VGPU_ENTERPRISE_MODE=turbo VGPU_TC_EXACT=0`; one thread: `VGPU_THREADS=1`, vCPU 2; threads: `VGPU_THREADS=n`, vCPUs 0 to 7 |
| Timing | wall seconds around each layer in the program, one uncounted layer of each kind first |

Reproduce: build A and B, compile `swa_decode` as above, then
`python3 -I scripts/ergo-swa/sweep.py --bin swa_decode --cpu 2 --pairs 5 --contexts 4096,32768,131072 --cfg A-turbo=<A>/shim:turbo --cfg B-turbo=<B>/shim:turbo --control`
(`--threads`, `--rows 16`, and `name=<shim>:turbo:VGPU_THREADS=8` for the other tables).

## Limits and what was not tested

* One program, one shape family (64 q / 8 kv heads, head dimension 128, fp16, batch 1), one host, one simulated profile. Other shapes are in the tests,
  not in the timings. Not Ergo, and whether the real Ergo's runtime issues cuDNN SDPA is still not known (`turbo/docs/ergo-swa.md`).
* bfloat16 was run through cuDNN in two test graphs and in the unit test, never timed. FP32 attention, FP8, the backward pass, paged or ragged K/V,
  padding, a bias, dropout and a sink all take the exact path as before.
* Only the cuDNN graph API's SDPA node. Attention written as CUDA kernels, as cuBLAS products, PyTorch's own kernels, and AMD (MIOpen, hipDNN) are not
  helped.
* The AVX2 target was tested for bits, not timed (the host has AVX-512). No host without AVX-512 was used.
* Thread scaling was measured on 4 cores only. The copies of K and V stay on the calling thread, so more cores are not expected to help a decode step
  much; a prefill chunk (softmax-bound) should scale further, not measured.
* The softmax is still double `exp`, one call per score (5% of the decode profile). A vector `exp` would change more bits and was left out. The prefill
  chunk was timed, not profiled.
* The size threshold (65,536 scores) was chosen so that a local layer's decode step keeps patch 0022's exact bits; it was not tuned by measurement.
  Around it a program gets exact bits for small operations and last-bit differences for large ones.
* An application that sets a non-default floating-point rounding mode on the calling thread would get different bits from worker threads; not handled
  (the exact path has the same exposure).
* The engine's full unit and e2e suites were not run on the patched tree, and the `turbo` workflow was not dispatched (no pull request by the round's rule).
