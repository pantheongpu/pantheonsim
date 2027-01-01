# Sliding-window attention for Ergo-shaped decode (round 13, part B)

Ergo (`turbo/docs/ergo-proxy.md`) uses grouped-query attention with 64 query heads, 8 key/value heads and head dimension 128, a sliding window of 512 keys in
three of every four layers and global attention in the fourth. A decode step therefore needs, in a local layer, 512 keys out of a context of any length.
This page measures what the simulator spends on such a layer, and the turbo patch `turbo/patches/0022-sdpa-window.patch` that makes a local layer cost
what its window costs. **The workload is a hand-written program shaped like one Ergo layer group, not Ergo.** Raw data: `docs/ergo-swa-data/`.

## Result

cuDNN scaled-dot-product attention (the graph API's `SDPA` node, as cudnn-frontend, PyTorch's cuDNN backend and Transformer Engine issue it), one query
token, fp16, 64 q / 8 kv heads, head dimension 128, window 512, one group of four layers (three local, one global). Seconds for the four layers, median of
five alternating runs (the order rotates between settings), `VGPU_THREADS=1`, one pinned vCPU, nvidia/h100 profile. A = the build before this patch,
B = with it. The "A/A control" row is a second copy of A-simple in the same alternation.

| context | | A, simple | A, turbo | B, simple | **B, turbo** | B turbo vs A turbo |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 512 | 3 local layers | 0.0331 | 0.0333 | 0.0334 | 0.0336 | 0.99x |
| 512 | global layer | 0.0107 | 0.0107 | 0.0107 | 0.0107 | 1.00x |
| 512 | four layers | 0.0438 | 0.0439 | 0.0441 | 0.0444 | 0.99x |
| 4096 | 3 local layers | 0.4738 | 0.4725 | 0.4713 | **0.0364** | 13.0x |
| 4096 | global layer | 0.1553 | 0.1555 | 0.1556 | 0.1563 | 0.99x |
| 4096 | four layers | 0.6284 | 0.6280 | 0.6275 | **0.1925** | 3.26x |
| 32768 | 3 local layers | 4.0643 | 4.0601 | 4.0704 | **0.0357** | 114x |
| 32768 | global layer | 1.3534 | 1.3559 | 1.3610 | 1.3488 | 1.01x |
| 32768 | four layers | 5.4178 | 5.4160 | 5.4317 | **1.3841** | 3.91x |
| 65536 (one run each) | four layers | | 12.07 | 12.05 | 3.10 | 3.89x |
| 131072 (one run each) | four layers | | 25.44 | 25.62 | 6.31 | 4.03x |

* **The output is bit for bit the same** in every setting: the hash of the layers' output bytes is identical in all five settings at 512, 4096 and 32768
  (`ab-cudnn.txt`, last column) and in the single runs at 64k and 128k. `scripts/ergo-swa/same_bits.sh` does the same comparison over 11 mask shapes (below).
  Last-bit differences between the patched and unpatched path: none, and none are allowed (see "Why the bits are the same").
* A local layer now costs about 12 ms whatever the context (0.0357 s for three layers at 32k, 0.0356 s at 64k, 0.0348 s at 128k; most of it is the
  graph executor's fixed cost, which is also what a 512-key context pays). The four-layer group cannot get past 4x, because the global layer is a quarter
  of the layers and the patch does nothing for it: at 32k the group is now 97% global layer. **The cost that remains is the global layer**
  (1.35 s at 32k, about 4.8 s per 100k keys): the cuDNN host path converts K and V to double and computes scores and probabilities in double.
* At context 512 the window is the whole context, there is nothing to skip, the patch declines, and the times are the unpatched ones (0.99x, inside the
  noise: the A/A control is 1.00x with a spread of 2.5%).
* Noise: the A/A control (A-simple twice) is within 0.3% of A-simple at 4096 and 32768 (total 0.6284 vs 0.6266, 5.4178 vs 5.4262); spreads (max minus min over median)
  are 0.8% to 4.6%, so the 13x, 114x and 3.3x to 3.9x rows are far outside them.
* **Simple and turbo are the same speed on this workload.** The cuDNN host path is plain double-precision host code that turbo's CPU kernels do not touch:
  A-simple vs A-turbo is 1.00x everywhere. The patch is gated on turbo (below), so B-simple is as slow as A-simple.
* Peak resident memory is unchanged by the patch: 1.49 GB at 32k (`/usr/bin/time`, A and B within 0.1%), 2.85 GB at 64k and 5.67 GB at 128k (measured with the
  patch's first build, A and B within 1%), set by the global layer and the simulated device memory.

### The same layers written as plain CUDA kernels (turbo cannot help)

`swa_decode ... kernel` is the other way a program gets masked attention: three kernels (scores, softmax, mix) that compute every score of the context and
mask the ones outside the window (a framework's masked path), and `kernel_skip` is the same three kernels written to skip the masked keys themselves.
Same program, simple vs turbo, A and B build alike (the patch does not touch kernels; `kernels-patched-build.txt` and `baseline-step1-unpatched.txt`):

| context | masked kernels, simple | masked, turbo | window-aware kernels, simple | window-aware, turbo |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 0.189 | 0.187 | 0.189 | 0.187 |
| 4096 | 1.441 | 1.429 | 0.514 | 0.508 |
| 32768 | 11.69 | 11.57 | 3.15 | 3.12 |

Turbo gains 1% to 2% on these (the `expf` and the arithmetic are the only turbo-visible work); it does **not** skip a masked region a kernel computes.
A kernel that is written to skip (`kernel_skip`, 3.7x faster at 32k) is the kernel's own doing, and its output hash is the same as the masked
kernel's in the same mode. So the patch only helps where the simulator, not the program, owns the attention: the cuDNN graph API. An Ergo engine that
uses its own fused window kernel is already as fast as its kernel is, and one that computes the full scores and masks them is not helped by turbo.

**Round 15 follow-up:** the global layer is the subject of patch 0026 (`turbo/docs/ergo-gattn.md`), which runs large attention operations in single precision
under turbo, with last-bit differences. `same_bits.sh` therefore runs its turbo cases with `VGPU_TURBO_GATTN=0`, so that this page's claim (patch 0022 changes
no bit) is still what it tests; the program has six more cases since (17), which the script only compares.

## What the patch does

`Runner::run_sdpa` (`engine/nvidia/src/cudnn_backend.cpp`) computes attention on the host: it reads Q, K and V as doubles, forms every score of the
`[batch, q heads, query rows, keys]` rectangle with a host matrix product, runs the operation's score subgraph (the masks, as generic graph operations), takes
the softmax of every row, and multiplies the probabilities by V. A sliding-window mask is applied after the scores are formed, so the cost does not depend on
the window.

With the patch, under turbo only:

1. `plan_sdpa_window` looks at the score subgraph. When it is nothing but diagonal band masks (cuDNN's causal and sliding-window masks, which cudnn-frontend
   emits as one right-bound mask and, for a window, a left-bound mask, in a chain), all fill with minus infinity, and every number they read (bounds, the
   two sequence lengths of a bottom-right alignment) is one by-value scalar, it takes each query row's range of kept keys in closed form (the comparison and
   the mode decide whether a mask bounds the keys from above or from below) and **checks the range against the mask's own predicate** at both edges of
   the range and one key outside each (`in_band`, the function the unpatched path runs). Anything it cannot prove, it declines.
2. K and V are read for the keys any row keeps only, one (batch, head) at a time (`read_key_window`: reading the layout whole would copy the span across
   all heads, which was the first version's remaining cost, 7/8 of K, growing with the context).
3. `run_sdpa` forms the scores of that sub-rectangle only and sets the keys outside each row's range to minus infinity from the plan, instead of running the
   masks; everything after (softmax, the probabilities rounded to the I/O type, the product with V, statistics) is the unpatched code on the shorter key axis.

It declines, and the operation runs exactly as before, for: padding or sequence-length tensors on the SDPA operation, paged or ragged K/V, a sink token,
dropout, FP8, a bias or any score modifier that is not a band mask (alibi, soft-capping, an explicit bias), a mask that fills with something other than
minus infinity, a mask with a non-scalar bound, a band that covers the whole context (nothing to skip), non-float virtual tensors, and the backward pass.
`VGPU_TURBO_SWA=0` turns the path off in a turbo run (to time it against the unpatched path in one build); `VGPU_TURBO_SWA_TRACE=1` prints one line per use.

### Why the bits are the same

A masked score is minus infinity, so its softmax numerator is `exp(-inf) = +0`. The row sum starts at +0 and adds non-negative terms, so leaving out a
zero term changes no bit; the maximum is the same. The probabilities of the kept keys are therefore the same doubles. The product with V is one chain per
output element (`acc = acc + p * v`, no reassociation: the header comment of `nvidia/src/host_gemm.hpp`), starting at +0: a skipped term is `+0 * v`, which is +0 or -0 for finite
`v`, and adding a zero to a chain that is never -0 changes nothing. The unpatched path takes the same branch for non-finite V values (it skips the zero
probabilities), and the patched path checks finiteness over the band it reads; a non-finite value in a masked key cannot reach a probability that is exactly 0 in
either path. The test below is the evidence, the argument is why it is expected.

### Why it is turbo-only

The change is bit-exact, so simple mode could have it too. Round 13's rule is that such fast paths are turbo overlay (`turbo/`, never `engine/`), and the
enterprise product's simple mode is the public engine's. Moving the patch into `engine/` is a decision for whoever owns the public repository.

## The test

`scripts/ergo-swa/same_bits.sh <engine-build-dir>` (the `swa-same-bits` job of `.github/workflows/turbo.yml`; run in the toolchain image) builds
`scripts/ergo-swa/swa_same_bits.cu` and runs 11 cuDNN graphs: decode (64 q / 8 kv heads, head dimension 128, window 512, context 4096), window 1, two
batches with a window of 512 over 513 keys, a window wider than the context, causal only, prefill chunks (64 query rows over 2048 keys, window 128; 3 rows
over 1500 keys with head dimension 128), top-left alignment (64 over 64 with window 16; 40 over 200 with window 8, two batches), a window without a causal
bound, and a top-left case with an additive bias. It runs them in simple mode, in turbo with `VGPU_TURBO_SWA=0` and in turbo with the path on, and requires
identical output hashes in all three, that the path never runs when switched off or in simple mode, and that it runs in each of the six cases where a
band is narrower than the context and in none of the four where it is not (the eleventh, a window without a causal bound, is only compared; the path
declines it for a reason not looked into) (`same-bits-run.txt`). All 11 pass.

`swa_decode` (`scripts/ergo-swa/`) is the workload above (`swa_decode [context] [layers] [cudnn|kernel|kernel_skip] [window] [repeat]`); it checks three heads of
a local and of a global layer against a double-precision reference (worst error over bound 0.013 to 0.019 against a bound of 1) and prints the hash;
`sweep.py` is the alternating timing harness; `mkpatch.sh` regenerates the patch from an edited copy of the file.

## Setup

| | |
| --- | --- |
| Host | AWS, Xeon Platinum 8488C (Sapphire Rapids), 16 vCPU, 30 GB, Ubuntu 24.04, kernel 7.0.0-1018-aws, no GPU; vCPU 2 pinned (sibling idle) |
| Build | the layer of this branch (`origin/main` `2a3f1617` plus patch 0022) built with the CI toolchain image (`scripts/toolchain-image.sh cuda13.0`, CUDA 13.0, g++ 13.3) for B; A is the same tree before the patch |
| Program | `swa_decode`, nvcc 13.0 `-O2 -arch=sm_90`, cudnn-frontend 1.30.0, the shim's cuDNN |
| Run | `VGPU_GPU=nvidia/h100 VGPU_THREADS=1 VGPU_QUIET=1 VGPU_JIT=1 VGPU_JIT_LINK=1 VGPU_JIT_FUSE=1`; turbo adds `VGPU_ENTERPRISE_MODE=turbo VGPU_TC_EXACT=0` (the settings `scripts/r6prove/ab.py` uses, no license needed), simple `VGPU_ENTERPRISE_MODE=simple` |
| Timing | wall seconds around each layer in the program (one uncounted layer of each kind first; plan building, allocation and the check excluded) |

## Limits and what was not tested

* One shape family: decode of one token (the 64 q / 8 kv / 128 geometry), batch 1, fp16. Prefill chunks and two batches are in the same-bits test, not in
  the timings. A prefill chunk of Q rows over a window W reads W + Q keys; the patch is expected to help in proportion, which was not measured.
* Only the cuDNN graph API's forward SDPA. Not covered: backward, AMD (MIOpen and hipDNN have their own host paths), PyTorch's flash or memory-efficient
  attention (they are CUDA kernels, so the "kernel" rows above apply), cuBLAS-based attention written as matrix products, and any Ergo engine's own kernel.
  Whether the real Ergo's runtime uses cuDNN SDPA is not known.
* The global layer is untouched and is now 97% of the group at 32k; speeding it (single-precision scores, no double copies of K and V) would change what the
  simulator computes, which this patch deliberately does not.
* One host and one simulated GPU profile (nvidia/h100), five alternating pairs (one run each at 64k and 128k, where a run takes up to 40 s), simulator threads
  at one. With several simulator threads the host matrix product splits the work, the unpatched layer is faster, and the ratio is smaller; not measured.
* The number of query rows per call and the sequence lengths are read as by-value scalars. A graph that passes them as device tensors (variable-length
  batches) takes the unpatched path.
