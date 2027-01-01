# Round 30 part C: eager launches replayed as card graphs ("autograph"), the decides measurement

Branch `r30-autograph`, off `origin/r29-fold` 0be1d805. Patch number reserved: 0102. **Nothing was built.** The decides measurement says that a
graph learner for eager launches cannot pay on the round's rows with today's stack, nor on part F's queued library calls (section 3). This document
is the result. Scripts are in `scripts/r30-autograph/` and data in `docs/autograph-r30-data/`.

Rig: AWS g6.2xlarge, NVIDIA L4 (sm_89, 24 GB), 8 vCPUs, us-east-1, driver 620.70.10, CUDA 13.0, torch 2.14.1+cu130, Ollama 0.21.0. Simulated card
`nvidia/l4` (the card's own profile). Every number below was measured on this rig in this round. Runs were pinned to vCPUs 0-7, one process at a
time. Every variant had its own route directory, kept between rounds, so the later rounds are the router's warm runs. Timings are medians of 3 kept
rounds after 2 warm rounds that were not kept (ResNet-50 decide.py: 1 warm round), alternating, with the order rotated and reversed each round.

## 0. Step 0

`base` = 0be1d805 built Release with `-DVGPU_LTO=OFF` (`scripts/r30-autograph/build.sh`).

- `turbo/tools/check.sh`: 615 files.
- Unit tests: 109/109 (turbo list) and 11/11 (host_gpu list).
- All 10 stand-in suites rc=0 with no FAIL line (`scripts/r28-fold/checks.sh`, `docs/autograph-r30-data/step0/summary.txt`).

## 1. The question and the method

The question: how much of each token (or iteration) is launch cost that one card graph per repeating stretch of eager launches would remove?

The existing card graphs (round 26, `turbo/docs/card-graph-r26.md`; round 28's GRAPHSHAPE and copy nodes) only take a program's own CUDA graphs. An eager
program pays two things per launch:
- the stack's launch path: shim entry, pass-through check, `try_launch`;
- the driver's `cuLaunchKernel`.

A card graph made from a recorded stretch would hold launches only up to the next point where the stack waits for the card or reads it back.

1. **Driver-call segments** (`probe.sh` + `segs.py`). A uprobe is placed on every launch, wait and copy function of `libcuda.so` (with the kernel
   handle, grid and block x of each launch, and the calling library from the call chain), over the decode window or the whole run.
   - The stream is cut at every `cuCtxSynchronize`, `cuStreamSynchronize`, `cuEventSynchronize` and device-to-host copy. Each piece is a segment,
     the most one card graph can hold.
   - A segment's signature is its sequence of (kernel, grid, block) for the stack's own launches.
   - "In a repeat" counts the launches of segments whose signature was seen before. Argument bytes are not visible to the probe, so this is an
     upper bound on exact repeats.
2. **Per-launch cost** (`launchcost.cu`: K one-block kernels per step, run eagerly and then as a CUDA graph, 3000 steps). Under `ALL=1` an eager
   launch costs 3.0 us in this stack, against 1.0 us as a node of a card graph; natively it costs 2.0 us eager and 1.0 us as a graph node
   (`launchcost-small.txt`).
   - mini-B with `VGPU_HOST_GPU_LAUNCHQ_PROF=1`: 6.8 us per launch inside `try_launch`, of which the driver's launch call is 3.6 us (the slope
     between `--new 16` and `--new 48`, `count-mini-B-*.log`).
   - The removable cost per launch replayed from a graph is therefore taken as 2 to 4 us.
3. **Timings** (`decide.sh` stage t and e):
   - native, `dflt` (0090 defaults), `dflt2` (A/A), `old` (`VGPU_HOST_GPU_DEFAULTS=0`), and for the eager loops also `all` (`ALL=1`);
   - mini-B and mini-h2048 by phase (`mini_start.py`, steady decode iteration);
   - ResNet-50 by `scripts/r28-libs2/decide.py` (per-leaf hooks, a synchronize around every leaf module);
   - **as main asked, ResNet-50 and a dense transformer stack as plain loops** (`eager_loop.py`: no hooks, one synchronize per iteration, median
     of 50). `tblock` is 8 blocks, hidden 1024, 16 heads, fp16, 64 tokens, with no data-dependent control flow;
   - granite3.1-moe:1b with `fold_oll.py`.
4. **perf** of the mini decode windows under `ALL=1` (`perf-*-all-decode.classes.txt`).

## 2. Result on the base tree (no queued library calls)

### Timings (ms per steady decode iteration, or per call)

| row | native | dflt | dflt2 (A/A) | old (DEFAULTS=0) | ALL=1 |
|---|---|---|---|---|---|
| mini-B decode iteration | 31.5 [31.2, 31.6] | 62.7 [62.2, 64.3] | 63.2 [62.1, 63.9] | 88.8 [85.4, 95.0] | 63.5 (single count run) |
| mini-h2048 decode iteration | 15.6 [15.4, 15.7] | 33.6 [33.3, 34.3] | 33.3 [33.2, 34.4] | 38.1 [37.3, 41.0] | - |
| ResNet-50 plain loop | 4.65 [4.54, 4.73] | 12.74 [12.67, 12.76] | 12.68 [12.40, 12.71] | 435.5 [434.2, 436.8] | 12.53 [12.48, 12.75] |
| tblock plain loop | 4.70 [4.66, 4.73] | 9.70 [9.57, 9.73] | 9.75 [9.65, 9.86] | 24.6 [24.4, 84.6] | 8.37 [8.30, 8.40] |
| ResNet-50 decide.py (hooks) | 10.6 [10.5, 11.0] | 18.2 [17.7, 18.3] | 17.9 [17.9, 18.2] | 483 [480, 491] | - |
| granite decode tok/s | 350.0 [348.9, 351.0] | 318.0 [317.7, 318.6] | 318.3 [315.4, 318.8] | 168.0 [167.3, 170.3] | - |

- Under the warm router, mini-B runs about 95% of its launches on the card (59,173 of 62,438 in a run), and mini-h2048 runs all of them there.
- Outputs:
  - The eager loops give one hash per variant in every round. tblock's hash equals native's; ResNet-50's equals decide.py's simulated hash.
  - `old` differs: its kernels run in the simulator.
  - mini rows: 3 shas in 3 rounds per simulated variant, the router's run-to-run choices (as in `turbo/docs/start-r29.md`).

### Segments (per token or iteration)

| row (variant probed) | stack launches | waits | launches per segment (2+ only) | launches in a repeated signature |
|---|---:|---:|---:|---:|
| mini-B decode (ALL=1) | 1,907 | 910 sync + 222 reads | 4-5 | 87.3% |
| mini-h2048 decode (ALL=1) | 1,153 | 410 sync + 197 reads | 4-5 | 91.7% |
| ResNet-50 plain loop (dflt) | 67 a forward | 157 a forward | 2-3 | 51.4% |
| tblock plain loop (ALL=1) | 218 an iteration | 123 an iteration | 6-9 | 86.8% |
| ResNet-50 decide.py (dflt) | 67 a forward | 175 a forward | 1 (every launch is followed by a wait) | 0% |
| granite decode | already one card graph a token (round 26) | | | |

What cuts the segments:
- **The stack's wait after every card-library call.** Every cuBLAS/cuBLASLt product and every cuDNN call (0061's `lib_call`, 0073's `lib2_call`)
  is followed by `cuCtxSynchronize`: 2,461 waits from the stack in 23 ResNet forwards, one per library call. This is the main cut on ResNet-50,
  tblock and mini-B.
- **The program's own reads.** mini-B's MoE calls `torch.nonzero(idx == e)` for each of 16 experts in each of 11 layers: each is a device-to-host
  read, about 220 a token.
- decide.py's per-leaf hooks synchronize around every module. That row cannot form any multi-launch segment, natively or here.

### Upper bound (estimate: repeated shapes, argument bytes not seen)

Removable time = launches in repeated segments x 2 to 4 us:

| row | removable, ms | of the iteration |
|---|---|---|
| mini-B | 1,660 x 2-4 us = 3.3 to 6.6 | 62.7 ms: 5 to 11% |
| mini-h2048 | 1,060 x 2-4 us = 2.1 to 4.2 | 33.6 ms: 6 to 13% |
| ResNet-50 plain loop | 34 x 2-4 us = 0.07 to 0.14 | 12.7 ms: 0.5 to 1% |
| tblock | 190 x 2-4 us = 0.4 to 0.8 | 9.7 ms: 4 to 8% |
| granite | 0 | |

The real share is lower than this. The bound assumes every repeated signature repeats with the same arguments:
- mini's attention segments change every token (`torch.cat` grows the KV cache, so `arange` and `masked_fill` sizes change);
- the expert segments depend on which experts `nonzero` selects;
- the shim entry and a key match stay on every eager launch.

perf of mini-B's decode under `ALL=1`: the main thread is on the CPU for the whole window. The real driver takes 23% of it (launch calls plus
waits), torch's CPU and CUDA sides 28%, libc 16%, the stack's runtime and host-GPU layer 13%. Only the launch-call share of the driver's time is
what a graph removes.

## 3. Again on part F's queued library calls (VGPU_HOST_GPU_LIBQ, patch 0105)

Main asked for this pass. The library calls' waits were what cut the segments, and part F's patch 0105 (`origin/r30-torchk` 63d8a5d8, including
the cuDNN / cuFFT commit) queues narrow cuBLAS / cuBLASLt calls behind the launches with no wait. Tree `libq` = that commit built on this rig;
script `libq.sh`; data `docs/autograph-r30-data/libq/`.

### Timings (ms per steady iteration, median [min, max] of 3 kept rounds; every variant from the `libq` tree)

| row | dflt | LIBQ=1 | LIBQ=1 again (A/A) | ALL=1 + LIBQ=1 |
|---|---|---|---|---|
| mini-B decode iteration | 63.3 [63.1, 63.6] | 58.3 [58.0, 58.4] | 58.1 [55.8, 59.1] | 56.7 [55.7, 57.5] |
| mini-h2048 decode iteration | 33.9 [33.0, 34.3] | 32.1 [31.8, 32.1] | 32.0 [32.0, 32.3] | 31.6 [30.9, 31.8] |
| tblock plain loop | 9.66 [9.62, 9.72] | 8.18 [8.14, 8.31] | 8.12 [8.04, 8.14] | 6.79 [6.64, 7.04] |
| ResNet-50 plain loop | 12.58 [12.46, 12.64] | 11.34 [11.32, 11.36] | 11.36 [11.24, 11.41] | 11.25 [11.18, 11.44] |

Hashes: one per variant on ResNet-50 (`7c030ea9e84eb743`, as on base) and on tblock (`56b5e30b8d4175ba`, native's).

### Segments with LIBQ=1 (ALL=1; one probe run each)

| row | segments | where the launches sit | launches in repeats with no library launch |
|---|---|---|---|
| tblock | 23 of about 214 launches each (whole iterations) | 99.7% share a segment with cuBLASLt launches | 0.3% |
| mini-B decode | 8-15 launches each (the `nonzero` reads still cut them) | 74% share a segment with library launches | 24.7% |
| mini-h2048 decode | 4-15 each | | 57.3% |
| ResNet-50 plain loop | unchanged: 2,463 waits, one per cuDNN / cuBLASLt call | LIBQ_LIB2 does not take this row's calls | 0% |

### The bound again (perf of the same windows, ALL=1 + LIBQ=1, `perf-*-all_libq*.children.txt`)

A learner of the round 26 kind captures noted `cuLaunchKernel` calls, so its graphs hold kernels only. It can take only the kernel-only repeats.
Its bound is the `try_launch` share times the share of launches in repeated kernel-only segments:

| row | `try_launch` share of the window | kernel-only repeats | bound |
|---|---:|---:|---:|
| mini-B decode | 15.8% | 24.7% | 3.9% |
| mini-h2048 decode | 15.4% | 57.3% | 8.8% |
| tblock (whole run of 600 iterations) | 7.3% | 0.3% | ~0 |
| ResNet-50 (whole run of 600 iterations) | 2.5% | 0% | 0 |

A learner that also captured the library calls would have a larger bound. It would re-issue each cuBLASLt / cuDNN call on the capturing stream,
with its handle, workspace and descriptors, and replay it as graph nodes. Taking all of `try_launch` plus `lib_call` as removable, with no replay
cost and exact argument repeats, gives:
- mini-B: 15.8 + 9.0 = 24.8%;
- mini-h2048: 15.4 + 5.1 = 20.5%;
- tblock: 7.3 + 8.1 = 15.4% of a whole run that includes about 3 s of start-up;
- ResNet-50: about 3%.

That bound ignores what a replay costs: a key match per eager launch, one push walk, the graph launch, and the shim entry, which stays. It also
assumes the arguments repeat. mini's attention arguments change every token as the KV cache grows, and its expert segments follow `nonzero`.

## 4. Decision

Main's rule was: build the learner on LIBQ if segments grow enough that the bound exceeds ~15% of a token on two rows. That is not the case for
the learner as specified, a card graph of recorded eager launches: its bound is 0 to 9% on every row, with and without LIBQ. Nothing was built,
and patch number 0102 is unused.

What would be needed for more, in order:
1. Library calls queued without waiting on every row. LIBQ does this for cuBLAS but not for ResNet-50's cuDNN calls on this rig (2,463 waits
   remain).
2. Library calls captured into the card graph (a new mechanism: the round 26 graph builder captures kernels only).
3. Argument patching for segments whose kernels repeat with new values: round 28's GRAPHSHAPE does this for program graphs, not eager segments.

Only with 1 and 2 does the generous bound reach 15-25% on mini-B, mini-h2048 and tblock. It stays about 3% on ResNet-50, and 0 on granite, whose
decode is already one card graph per token.

## 5. Proofs, tests, defaults

No code was changed, so there is no patch, no switch, no proof run and no default to set. Step 0 on the base tree is in section 0.

## 6. Not done, not measured

- The exactness of repeats: the probe does not read argument bytes. Every bound above is an upper bound.
- `granite` has no `host_gpu_graph` line, because Ollama's runner is killed (round 26's note).
- The mini rows' `dflt` probes ran in the simulator: in that one run the router chose its CPU side. `ALL=1` stands for the card path; the timed
  `dflt` runs put 95-100% of the launches on the card.
- `tblock`'s `dflt` probe ran in the simulator for the same reason (77 ms an iteration in that run).
- No nsys; no other card than the L4.
