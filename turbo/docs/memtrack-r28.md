# Round 28, part P: cheaper tracking and moving of memory between the simulator and the card

Patch `turbo/patches/0072-memtrack.patch` (a diff on top of 0067), new files `turbo/files/include/vgpu/host_gpu_r28_memtrack.hpp`,
`turbo/files/src/runtime/host_gpu_r28_memtrack_members.inc`, `turbo/files/tests/unit/test_turbo_memtrack_r28.cpp`. Switch
`VGPU_HOST_GPU_MEMTRACK` (off unless set). Scripts in `scripts/r28-memtrack/`, data in `docs/memtrack-r28-data/`.

Rig: g5.4xlarge, NVIDIA A10G (sm_86), 16 vCPUs (AVX2, no AVX-512), kernel 7.0.0-1021-aws, CUDA 13.0, Ollama 0.21.0 (its Vulkan backend is experimental and off;
`OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1` set in every Ollama run all the same). Simulated card `nvidia/l40s` for mini-Ergo, `nvidia/a10g` for Ollama.
Every number below is measured on this rig unless it says "estimate" or "not measured".

## Summary

- Two things were built behind `VGPU_HOST_GPU_MEMTRACK=1`: **exact small reads** (a small read of memory the card holds fetches just those bytes
  and leaves the chunk the card's) and **lazy pulls** (before a simulator launch, chunks only the card holds stay there until something touches them).
- **ALL=1** (5 alternating rounds, A/A control within 2%): decode x1.22 (mini-B), x1.49 (h2048), x1.36 (h4096); prefill-256 rows: prefill x1.15
  and x1.65, decode x1.50 and x1.60; whole-run wall x0.94 to x0.99.
- **The refused-launch storm** (part M's case): 566.6 s (one run in this A/B; 588.4 and 585.1 s in two earlier single runs) to 15.64 s
  (15.43-15.75, 5 runs): 36 times faster. 1,788,111 MiB pulled becomes 1,431 MiB.
- **Default rules** (`ROUTE=0`): no row changed beyond its A/A control, except Ollama granite prefill x1.33 (its changes of side no longer pull
  1.3 GiB).
- **Router on**: follows the policy it picks. One row is slower in wall: h2048 decode, x1.073: with the switch the router settles on the all-card
  policy (decode x1.13, prefill x0.85) where without it it settled on the default rules. That is the router's pricing (part V's item 3), but it is a
  slower row with the switch on.
- **Bits**: with the timing-based route rules off, the last logits are byte-identical with the switch at off, 1, lazy and exact on four rows
  including a storm. Verify error against the host-only simulator is the same number with and without the switch on every timed row.
  140 program files, 0 different. 94 of 94 unit tests, four stand-in suites pass.
- **Lazy pulls need a userfaultfd that answers kernel-mode touches** (`vm.unprivileged_userfaultfd=1` or `CAP_SYS_PTRACE`), or the opt-in
  `VGPU_HOST_GPU_MEMTRACK_USER=1`. Otherwise, detected at start, the run pulls eagerly as today; exact reads work everywhere.
- **Recommended default: stays off in this round** (section 7). Set it to 1 for all-card runs now.

## 1. What was measured first (the decides)

One run per cell of a build with counters added (`scripts/r28-memtrack/count_patch.py`; the timers add their own cost, so compare inside a table
only). `VGPU_HOST_GPU_ROUTE_DIR=off` in every run. "default" is `VGPU_HOST_GPU_ROUTE=0` (the rules before the router), "ALL" is `VGPU_HOST_GPU_ALL=1`.
Full tables: `docs/memtrack-r28-data/decide/`.

| workload, rules | wall s | MiB to card | MiB back | pushes: calls / s | gate pulls: calls / MiB / s | of them for a read <= 64 KiB | changes of side: calls / MiB pulled / s | pulled then never touched | written pages (faults) / write-watch s | sum walks and marks s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mini-B, ALL | 7.06 | 726.6 | 115.8 | 2401 / 0.08 | 1769 / 115.8 / 0.06 | 1689 | 0 | - | 3 / 0.00 | 0.17 |
| mini-B, default | 7.99 | 807.2 | 66.1 | 3492 / 0.16 | 0 | 0 | 0 | - | 13988 / 0.09 | 0.01 |
| mini-h2048-decode, ALL | 7.36 | 782.7 | 210.9 | 2351 / 0.08 | 3373 / 210.9 / 0.10 | not split in this run (3,349 exact reads in the A/B) | 0 | - | 3 / 0.00 | 0.32 |
| mini-h2048-decode, default | 7.26 | 580.0 | 8.8 | 2058 / 0.11 | 0 | 0 | 0 | - | 3266 / 0.06 | 0.00 |
| mini-h2048-p256, ALL | 7.80 | 792.9 | 797.6 | 2298 / 0.08 | 600 / 45.3 / 0.02 | not split (587 in the A/B) | 1 / 752 / 0.22 | 99.3% of 752 MiB | 3 / 0.05 | 0.19 |
| mini-h2048-p256, default | 7.67 | 717.9 | 52.2 | 1245 / 0.14 | 0 | 0 | 0 | - | 10858 / 0.05 | 0.01 |
| mini-h4096-decode, ALL | 16.36 | 2874.6 | 211.8 | 2178 / 0.36 | 3381 / 211.8 / 0.10 | not split (3,349 in the A/B) | 0 | - | 3 / 0.00 | 0.29 |
| mini-h4096-decode, default | 16.96 | 2610.1 | 17.9 | 2378 / 0.34 | 0 | 0 | 0 | - | 12404 / 0.10 | 0.00 |
| mini-h4096-p256, ALL | 17.60 | 2908.9 | 5712.0 | 2124 / 0.36 | 602 / 53.4 / 0.03 | 587 | 2 / 5659 / 1.25 | 99.7% of 5659 MiB | 1027 / 0.07 | 0.18 |
| mini-h4096-p256, default | 17.04 | 2830.9 | 103.5 | 1348 / 0.35 | 0 | 0 | 0 | - | 24716 / 0.07 | 0.01 |
| mini-B, ALL, MUFU refused (the storm) | 588.4 | 1016.1 | 1788111.2 | 5957 / 0.16 | 1761 / 115.3 / 0.07 | 1681 | 2733 / 1787982 / 552.75 | not recorded (the pass that records it was stopped after 40 minutes) | - / 139.75 | 1.19 |
| Ollama granite3.1-moe:1b, ALL | - | 1580.0 | 58.6 | 437 / 0.14 | 193 / 58.6 / 0.02 | 87 | 0 | - | 3 / 0.00 | 0.01 |
| Ollama granite3.1-moe:1b, default | - | 1588.6 | 1305.8 | 505 / 0.15 | 54 / 6.8 / 0.00 | 18 | 68 / 1298 / 0.40 | 98.4% of 1297 MiB | 966 / 0.17 | 0.01 |
| Ollama smollm2:latest, ALL | - | 2255.6 | 5.6 | 402 / 0.21 | 54 / 5.6 / 0.00 | 18 | 0 | - | 3 / 0.00 | 0.00 |
| Ollama smollm2:latest, default | - | 2255.6 | 5.6 | 402 / 0.20 | 54 / 5.6 / 0.00 | 18 | 0 | - | 3 / 0.00 | 0.00 |

Notes. "Write-watch s" is the time in its ioctls (mark, scan, release, and the marks of kept chunks); a fault itself is about 1 µs (`mbench`).
"Sum walks and marks" is the per-launch bookkeeping of ALL=1. The Ollama rows have no wall here (the server's run is four requests; its timings are
in section 3); the runner's counters were printed with `exitwatch.c` (Ollama ends its runner with a kill, which skips the exit summary). In the
mini-Ergo default rows the simulator's launches never find card-only chunks to pull, so there is nothing for lazy pulls to do there.

What it shows:

- **Steady state under ALL=1 is small reads.** mini-B: 1,769 pulls through the gate, 1,592 of them for a read of 64 bytes or less (the program
  reads a scalar; the gate pulls the whole 64 KiB chunk, makes it the simulator's, and the next launch that writes it makes it the card's again:
  115.8 MiB came back for 0.4 MiB read).
- **A change of side pulls everything and almost none of it is used.** mini-h2048-p256 under ALL=1 has one change of side: 752 MiB pulled in 0.22 s,
  99.3% of it never touched by the CPU side before the run ended.
- **The refused-launch storm (part M's case) is all pulls.** mini-B, ALL=1, every MUFU kernel refused (`VGPU_HOST_GPU_TURBO_OFF=mufu`): 14,500
  launches on the card, 2,938 in the simulator, 2,733 changes of side; 588.4 s wall (7.1 s without the refusals), 552.8 s of it in
  `reset_for_simulator`: 1,788,111 MiB came back (pull_dtoh 252 s, pull_write 200 s, keep marks 40.7 s, write-watch arm 38.2 s, scan 22.1 s).
- **Write tracking is not where the time is.** Default rules: 3k to 14k write-protect faults a run (about 1 µs each, `mbench`), 0.06 to 0.10 s of
  write-watch ioctls in runs of 7 to 17 s. Sum walks: 0.05 to 0.32 s under ALL=1.
- **Pushes are already few and large.** mini-B ALL=1: 2,401 push ranges for 726.6 MiB (0.08 s); h4096 decode: 2,875 MiB in 0.36 s, 12 to 13 GB/s,
  the card's copy rate (`mbench`: 13 GB/s from 16 MiB up).

Main's decision on these: build (1) lazy pulls and (2) exact small reads; drop (3) cheaper dirty tracking and (4) batched pushes. Section 6 has
the numbers behind dropping them.

## 2. What was built

`VGPU_HOST_GPU_MEMTRACK=1` (or `on`) turns on both parts; `lazy` and `exact` each one; unset or `0` is today's code path, untouched.

### 2.1 Exact small reads (`exact`)

A read through the gate of at most 64 KiB whose chunks only the card holds is answered with exactly those bytes: one `cuMemcpyDtoH` of the read's
length into the host memory under the gate's lock, no change of state. The chunk stays the card's, so the next launch on the card pushes nothing and
marks nothing. A limiter (`SmallReads`: 4 reads of one chunk between two card launches) sends a chunk that is read again and again down the old path,
which pulls it whole once. Writes, and reads over 64 KiB, take the old path.

### 2.2 Lazy pulls (`lazy`)

Before a launch of the simulator's, today's code pulls every chunk only the card holds. With `lazy`, a chunk whose host memory is a private heap
chunk is instead left on the card:

- its host pages are dropped (`MADV_DONTNEED`) and its range is registered for missing-page events on the write watch's own userfaultfd;
- the first touch of it by any thread (read or write) stops that thread in the kernel; a service thread (one per runtime) reads the event, reads the
  64 KiB chunk from the card (`cuMemcpyDtoH` into its own buffer) and installs it with `UFFDIO_COPY`, which wakes the thread. Invariant: a live
  entry has no host page and the card's bytes are the truth;
- during the simulator's side the residency table says "the simulator's" for these chunks, exactly as after a real pull, so every existing rule
  sees what it saw before;
- before the next launch on the card (and before a copy that reads the card), `r28memtrack_card_side()` hands the chunks still untouched back to the
  card: their table entry becomes "the card's" again, with no copy either way. A chunk touched in between stays the simulator's and is pushed as
  any written chunk is;
- a chunk that is freed (the memory manager's release hook) or about to be overwritten by a whole-chunk pull is cancelled: never read from the card;
- nothing is pulled at exit.

Not lazy: chunks in a spill file (no lazies at all once a spill file is in use), memory that is not 64 KiB-aligned heap chunks, a verify run
(`VGPU_HOST_GPU_VERIFY`: the simulator's memory is the reference there), more than 12,000 registered runs at once (the rest is pulled as before).

### 2.3 host_gpu.cpp hunks

One `#include` of the header, one of the members file, and one call per hook: `reset_for_simulator` (lazy), `pull_chunks` (cancel), `before_access`
(lost check; exact read), `launch` and `pull_for_copy` (hand back), `print_summary`, `for_device` (read the switch). Elsewhere: `WriteWatch::descriptor()`
and a privileged descriptor tried first when the switch asks for lazy pulls (`host_gpu_resident.hpp`); a release hook in `memory_backing`; a
thread-local flag around the SASS JIT's `fork` (section 4.3); the stand-in driver's `STUB_DTOH_FAIL_AFTER`.

The summary line at exit (with `VGPU_QUIET=0`): `host_gpu_memtrack: lazy= exact= flips= left_on_card_bytes= left_chunks= pulled_at_once_bytes=
armed_chunks= filled_chunks= filled_bytes= cancelled= freed_unread= freed= back_to_card= touched_between= strays= refused= runs_registered= flip_s=
arm_s= fill_s= exact_reads= exact_bytes= exact_left_to_gate= exact_s= kernel_touches= lost= fork_fills=`.

## 3. Results

### 3.1 The A/B

`scripts/r28-memtrack/ab28.sh` (through `scripts/r18/ab.py`): one build (0072 on r28-base 5c4ea8bf), the switch the only difference; 5 recorded
alternating rounds after one unrecorded warm-up round, one process at a time, vCPUs 0-15, `VGPU_MEMO=0`. "on" is `VGPU_HOST_GPU_MEMTRACK=1
VGPU_HOST_GPU_MEMTRACK_USER=1` (this rig's descriptor is user-mode only). Route directories: `VGPU_HOST_GPU_ROUTE_DIR=off` in the ALL=1 and ROUTE=0
variants; the two router variants each have their own, emptied before the row set (`routedir/ab28-a` for off, `routedir/ab28-mt` for on), so the
router rows start with no table and learn over the 6 runs. Cells are median (min-max); "on/off" is the ratio of medians, and in brackets the same
ratio for the A/A control (a second "off" variant against the first). Wall is the whole process. Ollama: a fresh server per run, wall is server
start to server end (load, four requests, unload; it includes fixed waits), tok/s are the warm second prefill and decode; Ollama 0.21.0, device
`library=CUDA name=CUDA0 description="NVIDIA A10G"` (the simulated card), "experimental Vulkan support disabled" in the server log.

| workload | rules | wall s, off | wall s, on | on/off [A/A] | prefill tok/s, off | on | on/off [A/A] | decode tok/s, off | on | on/off [A/A] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mini-B | ALL=1 | 7.06 (6.70-7.18) | 6.79 (6.78-6.91) | x0.962 [1.004] | 80.3 (79.7-81.0) | 81.6 (80.8-81.8) | x1.016 [1.002] | 10.11 (9.95-10.29) | 12.36 (12.06-12.64) | x1.222 [0.989] |
| mini-B | ROUTE=0 | 8.18 (7.93-8.26) | 8.07 (7.94-8.12) | x0.987 [0.988] | 55.0 (54.8-55.2) | 54.7 (54.0-54.9) | x0.995 [0.998] | 8.41 (8.30-8.62) | 8.36 (8.29-8.50) | x0.994 [1.009] |
| mini-B | router | 7.23 (7.04-8.55) | 6.98 (6.79-8.57) | x0.965 | 80.4 (43.0-80.9) | 81.1 (43.0-81.4) | x1.009 | 9.78 (7.62-9.90) | 12.07 (7.61-12.30) | x1.234 |
| mini-h2048-decode | ALL=1 | 7.74 (7.71-7.80) | 7.42 (7.14-7.45) | x0.958 [0.997] | 20.9 (20.7-21.0) | 21.0 (20.9-21.2) | x1.006 [1.000] | 16.59 (16.34-16.91) | 24.73 (23.80-25.04) | x1.491 [0.996] |
| mini-h2048-decode | ROUTE=0 | 6.95 (6.90-6.97) | 6.89 (6.59-6.95) | x0.992 [0.997] | 24.8 (24.7-24.9) | 24.8 (24.4-24.9) | x1.002 [1.001] | 21.92 (21.54-22.17) | 22.06 (21.29-22.22) | x1.006 [0.977] |
| mini-h2048-decode | router | 6.91 (6.45-7.86) | 7.42 (7.16-7.45) | x1.073 | 24.9 (20.7-26.0) | 21.2 (21.0-26.0) | x0.852 | 21.19 (16.01-21.87) | 23.85 (18.43-24.23) | x1.125 |
| mini-h2048-p256 | ALL=1 | 7.73 (7.67-7.77) | 7.68 (7.41-7.74) | x0.993 [0.995] | 128.8 (127.2-129.6) | 148.1 (148.1-149.0) | x1.150 [1.001] | 6.25 (6.07-6.29) | 9.36 (9.31-9.48) | x1.497 [1.001] |
| mini-h2048-p256 | ROUTE=0 | 7.29 (7.15-7.33) | 7.33 (6.96-7.36) | x1.004 [1.002] | 116.9 (116.5-117.2) | 117.0 (116.3-117.7) | x1.001 [1.001] | 11.23 (11.15-11.35) | 11.22 (11.16-11.39) | x0.999 [0.998] |
| mini-h2048-p256 | router | 7.73 (7.51-7.76) | 7.65 (7.51-7.68) | x0.990 | 129.4 (104.0-130.2) | 148.9 (104.0-149.5) | x1.150 | 6.23 (6.16-11.38) | 9.60 (9.30-11.49) | x1.541 |
| mini-h4096-decode | ALL=1 | 16.44 (16.34-16.52) | 16.03 (14.76-16.80) | x0.975 [0.997] | 19.9 (19.8-19.9) | 20.1 (19.9-20.1) | x1.007 [0.998] | 15.63 (15.13-15.86) | 21.23 (20.67-21.56) | x1.358 [0.990] |
| mini-h4096-decode | ROUTE=0 | 16.23 (16.15-16.32) | 14.95 (14.78-16.31) | x0.921 [0.996] | 19.1 (19.0-19.2) | 19.1 (18.9-19.1) | x0.998 [0.996] | 16.98 (16.86-17.13) | 17.14 (16.91-17.35) | x1.010 [1.025] |
| mini-h4096-decode | router | 16.42 (15.00-16.75) | 16.09 (14.81-16.75) | x0.980 | 19.9 (17.7-20.0) | 20.1 (17.6-20.2) | x1.008 | 15.49 (9.63-15.65) | 20.50 (9.62-21.36) | x1.323 |
| mini-h4096-p256 | ALL=1 | 17.64 (17.51-17.99) | 16.55 (15.65-16.59) | x0.938 [1.010] | 78.6 (78.1-79.0) | 129.9 (128.5-130.1) | x1.652 [0.999] | 5.68 (5.55-5.78) | 9.10 (8.74-9.11) | x1.603 [0.991] |
| mini-h4096-p256 | ROUTE=0 | 16.98 (15.63-17.72) | 17.04 (15.65-17.10) | x1.004 [1.004] | 79.7 (79.2-80.2) | 79.8 (79.5-80.3) | x1.000 [0.999] | 9.10 (8.96-9.46) | 9.35 (8.95-9.39) | x1.028 [1.004] |
| mini-h4096-p256 | router | 17.73 (17.04-18.27) | 16.63 (15.33-18.25) | x0.938 | 78.1 (56.1-78.7) | 129.6 (56.1-130.2) | x1.660 | 5.62 (5.56-6.84) | 8.99 (6.74-9.05) | x1.598 |
| ollama-granite3.1-moe-1b | ALL=1 | 13.23 (13.18-13.25) | 13.26 (13.19-13.29) | x1.002 [0.998] | 1135.4 (1128.6-1261.0) | 1186.2 (1132.3-1229.1) | x1.045 [1.007] | 235.56 (232.97-240.66) | 236.71 (225.98-239.26) | x1.005 [1.014] |
| ollama-granite3.1-moe-1b | ROUTE=0 | 14.96 (14.88-15.14) | 14.68 (14.66-14.80) | x0.981 [1.010] | 570.0 (537.9-590.9) | 757.9 (735.5-768.8) | x1.330 [0.996] | 236.34 (231.41-238.73) | 229.87 (221.11-239.39) | x0.973 [0.988] |
| ollama-smollm2-latest | ALL=1 | 13.62 (13.35-13.93) | 13.86 (13.40-13.96) | x1.017 [1.018] | 3836.3 (3772.3-3845.5) | 3834.8 (3754.1-3874.6) | x1.000 [0.995] | 190.06 (186.81-190.14) | 188.13 (187.74-192.33) | x0.990 [0.991] |
| ollama-smollm2-latest | ROUTE=0 | 15.05 (15.02-15.06) | 14.99 (14.66-15.28) | x0.996 [0.998] | 3779.0 (3753.6-3796.6) | 3774.1 (3744.8-3826.2) | x0.999 [1.003] | 190.88 (190.02-192.21) | 189.19 (189.06-190.73) | x0.991 [0.981] |
| mini-B storm (ALL=1, MUFU refused) | ALL=1 | 566.55 (one run) | 15.64 (15.43-15.75) | x0.028 | 1.11 | 33.2 (33.0-33.3) | x29.9 | 0.018 | 1.22 (1.21-1.24) | x67.8 |

Raw files: `docs/memtrack-r28-data/ab/`, per-variant tables with the shas in `ab-tables.md`.

Reading it:

- **ALL=1**: faster on every mini-Ergo row; the two Ollama rows are inside their A/A control (granite prefill x1.045 with overlapping ranges).
- **ROUTE=0**: the mini-Ergo rows do nothing different (the summary shows `lazy=0 exact_reads=0`: under these rules the simulator's launches find
  no card-only chunk) and stay inside the A/A control. Granite: prefill x1.33 (537.9-590.9 to 735.5-768.8 tok/s), wall x0.981; 1,304.6 MiB came
  back without the switch, 98.3 MiB with it (204 resets for the simulator's side, 963 chunks read at first touch, 101,877 handed back untouched). Its decode
  x0.973 against an A/A of x0.988 with overlapping ranges (231-239 and 221-239 tok/s): not separable from noise in 5 rounds.
- **h4096 rows, wall**: the wall has two modes about 1.4 s apart in "off" variants too (h4096-p256 ROUTE=0 off: 15.63-17.72; h4096-decode router
  off: one run at 15.00). The summary's `host_gpu_start: thread_s` moves with it. So h4096-decode ROUTE=0 "x0.921" is that, not the switch (its
  tok/s did not move).
- **Router**: per round the router's rows have the sha of the policy it ran (`ab-tables.md`). Round 1 is a trial of another policy in both variants (its own sha, slower). On
  mini-B, h4096-decode and both p256 rows it settles on the all-card policy with and without the switch, and the switch's gain is that policy's
  gain. On **h2048-decode** it settles on the default rules without the switch (rounds 2-4: 6.91 s, prefill 24.9, decode 21.5 tok/s) and on the
  all-card policy with it (rounds 0, 2-4: 7.42 s, prefill 21.2, decode 24.0 tok/s): decode is faster, prefill and wall are not (wall x1.073).

### 3.2 The two parts apart (ALL=1)

`docs/memtrack-r28-data/ab-parts/`, same method, variants off / `exact` / `lazy` (with `_USER=1`) / `1`:

| row | off | exact | lazy | 1 |
|---|---:|---:|---:|---:|
| mini-B decode tok/s | 9.87 (9.77-10.40) | 12.43 (12.01-12.58) | 10.23 (9.96-10.42) | 12.26 (12.07-12.58) |
| mini-B wall s | 7.08 (6.97-7.17) | 6.80 (6.76-6.97) | 6.90 (6.64-6.95) | 6.98 (6.48-7.04) |
| h2048-decode decode tok/s | 16.70 (16.17-16.98) | 24.86 (23.59-24.91) | 16.48 (16.25-16.85) | 24.59 (23.84-24.82) |
| h2048-decode wall s | 7.73 (7.71-7.81) | 7.41 (7.35-7.47) | 7.73 (7.71-7.74) | 7.38 (7.14-7.40) |
| h4096-p256 prefill tok/s | 78.4 (77.6-79.0) | 79.6 (78.8-79.8) | 128.6 (127.2-128.9) | 129.8 (128.3-130.4) |
| h4096-p256 decode tok/s | 5.62 (5.58-5.72) | 6.46 (6.41-6.60) | 7.76 (7.54-7.83) | 9.01 (8.89-9.11) |
| h4096-p256 wall s | 17.71 (16.36-18.06) | 17.52 (17.47-18.19) | 16.75 (16.60-16.84) | 16.55 (16.53-16.69) |
| storm wall s | (566.6) | not run | 16.07 (15.59-16.45) | 15.53 (15.39-15.78) |

Steady decode under ALL=1 is the exact reads; a change of side is the lazy pulls; the storm is the lazy pulls.

### 3.3 What the counters say with the switch on

| row | came back MiB, off | on | changes of side | left on the card (MiB, summed over the changes) | read at first touch | handed back untouched (chunks) | exact reads (bytes) |
|---|---:|---:|---:|---:|---:|---:|---:|
| mini-B, ALL=1 | 115.8 | 14.5 | 0 | 0 | 0 | 0 | 1,689 (421,632) |
| h2048-decode, ALL=1 | 210.9 | 5.1 | 0 | 0 | 0 | 0 | 3,349 (243,584) |
| h4096-decode, ALL=1 | 211.8 | 5.2 | 0 | 0 | 0 | 0 | 3,349 (457,600) |
| h2048-p256, ALL=1 | 797.6 | 47.3 | 1 | 718 | 64 chunks (4 MiB) | 12,772 | 587 (84,624) |
| h4096-p256, ALL=1 | 5,712.0 | 79.5 | 2 | 5,609 | 192 chunks (12 MiB) | 91,447 | 587 (150,544) |
| storm | 1,788,111 | 1,430.8 | 2,733 | 1,787,958 | 22,187 chunks (1,380 MiB) | 33,827,356 | 1,681 (421,568) |
| granite, ROUTE=0 | 1,304.6 | 98.3 | 204 | 6,419 | 963 chunks (60 MiB) | 101,877 | 18 (73,728) |

In the storm the 2,733 changes of side cost 2.40 s in all with the switch (0.29 s arming, 1.25 s reading chunks at first touch) against 552.8 s.
`touched_between=0`, `strays=0`, `refused=0`, `lost=0` in every run.

### 3.4 The same with a descriptor that answers the kernel's touches

`vm.unprivileged_userfaultfd=1` set for these runs only (and set back to 0 after), `VGPU_HOST_GPU_MEMTRACK=1` without the `_USER` switch
(`kernel_touches=1` in the summary). `docs/memtrack-r28-data/ab-priv/`: mini-B ALL=1 decode x1.248 [A/A 0.988], wall x0.957; h4096-p256 ALL=1 prefill
x1.652, decode x1.594, wall x0.944 [1.006]; storm 15.59 s (15.33-16.13), 5 runs. The same as the user-mode descriptor.

### 3.5 Bits and error

**Same bytes with the switch.** The default rules choose some routes from measured times (0061's warm race and measured library rule; the gemm
rule also looks at where the operands are), so two runs of one setting already give different low bits (`det-default-rules.txt`,
`det-gemm-pinned.txt`; turbo/docs/phase-r28.md on r28-phase describes it). With those off (`VGPU_HOST_GPU_ALT=0 GEMM=0 LIBS=0 RATES=0`),
`scripts/r28-memtrack/bits28.sh` compares the last logits of a run with the switch at 1, lazy and exact against a run without it:

| row | 1 | lazy | exact | what ran |
|---|---|---|---|---|
| storm16 (mini-B shape, 16 tokens + 2, ALL=1, MUFU refused) | same bytes | same bytes | same bytes | 6,967 / 6,818 chunks read at first touch; 2,161 exact reads |
| mini-B, ALL=1 | same bytes | same bytes | same bytes | 9,216 exact reads |
| h2048-p256, ALL=1 | same bytes | same bytes | same bytes | 1,550 exact reads; no change of side under these settings |
| h2048-decode, ROUTE=0 | same bytes | same bytes | same bytes | nothing for the switch to do |

Both with the user-mode descriptor (`bits/bits.txt`) and with the full one (`bits-priv/bits.txt`). The lazy path's bytes are shown by storm16 only.

**Error against the simulator on the host alone** (`scripts/r28-memtrack/verify28.sh`, one run per cell with the last logits dumped; differing
words of the logits and the worst |x - host| over the largest |host logit|; no NaN anywhere; `verify/error.txt`):

| row | ALL=1 off | ALL=1 on | ROUTE=0 off | ROUTE=0 on | router off | router on |
|---|---|---|---|---|---|---|
| mini-B (2,048 words) | 1664, 9.8e-4 | 1664, 9.8e-4 | 1687, 1.03e-3 | 1648, 1.08e-3 | 1648, 1.08e-3 | 1656, 9.8e-4 |
| h2048-decode (4,096) | 3133, 6.9e-3 | 3133, 6.9e-3 | 4084, 0.515 (ids differ) | 4084, 0.515 (ids differ) | 4084, 0.515 (ids differ) | 4084, 0.515 (ids differ) |
| h4096-decode | 3443, 1.02e-2 | 3443, 1.02e-2 | 3349, 1.09e-2 | 3349, 1.09e-2 | 3349, 1.09e-2 | 3349, 1.09e-2 |
| h2048-p256 | 3088, 9.5e-3 | 3088, 9.5e-3 | 3236, 7.4e-3 | 3236, 7.4e-3 | 3236, 7.4e-3 | 3236, 7.4e-3 |
| h4096-p256 | 3633, 1.31e-2 | 3633, 1.31e-2 | 3585, 1.63e-2 | 3585, 1.63e-2 | 3585, 1.63e-2 | 3585, 1.63e-2 |
| storm (mini-B, MUFU refused) | 1661, 1.18e-3 | 1677, 1.18e-3 | | | | |

The generated ids are the host's on every row but one: **h2048-decode under ROUTE=0 and under the cold router gives other ids than the host-only
run (worst relative error 0.515), with and without the switch, same numbers.** It is not from this patch (the switch does nothing on that row), it
was not investigated here, and it is reported to main. The mini-B ROUTE=0 and router cells differ between off and on by the run-to-run variation
above (their shas vary between runs of one variant in the A/B too). Ollama: the warm decode's text is the same in all 30 runs of each model; granite's first (cold) decode gave another text in 2 of the 5 runs of one "off" variant (ROUTE=0) and one text in the other 28, including all 10 with the switch on.

### 3.6 After the merge of r28-base ad88f02f

Sections 3.1 to 3.5 and the 140 files were run on 0072 over r28-base 5c4ea8bf. r28-base then moved to ad88f02f (two fixes of 0061's warms at
exit; no patch file changed, 0072 applies as it is) and was merged into the branch. On the merged head, same rig (`docs/memtrack-r28-data/merged/`,
`scripts/r28-memtrack/chain5.sh`):

| what | result |
|---|---|
| unit tests, `ctest -j16` | 93 of 94: `test_turbo_ptx_card` failed in 0.03 s under `-j16` and passes alone 3 of 3 (the same on r28-base at step 0) |
| stand-in suites: the four above and the base's new `run_host_gpu_warm_exit_stub` | PASS, all five |
| same bytes (`bits28.sh`, the four rows, 1 / lazy / exact against off) | same bytes, all 12 |
| mini-B, ALL=1 | decode 10.17 (9.78-10.24) to 12.21 (12.06-12.48), x1.201 [A/A 0.964]; wall x0.998 [1.012] |
| mini-B, ROUTE=0 | decode x0.976 [A/A 0.977]; wall x1.014 [1.029] |
| mini-B, router | decode x1.256; wall x0.961 |
| h4096-p256, ALL=1 | prefill 78.5 to 129.2 tok/s, x1.646 [1.000]; decode x1.578 [0.996]; wall x0.944 [0.995] |
| h4096-p256, ROUTE=0 | prefill x0.994 [0.998]; decode x0.990 [0.987]; wall x1.004 [1.003] |
| h4096-p256, router | prefill x1.651; decode x1.577; wall x0.941 |
| storm, switch on | 15.87 s (15.34-15.98), 5 runs, one sha |

The other rows, the verify table, the full-descriptor runs and the 140 files were not repeated on the merged head.

## 4. Hazards of the missing-page design

### 4.1 Touches made in kernel mode

A system call or a driver ioctl handed a pointer into a dropped chunk faults in kernel mode. What happens then depends on the descriptor:

| descriptor | how it is got | a kernel-mode touch of a lazy chunk |
|---|---|---|
| user-mode only (`UFFD_USER_MODE_ONLY`) | any process, `vm.unprivileged_userfaultfd=0` | not delivered: the call fails with `EFAULT` |
| full | `vm.unprivileged_userfaultfd=1`, or `CAP_SYS_PTRACE` | delivered: the call waits, the service thread answers, the call goes on |

- **Today's write watch** (before this patch) opens the descriptor with `UFFD_USER_MODE_ONLY` always. It only write-protects, in asynchronous mode,
  where the kernel resolves every fault itself, so the flag changes nothing for it.
- **With `VGPU_HOST_GPU_MEMTRACK` asking for lazy pulls**, the write watch first tries a full descriptor and falls back to the user-mode-only one.
- **This rig**: `vm.unprivileged_userfaultfd = 0`, uid 1000, no capabilities: user-mode only. Measured: `write()` from a dropped chunk fails with
  errno 14 (`lzprobe`, the unit test).
- **A default Ubuntu** ships `vm.unprivileged_userfaultfd=0` (the kernel's default since 5.11): the same as this rig. Not measured on another
  machine. **A container**: not measured. Docker's default seccomp profile is documented as blocking `userfaultfd` altogether; then the write watch
  itself is unavailable (as today) and there are no lazy pulls: everything is pulled as before.
- **Detected at start, not a crash.** `LazyPull::start` runs a self-test on a scratch page: a `write()` from a dropped page into a pipe (sets
  `kernel_touches`), then a user-mode touch with a 2 s limit. If kernel touches are not answered, lazy pulls are **not used** (the run pulls
  eagerly, as without the switch, and says so with `VGPU_HOST_GPU_LOG=1`) unless `VGPU_HOST_GPU_MEMTRACK_USER=1` is also set. If even the user-mode
  touch is not answered, no lazy pulls. The stand-in step `mt_plain` and the unit test check both outcomes; the storm row was run both ways (section 3).
- **Who could make such a touch.** The program has no pointer into this memory (it holds device addresses; the simulator's host memory behind them is
  private). The runtime's own driver calls never get a chunk pointer: pushes go through `push_buf` or the pinned pipe buffers and pulls come into
  `pull_buf` (every `cuMemcpyHtoD`/`DtoH` call site in host_gpu.cpp was read for this). `cuMemHostRegister` is used only for the program's own
  mapped host buffers (the hostmap rule), which are not chunks. A spill file's
  I/O is the one system call on chunk memory, and lazies are off when a spill file is in use. With `VGPU_HOST_GPU_MEMTRACK_USER=1` on a
  user-mode-only descriptor, a code path this audit missed would get `EFAULT` from its system call: that is why it is opt-in.

### 4.2 Deadlock between the faulting thread and the service read

The service thread's read (`r28memtrack_fetch`) takes no lock of the runtime's: it makes the context current and calls `cuMemcpyDtoH` into its own
buffer. The thread that waits may hold the gate's lock or anything else. The driver orders the copy after the work queued on the card.

The one way to wait for ever would be a fault taken *inside* a driver call (the driver touching a lazy chunk while it holds the context): excluded
by 4.1's rule that no driver call gets a chunk pointer.

Shown:

- **A fault inside a card launch.** Normally a card launch finds no lazy chunk (they are handed back first). The stand-in step `mt_noside`
  (`VGPU_HOST_GPU_MEMTRACK_TEST=noside`, a test knob) skips the hand-back, so every card launch finds the lazy chunks as the simulator's and pushes
  them: its reads of them happen on the launch path, under the gate's lock, between its driver calls. 14,243 chunks (890 MiB) were answered that
  way in the run; same output as the mode off; it ends.
- **Faults inside the simulator's launches and library calls.** The storm row runs 2,938 simulator launches and 802 cuBLAS calls kept on the
  host by rule (`host_gpu_libs: cublas=96/802/0`) between 14,500 card launches, with lazy chunks live across 2,733 changes of side: 22,187 chunks
  were answered at first touch. 20 timed runs with the user-mode descriptor and 5 with the full one: none hung, `strays=0`. Which touches came
  from a library call and which from the interpreter is not recorded.
- **Threads.** The unit test has 8 threads touch the same 16 lazy chunks at once, 40 rounds: one read of the card per chunk, all see its bytes.

Not shown: a fault under part O's queued launches (r28-launchq is not in this tree). The service read is an ordinary synchronous `cuMemcpyDtoH`,
which the driver orders after queued work, and it takes none of the runtime's locks, so the design does not depend on who holds the queue; but it
was not run together.

### 4.3 fork, the program's own madvise/mremap/munmap, exit

- **fork.** A child does not inherit the registration's service (the thread is not in the child) and its copy of a lazy chunk would be a zero page.
  A `pthread_atfork` prepare handler reads back every live chunk before the fork (`fork_fills` in the summary), so a child sees real bytes. One
  exception: the SASS JIT's fork, whose child only `exec`s the compiler, sets a thread-local flag and skips the read-back (found in the storm:
  without the exception 13,200 to 22,121 chunks were read back for compiler children that never looked at them). Unit test: a child reads a chunk
  that was lazy before the fork.
- **madvise / mremap / munmap by the program.** The program cannot name this memory (4.1). The memory manager's own release goes through the release
  hook, which unregisters the chunk and forgets it (unit test `lazy_chunks_of_the_memory_manager_are_forgotten_when_it_gives_them_back`).
- **Exit with chunks still lazy.** Nothing is pulled: the runtime's teardown does not touch them (an `atexit` flag only keeps a read that fails
  during teardown from being reported as a loss). Measured: h2048-p256 ALL=1 leaves 5,609 MiB on the card over its two changes of side and reads
  back 12 MiB in the whole run; "came back" is 79.5 MiB against 5,712 MiB. How many chunks were still lazy at the moment of exit is not a counter.

### 4.4 The service read failing

If `cuMemcpyDtoH` fails (a card error, or a sticky error from queued launches), the service thread installs zeros so that the waiting thread goes
on (it must not hang), and records the loss. The runtime then throws at its next step (the next launch, change of side or gated access):
`host_gpu: reading the card's memory back failed: data only the card held is lost`, the same program-visible path a failed pull has today
(the CUDA call fails; the card is marked dead). Between the touch and that step the simulator computed on zeros; its results are discarded with
the failed call. Tests: unit (`a_failed_read_of_the_card_gives_zeros_and_is_reported_and_nobody_hangs`) and the stand-in step `mt_fail`
(`STUB_DTOH_FAIL_AFTER=0`: `cudaLaunchKernel` fails with the message, `lost=1`, no hang within its 120 s limit).

### 4.5 Residency stamps (part O's incremental passes, 0064's home lists)

The service thread never changes the residency table. A lazy chunk is already "the simulator's" in the table from the change of side on, so a
first touch changes nothing there. The two places that do change it (`r28memtrack_reset`, `r28memtrack_card_side`) run on the launch path under
the gate's lock and go through `Residency`'s own methods and `update_slot`, which is what notes the change for 0064's home lists. Not tested
against r28-launchq (001178a9+): its `Residency::stamp` / `changed_objects` are not in this tree. If its stamps are set inside `Residency`'s
methods, this patch is covered; if they are set by callers, `r28memtrack_card_side` and `r28memtrack_reset` are the two places to add them.

## 5. Proofs

| what | result |
|---|---|
| 140 program files (`scripts/r28-memtrack/prove28.sh`, as `scripts/r27/prove65.sh`: 16 programs and 19 bench_turbo kernels, simple and turbo, D2H hash and counters, no card seen), r28-base against the branch | files=140 different=0, no empty hash file, no non-zero exit |
| the same, branch with `VGPU_HOST_GPU_MEMTRACK=1 VGPU_HOST_GPU_MEMTRACK_USER=1` set | files=140 different=0 |
| unit tests (the targets turbo.yml builds: `test_host_gpu_*`, `test_turbo_*`, `test_card_gate`, `test_hostmap_cache`, `test_enterprise_*`, `turbo_error`), `ctest -j16` | 94 of 94 pass (93 on r28-base + `test_turbo_memtrack_r28`, 11 cases) |
| `test_turbo_memtrack_r28` with the full descriptor (`vm.unprivileged_userfaultfd=1`) and with the user-mode one | 11 of 11 both ways; it prints which it had |
| stand-in driver suites `run_host_gpu_multi_stub`, `run_host_gpu_stub`, `run_host_gpu_alt_stub` (step 6 is this patch's: `mt_1`, `mt_lazy`, `mt_exact`, `mt_0`, `mt_reads`, `mt_plain`, `mt_noside`, `mt_fail`), `run_host_gpu_vmm_stub` | PASS, all four |
| `turbo/tools/check.sh` | passes ("turbo layer reproduces public resolved (615 files checked)") |
| CI wiring | `test_turbo_memtrack_r28` is in turbo.yml's target list and `-R` regex; step 6 runs inside the alt stub suite CI already runs |

Files: `docs/memtrack-r28-data/prove/RESULT.txt`, `units-mt.txt`, `stubs-mt.txt`. All of it ran on the rig, on 0072 over r28-base 5c4ea8bf; 3.6 has what
was repeated after the merge of ad88f02f.

## 6. What was not built, and why

- **Dirty tracking in larger blocks or by another mechanism.** `mbench` on this rig: a write to a page marked by today's userfaultfd
  write protection costs 0.96 µs once; marking 1 GiB costs 33 ms, scanning it 7.5 ms. Soft-dirty: 0.91 µs a fault (the same), and its clear is
  per process (11 ms here). `mprotect` + SIGSEGV per 64 KiB block: 8 µs a fault, 0.13 to 0.14 s per GiB written against 0.25 s (it wins only when
  every page of a block is written) and each call splits a mapping (5.5 µs). The runs have 3k to 14k faults: 3 to 14 ms. The driver's own
  registration was not tried: it pins memory, and pinned chunks cannot be dropped for lazy pulls. Nothing here could return more than about 0.1 s
  on rows of 7 to 17 s.
- **Pushes batched into one copy per launch.** Pushes are already ranges: 2,401 calls for 726.6 MiB on mini-B (34 µs a call, 0.08 s in all).
  `mbench`: 64 separate 64 KiB reads 0.76 ms, one read of their 16 MiB span 1.28 ms: batching scattered chunks into one span is slower unless they
  are nearly contiguous, and contiguous ones are already one range.
- **A second bulk move.** None was built. Part L (r28-phase) moves the live set at a route switch; lazy pulls make the simulator-bound half of
  such a move free until touched and are independent of it. Not tested together.

## 7. Recommended default

**In the code: off** (`VGPU_HOST_GPU_MEMTRACK` unset is today's path, byte for byte).

**Recommended: leave it off as the shipped default in this round, and turn it on (`=1`) with part V's router change.** The round's rule is "faster
on every row, or the router can price it". With fixed rules it is: no row slower beyond its A/A control, ALL=1 rows x1.2 to x1.6 on decode, the storm
x36. With the router on, one row (h2048 decode) is 7% slower in wall because the router then picks the all-card policy; part V's item 3 (the price
leaves out start and exit cost) is that pick. Re-run the router rows with ROUTE2 on before changing the default.

Until then:

- **Any run with `VGPU_HOST_GPU_ALL=1` or `VGPU_HOST_GPU_ROUTE=card`** (part M's matched-profile runs, the sm_120 case): set
  `VGPU_HOST_GPU_MEMTRACK=1`. It removes the refused-launch storm.
- **Lazy pulls take effect only where the descriptor answers kernel touches** (`sudo sysctl -w vm.unprivileged_userfaultfd=1`, or
  `CAP_SYS_PTRACE`), or with `VGPU_HOST_GPU_MEMTRACK_USER=1`. I would not make `_USER=1` a default: it rests on the audit in 4.1. On a default
  Ubuntu the switch at 1 therefore gives the exact reads and eager pulls: the steady-decode gain, not the storm's.
- `exact` alone has none of section 4's hazards (no new mechanism: one driver copy under the gate's lock) and is the part to default first if the
  two are split.

## 8. Not tested

- **Other cards and machines.** One rig (A10G, kernel 7.0, uid 1000). No L4, RTX PRO 6000 or sm_120 run; part M has not tried the branch on its
  sm_120 case (offered in the done message). A default Ubuntu install and a container were not run (4.1 says what is expected and why).
- **Together with the other parts.** 0072 is on 0067 alone: not run with part O's queued launches (r28-launchq), part L's bulk move (r28-phase),
  part V's ROUTE2, or 0068-0077 in one tree. 4.2 and 4.5 say what the design relies on there.
- **Several cards.** The multi-card stand-in suite passes with the switch off; lazy pulls with more than one device were not exercised (each
  runtime has its own service thread; the release hook's registry is shared).
- **Spill files and VMM mappings**: lazies are off by rule there; only the stand-in vmm suite with the switch off was run.
- **`VGPU_HOST_GPU_VERIFY` runs**: lazies are off by rule; exact reads with verify on were not run.
- **Long runs and memory pressure.** The longest run with the switch is 16 s. `MADV_DONTNEED` frees host pages of lazy chunks (less host memory
  in use, not measured); 12,000 registered ranges is a cap chosen, not tuned; the kernel's limit on mappings (`vm.max_map_count`) was not approached
  in these runs (`runs_registered` at most 2,331) and a failure to register falls back to pulling that range (`refused`, 0 in every run).
- **A real card error under a lazy chunk.** Only the stand-in driver's failing copy and the unit test's failing fetch; no real Xid.
- **A kernel-mode touch on a user-mode-only descriptor in a real program**: by 4.1 there is none; only the self-test's `write()` shows the
  `EFAULT`.
- **The storm's baseline in the A/B is one run** (566.6 s; 588.4 and 585.1 s in two earlier single runs, one of them on the counting build): no
  range. The storm's never-touched share was not recorded (the counting pass was stopped after 40 minutes).
- **Ollama decides** are one run per cell; smollm2:latest has nothing for either part to do under either rule set (5.6 MiB come back).
- **The h2048-decode ids difference under ROUTE=0** (3.5) was found, shown to be independent of the switch, and not investigated.
- **Dirty tracking and batched pushes** (section 6) were measured in isolation with `mbench`, not built.

## 9. Scripts (`scripts/r28-memtrack/`)

| script | what |
|---|---|
| `setup.sh`, `build.sh`, `units.sh`, `stubs.sh`, `step0.sh` | the rig's trees and builds, the unit tests, the stand-in suites, step 0 |
| `count_patch.py`, `decide.sh`, `count.py`, `dtable.py`, `exitwatch.c` | the counting build and the decides (section 1); `exitwatch.c` makes Ollama's runner print its summary |
| `mbench.cpp`, `lzprobe.cpp` | the pieces alone: write tracking and copies by size; the missing-page mechanism |
| `ab28.sh`, `table28.py`, `compact28.py` | the A/B (3.1) and its tables |
| `verify28.sh`, `bits28.sh` | error against the host-only simulator; same bytes with the switch (3.5) |
| `prove28.sh` | the 140 files (section 5) |
| `quick28.sh`, `oll28.py` | one mini-Ergo run with its summary lines; the Ollama runs |
| `chain3.sh`, `chain4.sh`, `chain5.sh` | the order everything above was run in on the rig, one process at a time |
