# Round 30 part E: weight loading under turbo with a card (patch 0104, `VGPU_HOST_GPU_WLOAD`)

Branch `r30-load`, off `origin/r29-fold` 0be1d805. Rig: g7e.4xlarge (eu-north-1), one RTX PRO 6000 Blackwell Server Edition (PCIe 5.0 x16),
16 vCPU Xeon Platinum 8559C, 124 GiB RAM, kernel 7.0.0-1021-aws, weights on the instance-store NVMe. Every number below is measured on that rig
unless marked as an estimate. Medians with (min-max). Data: `docs/load-r30-data/`, scripts: `scripts/r30-load/`.

## 1. Where the load time goes (before building)

Real Ergo group g1 (layers 1-9, 243 tensors, 81.4 GiB on the device; `scripts/r16/ergo_real.cu`, turbo/docs/ergo64-r29.md), ctx 512, the program's
check on, page cache dropped before every run, 3 alternating rounds on the fold tree (`scripts/r30-load/decide.sh`, data `ergo-decide/`).
`card` = `VGPU_HOST_GPU_ROUTE_DIR=off ALL=1 BIGCARD=1 MEMTRACK=1 MEMTRACK_USER=1 ERGOCARD=1` on the 0090 defaults; `d0card` = the same with
`VGPU_HOST_GPU_DEFAULTS=0` (the control).

| | load s | whole run s |
|---|---:|---:|
| native | 47.5 (47.4-47.6) | 56.1 (55.9-70.4) |
| card | 55.8 (55.8-59.1) | 70.2 (67.3-78.2) |
| d0card | 55.4 (55.4-55.8) | 63.2 (63.2-63.7) |

The three parts of the card's 55.8 s:

1. **Read.** `ergo_real` maps its shards and copies each tensor with one `cudaMemcpy` from the mapping: the program reads the disk with one
   thread. A read benchmark with no GPU (`scripts/r30-load/rdbench.cpp`, mmap + memcpy of the same 83.67 GiB, cold): 1 thread 47.7 s
   (1.75 GiB/s), 4 threads 42.6 s, 8 threads 29.4 s (2.85 GiB/s), 16 threads 27.6 s (3.03 GiB/s, the NVMe's ceiling); `MADV_WILLNEED` changes
   nothing (47.75 / 29.41); warm page cache, 1 thread 10.0 s (8.36 GiB/s). Native's 47.5 s load is this single-threaded read.
2. **Copy into the simulator's memory.** card - native = +8.3 s. `perf` of the card's load window (`perf-load-top.txt`): 45% of the samples
   are the kernel zeroing fresh pages (`kernel_init_pages`), about half for the simulator's new anonymous chunks and half for page-cache folios,
   34% the memcpy itself, the rest the fault path. The simulator's 81 GiB copy also takes the RAM the page cache would use (peak RSS 120.6 GiB
   of 124): a second card run reads the disk again (section 2, warm: card's load is 65 s while native's is 9.9 s).
3. **Push.** The first launch pushes the 83,340 MiB to the card in 1.66-1.70 s (`host_gpu_pipe`, ~50 GB/s). Small.

Decision: build. With every kernel on the card (ALL) the simulator's copy of the weights is never read by a kernel; sending the program's bytes
to the card at the copy removes part 2 and part 3 and lets the read use several threads (estimate before building: ~29-30 s cold, from
rdbench's 8 threads).

## 2. What patch 0104 does

`VGPU_HOST_GPU_WLOAD` (read through `r28_env`, off unless set): `1` = both paths below, `direct`, or `par`. `VGPU_HOST_GPU_WLOAD_THREADS`
(1-64, default 8), `VGPU_HOST_GPU_WLOAD_MIN` (bytes, default 4 MiB, at least 64 KiB).

- **direct** (`host_gpu_r30_load_members.inc`, `r30load_direct`): a host-to-device `cudaMemcpy` of at least MIN bytes, under turbo, one
  runtime, ALL on, no verify, into chunks the simulator has never written (state Host, not kept or shared). The 64 KiB chunks the copy covers
  whole are sent to the card: several threads (`exec::run_parallel`) copy the program's bytes into two 64 MiB pinned blocks in turn, each
  block goes out with `cuMemcpyHtoDAsync`; the chunks are marked the card's (`Where::Card`, `update_slot`, a memtrack watch cancelled) and the
  simulator never materializes them. The partial chunks at the two ends go into the simulator's memory as before. Anything else (a chunk
  already written, a kept page, no backing) and the copy takes the old path untouched (`left_state`, `left_shape` count them). A host read of
  such a chunk later pulls it from the card through the gate, as for any chunk a kernel wrote.
- **par** (`host_gpu_r30_load.inc`, `par_write`): when direct does not take the copy and the destination holds no card copy
  (`MemoryManager::write_parallel_ok`: one ordinary allocation, no spec, memo sink, host map, card-resident chunk or pending fault), the copy
  into the simulator's memory is cut at chunk boundaries and written by THREADS threads (the zeroing and memcpy in parallel).

Engine hunks (patch 0104): the `cudaMemcpy` H2D body calls `r30load::write` after 0093's THIN; `host_gpu.cpp` includes, inits and prints the
summary (`host_gpu_wload:` line, only with the switch); `memory.hpp/.cpp` add `write_parallel_ok`; the stand-in suite gets step 104.

## 3. Ergo g1 A/B (`scripts/r30-load/run_ergo_ab.sh`, data `ergo-ab/`)

Cold page cache before every run. Tree `load` = this branch; `card_fold` = the same variant on the fold tree (the build without the patch).
Rounds alternate, order rotated and reversed every other round.

### 3a. Cold, 5 rounds

| variant | load s | whole s | first pass s | s/group 512 | peak RSS GiB | check worst err/bound | PASS | out hash |
|---|---:|---:|---:|---:|---:|---:|---|---|
| native | 47.7 (47.7-47.9) | 56.3 (56.3-56.4) | 1.03 | 0.0092 | 82.2 | 0.666 | 5/5 | 73ff04e1592c9105 |
| card (A) | 56.0 (55.7-56.5) | 67.3 (67.0-67.8) | 4.22 | 0.0107 | 120.6 | 0.500 | 5/5 | 0f120ad18b0b3bc8 |
| card_again (A/A) | 56.2 (55.9-56.3) | 67.5 (67.3-67.8) | 4.24 | 0.0107 | 120.7 | 0.500 | 5/5 | 0f120ad18b0b3bc8 |
| **card_wl** (WLOAD=1) | **33.8 (33.8-33.8)** | **39.8 (39.8-39.8)** | 2.41 | 0.0107 | 82.3 | 0.500 | 5/5 | 0f120ad18b0b3bc8 |
| d0card (DEFAULTS=0) | 56.2 (56.0-56.2) | 64.1 (63.9-64.1) | 1.93 | 0.0264 | 120.5 | 0.500 | 5/5 | 5637a96fe59342cc |
| d0card_wl | 33.8 (33.8-33.9) | 36.3 (36.3-36.4) | 0.10 | 0.0255 | 81.8 | 0.500 | 5/5 | 5637a96fe59342cc |

A/A: 56.0 against 56.2 s load, 67.3 against 67.5 whole (0.3%). With the switch: load -22.2 s (-40%), whole -27.5 s (-41%), peak RSS -38 GiB,
the same output hash and the same check (worst error 0.5 of the bound, routing 9/9) in every run. All 90 copies went straight to the card
(`direct=90 direct_mib=83340.0 edge_mib=0.0 left_state=0 left_shape=0 failed=0`), the first launch pushed nothing (`host_gpu_pipe: mib=0.0`);
the direct path's own time is 33.5 s, of it 33.4 s reading the program's mapping (`read_s`) and 0.09 s waiting for the card. The first pass
(warm_s) drops 4.22 → 2.41 s because the pushes are gone. The DEFAULTS=0 control gains the same 22.4 s.

### 3b. Cold, 3 rounds: threads, the parallel path, card-less, the build without the patch

| variant | load s | whole s | peak RSS GiB | PASS | out hash |
|---|---:|---:|---:|---|---|
| card_wl4 (THREADS=4) | 45.7 (45.6-45.8) | 51.6 (51.6-51.8) | 82.3 | 3/3 | 0f120ad18b0b3bc8 |
| card_wl (THREADS=8, 3a) | 33.8 | 39.8 | 82.3 | 5/5 | 0f120ad18b0b3bc8 |
| card_wl16 (THREADS=16) | **27.3 (27.2-27.3)** | **33.3 (33.3-33.4)** | 82.3 | 3/3 | 0f120ad18b0b3bc8 |
| card_par (WLOAD=par) | 36.1 (36.1-36.1) | 48.0 (48.0-48.0) | 121.4 | 3/3 | 0f120ad18b0b3bc8 |
| cpu (no card) | 55.8 (55.5-56.3) | 61.8 (61.6-62.4) | 120.4 | 3/3 | 255ac20da95a7de1 |
| cpu_par (no card, WLOAD=par) | 35.0 (34.8-35.1) | 41.6 (41.5-41.6) | 121.6 | 3/3 | 255ac20da95a7de1 |
| card_fold (fold tree) | 56.4 (56.4-59.9) | 67.8 (67.8-71.3) | 120.4 | 3/3 | 0f120ad18b0b3bc8 |

The direct path tracks the disk: 16 threads give 27.3 s, rdbench's 27.6 s (the NVMe's 3 GiB/s). `par` alone takes 20 s off the load (the
zeroing and copy in parallel) with or without a card, but keeps the 81 GiB copy and the first launch's push (card_par whole 48.0 s against
39.8). `card_fold` against `card` (load tree, switch off): 56.4 against 56.0 load: the patch costs nothing when off.

### 3c. Warm: each recorded run follows the same command once (3 rounds)

| variant | page cache before, GiB | load s | whole s | PASS | out hash |
|---|---:|---:|---:|---|---|
| native | 82 | 9.9 (9.9-10.1) | 12.6 (12.5-12.8) | 3/3 | 73ff04e1592c9105 |
| card | 39 | 65.0 (64.7-65.4) | 75.8 (75.4-75.9) | 3/3 | 0f120ad18b0b3bc8 |
| **card_wl** | 81 | **2.0 (2.0-2.0)** | **4.3 (4.3-4.3)** | 3/3 | 0f120ad18b0b3bc8 |

Without the switch the simulator's copy pushes the weights out of the page cache (39 GiB left), and a repeat card run is slower than a cold one
(65 s: it reads half from disk while the RAM is full). With the switch the whole group stays cached and a repeat run loads in 2.0 s, 33x
faster than the card today and 5x faster than native (whose load is the single-threaded copy from the cache).

## 4. Qwen4-35B-A3B FP8 and qwen3.5:4b in Ollama

Same rig, the same variants with ERGOCARD left out (`scripts/r30-load/ab2.sh`, data `qwen4/`, `ollama/`). Page cache as the runs leave it
(one unrecorded native run first; 124 GiB of RAM holds these models twice over).

### 4a. Qwen4-35B-A3B FP8, transformers `generate()` (`q28.py`, 89-token prompt, 1 warm token, 2 new), 3 rounds

| variant | load s | warm (first forward) s | prefill tok/s | decode tok/s | whole s | last scores sha | text |
|---|---:|---:|---:|---:|---:|---|---|
| native | 65.9 (65.7-66.1) | 21.2 (9.4-21.9) | 648.1 | 0.374 | 93.7 (81.6-94.9) | cd2ae9e196fb6064 | 'Elise' |
| card (A) | 67.3 (67.3-68.2) | 24.6 (24.1-42.1) | 353.1 | 0.096 | 106.7 (106.0-128.9) | de359c683a5b9ebf | 'Elise' |
| card_again (A/A) | 67.3 (67.1-67.5) | 24.5 (23.8-42.7) | 352.2 | 0.099 | 106.2 (105.5-127.3) | de359c683a5b9ebf | 'Elise' |
| card_wl | 66.7 (66.5-67.0) | 25.8 (23.1-37.6) | 354.0 | 0.097 | 107.7 (104.3-121.2) | de359c683a5b9ebf | 'Elise' |
| d0card | 72.9 (72.2-83.2) | 23.5 (23.5-29.9) | 45.6 | 0.052 | 123.9 (122.9-144.1) | 9abd535d3832e3f1 | 'Elise' |
| d0card_wl | 67.0 (66.8-67.4) | 23.6 (23.0-26.8) | 44.7 | 0.034 (0.021-0.037) | 128.3 (125.4-152.9) | 9abd535d3832e3f1 | 'Elise' |

No gain: the card's load is only 1.4 s over native's here (transformers' own load is the 66 s), and only 2,020 MiB of the 57,721 MiB that go
to the card arrive as `cudaMemcpy` copies of at least 4 MiB (`direct=9`). With `VGPU_HOST_GPU_WLOAD_MIN=65536` (2 runs, `qwen4-min.jsonl`)
it is 565 copies and 2,574 MiB, load 66.9 against 67.2: the rest of the weights do not reach the card through the runtime's host-to-device copy
(not traced further: the gap it could close is 1.4 s). Same text and the same last-scores hash with and without the switch in every run.

The DEFAULTS=0 control shows the cost of the direct path when the simulator still runs kernels: with the 0090 defaults off, 78 copies find
their chunks already written (`left_state=78`), 24,611 MiB go straight to the card, and the simulator's later kernels pull them back
(59,398 against 34,787 MiB came back); load is 5.9 s shorter but decode drops 0.052 → 0.034 tok/s and the whole run is 4.4 s longer. Under the
0090 defaults (THIN, ERGO2/ERGOCARD with ALL) nothing came back (170 MiB both ways).

### 4b. qwen3.5:4b in Ollama 0.40.21 (`oll28.py`, server start, load, 66-token prompt, 8 new tokens), 5 rounds

| variant | load s | ttft s | prefill tok/s | decode tok/s | whole s | text |
|---|---:|---:|---:|---:|---:|---|
| native | 2.33 (2.33-2.35) | 0.21 | 319.7 | 177.5 | 5.09 (5.07-5.10) | ' Mary, who had been widowed by' |
| card (A) | 3.57 (3.57-5.18) | 1.96 (1.94-5.33) | 33.8 | 45.6 | 6.81 (6.80-13.37) | same |
| card_again (A/A) | 3.57 (3.56-3.58) | 1.95 | 33.9 | 45.5 | 6.82 (6.78-6.86) | same |
| **card_wl** | **3.08 (3.06-4.15)** | 1.95 | 33.9 | 45.6 | **6.34 (6.31-7.23)** | same |
| d0card | 4.07 (4.07-45.95) | 2.60 (2.58-67.95) | 25.4 | 39.0 | 8.00 (7.97-116.88) | same |
| d0card_wl | 3.58 (3.57-3.82) | 2.60 | 25.4 | 39.0 | 7.52 (7.46-7.77) | same |

Load -0.49 s (-14%; A/A 0.00 s), the same text, prefill and decode unchanged; the DEFAULTS=0 control gains the same 0.49 s. Ollama's runner is
stopped with the server, so no `host_gpu_wload:` line is printed: that the direct path took the copies is inferred from the steady 0.49 s,
not shown by a counter. The first card and d0card runs are each variant's first start of the simulator after the native warm-up (the outliers).

## 5. Proofs

- 140-file proof (`scripts/r28-libs2/prove.sh ~/r29 <out> fold load 1`: 16 whole programs and the 19 bench_turbo kernels, simple and turbo,
  D2H hashes and counters, no card): `files=140 different=0 empty_hash_files=0 rc_nonzero_fold=0 rc_nonzero_load=0 only_in_load=0`.
- Unit tests (`scripts/r29-ergo2/checks.sh load u`): the workflow's turbo list, now 110 names with `test_turbo_load_r30`, 110/110; the host_gpu
  list 11/11 (9a3ecf83).
- Stand-in suites (`checks.sh load s`): all 10 PASS on 9a3ecf83 (`CHECKS load: PASS`), `run_host_gpu_stub.sh` with the new step 104 (wload and
  wloadread with and without `VGPU_HOST_GPU_WLOAD=1`, the same output, `direct=2 failed=0`; `=par` splits the 8 MiB copy, the same output; no
  summary line without the switch). The 140-file proof and the A/B ran on dda584ed, whose engine code is the same as 9a3ecf83's (later commits
  changed only step 104's expected `par=` count, the workflow list, scripts and this doc).
- `turbo/tools/check.sh`: `turbo layer reproduces public resolved (615 files checked)`.
- Every timed row: the program's own verification. Ergo: CHECK worst error over bound 0.5 (card, all variants) / 0.666 (native), routing 9/9,
  PASS in every run, one output hash per (tree, defaults) and the same with and without the switch. Qwen4: the same text and last-scores hash
  with and without the switch. Ollama: the same text in every run.

## 6. Recommended default

- `VGPU_HOST_GPU_WLOAD`: **on (`1`) with ALL when the 0090 defaults are on** (the way 0093's THIN and ERGOCARD follow ALL,
  `kR29DefaultWith`). Ergo g1: load -40% cold, -97% warm, peak RSS -38 GiB, no change in output; Ollama -0.49 s load; Qwen4 no change.
  Not with `VGPU_HOST_GPU_DEFAULTS=0`: there the simulator still runs kernels that read the weights and the Qwen4 control lost decode speed
  (section 4a). The direct path needs ALL by construction; it does nothing without it.
- `par` (part of `1`): it changes no output and halves the simulator's own copy time (Ergo cpu 55.8 → 35.0 s load); safe to have on with `1`.
- `VGPU_HOST_GPU_WLOAD_THREADS`: 8 in the code; 16 measured better on this 16-vCPU rig (cold Ergo load 27.3 against 33.8 s, the NVMe's
  ceiling). Suggest the default become min(16, the CPUs the process may use) at the fold; not built here.
- These are my recommendation only: main decides the defaults at the fold.

## 7. Not tested

- Ergo groups other than g1, other contexts than 512, more than one card (the direct path refuses with more than one runtime), the 8-GPU Ergo.
- Why most of Qwen4's 57 GiB does not reach the card through the runtime's `cudaMemcpy` (2.5 GiB does): not traced; the card-vs-native load
  gap there is 1.4 s.
- Ollama with a `host_gpu_wload:` counter (the runner is killed with the server, so no summary prints): the 0.49 s gain is inferred.
- A host read of a direct-loaded weight before any launch on a real model (the stand-in step 104 `wloadread` covers it on the stand-in card).
- `VGPU_HOST_GPU_WLOAD_MIN` other than 4 MiB and 64 KiB; the pinned block size (2 x 64 MiB) was not varied.
- Other disks: the read is bound by this instance-store NVMe (~3 GiB/s); EBS gp3 would be slower and the thread count matter less.
