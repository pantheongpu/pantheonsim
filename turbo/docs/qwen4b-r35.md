# Round 35 part B: Qwen4's remaining simulator time (patch 0146, VGPU_HOST_GPU_SETTLESCAN and VGPU_HOST_GPU_SIMFLOOR)

Branch `r35-qwen4b` off origin/r35-pr (44cefcc5 = r34-pr f46778bad + the round 35 plan). Patch `turbo/patches/0146-settlescan.patch`
(`host_gpu_resident.hpp`: `WriteWatch::covers` / `pagemap_fd`; `host_gpu.cpp`: the walk, the two floor tests, the stats line) and layer files
`include/vgpu/host_gpu_r35_settle.hpp`, `src/runtime/host_gpu_r35_settle_members.inc`, test `tests/unit/test_turbo_settle_r35.cpp`.
Scripts `scripts/r35-qwen4b/` (`setup.sh` the rig, `decide.sh` / `screen.sh` / `screen2.sh` / `prof.sh` the screens, `regress.sh`, `run.sh`
the rows, `proofs.sh`). Data `docs/qwen4b-r35-data/` (no logs).

Question (ROUND35.md part B): part N (turbo/docs/qwen4speed-r34.md) left ~45 s of simulator time on a cold Qwen4 run: a fill (10 s), two cat kernels
(14 s), the batched FP8 matmul under the size floor (9 s). Why does each stay in the simulator? Send them to the card when it pays.

## 1. Rig and method

AWS g7e.4xlarge us-west-2, RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GiB), driver 620.70.10, 16 vCPUs, 124 GiB, CUDA 13.0, torch 2.14.1+cu130,
transformers 5.27.0.dev0; Qwen/Qwen4-35B-A3B-FP8 on the instance-store NVMe. Part N's run (scripts/r34-qwen4speed/q4n.sh): load, 1 warm token,
the 89-token lighthouse prompt, 4 new tokens, greedy, `--use-kernels off`, one process at a time on vCPUs 0-15.
"Cold" below is `VGPU_HOST_GPU_ROUTE_DIR=off`: every run is the router's cold default policy, which is what a user's first run (and second, before
route3's trial) gets.

## 2. Where a cold run's time goes (the decides measurement, tree base)

### 2.1 Trained runs have no simulator time

`decide.sh`, one route directory kept across rounds (whole s): native 87-99. dflt round 1 (cold) 182.0, round 2 (steady) 166.1, round 3 (trial,
card) 122.9, round 4 (card) 122.3, with 0 simulator launches. Part N's 45 s are only in rounds 1-2.

Main asked about the 122 s against part N's 109 s (`regress.sh`). Every variant started from a copy of the trained directory, all runs
"choice, card", 3 rounds, whole s:

| variant | round 1 | round 2 | round 3 |
|---|---:|---:|---:|
| native | 86.3 | 75.0 | 75.2 |
| dflt | 119.8 | 107.8 | 107.5 |
| LAUNCHCOST=0 | 116.7 | 106.7 | 107.1 |
| PULLPIPE=0 | 117.1 | 107.4 | 108.3 |
| PUSHFILL=0 | 118.0 | 108.6 | 108.5 |
| GRAPHBOUND=0 | 116.6 | 108.4 | 108.2 |

No regression: a steady trained run is 107-108 s, part N's 109 s, and no round 34 switch costs Qwen4. The 122 s were the trial and the first
choice run. All 18 texts are native's.

### 2.2 The census of a cold run

Route directory off, VGPU_HOST_GPU_LOG=1 (`docs/qwen4b-r35-data/census.txt`). Total simulator seconds kept: 51-59 s.

| kernel | sim s | launches | phase | why it stays |
|---|---:|---:|---|---|
| w8a8_block_dynamic_fp8_matmul_batched_kernel (Triton) | 16.3-17.4 | 191 | decode tokens 2-4 | size floor: 4096-8192 threads x 322-662 instructions (x8 for the loop) under VGPU_HOST_GPU_MIN_WORK (64M) |
| CatArrayBatchedCopy_vectorized<OpaqueType<1>> (x2) | 14.2-21.3 | 280 | weight loading | cost test: "57 GB to push" (every tracked byte charged) |
| vectorized_elementwise_kernel<FillFunctor<int>> | 8.8-10.0 | 288 | warm, prefill, decode (one before each batched matmul) | cost test: "57 GB to push" |

- The cats already run as host memory copies: turbo_copy's CatVector, which runs with a card since round 18. perf of the load window: 40% of
  samples in first-touch page faults (kernel_init_pages, huge-page allocation) inside that copy and torch's own CPU copies. Their "simulator time"
  is the copy writing fresh pages of the simulator's memory, the cost of holding the 57 GB of weights in host memory. The card cannot save it:
  see KRENT below.
- The Fill and the batched matmul run in the simulator: perf of a decode token is 80% the PTX interpreter's mma (exec_mma, mma_narrow_sum), on all
  16 threads.

### 2.3 Screens: sending them to the card as they are does not pay

One run each, cold (`screen.sh`, LOG on; data `screen1/`):

| variant | whole s | load s | warm s | decode s (4 tokens) | note |
|---|---:|---:|---:|---:|---|
| cen (defaults) | 168.6 | 81.1 | 33.0 | 37.8 | |
| mw (MIN_WORK=8M: the batched matmul passes the floor) | 174.7 | 81.2 | 38.9 | 37.8 | sim kept 51.4 -> 35.5 s; token times unchanged |
| mt (MEMTRACK=1 + MEMTRACK_USER + BIGCARD in the default policy) | 184.0 | 80.5 | 41.3 | 44.6 | |
| kall (KRENT=all) | killed at 263 s | at 51% of loading | | | |
| kmt (KRENT=all + mt) | killed at 245 s | at 47% of loading | | | |

- **KRENT=all** (asked by main for part C) prices the load-time cat by its own rent and buys a 57 GB push (a SASS kernel: no write map, so every
  tracked chunk is the card's after it). Each loader write after that pulls chunks back: perf 69-92% in `pull_chunks` / memcpy. On Qwen4 it is a
  large loss. It must not be a default without a guard for weight loading.
- **mw**: with the batched matmul on the card, the decode tokens took exactly as long. perf of mw's decode: 61% in `WriteWatch::scan` from
  `keep_settle`, the PAGEMAP_SCAN ioctl. The cause is in the next section.

### 2.4 The keep walk

Before every card launch that follows a simulator launch, `settle_keeps_for_launch` judges every chunk the card keeps (round 15). For each run of
chunks whose host memory is contiguous it asks the kernel once (PAGEMAP_SCAN, a 64-region answer that lists every region). The simulator's heap
hands chunks out in 2 MiB blocks, so Qwen4's 57 GB of weights make ~39,000 runs: a walk is ~40,000 ioctls over 14.9M pages. A cold run makes 514-685
walks (`host_gpu_launch: keep_walks`); `host_gpu_resident: watch_scans` was 20.3M ioctls in cen and 27.4M in mw. Timed in patch 0146's
`host_gpu_settlescan:` line on fin (renamed `host_gpu_keepwalk:` before the handback, see 5): **38.0 s of a 180 s cold run is the keep walk** (633 walks, 60 ms each). Each card launch costs a walk, so
moving the matmul to the card moved its simulator time into walks.

Decision (reported to main): the three kernels cannot be sent profitably as things are. Make the walk cheap, then let the batched matmul pass the
floor on its measured time.

## 3. The changes

### 3.1 VGPU_HOST_GPU_SETTLESCAN: the walk in few scans

`r35st_settle_all` (members file) replaces the walk's per-range `settle_span` calls when on:
- it gathers the runs of every kept range with keep_settle's own pre-scan rules (`collect_runs`: a chunk with another host pointer now lapses, a
  chunk with no memory of its own stays kept, runs break where keep_settle's break);
- it sorts them by host address and joins neighbours that one write-watch registration covers (`WriteWatch::covers`). The heap's registrations
  are widened to 2 MiB blocks and join, so a joined span holds only watched mappings: the kernel's CHECK_WPASYNC test is the one keep_settle's
  scans pass;
- it asks one PAGEMAP_SCAN per span, with a 1024-region answer and a category filter that lists only CHANGED pages (`scan_changed`: not
  write-protected, or written, or not present). Pages of a span that belong to no run are passed over;
- a span the kernel does not answer is judged again run by run with keep_settle's scan; a run that fails that too lapses whole, as before.

The rest of the walk (the slots raised first, the kept chunks shared again, `update_slot`) is unchanged, for the same keeps the old loop would
have visited. What is kept is what keep_settle keeps, with one difference. keep_settle keeps a page that is swapped out; this lapses its chunk.
That costs one more push and never keeps a chunk whose bytes changed (PAGEMAP_SCAN's any-of filter cannot express "not present and not swapped").

### 3.2 VGPU_HOST_GPU_SIMFLOOR: the size floor yields to a measured time

In both places the size policy keeps a launch (`OffloadPolicy::admits`: the early policy before the verdict, and the policy after it), a launch
whose kernel's measured simulator time for this grid (`SimTimeTable::predict`: two whole launches, or one long one) is at least the bound passes
the floor. It then meets the cost test and the size rules as any launch does. "1" = 5 ms, a number = that many ms. With 5 ms, 54-173 of the
batched matmul's launches passed in the screens. The table is per kernel name, and the specializations' per-block minimum makes the first launches
of each shape read low.

Both switches are read once per process through r28_env. The `host_gpu_keepwalk:` line (`host_gpu_settlescan:` in the data files) (printed with the other turbo lines) gives walks,
runs, spans, the span ioctls, fallbacks, the walk time (timed with the switch on or off) and the floor's passes.

### 3.3 Screen on fin (one run each, cold, no LOG; `screen2/`)

| variant | whole s | warm s | prefill s | decode s | walk s (walks) | span ioctls |
|---|---:|---:|---:|---:|---|---:|
| off (fin as built) | 180.4 | 40.0 | 11.09 | 42.2 | 38.0 (633) | (keep_settle's) |
| ss (SETTLESCAN=1) | 159.5 | 32.4 | 8.33 | 31.7 | 19.4 (633) | 567,595 |
| sf (SIMFLOOR=1) | 176.3 | 39.6 | 10.67 | 37.7 | 41.6 (685) | |
| ssf (both) | 154.0 | 32.3 | 8.27 | 26.2 | 21.1 (685) | 614,395 |

The walk is half as long (60 -> 31 ms). What is left is the kernel's walk of the pages (perf of ssf's decode: 27% in `pagemap_scan_pmd_entry` /
`pagemap_page_category`, at the 4 KiB level), the walk's own loops over 900k chunk states (9%), and the heap's `madvise(MADV_DONTNEED)` of
chunks given back (16%, `make_cold` / `give_back`: not this patch's).

## 4. The rows (`run.sh final`, data `final/`)

Trees: base = origin/r35-pr 44cefcc5c (no 0146), fin = ea10044b4 (0146; the merge with the later origin/r35-pr changes no 0146 code, see 5).
"new" = VGPU_HOST_GPU_SETTLESCAN=1 + VGPU_HOST_GPU_SIMFLOOR=1, "ss" = SETTLESCAN=1 alone; dflt = fin as built (0090's list, without them).
Median [min, max]. Native's text is "Elise Halvors"; every cold run (base included) gives "Elise Marchand", the known tie at decode step 2
(native's top-2 gap 0.5 ulp).

### 4.1 Qwen4, cold (VGPU_HOST_GPU_ROUTE_DIR=off: every run is a first run), 5 rounds each, interleaved

| variant | runs | whole s | warm s | prefill s | decode s (4 tokens) | keep walk s |
|---|---:|---|---|---:|---:|---|
| base | 5 | 168.39 [167.15, 177.94] | 32.70 [32.42, 38.52] | 10.65 | 37.89 | (not timed) |
| dflt (fin) | 5 | 168.38 [167.26, 178.15] | 33.29 [32.51, 34.14] | 10.70 | 37.58 | 31.15 [30.99, 31.21] |
| dflt2 (A/A) | 5 | 168.57 [166.34, 178.57] | 33.15 [30.35, 38.86] | 10.71 | 37.72 | 31.12 [31.10, 38.26] |
| ss | 5 | 149.74 [148.58, 150.99] | 26.63 [26.23, 27.16] | 8.26 | 27.76 | 19.38 [19.31, 20.41] |
| **new** | 5 | **145.14 [144.51, 155.17]** | 26.68 [26.39, 32.76] | 8.29 | 22.81 | 21.05 [21.00, 21.16] |
| new2 (A/A) | 5 | 144.10 [143.59, 154.56] | 26.23 [26.18, 32.54] | 8.30 | 22.34 | 21.02 [21.00, 21.22] |
| d0 (fin, DEFAULTS=0), 3 rounds | 3 | 845.97 [829.50, 846.02] | 535.78 [533.03, 543.34] | 150.97 | 50.07 | 0.01 |

A/A: dflt vs dflt2 0.1%, new vs new2 0.7%. A cold run: 168.4 -> 145.1 s (-23.2 s, -13.8%); SETTLESCAN alone gives 18.6 s of it, SIMFLOOR
another 4.6 s (decode 27.8 -> 22.8 s). The first round of every variant is ~10 s slower (page cache), so the max column is round 1.
Target from ROUND35.md (109 s toward 75.7 s) is the trained run, which 0146 does not change (4.2): what is left of a cold run's 145 s over a
trained run's 108 s is the remaining walk (21 s) and the batched matmul's launches that still run in the simulator (the first of each shape).

### 4.2 Qwen4 with a kept route directory (round 1 cold, 2 steady, 3 trial, then the card), 6 rounds

| variant | r1 | r2 | r3 | r4 | r5 | r6 | median r3-r6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| native | 78.56 | 75.25 | 75.21 | 75.41 | 75.01 | 75.21 | 75.21 |
| dflt | 168.30 | 167.38 | 109.20 | 108.55 | 108.45 | 107.60 | 108.50 |
| new | 145.36 | 144.41 | 108.89 | 108.51 | 109.01 | 108.45 | 108.70 |

The two runs before route3 sends Qwen4 to the card are 23 s faster each; trained runs are the same (0 simulator launches, 0 walks).
Six runs: dflt 769.5 s, new 724.6 s.

### 4.3 No-regression rows

mini-B, mini-h2048, granite (`scripts/r30-fold/ab.sh fin`, B=base, 2 warm + 5 kept, `final/mini/table.md`): new is "same" against dflt in every
column (granite whole 3.67 vs 3.67 s, decode 547.0 vs 545.3 tok/s; mini-h2048 3.83 vs 3.84 s; mini-B 5.94 vs 6.47 s, inside mini-B's 8% A/A).
Texts and ids = native in every run, verify worst abs inside the A/A pair's (mini-B 1.40e-3, mini-h2048 7.66e-3). One of granite's two warm
runs for new took 9.4 s (prefill 2.24 s vs 0.71 s) where the other warm run and all kept runs match dflt, so its series total is +16%; one
run, not repeated.

llama3.1:8b on Ollama 0.40.21 (`scripts/r30-ollbig/decide.sh`, 7 rounds, 5 kept, `final/oll/table.md`, vs dflt): first-run 66a/66b/483a/1899a
tok/s -1.7%, -1.2%, -0.4%, +0.3%, whole -0.3%; warm prefill -0.4%, decode ms/tok -0.2%, run s 0.0%. base vs dflt differ by up to 1.5% the same
way: no change. All texts native's. d0 (DEFAULTS=0) is 43% slower, as before.

### 4.4 Verify (scripts/r34-keepfix/tieverify.py against native round 2, `final/tieverify8.txt`, `tieverify24.txt`)

| rows | --tol 8 | --tol 24 |
|---|---|---|
| q4cold base/dflt/dflt2/ss/new/new2 (30 runs) | 29 BAD at worst_before 9.5 ulp, 1 tie (dflt r5, 7.0) | all tie |
| q4slow d0 (3) | BAD, 17.0 ulp | tie |
| q4route dflt/new r1-r2 | dflt r1 9.5 (BAD), r2 tie 5.0; new r1 tie 7.5, r2 tie 5.0 | tie |
| q4route dflt/new r3-r6 | ok (0.0) | ok |

Every cold run of base and fin, with or without the new switches, has the same 9.5 ulp at step 1 (the simulator's bf16 matmul, round 34
part N's finding) and the same divergence: 0146 moves no number. The card runs are bit-identical to native.

## 5. Proofs (branch head after merging origin/r35-pr eaf422fba: fin3 = 9afeae8ce, against base2 = eaf422fba; `scripts/r35-qwen4b/proofs.sh fin3 base2`)

The merge put parts C/F/G/I's patches 0148, 0150, 0151 after 0146. 0148 and 0150 add their includes at the same place 0146 did, so 0146's
include moved up (after the coldstart include); nothing else changed. apply.sh: rc 0, no "does not apply" (laptop and rig).

On the merged head (fin2, 151d39233), the r28 settle stand-in failed: "a host_gpu_settle line with both switches unset". That was 0146's stats
line, then named `host_gpu_settlescan:`, which matches the stand-in's `^host_gpu_settle`. It is now `host_gpu_keepwalk: settlescan=...`
(9afeae8ce, a stderr line only). Proofs on fin3 (rig, `final/proofs3.txt`):

- apply rc 0; check.sh "615 files checked"; scripts/ci/turbo-lint.sh "turbo-lint: ok";
- unit: 164 tests selected, 100% passed; test_turbo_settle_r35 alone: 1/1 (4 cases);
- stand-in suites: 17 ok, 0 failed (settle included);
- 140-file proof base2 vs fin3: different=0 unset, different=0 with DEFAULTS=0, different=0 with SETTLESCAN=1 + SIMFLOOR=1 (base cannot read them,
  so the files match the unchanged engine).

### 5.1 The head after the second merge (origin/r35-pr 1e1027349: parts A and E, patches 0145 and 0149)

fin4 = 15bf970ac against base4 = 1e1027349 (`final4/`): apply rc 0, check.sh 615 files, turbo-lint ok, unit 166/166, stand-ins 17 ok,
140 files different=0 unset / DEFAULTS=0 / SETTLESCAN=1 + SIMFLOOR=1, test_turbo_settle_r35 1/1. Qwen4 cold (route off), 2 rounds, whole s:

| variant | r1 | r2 | keep walk s (r1, r2) |
|---|---:|---:|---|
| base4 | 179.11 | 168.53 | - |
| dflt (fin4) | 190.62 | 170.67 | 32.96, 31.11 |
| new (fin4) | 160.84 | 143.65 | 21.26, 21.02 |

The same gain on top of COLDROUTE and HEAPWARM (now in 0090's list): -27 s on round 2. All texts "Elise Marchand" (the step-2 tie).

## 6. Defaults I recommend

- **VGPU_HOST_GPU_SETTLESCAN: on (join kR28DefaultOn).** -18.6 s on every cold Qwen4 run, the same keeps (unit test against keep_settle and the
  kernel; the same numbers in every row), no other row moves. Its one difference (a swapped-out page lapses its chunk) can only cost a push.
- **VGPU_HOST_GPU_SIMFLOOR: on, "1" (5 ms), together with SETTLESCAN.** -4.6 s more on Qwen4 cold runs; no change on the other rows. Without
  SETTLESCAN it is worth little (screen: 180.4 -> 176.3 s), because each launch it sends costs a walk.
- I did not add them to 0090's list on this branch (the round's integrator owns kR28DefaultOn and the defaults tests). Adding both as "1" there
  gives the rows' "new" column.
- KRENT=all: do not make it a default (2.3: Qwen4's weight loading never finishes in time).

## 7. Not tested / open

- Fill<int> and the cats still run on the host (the cats are first-touch page faults of the 57 GB load; no switch here changes them).
- The remaining walk (21 s cold): the kernel's 4 KiB page walk of 57 GB per walk; a write map per kept chunk range (no walk at all) would be
  the next step. madvise(MADV_DONTNEED) of the heap's given-back chunks is 16% of a decode token's samples; not investigated.
- SIMFLOOR's bound is one value (5 ms); 2 and 10 ms were not run. Its table's per-kernel-name prediction is not per shape.
- Rows on other cards (only the RTX PRO 6000), and AMD (no AMD path touched; the stand-ins pass).
- The full rows ran on fin (ea10044b4); the merged head (fin4) was built, proved and given 2 Qwen4 cold rounds (5.1); mini/llama rows not rerun on it.
