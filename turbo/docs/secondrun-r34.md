# Round 34 part F (patch 0132): the second run's driver finalizations

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r34-secondrun` off origin/main 95d6eb76. Rig: g7e.4xlarge eu-west-2 (i-0xxxxxxxxxxxxxxxx), RTX PRO 6000 Blackwell Server Edition (sm_120), 16
vCPU, driver 620.70.10, CUDA 13.0 toolkit, torch 2.14.1+cu130. Simulated card: `nvidia/rtx-pro-6000-server` on every row. Builds
(scripts/r29-ergo2/build.sh, Release, LTO off): `base` = origin/main plus this branch's scripts only (9d7b31e6), `fin` = this branch (4e8f4dbd, then
4cb93fc0's header/test/patch rebuilt in place; the code measured is 4cb93fc0's). Scripts: `scripts/r34-secondrun/` (`setup.sh`, `dump.py` a
diagnostic edit that dumps the images, `ldtest.cpp` + `ldrun.sh` the stand-alone loader, `turbo.sh` + `series.sh` the turbo series, `table.py`,
`proofs.sh`). Data: `docs/secondrun-r34-data/`.

**Part K update (section 6).** The helper now also replays the card cuBLAS's product shapes: mini-h2048 ALL+BIGCARD run 2 20.45 -> **5.80 s** (F's helper alone 13.53), runs 1-3 60.8 -> 32.4 s, same ids and verify; nothing to gain on mini-B or Ollama under the defaults. Still off by default.

**Answer.** The driver finalizes about 112 MiB of Mercury code per process [inferred from two runs, see below] and loads every image past that
point unfinalized and uncached. The "8 images" of wmapdef-r33 are whatever does not fit in run 1's budget. A fresh process gets a fresh budget.
`VGPU_HOST_GPU_SECONDRUN=1` writes the images the run did not finalize to the history and starts a detached low-priority helper that loads them
in processes of their own, so the driver's cache holds them before the next run. mini-h2048 ALL+BIGCARD, first three runs from an empty history:
**59.3 s -> 38.7 s** (run 2 20.4 -> 12.3 s, run 3 18.5 -> 5.7 s), the same ids and the same verify error. It costs run 1 +0.26 s (+1.3%) and a
22 s helper after it (690 MiB of card memory, idle CPU priority). **Off by default** (not a pure win, see section 4). What remains of run 2 (12.3 s
against 5.6 s steady) is the card cuBLAS's own kernels, which the same budget cuts and which the helper cannot see (section 3.3).

## 1. Why (stand-alone first)

`dump.py` (a diagnostic edit of the base build, not in turbo/) dumped the 27 images turbo gives the card on mini-h2048 ALL+BIGCARD (all patched sm_120
cubins with Mercury sections). On this rig turbo needed **three** runs to settle, not two as in wmapdef-r33: run 1 finalized images 1-9 (+11, 25),
run 2 images 10-17 (+27), run 3 images 18-26 (`dump/loads{1,2,3}.txt`; mod_load_s 10.0 / 11.0 / 12.5).

`ldtest.cpp` loads the dumped images into one context with plain `cuModuleLoadData`, as turbo does, and prints each load's seconds and the cache
right after (`CUDA_CACHE_PATH` fresh per series, `ld/<series>/`):

| series | run 1 load s / cache files | run 2 | run 3 |
|---|---|---|---|
| seq (one process, turbo's order) | 16.0 / 23 | 12.8 / 28 | 4.1 / 29 (settled) |
| one (a process per image) | 31.5 / 29: all finalized | 1.38 / 29 | 1.39 / 29 |
| seq + `cuModuleUnload` after each load | 15.5 / 22 | 13.6 / 28 | - |
| seq + a new context every 9 images | 15.5 / 22 | 13.4 / 28 | - |
| seq + `cuFuncLoad` of every function after each load | 15.6 / 22 | 13.4 / 28 | - |
| `CUDA_CACHE_MAXSIZE` 4 GiB or 256 MiB | 15.6 / 22 | 13.5 / 28 | - |
| `CUDA_DISABLE_FUNCTION_LAZY_FINALIZATION=1`, `CUDA_FORCE_ENABLE_FUNCTION_LAZY_FINALIZATION=1`, `CUDA_SELECTIVE_DEVICE_CODE_RECOMPILE=0/1`, `CUDA_CACHE_GPU_CODE_BINARIES=1` | 15.5-15.9 / 22 | 13.0-13.5 / 28 | - |
| `CUDA_CACHE_GPU_CODE_BINARIES=0` | 14.3 / 0 | 14.5 / 0 (pays every run) | - |

(The variable names come from `strings libcuda.so.1`; none is documented.)

- The split is a per-process budget: within one process, a load either finalizes (0.08-0.14 s/MiB, and the cache grows by one file) or returns at
  once (0.005-0.007 s/MiB, nothing written). Once refusals start, a later small image still finalizes. In `seq` run 1, image 14 (41 MB) was refused
  at 85.9 MB written and image 15 (8.9 MB) then finalized. The bytes written when the first image that does not fit arrives: run 1 wrote 115.2 MB
  and refused image 21, which would have taken it to about 118 MB; run 2 wrote 95.4 MB and refused a 22.8 MB image (about 118 MB). So the budget is
  about 112 MiB of finalized code per process [inferred from these two runs; not documented].
- It does not depend on the context (a new one changes nothing), on how much is loaded at once (unloading changes nothing), on the cache size, or
  on whether the cache is written at all (with `CUDA_CACHE_GPU_CODE_BINARIES=0`, 17 of 27 are still finalized and the rest refused, every run).
- A refused image loads whole and its functions load (`cuFuncLoad` of all 1,317 functions of image 14: 0.08 s). In turbo the refused images'
  kernels run with the same ids and the same verify error (section 3).
- One process per image finalizes all 27 in one pass. That is the fix: finish the leftovers in fresh processes after the run.

## 2. The change (patch 0132, `VGPU_HOST_GPU_SECONDRUN`, off unless set)

`turbo/files/include/vgpu/host_gpu_r34_secondrun.hpp` (header-only), `turbo/patches/0132-secondrun.patch` (host_gpu.cpp: the note at each card module
load, the exit step; src/cli/main.cpp: the helper's two hidden commands), unit test `turbo/files/tests/unit/test_turbo_secondrun_r34.cpp` (9 cases,
in both turbo.yml lists).

- **Note** (function_for, after each card module load that returned 0, cubins only): the image's Mercury sections are checked (ELF section names
  `.nv.capmerc.*` / `.nv.merc.*`), then its hash. If the hash is not marked done and the load was fast for its size (`< 0.002 s + 0.03 s/MiB`: the
  measured finalize rate is 0.08-0.14 s/MiB, a hit or a refusal 0.005-0.007), a copy of the bytes is kept. A slow load (finalized in this process)
  is marked done at exit. A cache hit cannot be told from a refusal, so it is noted too: the helper loads it once as a hit and marks it done.
- **Exit** (the runtime's atexit, after the summary and the history): the kept images go to `<history>/secondrun/q/<hash>.img`. If the queue is not
  empty and `<history>/secondrun/lock` is free (flock), the CLI beside the shim directory is started detached (double fork, setsid, the lock on its
  fd 3, all other fds closed, a clean environment with turbo's `CUDA_CACHE_PATH`): `vgpu __turbo-secondrun <driver> <device> <dir> <cap>`, at nice
  19, `SCHED_IDLE` and idle I/O priority. A helper that already holds the lock: nothing is started (`helper=busy`), and the images stay queued for
  the next exit.
- **Helper**: chunks the queue in order, at most 96 MiB per chunk (under the budget), and runs `vgpu __turbo-secondrun-load` once per chunk (a fresh
  process: dlopen the driver, primary context, load and unload each image). After each chunk it marks the hashes done and removes them from the
  queue. Time cap `VGPU_HOST_GPU_SECONDRUN_CAP_S` (default 600 s): the chunk in flight is killed and the rest stays queued.
- Only with turbo's own driver cache (`CUDA_CACHE_PATH` planted by patch 0035, not the user's, no `CUDA_CACHE_DISABLE`). Turbo's own work is
  unchanged: the note only reads the bytes, the exit step runs after everything else, and the helper only fills the driver's cache.
- Line: `host_gpu_secondrun: on=1 mercury= finalized= noted= already= queued= noted_mib= note_s= write_s= helper=none|started|busy|no_cli|...`.

## 3. Measurement (scripts/r34-secondrun/series.sh: 5 repetitions, order rotated; each series 4 runs in a row from an empty history and route directory)

mini-h2048 (`$(cfg h2048) --prompt 64 --new 16`) under `ALL=1 BIGCARD=1`, vCPUs 0-15, every run with `--dump` of the final logits. Variants: `base`
(base build, nothing else set), `aa` (fin, switch unset: the A/A against base), `sr` (fin, `SECONDRUN=1`, each next run started after the helper
finished), `srnow` (fin, `SECONDRUN=1`, each next run started as soon as the previous one exited, with the helper still working), `d0` (fin,
`VGPU_HOST_GPU_DEFAULTS=0`, the control). Medians of the 5 repetitions [min, max] per run index (`table.md`). Verify = worst |logit diff| / largest
logit against native's final logits, worst over the 5 repetitions.

| variant | run | wall s | mod_load s | prefill s | decode tok/s | helper s after the run | ids | verify |
|---|---:|---|---|---|---|---|---|---|
| base | 1 | 20.45 [20.44, 20.79] | 10.00 | 16.78 | 53.0 | - | = native | 7.576e-3 |
| base | 2 | 20.37 [20.29, 20.45] | 11.04 | 17.28 | 53.2 | - | = native | 7.576e-3 |
| base | 3 | 18.45 [18.42, 18.52] | 12.36 | 14.27 | 11.7 | - | = native | 7.576e-3 |
| base | 4 | 5.63 [5.60, 5.63] | 1.26 | 2.55 | 53.6 | - | = native | 7.576e-3 |
| aa | 1-4 | 20.45 / 20.37 / 18.43 / 5.63 | 10.00 / 11.04 / 12.36 / 1.26 | | | - | = native | 7.576e-3 |
| **sr** | 1 | 20.71 [20.66, 21.07] (+1.3%) | 9.97 | 16.85 | 52.7 | 22.36 [22.15, 22.37] | = native | 7.576e-3 |
| **sr** | 2 | **12.32 [12.30, 12.35] (-39.5%)** | **1.26** | 8.87 | 23.6 | 2.02 (no helper: nothing queued) | = native | 7.576e-3 |
| **sr** | 3 | **5.67 [5.65, 6.01] (-69.3%)** | 1.26 | 2.58 | 53.2 | 2.02 | = native | 7.576e-3 |
| sr | 4 | 5.64 [5.62, 5.66] (+0.2%) | 1.26 | 2.58 | 53.5 | 2.02 | = native | 7.576e-3 |
| srnow | 1 | 20.71 [20.64, 20.75] | 10.00 | 16.87 | 52.8 | - | = native | 7.576e-3 |
| srnow | 2 | 20.76 [20.53, 20.82] (+1.9%) | 10.26 | 16.82 | 23.3 | - | = native | 7.576e-3 |
| srnow | 3 | 6.73 [6.70, 7.08] (-63.5%) | 1.26 | 3.65 | 53.7 | - | = native | 7.576e-3 |
| srnow | 4 | 5.66 [5.66, 5.67] | 1.26 | 2.58 | 53.4 | - | = native | 7.576e-3 |
| d0 (control) | 1-4 | 19.79 / 17.59 / 8.21 / 5.27 | 15.71 / 13.57 / 4.19 / 1.24 | | 24.6 / 15.3 / 31.8 / 31.6 | - | = native | 7.576e-3 |

("helper s after the run" is turbo.sh's wait, which starts with a fixed 2 s sleep: 2.02 means no helper ran.)

| variant | runs 1+2 wall s | runs 1-3 | runs 1-4 |
|---|---|---|---|
| base | 40.82 [40.74, 41.24] | 59.31 [59.16, 59.66] | 64.94 |
| aa (A/A) | 40.82 [40.80, 41.09] | 59.24 [58.93, 59.53] | 64.87 |
| **sr** | **33.03 [33.00, 33.37] (-19.1%)** | **38.74 [38.66, 39.05] (-34.7%)** | 44.38 (-31.7%) |
| srnow | 41.47 [41.28, 41.51] (+1.6%) | 48.21 [48.13, 48.36] (-18.7%) | 53.87 (-17.0%) |
| d0 | 37.40 | 45.56 | 50.82 |

A/A: aa against base, within 0.2% on every run and sum (the switch off changes nothing). Same ids as native in all 100 runs; the same verify
error (7.576e-3, wmapdef-r33's value) in every run of every variant.

### 3.1 What the helper costs

- Run 1: +0.26 s (+1.3%; the ranges overlap at 20.66-20.79). Noting 27 images is 0.08 s (hash and section check), writing 16 images (162 MiB) to the
  queue 0.05 s; the rest is the fork and exit [not split further].
- The helper after run 1: 22.4 s of wall (2 s of which is turbo.sh's sleep) at idle priority on an otherwise idle rig; 16-17 queued images
  (162 MiB: two load processes by the 96 MiB chunk rule); 690 MiB of card memory while it runs (`nvidia-smi` 2 s after the run); cache 111 -> 278 MB.
- A run started while the helper works (`srnow` run 2): +0.39 s (+1.9%) against base's run 2, ranges apart ([20.53, 20.82] against [20.29,
  20.45]). It gains nothing either: its loads come before the helper's, so it finalizes in its own budget what the helper has not done yet.
  In all 5 repetitions the first helper had finished by run 2's exit; run 2 queued its 4-5 leftovers and started a second helper, which was
  still working during run 3 (started at once): run 3 is 6.73 s against `sr`'s 5.67 s, with every image already in the cache (mod_load 1.26 s).
  So a run that overlaps a helper pays about 0.4-1.1 s for the shared CPU and card. The helper's card context (690 MiB) did not make any run fail;
  this card has 96 GiB [a card near full memory was not tested].

### 3.2 Steady state

Once settled (run 4), `sr` equals base (5.64 against 5.63 s): nothing is queued, the note costs 0.03 s (27 `stat`s and hashes), and no helper
starts (`helper=none`).

### 3.3 What remains of run 2: the card cuBLAS's kernels

`sr` run 2 loads all 27 images from the cache (mod_load 1.26 s) and still takes 12.3 s against 5.6 s steady: prefill 8.9 s against 2.6 s, decode
23.6 against 53 tok/s. Between the helper's end and run 2's end the cache grows by 7 files (48 MB) that are none of turbo's images (`smoke2`). With
`VGPU_HOST_GPU_LIBS=0` (no card cuBLAS) run 2 is 5.20 s, the steady value (`smoke3`, one series). So the rest is the driver finalizing the real
cuBLAS's sm_120 kernels, which run 1's budget had no room for. Those images are loaded by cuBLAS's own static runtime inside the driver's link
namespace (patch 0061), not by `function_for`, so the helper cannot see them. Follow-up (not done): capture cuBLAS's module loads in the namespace
(its runtime gets the driver's entry points through cuGetProcAddress) and queue those images too. That would make run 2 about 5.6 s.

## 4. Proofs

Part F's proofs were not run; part K's (on F's code plus K's) are in section 6.4.

## 5. Recommendation

Keep `VGPU_HOST_GPU_SECONDRUN` **off** by default. Same bits and a large win from run 2 on (runs 1-3 -34.7%), but not a pure win: run 1 is 1.3%
slower, the machine runs a 22 s idle-priority helper with a 690 MiB card context after the run, and a run started while it works is 1.9% slower.
Turn it on where a machine runs the same Blackwell-profile program repeatedly under ALL (CI runners that keep the history directory, or benchmark
loops with a pause between runs). Off Blackwell profiles (no Mercury sections) it notes nothing and never starts a helper.

## Not tested

- Other rows: mini-B, Ollama, Qwen4 under ALL on this profile (only mini-h2048 was measured); other Blackwell cards (B200, RTX 5090).
- A card near full memory with the helper's 690 MiB context; several turbo processes sharing one history directory at once (the lock is
  unit-tested, the race of two exits is not run).
- The cuBLAS kernels (section 3.3).
- Whether the budget is the same on other drivers (620.70.10 only).


## 6. Part K (round 34 wave 2): the card cuBLAS's kernels, and the other rows

Branch `r34-secondrun2` off origin/r34-pr (f833e1f9: main + parts E and G) with `r34-secondrun` merged in. Rig: g7e.4xlarge us-west-2, RTX PRO 6000
Blackwell Server Edition, driver 620.70.10, CUDA 13.0 toolkit, torch 2.14.1+cu130, Ollama 0.21.0; simulated `nvidia/rtx-pro-6000-server` on every row.
Builds (scripts/r29-ergo2/build.sh, Release, LTO off): `base` = origin/r34-pr, `fin` = part F's 0132 (images only, 51f54981), `k` = this branch
(images and the library's shapes). Scripts: `scripts/r34-secondrun2/` (`kseries.sh` one series of runs from an empty history, `decide.sh`,
`full.sh` the measurement, `ktable.py`). Data: `docs/secondrun-r34-data/k/` (`table.md` = ktable.py's output, `*/series.txt` per series, `secondrun-lines.txt`).

### 6.1 The change: the helper also replays the card cuBLAS's product shapes

Section 3.3 left run 2 at 12.3 s against 5.6 s steady: the driver finalizing the real cuBLAS's sm_120 kernels, which cuBLAS loads through its own
static runtime inside the driver's namespace (patch 0061) where turbo does not see the loads. Instead of capturing those loads, the helper makes the
library load the same kernels in a process of its own:

- **Note** (lib_call, after the card's libraries are loaded, mu held; cublasGemmEx and its strided and pointer-batched forms, LibCall::kGemm): each
  product's LibGemm without its addresses, the handle's math mode, the library directory the runtime loaded cuBLAS from and its workspace size
  (`VGPU_HOST_GPU_LIBS_WS_MIB`, 32 MiB) make a record; its hash is looked up in a sorted list of the hashes met in the process (115 shapes on
  mini-h2048: 0.003 s for the run's 2,062 calls) and, when new and not marked done (`<history>/secondrun/done/L<hash>`), kept.
- **Exit**: the kept records go to `<history>/secondrun/lq/<hash>.txt`; a non-empty `lq` starts the helper as a non-empty `q` does.
- **Helper**: after the image chunks, `vgpu __turbo-secondrun-lib <driver> <device> <record>...` (at most 64 records a process, a fresh budget
  each): dlopen the driver (RTLD_GLOBAL, so cuBLAS's own runtime finds the same one), libcublasLt and libcublas from the record's directory (.13,
  then .12, as libs_load), cublasCreate, the same workspace size, pointer mode host; per record its math mode, zeroed scratch laid out as
  lib_warm_one lays its operands out (each at a 256-byte boundary), alpha 1 and beta 0 in the compute type's scalar, the call, cuCtxSynchronize,
  free. Then the hashes are marked done and the records removed. The results are thrown away: the program's calls, and so its bits, are not changed.
- Line: `host_gpu_secondrun: ... lib_shapes= lib_already= lib_queued= lib_note_s= helper=`.
- cuBLASLt matmuls (LibCall::kLt) are not replayed: their descriptors can carry device pointers (bias, scales). None of K's rows makes one on the card
  (`lt=0/0/0` in every run).

### 6.2 Decides (one series per variant, runs 1/2/3 wall s from an empty history; `dec-*`)

| row | base | sr (F's helper) |
|---|---|---|
| mini-h2048 ALL+BIGCARD | 20.86 / 20.48 / 19.79 | 21.14 / 13.89 / 5.79 |
| mini-h2048 ALL+BIGCARD, `LIBS=0` | 19.85 / 17.96 / 8.11 | 20.09 / **5.06** / 5.09 |
| mini-B (defaults) | 21.64 / 6.99 / 7.45 | 21.67 / 6.94 / 7.73 (mercury=1-2, all finalized in run 1: nothing noted) |
| Ollama granite3.1-moe:1b, first request ttft s | 10.17 / 1.73 / 2.19 | 10.19 / 1.48 / 1.92 (cache 49 files after run 1, unchanged after) |

With no card cuBLAS (`LIBS=0`) F's helper already makes run 2 steady, so the 8.8 s left in sr's run 2 is the library's kernels (section 3.3).
mini-B and Ollama under the defaults fit in run 1's budget: nothing is left for a helper there.

### 6.3 Measurement (`full.sh`: 5 repetitions, order rotated, each series from an empty history; medians [min, max]; `table.md`)

Variants: `base` (r34-pr, nothing set), `aa` (k, nothing set: the A/A), `sr` (fin = F's helper, `SECONDRUN=1`), `srk` (k, `SECONDRUN=1`), `d0` (k,
`VGPU_HOST_GPU_DEFAULTS=0`, the control). Every next run starts after the helper finished (its lock free). Verify = worst |logit diff| / largest logit
of the final logits against native's, worst over the repetitions.

mini-h2048 ALL+BIGCARD (`--prompt 64 --new 16`):

| variant | run 1 | run 2 | run 3 | run 4 | helper s after run 1 | runs 1-2 | runs 1-3 | ids | verify |
|---|---|---|---|---|---|---|---|---|---|
| base | 20.51 [20.46, 20.60] | 20.45 [20.13, 20.54] | 19.88 [19.78, 20.22] | 5.72 [5.72, 5.75] | - | 40.91 | 60.80 | = native | 7.576e-3 |
| aa | 20.51 [20.50, 20.57] | 20.46 [20.14, 20.54] | 19.84 [19.70, 20.17] | 5.71 [5.71, 5.73] | - | 40.97 | 60.82 | = native | 7.576e-3 |
| sr | 20.78 [20.72, 20.83] | 13.53 [13.47, 13.55] | 5.78 [5.74, 5.79] | 5.78 [5.77, 6.11] | 22.36 | 34.30 | 40.07 | = native | 7.576e-3 |
| **srk** | 20.76 [20.73, 20.79] (+1.2%) | **5.80 [5.76, 5.89] (-71.6%)** | 5.78 [5.74, 5.79] | 5.78 [5.76, 5.79] (+1.0%) | 31.83 [31.82, 32.03] | **26.58 (-35.0%)** | **32.37 (-46.8%)** | = native | 7.576e-3 |
| d0 | 20.19 [20.14, 20.50] | 18.09 [18.00, 18.21] | 8.37 | 5.35 | - | 38.34 | 46.71 | = native | 7.576e-3 |

(Percentages against base. Sums: medians of the per-repetition sums, ranges in `table.md`.)

- srk's run 2 is the steady run: the helper's replay of run 1's 115 shapes (one process, after the two image chunks) put the library's kernels in
  the cache. Its run 1 notes 27 images (14 queued, 158 MiB) and 115 shapes (0.003 s); its later runs find all 115 marked done (`lib_already=115`,
  `helper=none`; `secondrun-lines.txt`).
- The helper after run 1 takes 31.8 s instead of sr's 22.4 s (the replay process: dlopen of cuBLAS, 115 products on zeroed scratch, at idle
  priority), 690 MiB of card memory 2 s after the run.
- Steady state (run 4) is 5.78 s against base's 5.72 s (+1.0%, ranges apart): the note's 27 stats and hashes (0.036 s) and the shape lookups
  (0.003 s) plus the exit step; sr pays the same (5.78).
- A/A: aa against base within 0.3% on every run and sum.

mini-B (defaults, `--prompt 128 --new 32`; runs 1/2/3 wall s): base 21.39 / 7.64 [6.82, 12.38] / 7.48; aa 21.41 / 7.86 / 7.84; sr 21.65 / 7.46 /
7.48; srk 21.58 / 7.99 / 7.88; d0 21.44 / 6.52 / 6.54. Runs 2 and 3 vary by 1-5 s in every variant (mod_load 0.01-5.5 s), so nothing here is told
apart: there is nothing for the helper to do (1-2 Mercury images, finalized in run 1; srk queues 192 shapes after run 1 and 2-8 new ones after each
later run, a 2-7 s helper). Same ids as native in every run, verify 1.4-1.6e-3 in every variant.

Ollama 0.21 granite3.1-moe:1b (defaults; `fold_oll.py`: first request streamed, ttft_s; same text as native in every run but d0's run 3): ttft
run 1/2/3: base 10.01 / 1.48 / 2.18, aa 10.00 / 1.73 / 2.19, sr 9.97 / 1.48 / 2.17, srk 10.18 / 1.73 / 2.18, d0 38.30 / 2.34 / 10.77. The runner
prints no summary line and leaves no history beside the driver cache: Ollama ends it before its atexit handlers run, so the exit step (and the
helper) never runs under Ollama; the cache holds every image after run 1 anyway (49 files, unchanged after). The aa/srk run 2 at 1.73 against
base/sr 1.48 is not the switch (srk = aa). A re-run in ABBA order (`granite-aa.sh`, vCPUs 2-15, 4 series each, `gaa-*`): run 2 ttft base 1.75 /
1.49 / 1.49 / 1.75, k (switch unset) 1.75 / 1.74 / 1.74 / 2.17. The whole step is in Ollama's load_duration of the model (0.94 against 1.18-1.19 s)
and every value sits on one of two levels 0.25 s apart, in both builds: a quantized wait, most likely Ollama 0.21 polling its runner's status
every 250 ms [inferred from the levels, not read in Ollama's source], so a start a few ms later moves to the next poll. With the switch unset the
k build's only new work is one branch per card library call (`r34sr_note_lib`: kind check, then the cached state -1). Over all run-2 samples the k
build (aa, srk, gaa) sat on the upper level 14 of 14 times, base and fin 3 of 14. A diagnostic build `k2` (k with that call made a no-op, not
committed; `granite-k2.sh`, rotated, `gk2-*`) gave run 2 ttft 2.21 / 1.75 / 1.48 / 1.74 against base 1.48 / 1.96 / 1.51 / 1.48 and k 1.72 / 1.76 /
1.82 / 1.74: k2 sits mostly on the upper level too, so the per-call hook is not what moves it. What does is a few ms of runner start somewhere
in the k builds (a larger Impl, the header's code), below the poll's resolution [not settled]. Off by default, the switch-off cost on Ollama is
therefore at most one 0.25 s poll on the model's first load, and [inferred] usually a few ms.

### 6.4 Proofs (k tree, `scripts/r34-secondrun/proofs.sh k base`)

`proofs.out`: apply.sh rc 0; check.sh 615 files; unit tests 134/134 (turbo list, test_turbo_secondrun_r34 with its 3 new cases: shape lines, the
scratch layout, note_lib + finish's lq) and 11/11 (host_gpu list); stand-in suites 16 ok, 0 failed; the 140-file proof base (r34-pr) against k:
0 different unset, 0 with `VGPU_HOST_GPU_DEFAULTS=0`, 0 with `VGPU_HOST_GPU_SECONDRUN=1` on both sides (no card: the switch notes nothing).

### 6.5 Recommendation

Keep `VGPU_HOST_GPU_SECONDRUN` **off** by default (not in 0090's list). With the library's shapes the helper is a large and clean win where run 1
overflows the driver's finalize budget (mini-h2048 ALL+BIGCARD: run 2 20.45 -> 5.80 s, the first three runs 60.8 -> 32.4 s, same bits), but it is
not a pure win: run 1 +1.2%, steady runs +1.0%, a 32 s idle-priority helper with a 690 MiB card context after the first run, and nothing gained on
mini-B or Ollama under the defaults (they fit in run 1's budget; Ollama never runs the exit step). Turn it on for repeated ALL/BIGCARD runs of
large programs on Blackwell profiles.

### 6.6 Not tested (part K)

- cuBLASLt matmuls on the card (none of these rows makes one); other Blackwell cards; drivers other than 620.70.10.
- A run started while the helper replays (srnow with the replay); a card near full memory with the helper's context.
- Ollama with a runner that exits normally (the exit step never ran under Ollama 0.21); the runner start of k against base below Ollama's 0.25 s
  poll (6.3).
