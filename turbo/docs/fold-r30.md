# Round 30: the fold (round 29 fold + round 30 parts A, B, E, F, G, H, I, J; C and D as documents)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r30-fold`, off `origin/r29-fold` (the round 29 fold, merged again as it moved: last d1030163, its interim `turbo/docs/fold-r29.md`; it has not moved since). The finished round 30 parts are merged in
patch order. The new defaults are set in 0090's list. No pull request was opened from here: main puts this branch into PR #28. Scripts:
`scripts/r30-fold/`. Data: `docs/fold-r30-data/`. Every number below was measured in this round on the rig named; none is compared with a
number from another rig or round.

## 1. What is in

| patch | part | branch (head merged) | switch | default in the fold |
|---|---|---|---|---|
| 0100 | A launch | r30-launch 8f60566d (it already merged r30-torchk) | `VGPU_HOST_GPU_LAUNCH` | **on** |
| 0101 | B ollbig | r30-ollbig 0b7fe2bd | `VGPU_HOST_GPU_LOADALL`, `VGPU_HOST_GPU_LIBSPAN` | **on** (both) |
| 0104 | E load | r30-load 55fd06fe | `VGPU_HOST_GPU_WLOAD` (+ `_THREADS`, `_MIN`) | **on while `VGPU_HOST_GPU_ALL` is on** (kR29DefaultWith); threads min(16, CPUs) |
| 0105 | F torchk | r30-torchk f52e09ee | `VGPU_HOST_GPU_LIBQ` (+ `VGPU_HOST_GPU_LIBQ_LIB2`, on whenever LIBQ is) | **on** |
| 0106 | G router | r30-router dbb916c3 | `VGPU_HOST_GPU_ROUTE3_ASFIXED` (+ `_LIB`, `_PROBE`, `_FIRST`, `VGPU_HOST_GPU_ROUTE3_AGAIN_RATIO`) | **on**, and `VGPU_HOST_GPU_ROUTE3` **on**: route3 + ASFIXED is the default router |
| 0107 | H firstfwd | r30-firstfwd 5ba6b7f7 | `VGPU_HOST_GPU_FIRSTFWD` | **on** |
| 0108 | I moe35 | r30-moe35 3c6813b9 | `VGPU_HOST_GPU_LIBS_SAME`; `VGPU_HOST_GPU_SIM_NAMES` (diagnostic) | off |
| 0109 | J cpuamx | r30-cpuamx a6e18ead | `VGPU_TURBO_AMX`, `VGPU_TURBO_NN_ROWS` | off |
| (none) | C autograph | r30-autograph aa5bedff | none: the decides measurement says it cannot pay (`turbo/docs/autograph-r30.md`) | - |
| (none) | D atomics | r30-atomics 340abf9d | none: the brief's premise no longer holds (`turbo/docs/atomics-r30.md`) | - |

Each part's own document has its A/B, its proofs and its recommendation: `turbo/docs/launch-r30.md`, `turbo/docs/ollbig-r30.md`, `turbo/docs/load-r30.md`, `turbo/docs/router-r30.md`, `turbo/docs/torchk-r30.md`, `turbo/docs/firstfwd-r30.md`,
`turbo/docs/moe35-r30.md`, `turbo/docs/cpuamx-r30.md`, `turbo/docs/autograph-r30.md`, `turbo/docs/atomics-r30.md`.

How it was merged (git and text only on the laptop; `turbo/tools/apply.sh` and `check.sh` after each merge, 615 files every time):
- **Workflow** (`.github/workflows/turbo.yml`): every part branched before the round 29 CI redesign (ci-turbo, 0cba0d48), so every part's
  workflow hunk conflicted. The redesign was kept. The parts' unit tests were added to its two lists (`targets=` and the ctest `-R`):
  test_turbo_launch_r30, test_turbo_loadall_r30, test_turbo_load_r30, test_turbo_libq_r30, test_turbo_router_r30, test_turbo_firstfwd_r30 (+ `_on`, + `_off` from the fold), test_turbo_simnames_r30,
  test_turbo_libsame_r30, test_turbo_cpuamx_r30, each with its comment line. Part F's stand-in suite (`run_host_gpu_r30_libq_stub.sh`) was
  added to `scripts/ci/standin-suites.sh` as `libq`. Part I's card-side steps live in suites that were already listed (run_host_gpu_stub.sh
  step 59d, run_host_gpu_warm_exit_stub.sh step 5).
- **Patches written out again** (scratchpad tool: the tree up to the patch, the patch applied with `--reject`, the reject placed by hand, the
  patch written as the diff over its own files):
  - 0101 over 0100: one hunk of host_gpu.cpp (0101's LIBSPAN members, before `entry_of`, now after 0100's `r30launch_walked` line). Context only.
  - 0105 over 0101: both parts replaced the stand-in cuBLAS's no-op `cublasGemmEx` (`nvidia/tests/e2e/host_gpu_r28_libs2_stub_lib.c`) with
    a real product, under different variables. There is now one `cublasGemmEx`: `STUB_BLAS_GEMM=1` gives part F's product (float sums, no
    transpose, a "blas gemm" note in STUB_LOG, `STUB_BLAS_GEMM_FAIL`), else `STUB_GEMM_F32=1` part B's (double sums, transposes,
    `STUB_GEMM_MARK`), else nothing as before. Each suite sets only its own variable, so each sees its part's product unchanged.
  - 0104 over 0100/0101: host_gpu.cpp's include block, and run_host_gpu_stub.sh's step 104 now follows 0101's step 101. The fold changed
    step 104's expected `threads=8` to any count (the new default follows the CPUs) and added step 104b (below).
  - 0105 over 0104: one context line of print_summary.
  - 0107 over 0100/0104/0105: one context line in host_gpu.cpp's and one in runtime_api.cpp's include blocks.
  - 0106 applied as written (one stand-in step).
  Every other patch applies as written.
- **README**: rows for 0100, 0101, 0108 and 0109 were missing (their branches added none) and were written; 0104's, 0105's, 0106's and 0107's rows
  say the new default.
- **One fix made in the fold** (main's decision, commit 1b0a0ecf): LOADALL no longer offers a fatbin with no PTX image to 0074's workers. The
  check (`r30ollbig::fatbin_has_ptx`) reads the wrapper's container and its entry headers (kind 1 or 64) and decompresses nothing; the wrapper
  is read as one container, as the worker's `extract_ptx` reads it. A header that does not parse is still offered, as before. The summary line
  gains `no_ptx=N`. Why: torch registers 476 fatbins with SASS alone; the workers spent 2.4 s of CPU finding no PTX in them, +0.24 s per
  ResNet-50 process on the L4 (section 4.3). Unit test `only_a_fatbin_with_ptx_is_offered` (test_turbo_loadall_r30); stand-in step 101b
  (run_host_gpu_stub.sh: vars80, SASS for sm_80 and sm_86 only, gives `offered=0 no_ptx>=1`, nothing ahead, the same output; fit75p, PTX
  only, gives `no_ptx=0`). 0101 was written out again and 0104 restacked over it (its step 104 now follows step 101b).
- **A second fix made in the fold** (main's decision, commit 5350d2f2): under ASFIXED, route3 trusts a policy's cold-run exploration score only
  when it came from at least 500 of that policy's own units (`r30router::kColdMinUnits`; `VGPU_HOST_GPU_ROUTE3_COLD_MIN_UNITS=N` changes it,
  `0` turns the rule off). A score from fewer units is saved as 0 (not priced), so the plan gives that policy a trial run instead of ruling it
  out on a few launches. The cut is in `r29r3_before_save` (the units counted are `r27_default_units` / `r27_card_units` / `r27_cpu_units`);
  the asfixed summary line gains `cold_min_units=`. Why: one mini-B series on the A10G stayed 40% slow for all 10 runs after its cold run
  scored the card 3.693 from 54 card launches (section 4.3). Unit test `a_cold_score_from_few_units_leaves_the_policy_to_a_trial`
  (test_turbo_router_r30): the same record with a trusted score keeps the default policy, with the score from 54 units it trials the card,
  and a score from 30,018 units still rules the policy out.
- The round 29 fold's later heads were merged as they came: 0cba0d48 (the CI redesign) at the start, d1030163 (`turbo/docs/fold-r29.md`, interim) after part A.

## 2. Defaults (nothing set)

In `turbo/files/include/vgpu/host_gpu_r28_defaults.hpp` (the round 28/29 mechanism: read through `r28_env`, a set value wins,
`VGPU_HOST_GPU_DEFAULTS=0` or `off` gives the old default back):

- **On:** `VGPU_HOST_GPU_LAUNCH`, `VGPU_HOST_GPU_LOADALL`, `VGPU_HOST_GPU_LIBSPAN`, `VGPU_HOST_GPU_LIBQ`, `VGPU_HOST_GPU_FIRSTFWD` join `kR28DefaultOn`. `VGPU_HOST_GPU_LIBQ_LIB2` needs no entry:
  it is read on its own (not through `r28_env`) and is on unless `0`, so it follows LIBQ.
- **On, and read through `r28_env` where it was getenv:** `VGPU_HOST_GPU_ROUTE3` and `VGPU_HOST_GPU_ROUTE3_ASFIXED` join `kR28DefaultOn`:
  route3 + ASFIXED (all four parts) is the default router. ROUTE3 was read with getenv in three places; all three now read it through `r28_env`:
  `host_gpu_r27_route_members.inc` (route3 and the route2 it implies), `host_gpu_r29_router3_members.inc` (route3's own members, its ERGOCARD),
  and `host_gpu_r29_ergo2.hpp` (ERGO2 under route3's card policy). So under the defaults ERGO2/ERGOCARD's "on under route3's card policy" rule
  of the round 29 fold applies too.
  Since 5350d2f2 ASFIXED also needs 500 of a policy's own units before it trusts that policy's cold-run score (section 1).
- **On while ALL is on:** `VGPU_HOST_GPU_WLOAD` joins `kR29DefaultWith` with `VGPU_HOST_GPU_ALL` (as THIN, ERGO2, ERGOCARD). Not under
  `DEFAULTS=0`. With WLOAD on, `VGPU_HOST_GPU_WLOAD_THREADS` defaults to min(16, the CPUs in the process's affinity mask) instead of 8
  (`r30load::default_threads`, `usable_cpus`); a set value wins.
- **Off:** `VGPU_HOST_GPU_LIBS_SAME`, `VGPU_HOST_GPU_SIM_NAMES`, `VGPU_TURBO_AMX`, `VGPU_TURBO_NN_ROWS` (not listed; SIM_NAMES is read with getenv
  and is a list, not a switch).

Why:
- LAUNCH: same bits (140/140), same verify error and texts, decode +2-3% on mini-B above its A/A; nothing on Ollama decode (graph replays). Part A
  recommends on.
- LOADALL: 1.6-1.8x on every Ollama model's first request when patch 0074 has no record (first run, any new command line, ROUTE_DIR=off); with a
  record it changes nothing; it costs worker CPU during load. Under DEFAULTS=0 it does nothing (it rides on LOAD). Part B recommends on.
- LIBSPAN: gpt-oss:20b long prompts 9-20x (operands across ggml's 2 MiB pool pieces no longer refused), gemma4:e4b's 1899-token prompt 2.2x,
  texts = native. Part B recommends on.
- WLOAD with ALL (main's decision from part E's report): Ergo cold load 56.0 -> 33.8 s (27.3 s with 16 threads on 16 vCPUs), warm load
  65.0 -> 2.0 s, peak RSS -38 GiB, same output hash; Ollama loads 0.49 s faster. Not under DEFAULTS=0: there the simulator still reads the
  weights and Qwen4 decode dropped 0.052 -> 0.034 tok/s.
- ROUTE3 + ASFIXED (main's decision from part G's report): on the A10G its kept-run medians beat the shipped router on 4 of 6 rows (qwen3.5
  -0.1% against +7.4% over the best fixed setting, mini-B +0.9% against +8.3%), and it removes part F's cold run that never prices the card.
- LIBQ: never slower on part F's rows; mini-B decode +10-22%, ResNet-50 plain loop -19%, same ids and hashes. Part F recommends on, after the
  fold's own A/A (section 4).
- FIRSTFWD: -0.29 s on the first forward of both mini rows on the L4, -0.02 s on ResNet-50, error band unchanged. Part H recommends on (with the
  note that it is new loader code).
- LIBS_SAME: costs +2.4% of a request; it is what to set when library outputs must be the card's bits (qwen3.5:35b-a3b's text). Part I: off.
- TURBO_AMX, NN_ROWS: no wall-time gain on any measured row, some losses. Part J: off.

What the fold changed for the defaults:
- `test_turbo_defaults_r28`: the seven names in the on list (ROUTE3 moved from the off list), WLOAD with ALL (unset: off; with ALL: `1`;
  DEFAULTS=0: off), the four in the off list (with LIBQ_LIB2), and a new test `round30_defaults`:
  unset reads `1` for the seven and nothing for the four; `DEFAULTS=0`/`off` turns the seven off; the user's `1` wins over `DEFAULTS=0`, the
  user's `0` wins over the default, and the four can still be set.
- `test_turbo_router_r30`: new `route3_and_asfixed_are_the_default_router` (both on unset, both off under DEFAULTS=0, set values win both ways,
  the parts on with it, ERGO2's card-policy rule following route3 as read).
- `test_turbo_load_r30`: new `the_default_thread_count_follows_the_cpus` (min(16, cpus), at least 1, a set value wins, out of range gives the
  default) and `on_with_all_under_the_defaults`. Stand-in step 104b (run_host_gpu_stub.sh, which pins DEFAULTS=0 for its other steps):
  DEFAULTS=1 with ALL and WLOAD unset gives the direct path (direct=2) and the same output; WLOAD=0 there gives no summary line.
- The parts' own tests expected "off by default" and now expect the default: `test_turbo_loadall_r30` (LOADALL and LIBSPAN on when unset,
  off under DEFAULTS=0, a set value wins), `test_turbo_launch_r30` (`on_by_default_from_the_round30_fold`:
  unset on, DEFAULTS=0 off, a set value wins both ways), `test_turbo_libq_r30` (unset on with LIB2, DEFAULTS=0/off off), `test_turbo_firstfwd_r30`
  (its reference reads through `r28_env`; new registration `test_turbo_firstfwd_r30_off` with `VGPU_HOST_GPU_DEFAULTS=0` in 0107's CMake hunk).
- `run_host_gpu_r30_libq_stub.sh`: the baseline is now `VGPU_HOST_GPU_LIBQ=0`; new step 1b: unset gives the queued run (queued=4) and
  `VGPU_HOST_GPU_DEFAULTS=0` gives no host_gpu_libq line, both with the mode-off output.

## 3. Proofs

Rigs (`machine.txt` in the data; both 8 vCPUs, driver 620.70.10):
- **A10G** (us-east-1, AMD EPYC 7R32): the rig of record. Trees: `r29b` = origin/r29-fold d1030163, `r30` = a7d9d2c8 (every part,
  the defaults), `r30g` = 1b0a0ecf (the same plus the LOADALL fix), `r30h` = 5350d2f2 (plus the route3 cold-score fix: the PR head;
  45a14360 after it changes only CI, and the commits after that only docs and scripts).
- **L4** (us-west-2, AMD EPYC 7R13): the cross-check. Trees: `r30` = 2e23c6cd (before parts E and G), `r30f` = a7d9d2c8, `r30g` = 1b0a0ecf.

`scripts/r30-fold/proofs.sh <r30 tree> <r29 tree>` on each tree: the layout, `apply.sh`, `check.sh`, both unit lists, every stand-in suite of
`scripts/ci/standin-suites.sh` (3 at a time; a SKIP is a failure), then `scripts/r28-libs2/prove.sh` (140 files of output hashes from the
stand-in programs) r29 fold against this fold, first with nothing set (the new defaults) and again with `VGPU_HOST_GPU_DEFAULTS=0`.

| rig | tree | check.sh | units (turbo / host_gpu) | stand-in suites | 140 files, unset | 140 files, DEFAULTS=0 |
|---|---|---|---|---|---|---|
| L4 | 2e23c6cd | 615 OK | 118/118, 11/11 | 16 ok, 0 failed | 0 different | 0 different |
| A10G | a7d9d2c8 | 615 OK | 120/120, 11/11 | 16 ok, 0 failed | 0 different | 0 different |
| L4 | 1b0a0ecf | 615 OK | 120/120, 11/11 | 16 ok, 0 failed | 0 different | 0 different |
| A10G | 1b0a0ecf | 615 OK | 120/120, 11/11 | 16 ok, 0 failed | 0 different | 0 different |
| A10G | 5350d2f2 (the PR head) | 615 OK | 120/120, 11/11 | 16 ok, 0 failed | 0 different | 0 different |

(`empty_hash_files=0`, no non-zero return code on either side, no file only on one side, in every row. The L4 did not run 5350d2f2: the router fix changes only what route3 writes after a cold run, and the A10G is where the lock
was seen.) The laptop ran `apply.sh` and
`check.sh` (615 files) after every merge and commit; no build or test ran on it.

## 4. Timing table

`scripts/r30-fold/run.sh` (rows) on the A10G: `SIMGPU=nvidia/a10g ROUNDS=8 KEEP=5 B=r29b`. One process at a time on vCPUs 0-7; the order
rotated and reversed round by round; every variant keeps its own route directory, empty at the start; 2 warm rounds then 8, all recorded.
The tables give medians with [min, max] over the first 5 kept rounds; section 4.2 the total over all 10 runs. Variants:
`native`; `r29` the round 29 fold (nothing set: its defaults); `dflt` this fold (nothing set: the new defaults); `dflt2` the same again (the
A/A: its distance from `dflt` is the noise); `old` this fold with `VGPU_HOST_GPU_DEFAULTS=0` (Ollama 0.21 rows also `GGML_CUDA_DISABLE_FUSION=1`,
as the round 28 and 29 folds ran it). "verdict" says faster or slower only past the A/A. Texts are compared whole; `verify` is
`scripts/r30-fold/verify.sh` (each torch row once with the outputs dumped and compared with native: the largest absolute difference over the
largest logit; `ids = native` the generated ids).

### 4.1 A10G, the rig of record

Ollama rows (tree a7d9d2c8; the LOADALL fix of 1b0a0ecf does not touch them: every fatbin libggml-cuda registers has PTX, `no_ptx=0`):

### granite (Ollama; 5 kept rounds; A/A whole run 0.4%, decode 0.2%)

| variant | whole run s | vs dflt | verdict | mean s | trials | decode tok/s | vs dflt | verdict | prefill tok/s | first token s | texts | = dflt text | = native text |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native | 4.85 [4.82, 4.86] | -21.9% | faster | 4.84 | 0 | 415.4 [415.4, 415.6] | +18.1% | faster | 14559 | 1.52 | 1 | 5/5 | 5/5 |
| r29 | 6.27 [6.26, 7.42] | +0.9% | same | 6.50 | 0 | 344.5 [342.6, 345.6] | -2.0% | slower | 6882 | 2.01 | 1 | 5/5 | 5/5 |
| dflt | 6.21 [6.17, 6.28] | +0.0% | same | 6.21 | 0 | 351.6 [349.7, 353.0] | +0.0% | same | 7021 | 2.01 | 1 | 5/5 | 5/5 |
| dflt2 | 6.19 [6.15, 6.20] | -0.4% | same | 6.18 | 0 | 352.2 [349.5, 353.0] | +0.2% | same | 7084 | 2.00 | 1 | 5/5 | 5/5 |
| old | 10.64 [10.57, 34.39] | +71.3% | slower | 15.37 | 1 | 159.9 [158.7, 160.5] | -54.5% | slower | 3311 | 3.71 | 1 | 0/5 | 0/5 |

### smollm2-135m (Ollama; 5 kept rounds; A/A whole run 0.0%, decode 0.3%)

| variant | whole run s | vs dflt | verdict | mean s | trials | decode tok/s | vs dflt | verdict | prefill tok/s | first token s | texts | = dflt text | = native text |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native | 4.10 [3.69, 4.12] | -5.1% | faster | 4.02 | 0 | 628.2 [625.8, 632.1] | +22.7% | faster | 31684 | 1.27 | 5 | 0/5 | 5/5 |
| r29 | 4.62 [4.41, 5.03] | +7.0% | slower | 4.66 | 0 | 514.1 [512.8, 518.3] | +0.4% | same | 12571 | 1.48 | 1 | 5/5 | 0/5 |
| dflt | 4.32 [4.29, 4.55] | +0.0% | same | 4.40 | 0 | 512.0 [511.2, 514.4] | +0.0% | same | 16374 | 1.25 | 1 | 5/5 | 0/5 |
| dflt2 | 4.32 [4.30, 4.57] | +0.0% | same | 4.41 | 0 | 513.4 [511.9, 516.4] | +0.3% | same | 16222 | 1.23 | 1 | 5/5 | 0/5 |
| old | 7.36 [7.33, 10.97] | +70.4% | slower | 8.08 | 0 | 313.8 [311.7, 317.1] | -38.7% | slower | 3983 | 2.29 | 1 | 5/5 | 0/5 |

### qwen35-4b (Ollama; 5 kept rounds; A/A whole run 0.7%, decode 0.1%)

| variant | whole run s | vs dflt | verdict | mean s | trials | decode tok/s | vs dflt | verdict | prefill tok/s | first token s | texts | = dflt text | = native text |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native | 12.14 [12.12, 12.17] | -12.0% | faster | 12.15 | 0 | 98.3 [98.2, 98.4] | +12.7% | faster | 2458 | - | 1 | 5/5 | 5/5 |
| r29 | 14.88 [14.59, 14.97] | +7.8% | slower | 14.84 | 0 | 84.0 [83.7, 84.0] | -3.7% | slower | 1373 | - | 1 | 5/5 | 5/5 |
| dflt | 13.80 [13.63, 13.95] | +0.0% | same | 13.80 | 0 | 87.2 [86.8, 87.3] | +0.0% | same | 1536 | - | 1 | 5/5 | 5/5 |
| dflt2 | 13.71 [13.70, 13.93] | -0.7% | same | 13.78 | 0 | 87.1 [87.1, 87.3] | -0.1% | same | 1536 | - | 1 | 5/5 | 5/5 |
| old | 23.98 [23.70, 62.33] | +73.8% | slower | 31.58 | 1 | 75.5 [75.3, 75.7] | -13.4% | slower | 677 | - | 1 | 5/5 | 5/5 |


Texts: every simulated variant's text equals the A/A's on every row. On granite and qwen3.5 it equals native's too; on smollm2:135m native
itself gave 5 different texts over 5 runs and the simulated variants one (r29's included). `old` on granite (Ollama 0.21's fusion off, as the
earlier folds ran it) gives another text, as it did in round 29.

Torch rows on 1b0a0ecf (the same variants, `r30-fold/ab.sh`, rerun after the fix):

### mini-B (mini-Ergo, torch; A/A whole run 39.6%, decode 43.1%)

| variant | whole run s | vs dflt | verdict | mean s | trials | decode tok/s | vs dflt | verdict | prefill s | rc | shas | verify: worst abs / largest logit vs native | ids = native |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native | 5.91 [5.54, 5.95] | -14.1% | same | 5.85 | 0 | 27.7 [27.2, 28.2] | +76.7% | same | 0.595 | 0 | 1 | - | - |
| r29 | 7.92 [7.81, 8.04] | +15.0% | same | 7.91 | 0 | 12.4 [12.2, 12.7] | -20.9% | same | 0.936 | 0 | 5 | - | - |
| dflt | 6.88 [6.85, 7.44] | +0.0% | same | 7.07 | 0 | 15.7 [15.6, 15.8] | +0.0% | same | 0.640 | 0 | 4 | - | - |
| dflt2 | 9.61 [9.56, 10.06] | +39.6% | same | 9.76 | 0 | 8.9 [8.0, 9.0] | -43.1% | same | 1.790 | 0 | 4 | - | - |
| old | 9.60 [9.55, 11.59] | +39.4% | same | 9.99 | 0 | 8.9 [7.0, 9.0] | -43.1% | same | 1.599 | 0 | 5 | - | - |

### mini-h2048 (mini-Ergo, torch; A/A whole run 0.9%, decode 1.5%)

| variant | whole run s | vs dflt | verdict | mean s | trials | decode tok/s | vs dflt | verdict | prefill s | rc | shas | verify: worst abs / largest logit vs native | ids = native |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native | 5.46 [5.01, 5.47] | -4.9% | faster | 5.37 | 0 | 50.5 [50.4, 52.8] | +95.3% | faster | 0.522 | 0 | 1 | - | - |
| r29 | 6.03 [5.61, 6.21] | +5.0% | slower | 5.99 | 0 | 25.7 [25.6, 26.7] | -0.6% | same | 0.899 | 0 | 3 | - | - |
| dflt | 5.74 [5.28, 6.21] | +0.0% | same | 5.80 | 0 | 25.9 [14.7, 26.2] | +0.0% | same | 0.610 | 0 | 5 | - | - |
| dflt2 | 5.69 [5.66, 6.23] | -0.9% | same | 5.86 | 0 | 26.3 [14.8, 26.9] | +1.5% | same | 0.587 | 0 | 3 | - | - |
| old | 6.69 [6.31, 6.73] | +16.6% | slower | 6.61 | 0 | 20.4 [18.1, 20.5] | -21.2% | slower | 1.406 | 0 | 4 | - | - |

### resnet50-plain (decide.py without the leaf hooks (plain loop), median call of 5 after a first call; A/A process 0.0%, call 0.6%)

| variant | process s | vs dflt | verdict | median call ms | vs dflt | verdict | first call ms | out hashes | rc | verify: worst abs / largest vs native |
|---|---|---|---|---|---|---|---|---|---|---|
| dflt | 2.55 [2.52, 2.57] | +0.0% | same | 11.5 [11.2, 11.7] | +0.0% | same | 396.3 | 1 | 0 | - |
| dflt2 | 2.55 [2.52, 2.57] | +0.0% | same | 11.6 [11.2, 11.7] | +0.6% | same | 397.3 | 1 | 0 | - |
| native | 2.48 [2.46, 2.50] | -2.4% | faster | 5.0 [4.8, 5.1] | -56.5% | faster | 278.5 | 1 | 0 | - |
| old | 6.20 [6.19, 6.23] | +143.4% | slower | 632.8 [627.3, 637.5] | +5405.6% | slower | 892.7 | 1 | 0 | - |
| r29 | 2.59 [2.58, 2.60] | +1.7% | same | 13.8 [13.5, 13.9] | +20.4% | slower | 418.2 | 1 | 0 | - |

(These torch rows were run with `r30-fold/ab.sh` alone, without `verify.sh`: their verify columns are empty. The fix does not change any output:
the 140-file proof on 1b0a0ecf, and the same out hashes in every resnet50 run. The verify values of these rows on a7d9d2c8 follow below.)

**mini-B's dflt2 is not noise: route3 kept the default policy for the whole series.** See section 4.3, the third item.

The same torch rows on a7d9d2c8, before the fix (LOADALL then offered torch's 476 SASS-only fatbins):

### mini-B (mini-Ergo, torch; A/A whole run 0.2%, decode 1.8%)

| variant | whole run s | vs dflt | verdict | mean s | trials | decode tok/s | vs dflt | verdict | prefill s | rc | shas | verify: worst abs / largest logit vs native | ids = native |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native | 5.94 [5.55, 5.97] | -17.3% | faster | 5.87 | 0 | 27.9 [27.4, 28.0] | +76.9% | faster | 0.602 | 0 | 1 | 0.000e+00 | yes |
| r29 | 7.35 [7.28, 7.58] | +2.4% | slower | 7.38 | 0 | 14.5 [14.5, 14.9] | -7.8% | slower | 0.942 | 0 | 2 | 1.403e-03 | yes |
| dflt | 7.18 [6.70, 7.66] | +0.0% | same | 7.25 | 0 | 15.8 [15.4, 16.1] | +0.0% | same | 0.635 | 0 | 5 | 1.462e-03 | yes |
| dflt2 | 7.20 [7.17, 7.35] | +0.2% | same | 7.22 | 0 | 15.5 [15.4, 15.9] | -1.8% | same | 0.629 | 0 | 2 | 1.345e-03 | yes |
| old | 9.63 [9.27, 11.56] | +34.1% | slower | 9.88 | 0 | 8.8 [7.1, 8.8] | -44.3% | slower | 1.595 | 0 | 5 | 1.403e-03 | yes |

### mini-h2048 (mini-Ergo, torch; A/A whole run 0.1%, decode 1.1%)

| variant | whole run s | vs dflt | verdict | mean s | trials | decode tok/s | vs dflt | verdict | prefill s | rc | shas | verify: worst abs / largest logit vs native | ids = native |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native | 5.47 [5.43, 5.48] | -9.1% | faster | 5.46 | 0 | 51.3 [51.0, 52.6] | +97.4% | faster | 0.520 | 0 | 1 | 0.000e+00 | yes |
| r29 | 5.64 [5.61, 6.21] | -6.3% | faster | 5.84 | 0 | 25.6 [25.4, 26.2] | -1.5% | same | 0.908 | 0 | 3 | 1.136e-02 | yes |
| dflt | 6.02 [5.99, 6.48] | +0.0% | same | 6.16 | 0 | 26.0 [14.8, 26.6] | +0.0% | same | 0.587 | 0 | 3 | 1.263e-02 | yes |
| dflt2 | 6.02 [5.98, 6.55] | +0.1% | same | 6.18 | 0 | 25.7 [15.0, 26.6] | -1.1% | same | 0.598 | 0 | 3 | 1.231e-02 | yes |
| old | 6.71 [6.17, 6.78] | +11.5% | slower | 6.62 | 0 | 20.2 [18.4, 20.7] | -22.2% | slower | 1.407 | 0 | 3 | 1.010e-02 | yes |

### resnet50-plain (decide.py without the leaf hooks (plain loop), median call of 5 after a first call; A/A process 0.0%, call 0.8%)

| variant | process s | vs dflt | verdict | median call ms | vs dflt | verdict | first call ms | out hashes | rc | verify: worst abs / largest vs native |
|---|---|---|---|---|---|---|---|---|---|---|
| native | 2.48 [2.48, 2.50] | -13.0% | faster | 4.8 [4.8, 5.1] | -58.0% | faster | 280.6 | 1 | 0 | 0.000e+00 |
| r29 | 2.59 [2.58, 2.62] | -9.0% | faster | 13.6 [13.4, 14.0] | +17.9% | slower | 419.9 | 1 | 0 | 2.232e-05 |
| dflt | 2.85 [2.81, 2.93] | +0.0% | same | 11.5 [11.2, 11.6] | +0.0% | same | 393.1 | 1 | 0 | 2.232e-05 |
| dflt2 | 2.85 [2.85, 2.89] | -0.0% | same | 11.6 [11.2, 11.7] | +0.8% | same | 393.0 | 1 | 0 | 2.232e-05 |
| old | 6.22 [6.13, 6.28] | +118.2% | slower | 630.0 [625.1, 646.7] | +5375.1% | slower | 889.5 | 1 | 0 | 1.878e-04 |


### 4.2 Run totals, A10G (all 10 runs of each series, the router's first runs included)

| row | variant | runs | total s | vs dflt |
|---|---|---|---|---|
| granite | dflt | 10 | 65.4 | +0.0% |
| granite | dflt2 | 10 | 65.6 | +0.3% |
| granite | old | 10 | 141.7 | +116.8% |
| granite | r29 | 10 | 67.2 | +2.8% |
| mini-B | dflt | 10 | 75.2 | +0.0% |
| mini-B | dflt2 | 10 | 77.2 | +2.6% |
| mini-B | old | 10 | 98.3 | +30.7% |
| mini-B | r29 | 10 | 77.1 | +2.5% |
| mini-h2048 | dflt | 10 | 61.3 | +0.0% |
| mini-h2048 | dflt2 | 10 | 61.2 | -0.1% |
| mini-h2048 | old | 10 | 66.1 | +8.0% |
| mini-h2048 | r29 | 10 | 59.8 | -2.4% |
| qwen35-4b | dflt | 10 | 142.3 | +0.0% |
| qwen35-4b | dflt2 | 10 | 152.3 | +7.0% |
| qwen35-4b | old | 10 | 279.8 | +96.6% |
| qwen35-4b | r29 | 10 | 155.7 | +9.4% |
| resnet50-plain | dflt | 10 | 28.6 | +0.0% |
| resnet50-plain | dflt2 | 10 | 29.8 | +4.3% |
| resnet50-plain | old | 10 | 62.1 | +117.1% |
| resnet50-plain | r29 | 10 | 26.0 | -9.0% |
| smollm2-135m | dflt | 10 | 46.7 | +0.0% |
| smollm2-135m | dflt2 | 10 | 47.0 | +0.7% |
| smollm2-135m | old | 10 | 83.3 | +78.6% |
| smollm2-135m | r29 | 10 | 47.9 | +2.6% |

Torch rows on 1b0a0ecf:

| row | variant | runs | total s | vs dflt |
|---|---|---|---|---|
| mini-B | dflt | 10 | 72.5 | +0.0% |
| mini-B | dflt2 | 10 | 97.3 | +34.2% |
| mini-B | native | 10 | 58.5 | -19.3% |
| mini-B | old | 10 | 98.9 | +36.4% |
| mini-B | r29 | 10 | 80.6 | +11.1% |
| mini-h2048 | dflt | 10 | 57.5 | +0.0% |
| mini-h2048 | dflt2 | 10 | 57.8 | +0.5% |
| mini-h2048 | native | 10 | 54.1 | -5.9% |
| mini-h2048 | old | 10 | 67.0 | +16.5% |
| mini-h2048 | r29 | 10 | 60.2 | +4.8% |
| resnet50-plain | dflt | 10 | 25.5 | +0.0% |
| resnet50-plain | dflt2 | 10 | 25.6 | +0.3% |
| resnet50-plain | native | 10 | 24.8 | -2.7% |
| resnet50-plain | old | 10 | 61.9 | +142.9% |
| resnet50-plain | r29 | 10 | 25.9 | +1.7% |

(native's Ollama series has 9 records: its first warm run left none, and its next one was the 60 s cold model load, so native's totals are not
shown.)

### 4.3 Two costs found in the fold's first table, and what they were

**gemma4:e4b's 483-token request on the L4, +5 s (the router, not LOADALL; gone with route3).** On the L4 tree before parts E and G
(2e23c6cd), the long-prompt row's 483a prefill took 5.8-6.2 s under the new defaults against 0.8 s on the round 29 fold, in most runs. A first
bisect (each new default set to 0, 2 runs each) pointed at LOADALL; the second (LOADALL's workers 2 and 8, and qwen3.5:4b) did not hold that
up (a LOADALL=0 run took 6.17 s too). Over all 55 first runs the 483a time follows `host_gpu_route`'s `spent_s`: 5.2-5.6 s spent with 1-2 cpu
units explored in every slow run, 0.1-0.8 s in every fast one. It is the shipped router's cold-run exploration pricing a unit on the cpu, and
the unit it lands on is the 483-token prefill when the earlier requests are faster (LOADALL makes them faster). On the final head (route3 +
ASFIXED the default router) the same row on the same L4 shows `explored_units=0 spent_s=0` in all 10 dflt runs and 483a in 0.59-0.66 s (r29
0.77-0.80 s); on the A10G the same. Data: `fold-r30-data/l4/long`, `l4-bisect/bisect*`, `l4-final/head-a7d9d2c8/long`.

**ResNet-50's process +0.24 s (LOADALL on torch's SASS-only fatbins; fixed).** On the L4, resnet50-plain's process took 2.65 s against
r29's 2.52 s while the model call was 15% faster. A bisect of every default (1 warm + 4 kept, rotated; `l4-bisect/rbisect/runs.txt`):
dflt 2.71 s, dflt2 2.77, r29 2.52, LOADALL=0 2.47, LOAD=0 2.49, FIRSTFWD=0 2.82, LAUNCH=0 2.77, LIBQ=0 2.74, LIBSPAN=0 2.75 (the call's
11.5 ms against 13.3 is LIBQ's: LIBQ=0 gives 13.5). `host_gpu_loadall: offered=476` with `host_gpu_load: not_ptx=476 prepared=0
worker_s=2.40`: the cost was real (outside the A/A) and was the workers' time on fatbins with no PTX. After the fix (1b0a0ecf, same L4, same
method; `l4-final/fix-1b0a0ecf/resnet/runs.txt`):

| variant | process s | median call ms | first call ms |
|---|---:|---:|---:|
| dflt (1b0a0ecf) | 2.47 [2.43, 2.50] | 11.8 | 374 |
| dflt2 | 2.45 [2.45, 2.48] | 11.9 | 375 |
| r29 | 2.50 [2.49, 2.50] | 13.8 | 398 |
| LOADALL=0 | 2.45 [2.43, 2.46] | 11.8 | 377 |
| a7d9d2c8 (before the fix) | 2.72 [2.66, 2.76] | 11.7 | 371 |

`host_gpu_loadall: on=1 record=0 offered=0 waiting=0 threads=0 no_ptx=476` (no worker starts). The same output hash everywhere.

**mini-B on the A10G: one route3 series never priced the card (the new default router; fixed in 5350d2f2).** In the torch rows on 1b0a0ecf, dflt2 on mini-B
took 9.6 s for all 10 runs against dflt's 6.9 s (`a10g-fix/ab/mini-B.jsonl`, `host_gpu_route`, `host_gpu_route3_record`):
- its cold run (run 0) went with the shipped router's exploration, which scored the card 3.693 against the default policy's 1.000 and the
  cpu's 1.094 from 54 card launches; the run stayed on the default policy (`cold_inc=default`);
- route3 with ASFIXED's `_FIRST` (first_cheapest) priced the cheapest unpriced choice next, the cpu: 8.18 s, a loss;
- from then on it kept the default policy (steady 5.06 s, whole run 9.6 s) and never priced the card in a steady run (`card:steady=0.000(0)`).
dflt, the same build minutes apart, had `cold_inc=card` and ran 6.85-6.88 s from its second run on. On a7d9d2c8's table, mini-B's dflt2 also
started on the default policy but priced the card in its second run and kept it; mini-h2048's dflt and dflt2 went back to the default policy
twice each before settling on the card. So route3 + ASFIXED locked one mini-B series of the four this fold ran: part G's "removes the cold run
that never prices the card" does not hold when the cold run's exploration overprices the card. Main's decision: fix it in this fold, and if that
is not green within about 4 hours, take ROUTE3 out of the defaults instead. It was fixed (section 1, 5350d2f2): the 3.693 came from 54 card
units, under the 500 the router now needs, so it is saved as "not priced" and the card gets a trial.

The router check on 5350d2f2 (A10G; dflt only; each series from an empty route directory; `a10g-routerfix/rt-miniB`, `rt3`, made by
`scripts/r30-fold/rtcheck.py`; runs in order, the policy route2 ran when the program prints it, `?` for Ollama, whose runner log is not
kept; "late" = median of runs 4-9; locked = late more than 5% over the best series):

| row | series | late medians, s | locked | runs 0-3 |
|---|---:|---|---|---|
| mini-B | 6 x 10 runs | 6.82-6.89 | none | every run on the card, run 0 8.9-10.0 s |
| mini-h2048 | 3 x 10 | 5.75-5.78 | none | default, card, card, default; then mostly card (two series ran the default policy at runs 5-6, 6.1 s) |
| granite3.1-moe:1b | 3 x 10 | 6.18-6.21 | none | 8.2, 7.3, then 6.2 |
| qwen3.5:4b | 3 x 10 | 13.71-13.93 | none | 17.0-18.9, 15.2-15.5, then 13.7 |

Main's bar: no series locked off its best policy after run 4, and Ollama medians within the A/A of the numbers in section 4.1. Both
hold: granite 6.18-6.21 s against 6.21 (A/A 0.4%), qwen3.5:4b 13.71-13.93 against 13.80 (A/A 0.7%; one series sits at 13.93, +0.9%, from
alternate runs at 13.9 against 13.7, not a policy change).

In all 6 fresh mini-B series the cold run went to the card, so the lock's path was not hit live. A replay shows the fix on that path
(`a10g-routerfix/replay2`): the locked series' record from 1b0a0ecf, loaded by the 5350d2f2 build, 3 runs each, alternating:

| record | policy, each run | whole run, s |
|---|---|---|
| as saved by 1b0a0ecf (card cold score 3.693) | default, default, default | 9.58, 9.62, 9.66 |
| the card score as 5350d2f2 saves it (0) | card, card, card | 6.85, 6.94, 6.92 |

(The first replay, `replay`, did not load the record: the route file's name comes from the build, so 5350d2f2 looked for another file and
both variants started cold; `replay2` puts the record under the new name.) The replay changes the saved number by hand; the save path
itself is covered by the unit test.

### 4.4 Long prompts (Ollama gemma4:e4b, part B's "first" step)

`scripts/r30-fold/long.sh`: a fresh server per run, no route record (`VGPU_HOST_GPU_ROUTE_DIR=off`), requests of 66, 66, 483 and 1899 prompt
tokens with 32 new each, 2 warm + 3 kept, rotated. Tree a7d9d2c8 (the fix does not touch Ollama).

A10G:

| variant | runs | load s | first req 66 wall s | first req prefill tok/s | first req decode tok/s | 483 prefill tok/s | 1899 prefill tok/s | warm prefill tok/s | warm decode ms/token | texts (first / warm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| native | 3 | 4.943 [4.934, 4.958] | 0.663 [0.662, 0.664] | 208.3 [208.0, 208.3] | 91.9 [91.8, 92.2] | 5742.5 [5738.7, 5747.6] | 7493.3 [7492.4, 7506.1] | - | - | 1 / 0 |
| r29 | 3 | 9.091 [9.090, 9.116] | 4.703 [4.692, 4.721] | 19.8 [19.7, 19.8] | 22.6 [22.5, 22.8] | 312.3 [265.4, 320.1] | 1164.6 [1163.7, 1213.6] | - | - | 1 / 0; first = native yes, warm = native no |
| dflt | 3 | 8.679 [8.671, 8.680] | 2.245 [2.235, 2.532] | 43.0 [41.0, 43.3] | 43.7 [34.0, 43.8] | 672.1 [657.0, 703.0] | 2569.8 [2560.0, 2628.2] | - | - | 1 / 0; first = native yes, warm = native no |
| dflt2 | 3 | 8.402 [8.159, 8.676] | 2.263 [2.259, 2.511] | 42.8 [41.3, 42.9] | 43.1 [34.2, 43.2] | 668.0 [665.8, 670.6] | 2594.4 [2504.6, 2622.2] | - | - | 1 / 0; first = native yes, warm = native no |
| old | 3 | 10.1 [10.1, 10.1] | 5.673 [5.669, 5.684] | 16.5 [16.4, 16.5] | 18.6 [18.5, 18.6] | 324.7 [227.7, 325.2] | 1123.5 [1095.2, 1130.1] | - | - | 1 / 0; first = native yes, warm = native no |

L4 (`l4-final/head-a7d9d2c8/long`):

| variant | runs | load s | first req 66 wall s | first req prefill tok/s | first req decode tok/s | 483 prefill tok/s | 1899 prefill tok/s | warm prefill tok/s | warm decode ms/token | texts (first / warm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| native | 3 | 4.553 [4.552, 4.561] | 0.631 [0.630, 0.635] | 233.6 [233.1, 235.1] | 91.4 [90.8, 91.5] | 5137.9 [5008.7, 5163.2] | 6493.4 [6473.2, 6514.4] | - | - | 1 / 0 |
| r29 | 3 | 7.689 [7.673, 7.942] | 3.254 [3.247, 3.275] | 25.3 [25.1, 25.3] | 47.3 [47.1, 47.3] | 579.7 [576.6, 597.1] | 1194.3 [1030.8, 1234.2] | - | - | 1 / 0; first = native yes, warm = native no |
| dflt | 3 | 7.565 [7.028, 7.591] | 2.089 [1.990, 2.170] | 45.9 [43.4, 49.5] | 47.8 [47.6, 47.9] | 776.5 [770.5, 783.9] | 2500.5 [2475.9, 2509.1] | - | - | 1 / 0; first = native yes, warm = native no |
| dflt2 | 3 | 7.328 [7.323, 7.336] | 2.106 [2.095, 2.208] | 45.4 [42.4, 45.7] | 47.8 [47.8, 47.9] | 773.6 [759.7, 779.4] | 2510.1 [2483.6, 2524.1] | - | - | 1 / 0; first = native yes, warm = native no |
| old | 3 | 8.443 [8.440, 8.692] | 3.849 [3.834, 3.853] | 20.9 [20.8, 20.9] | 43.8 [43.8, 44.4] | 553.7 [550.6, 554.4] | 1117.2 [1110.1, 1122.9] | - | - | 1 / 0; first = native yes, warm = native no |

(The first-request text equals native's for every variant. This step sends no warm requests (0 warm texts), so the table script's
"warm = native no" compares nothing.)

### 4.5 L4 cross-check (tree 2e23c6cd: before parts E and G; 3 kept rounds)

### granite (Ollama; 3 kept rounds; A/A whole run 0.3%, decode 0.1%)

| variant | whole run s | vs dflt | verdict | mean s | trials | decode tok/s | vs dflt | verdict | prefill tok/s | first token s | texts | = dflt text | = native text |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native | 4.29 [4.29, 4.29] | -19.6% | faster | 4.29 | 0 | 346.9 [346.8, 347.1] | +11.2% | faster | 16244 | 1.27 | 1 | 3/3 | 3/3 |
| r29 | 5.31 [5.28, 6.46] | -0.4% | same | 5.68 | 0 | 310.9 [308.6, 312.2] | -0.4% | same | 8021 | 1.69 | 1 | 3/3 | 3/3 |
| dflt | 5.33 [5.32, 6.47] | +0.0% | same | 5.71 | 0 | 312.1 [311.8, 314.3] | +0.0% | same | 8119 | 1.69 | 1 | 3/3 | 3/3 |
| dflt2 | 5.32 [5.27, 6.47] | -0.3% | same | 5.69 | 0 | 311.6 [311.2, 312.5] | -0.1% | same | 8193 | 1.68 | 1 | 3/3 | 3/3 |
| old | 7.70 [7.68, 26.00] | +44.3% | slower | 13.79 | 1 | 154.1 [153.6, 156.6] | -50.6% | slower | 3880 | 3.03 | 1 | 0/3 | 0/3 |

### smollm2-135m (Ollama; 3 kept rounds; A/A whole run 0.8%, decode 0.0%)

| variant | whole run s | vs dflt | verdict | mean s | trials | decode tok/s | vs dflt | verdict | prefill tok/s | first token s | texts | = dflt text | = native text |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native | 3.48 [3.48, 3.49] | -7.7% | faster | 3.48 | 0 | 513.5 [512.9, 516.6] | +14.0% | faster | 37883 | 1.02 | 3 | 0/3 | 3/3 |
| r29 | 3.85 [3.80, 4.24] | +2.0% | same | 3.96 | 0 | 448.5 [448.0, 449.6] | -0.4% | same | 14415 | 1.20 | 1 | 3/3 | 0/3 |
| dflt | 3.77 [3.75, 4.22] | +0.0% | same | 3.92 | 0 | 450.3 [448.0, 451.2] | +0.0% | same | 18903 | 1.20 | 1 | 3/3 | 0/3 |
| dflt2 | 3.74 [3.74, 4.18] | -0.8% | same | 3.89 | 0 | 450.5 [447.4, 453.3] | +0.0% | same | 18986 | 1.20 | 1 | 3/3 | 0/3 |
| old | 6.27 [6.26, 9.97] | +66.1% | slower | 7.50 | 1 | 292.8 [285.4, 292.8] | -35.0% | slower | 3757 | 1.80 | 1 | 3/3 | 0/3 |

### qwen35-4b (Ollama; 3 kept rounds; A/A whole run 0.8%, decode 0.0%)

| variant | whole run s | vs dflt | verdict | mean s | trials | decode tok/s | vs dflt | verdict | prefill tok/s | first token s | texts | = dflt text | = native text |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native | 12.77 [12.75, 12.78] | -13.7% | faster | 12.77 | 0 | 72.7 [72.6, 72.8] | +11.4% | faster | 2490 | - | 1 | 3/3 | 3/3 |
| r29 | 14.78 [14.68, 15.04] | -0.1% | same | 14.83 | 0 | 64.8 [64.7, 64.8] | -0.7% | same | 1436 | - | 1 | 3/3 | 3/3 |
| dflt | 14.80 [14.77, 15.03] | +0.0% | same | 14.87 | 0 | 65.2 [65.2, 65.2] | +0.0% | same | 1462 | - | 1 | 3/3 | 3/3 |
| dflt2 | 14.92 [14.72, 15.03] | +0.8% | same | 14.89 | 0 | 65.2 [65.1, 65.2] | -0.0% | same | 1457 | - | 1 | 3/3 | 3/3 |
| old | 22.04 [21.95, 55.13] | +48.9% | slower | 33.04 | 1 | 61.1 [61.0, 61.1] | -6.3% | slower | 809 | - | 1 | 3/3 | 3/3 |

### mini-B (mini-Ergo, torch; A/A whole run 4.6%, decode 11.7%)

| variant | whole run s | vs dflt | verdict | mean s | trials | decode tok/s | vs dflt | verdict | prefill s | rc | shas | verify: worst abs / largest logit vs native | ids = native |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native | 5.05 [5.05, 5.12] | -19.8% | faster | 5.07 | 0 | 29.4 [28.7, 29.9] | +81.1% | faster | 0.556 | 0 | 1 | 0.000e+00 | yes |
| r29 | 6.97 [6.91, 7.09] | +10.7% | slower | 6.99 | 0 | 13.0 [12.7, 13.1] | -20.1% | same | 0.892 | 0 | 3 | 1.489e-03 | yes |
| dflt | 6.30 [6.21, 6.67] | +0.0% | same | 6.40 | 0 | 16.3 [14.2, 16.3] | +0.0% | same | 0.593 | 0 | 3 | 1.402e-03 | yes |
| dflt2 | 6.59 [6.13, 6.90] | +4.6% | same | 6.54 | 0 | 14.4 [13.9, 16.2] | -11.7% | same | 0.589 | 0 | 3 | 1.402e-03 | yes |
| old | 8.57 [8.43, 9.17] | +36.0% | slower | 8.72 | 0 | 9.1 [9.0, 9.4] | -44.3% | slower | 1.430 | 0 | 3 | 1.402e-03 | yes |

### mini-h2048 (mini-Ergo, torch; A/A whole run 0.4%, decode 1.9%)

| variant | whole run s | vs dflt | verdict | mean s | trials | decode tok/s | vs dflt | verdict | prefill s | rc | shas | verify: worst abs / largest logit vs native | ids = native |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native | 4.50 [4.50, 4.50] | -9.0% | faster | 4.50 | 0 | 56.8 [56.8, 59.0] | +112.5% | faster | 0.493 | 0 | 1 | 0.000e+00 | yes |
| r29 | 5.08 [5.07, 5.22] | +2.8% | slower | 5.12 | 0 | 26.0 [25.7, 26.2] | -2.9% | same | 0.850 | 0 | 3 | 1.010e-02 | yes |
| dflt | 4.95 [4.93, 5.19] | +0.0% | same | 5.02 | 0 | 26.7 [26.6, 27.2] | +0.0% | same | 0.542 | 0 | 3 | 1.136e-02 | yes |
| dflt2 | 4.92 [4.92, 5.19] | -0.4% | same | 5.01 | 0 | 27.2 [26.6, 27.5] | +1.9% | same | 0.540 | 0 | 3 | 1.136e-02 | yes |
| old | 5.58 [5.40, 5.60] | +12.8% | slower | 5.52 | 0 | 22.1 [20.6, 22.3] | -17.3% | slower | 1.217 | 0 | 2 | 1.010e-02 | yes |

### resnet50-plain (decide.py without the leaf hooks (plain loop), median call of 5 after a first call; A/A process 0.2%, call 0.1%)

| variant | process s | vs dflt | verdict | median call ms | vs dflt | verdict | first call ms | out hashes | rc | verify: worst abs / largest vs native |
|---|---|---|---|---|---|---|---|---|---|---|
| native | 2.36 [2.35, 2.36] | -11.0% | faster | 5.1 [4.9, 5.4] | -55.7% | faster | 226.9 | 1 | 0 | 0.000e+00 |
| r29 | 2.52 [2.51, 2.52] | -4.8% | faster | 13.5 [13.3, 13.8] | +17.5% | slower | 394.8 | 1 | 0 | 3.040e-05 |
| dflt | 2.65 [2.62, 2.67] | +0.0% | same | 11.5 [11.4, 11.8] | +0.0% | same | 372.9 | 1 | 0 | 3.040e-05 |
| dflt2 | 2.65 [2.64, 2.67] | +0.2% | same | 11.5 [11.4, 11.7] | +0.1% | same | 370.8 | 1 | 0 | 3.040e-05 |
| old | 5.36 [5.35, 5.36] | +102.5% | slower | 509.6 [509.0, 515.9] | +4345.3% | slower | 742.4 | 1 | 0 | 1.882e-04 |

The router rows here are the shipped router's (part G was not in this tree); the long row of this tree is the one in section 4.3.

### 4.6 RTX PRO 6000: Ergo g1 and Qwen4 under the new defaults (`scripts/r30-fold/big.sh`)

Rig: g7e (us-east-2, i-0xxxxxxxxxxxxxxxx), one RTX PRO 6000 Blackwell Server Edition (sm_120, 97,887 MiB), 16 vCPU Xeon Platinum 8559C,
124 GiB RAM, driver 620.70.10. Trees under `~/r29`: `fold` = the round 29 fold build 988c074e (the rig's round 29 tree: d1030163 differs
from it only by the trsm-only 0092 fix and CI), `r30` = 8d2a8f28 (built here with `scripts/r29-ergo2/build.sh`, J=4). Simulated card
`nvidia/rtx-pro-6000-server`. Ergo g1 weights (layers 1-9, shards 3-11, revision 6c3135eb, 81.4 GiB; shards 6-9 match round 16's sha256) on the
instance-store NVMe through `scripts/r30-load/weights.sh`; Qwen4-35B-A3B-FP8 on the root EBS volume. Data: `docs/fold-r30-data/rtx-big/`.

What ran: big.sh's two parts with the same arguments, through a rig-local copy (`rtx-big/go.sh`) that adds one variant, `d0` (this build with
`VGPU_HOST_GPU_DEFAULTS=0`, its own route directory), interleaved with the others, and one mini-B row under ALL=1. Variants: `native`;
`r29` (round 29 fold, nothing set); `r30` (this fold, nothing set: route3 + ASFIXED); `d0`. Each simulated variant keeps one route directory,
empty at the start. Two watchdogs (`wd.sh`, `wd2.sh`, log `wd.log`) were added during the run to keep it inside the rig's time: a `d0` Ergo run
past 600 s and a `d0` Qwen4 run past 900 s were killed, `d0` was skipped in Qwen4 round 2, and Qwen4 stopped after round 2 of 4 (the rig powers
off at 07:12 UTC). There is no A/A variant in big.sh; the spread of each series is the noise measure here.

**Ergo g1** (`scripts/r30-load/ab.sh`, ctx 512, the program's check on, page cache dropped before every run, 4 alternating rounds; medians
(min-max) over the runs that finished):

| variant | runs | load s | whole s | first pass (warm) s | s/group 512 | peak RSS GiB | to card MiB | check worst err/bound | PASS | out hash |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| native | 4/4 | 35.3 (35.3-35.3) | 43.7 (43.7-43.8) | 1.00 (1.00-1.00) | 0.0092 (0.0092-0.0092) | 82.2 (82.2-82.2) | - | 0.666 (0.666-0.666) | 4/4 | 73ff04e1592c9105 |
| r29 | 4/4 | 46.9 (46.6-47.6) | 53.3 (52.5-74.1) | 0.35 (0.34-20.17) | 0.0942 (0.0597-0.0951) | 120.2 (119.8-120.5) | 27 (4-83385) | 0.500 (0.500-0.500) | 4/4 | 255ac20da95a7de1 5637a96fe59342cc b82fb4e0d31252ab |
| r30 | 4/4 | 46.6 (46.2-48.1) | 53.4 (52.1-74.0) | 0.34 (0.33-20.39) | 0.0947 (0.0614-0.0956) | 120.2 (120.1-120.7) | 27 (27-83387) | 0.500 (0.500-0.500) | 4/4 | a401cbf6bc29c135 b82fb4e0d31252ab |
| d0 | 1/4 | 46.7 | 52.6 | 0.33 | 0.0940 | 120.0 | 27 | 0.500 | 1/1 | b82fb4e0d31252ab |

- r30 against r29: whole run +0.2% (53.4 vs 53.3), load -0.6%: the same within the series' own spread (r29's three non-trial runs 52.5-53.6 s).
  Both have one slower run (74.0 / 74.1 s): run 1, where each router tried the card once (r30: route2 `plan=trial policy=card`, 83,387 MiB
  pushed and pulled back, group 0.061 s) and then went back to the simulator (r30 runs 2-3: `plan=choice policy=default`, nothing on the card).
- What the new default turned on: ERGO2 is on in every r30 run (`host_gpu_ergo2: on=1 asked=18`) but declined all 18 (`declined_off=18`);
  ERGOCARD stayed off (`host_gpu_ergocard: on=0 engaged=0`); route3's card policy held only in the trial run and ended at unit 2 after 4 s. So
  on this program route3 chose the simulator, and the ERGO2/ERGOCARD rule did not move any work to the card.
- Outputs: every run PASSes the program's check (worst err/bound 0.500 for all simulated runs, routing the same 9/9). The out hash is
  b82fb4e0d31252ab for every non-trial simulated run of r29, r30 and d0; the trial runs and one r29 run (4 MiB to the card) give other hashes,
  still within the check.
- `d0` (DEFAULTS=0): run 0 52.6 s, the same as the others. Runs 1-3 did not finish loading in 600 s (peak RSS 126 GB of 124 GiB, no LOAD line)
  and were killed. Not traced; it is the control, not the shipped setting.

**Qwen4-35B-A3B-FP8** (q28.py, big.sh's default prompt, 44 tokens; 8 new tokens, 1 warm; cap 2400 s), every run, in run order:

| run | variant | rc | whole s | load s | warm s | decode tok/s | router (route2) | to card / back MiB | ids sha | text |
|---|---|---|---:|---:|---:|---:|---|---|---|---|
| 0 | native | 0 | 242.8 | 217.7 | 14.6 | 2.064 | - | - | d17e42d4a3016c7a | "It seems like you're referencing a specific" |
| 0 | r29 | 0 | 662.9 | 89.6 | 390.5 | 0.080 | (shipped router) | 4,488 / 684 | 0dad84b122863318 | 'The history of the lighthouse on the' |
| 0 | r30 | 0 | 669.7 | 81.2 | 403.3 | 0.079 | cold, policy=cpu | 58,035 / 57,915 | 0dad84b122863318 | 'The history of the lighthouse on the' |
| 0 | d0 | 0 | 650.0 | 80.9 | 387.7 | 0.080 | - | 5,344 / 596 | 220699ee47cee2a1 | 'The sentence you provided is already clear and' |
| 1 | native | 0 | 77.2 | 63.0 | 7.3 | 2.096 | - | - | d17e42d4a3016c7a | (as run 0) |
| 1 | d0 | killed | 1236.9 | - | - | - | - | - | - | (no warm token in 1,236 s) |
| 1 | r30 | 0 | 824.3 | 260.2 | 384.1 | 0.084 | trial, policy=card | 81,976 / 797,998 | 34943ff9f80ff30b | 'That is a fascinating opening line! It' |
| 1 | r29 | timeout | 2400.5 | - | - | - | (trial) | - | - | (no token in 2,400 s) |
| 2 | r30 | 0 | 641.3 | 81.2 | 381.8 | 0.083 | steady, policy=cpu | 0 / 0 | 34943ff9f80ff30b | 'That is a fascinating opening line! It' |
| 2 | d0 | skipped | - | - | - | - | - | - | - | - |
| 2 | native | 0 | 80.0 | 62.9 | 8.1 | 2.084 | - | - | d17e42d4a3016c7a | (as run 0) |
| 2 | r29 | 0 | 959.5 | 81.1 | 695.2 | 0.084 | (shipped router) | 57,439 / 2,981,352 | 34943ff9f80ff30b | 'That is a fascinating opening line! It' |

- r30 against r29, run for run: run 0 +1.0% (669.7 vs 662.9 s, both all in the simulator), run 1 824 s against r29's 2,400 s timeout (both
  routers' card trial; r29's produced no token), run 2 641 s against 959 s (r30 settled on the simulator, `policy=cpu`, nothing sent; r29 ran
  102,563 launches on the card and pulled 2.98 TB back). Decode 0.079-0.084 tok/s in both. No regression; from the second run on r30 is faster.
- r30's cold run logged `cuModuleLoadData failed (999) (the image with the simulator's addresses) for the card's sm_120 cubin` (1 launch failed on
  the card, `refused_image=424`; run 1: 2 failed, `refused_image=42`); the run went on in the simulator. The message is in no r29 log (r29's run 2
  sent 102,563 launches to the card without it). Not traced.
- Text: r30 gives the same ids as r29 whenever both finished in the same run (run 0: 0dad84b1; run 2: 34943ff9). No simulated run gives
  native's text, in either fold (and d0 a third text): this prompt's greedy text is not native's on the simulator in round 29 either, so it is
  not a round 30 change. (The 44-token prompt is big.sh's default; the round 29 big2 run used part A's 89-token prompt, where turbo with ALL gave
  native's text: those numbers are not comparable with these.)
- d0: one finished run (650.0 s), the same as r29/r30's run 0; its second run made no warm token in 1,237 s (as in Ergo, the DEFAULTS=0 control
  is the one that stalls after its first run; not traced).

**mini-B under ALL=1** (ab26.py on this build, simulated `nvidia/a10g`, vCPUs 0-7, one run each, cap 1500 s; `miniB-all.jsonl`). Asked because
round 29's three-card rows found mini-B ~170x slower under ALL on sm_120:

| variant | whole s | prefill s | decode tok/s | sha |
|---|---:|---:|---:|---|
| native | 14.44 | 3.091 | 44.59 | 213c0ffea170c168 |
| r30 (nothing set) | 10.00 | 1.479 | 10.29 | a64780d4c2a9c8c7 |
| r30 + ALL=1 | 954.98 | 45.184 | 0.035 | 9da286a044c87791 |

Round 30 does not change it. Under ALL the same 6,171 launches are refused (`refused_never=6171`, class `never`, `insn=ENDCOLLECTIVE`: at::native
sbtopk `gatherTopK` (two forms) and cub `DeviceSelectSweepKernel`), ERGOCARD engaged and refused the same 6,171, `host_gpu_side: changes=12342
moved_mib=4038494.7`: 4.04 TB came back from the card for 1.17 GB sent. Without ALL the router keeps mini-B in the simulator (1 launch on the
card) and the run is 10.0 s. (One run each; the native row's 14.4 s includes its first CUDA start on this rig.)

Verdict for the RTX PRO 6000 check: **pass**. No regression past the series' spread against round 29 on Ergo g1 (+0.2%) or Qwen4 (+1.0% on the
one like-for-like run, faster on the next two); Ergo's check passes in every run; Qwen4's text is r29's in every run both finished. Left open:
the sm_120 `cuModuleLoadData` 999 on r30's cold Qwen4 run, the DEFAULTS=0 stalls after the first run, and ALL=1 on mini-B (unchanged from
round 29).

## 5. Not in yet

- Nothing of round 30's parts is left out. Parts C (autograph) and D (atomics) built nothing (their documents say why).

## 6. Not tested

- **Big cards under the new router default: now run** (section 4.6, RTX PRO 6000): Ergo g1 and Qwen4 pass, no regression against round 29.
  Not covered there: Qwen4 rounds 3-4 (stopped for time: 3 runs per variant), an A/A variant, ERGO2/ERGOCARD doing work on the card (route3
  chose the simulator on both models, so the rule never moved work), and the DEFAULTS=0 control past its first run (it stalled on both models).
- WLOAD with ALL and its new thread default (min(16, CPUs)) on a real weight load: only the stand-in (step 104b) and the unit tests ran here;
  part E's Ergo numbers were with 8 and 16 threads set by hand on 16 vCPUs.
- The route3 cold-score rule live on its own path: no fresh series on 5350d2f2 had a cold run that left the card under 500 units (the
  replay and the unit test cover it). The L4 did not run 5350d2f2.
- More than 10 runs per series; other cards than the A10G and L4; gpt-oss:20b, llama3.1:8b and Qwen4 in the timing table; Ollama with a route
  record (every Ollama row here starts each series from an empty route directory, the long row from none).
- LOADALL's thread count on more than 8 CPUs (the 483a bisect varied it on 8 vCPUs only and found it changed nothing there).
