# Round 33 part A: VGPU_HOST_GPU_WMAPSCAN as a default, and the compile-cache size

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r33-wmapdef` off origin/main 1683816d. Rig: g7e.4xlarge eu-central-1 (i-0xxxxxxxxxxxxxxxx), RTX PRO 6000 Blackwell Server Edition (sm_120),
16 vCPU, 124 GiB, driver 620.70.10, CUDA 13.0 toolkit, torch 2.14.1+cu130, Ollama 0.40.21 (`OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`) and
0.21.0 (granite). Simulated card: `nvidia/rtx-pro-6000-server` on every row. Builds (scripts/r29-ergo2/build.sh, Release, LTO off): `base` =
origin/main 1683816d (WMAPSCAN off when not set), `fin` = this branch (on when not set). Scripts: `scripts/r33-wmapdef/` (`setup.sh`, `cache.sh`,
`run.sh`, `table.py`, `diag.py` + `diagrun.sh`). Data: `docs/wmapdef-r33-data/`.

**Answers.** (1) WMAPSCAN is now a 0090 default (no row more than 1% worse than base; same texts as base). (2) A larger `CUDA_CACHE_MAXSIZE`
does not remove the second-run finalization: no cache default, no patch 0121. Section 3 has the trace of the second-run cost; it is the driver,
not our image bytes.

## 1. The change (no patch file)

Patch 0120 already reads `VGPU_HOST_GPU_WMAPSCAN` through `r28_env`, so making it a default is one entry in `kR28DefaultOn`
(`turbo/files/include/vgpu/host_gpu_r28_defaults.hpp`). `VGPU_HOST_GPU_WMAPSCAN=0` or `VGPU_HOST_GPU_DEFAULTS=0` gives round 17's read back. The
duplicated ROUTE3 / ROUTE3_ASFIXED line of that list was removed (a membership list: no change). Unit cases: `round33_wmapscan_default` in
`test_turbo_defaults_r28.cpp` (on when not set, `WMAPSCAN_STATS` is not a default, "0" wins, DEFAULTS=0 / "off" turn it off, a set "1" still wins)
and `switch_is_on_unless_turned_off` in `test_turbo_wmapscan_r32.cpp` (replaces `switch_is_off_unless_set`). The header comments say the new
default. Patch number 0121 is not used.

## 2. Item 1: the rows prefill2-r32 lacks

Medians of 5 kept runs after 2 warm [min, max], order rotated and reversed per round (scripts/r30-ollbig/decide.sh, scripts/r30-fold/ab.sh).
Every simulator row of the Ollama tables has `VGPU_HOST_GPU_WMAPSCAN_STATS=1` (both arms, so the timing wrapper is the same on both).
Variants: `base` (base build, its defaults), `dflt` and `dflt2` (fin, its defaults; the A/A pair), `d0` (fin, `VGPU_HOST_GPU_DEFAULTS=0`, the
control), all with `ROUTE_DIR=off` as prefill2-r32; `baselat` / `dlat`: base / fin with a route directory of the model's own (LOAD's record and the
router's table, filled by one untimed run). "vs" is against `base` (`baselat` for `dlat`). Full tables with ranges, read_wmap counts and
per-variant text counts: `docs/wmapdef-r33-data/oll/table.md`, `oll-llat/table.md`, `mini/table.md`.

### Ollama, first run (fresh server; requests 66a, 66b, 483a, 1899a with 32 new tokens; prefill tok/s)

| model | variant | 66a | 66b | 483a | 1899a | whole s | read_wmap s |
|---|---|---:|---:|---:|---:|---:|---:|
| gemma4:e4b | base | 49.3 | 689.0 | 1386 | 4584 | 9.51 | 0.565 |
| | **dflt** | 51.0 (+3.6%) | **1033 (+50%)** | 1520 (+9.6%) | **5941 (+30%)** | 9.42 (-1.0%) | 0.270 |
| | dflt2 | 50.8 | 1030 | 1481 | 5948 | 9.41 | 0.271 |
| | d0 | 26.7 | 492 | 1114 | 2464 | 13.0 | 0.657 |
| | baselat / dlat | 73.2 / 73.6 | 2040 / 2039 | 1760 / 1751 | 9051 / 9099 | 7.35 / 7.30 | 0.001 / 0.005 |
| gpt-oss:20b | base | 108.8 | 612.5 | 3015 | 4474 | 11.6 | 0.434 |
| | **dflt** | 116.5 (+7.1%) | **1011 (+65%)** | **4018 (+33%)** | **6266 (+40%)** | 11.4 (-2.3%) | 0.125 |
| | dflt2 | 116.1 | 1013 | 4131 | 6242 | 11.5 | 0.124 |
| | d0 | 32.1 | 86.7 | 18.5 | 213.7 | 47.5 | 0.447 |
| | baselat / dlat | 164.2 / 163.9 | 1974 / 1984 | 4640 / 4638 | 8144 / 8114 | 7.14 / 7.17 | 0.003 / 0.005 |
| llama3.1:8b | baselat / dlat (9 rounds, 7 kept) | 170.5 / 170.8 | 563.7 / 574.2 | 1576 / 1562 (-0.9%) | 8765 / 8763 | 5.17 / 5.15 | - |
| qwen3.5:4b | baselat / dlat | 109.5 / 109.4 | 703.3 / 696.5 (-1.0%) | 1131 / 1123 (-0.6%) | 6110 / 6060 (-0.8%) | 5.81 / 5.78 | - |

Native for reference (first run): gemma 208 / 4229 / 13490 / 18650, gpt-oss 119 / 3117 / 14125 / 17999, llama 516 / 5900 / 12696 / 14056, qwen
344 / 2134 / 9117 / 12975 tok/s. The first-run `ROUTE_DIR=off` rows of qwen and llama are prefill2-r32's (not rerun).

The llama route-directory pair was first run with 7 rounds (5 kept) in the main pass: 483a was 1530 [1487, 1539] against 1576 [1474, 1582]
(-3.0%, overlapping ranges). The pair was rerun alone with 9 rounds (7 kept, the row above): -0.9%. With a route directory, read_wmap runs only
11-21 times a run (5 ms at most), so the switch cannot move a request by 3%; the first pass is counted as noise.

### Ollama, warm (thin_oll.py: 10 warm prefills, then a 256-token decode)

| model | base prefill tok/s | dflt (vs base) | dflt2 | d0 | baselat / dlat (vs) | base decode ms/tok | dflt | baselat / dlat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gemma4:e4b | 3070 | **3808 (+24.0%)** | 3814 | 115 | 5142 / 5130 (-0.2%) | 14.4 [11.4, 14.6] | 11.2 [10.9, 14.3] | 5.18 / 5.19 (+0.2%) |
| gpt-oss:20b | 2974 | **4381 (+47.3%)** | 4392 | 113 | 5902 / 5875 (-0.4%) | 5.17 | 4.81 (-7.0%) | 4.69 / 4.72 (+0.6%) |
| llama3.1:8b | 3142 | **3601 (+14.6%)** | 3562 | 3203 | 3994 / 3985 (-0.2%) | 5.87 | 5.81 (-1.0%) | 4.91 / 4.92 (+0.3%) |
| qwen3.5:4b | 2400 | 2508 (+4.5%) | 2528 | 1118 | 2729 / 2730 (+0.0%) | 10.9 | 10.9 (-0.6%) | 5.88 / 5.85 (-0.5%) |

Whole warm runs: dflt -5.1% (gemma), -2.1% (gpt-oss), -1.0% (llama), +0.7% (qwen; dflt2 -2.8%, the A/A spread); route-directory rows within ±0.2%.

### Mini rows and granite (scripts/r30-fold/ab.sh, vCPUs 0-7; `r29` there is the base build)

| row | base whole s | dflt whole s | vs base | dflt2 (A/A) | old (DEFAULTS=0) | base decode tok/s | dflt decode tok/s | verify (worst abs / largest logit) | ids = native |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| granite3.1-moe:1b | 3.70 [3.69, 3.71] | 3.71 [3.69, 3.72] | +0.3% | 3.73 | 6.91 | 549.5 | 548.7 (-0.1%) | text = native 5/5 on both | - |
| mini-B | 5.89 [5.84, 8.08] | 5.94 [5.87, 11.98] | +0.8% | 5.91 | 5.88 | 14.7 | 14.5 (-1.4%) | 1.168e-3 on both | yes |
| mini-h2048 | 3.78 [3.77, 3.98] | 3.79 [3.76, 3.80] | +0.3% | 3.92 | 3.90 | 32.7 | 32.4 (-0.9%) | 7.576e-3 on both | yes |

A/A (dflt against dflt2): granite 0.4% / 0.3%, mini-B 0.5% / 0.4%, mini-h2048 3.5% / 15.8% (its decode is two-valued, 31-33 or 37-38 tok/s,
in every variant; round 32's cutfix table shows the same). mini-B decode -1.4% is inside its A/A and its ranges overlap. Whole-run times, the
row's main number, are within 1% of base on all three rows. (How often read_wmap runs on these rows was not counted: no STATS on them.)

### Texts

Same text as base on every row. Ollama first-run texts: one text per variant on every model, native's on gemma, llama and qwen; on gpt-oss the
first-run text differs from native's on base too (as in turbo/docs/ollbig-r30.md), and dflt's is base's. Warm decode texts: llama, qwen, gpt-oss 7/7 native's
on every variant. gemma4's 256-token warm decode varies run to run on both arms: native's text in 4/7 runs of base, 2/7 of dflt, 5/7 of dflt2 (the
A/A), 6/7 of baselat, 7/7 of dlat. The spread between dflt and dflt2 (same build, same settings) is as large as any difference between arms, so it is
not the switch. Mini rows: the same ids as native on every variant, and the same verify error as base.

## 3. Item 2: CUDA_CACHE_MAXSIZE (cutfix-r32 section 7)

`scripts/r33-wmapdef/cache.sh`: fin, mini-h2048 under ALL+BIGCARD, 4 runs in a row from an empty history directory (turbo puts the driver's cache in
`<history>/cuda-cache`, patch 0035) and an empty route directory. All 19,786 launches ran on the card in every run; the ids were the same in every
run.

| series | run 1 wall / mod_load_s | run 2 | run 3 | run 4 | cache after runs 1 / 2 / 3 |
|---|---|---|---|---|---|
| dflt (size not set) | 25.7 / 19.8 | 17.2 / 13.1 | 5.13 / 1.27 | 5.08 / 1.26 | 198 MB, 33 files / 323 MB, 45 / 326 MB, 46 |
| max4g (`CUDA_CACHE_MAXSIZE=4294967296`) | 21.3 / 17.4 | 19.1 / 14.7 | 5.13 / 1.27 | 5.11 / 1.27 | 179 MB, 29 / 323 MB, 45 / 326 MB, 46 |
| roff (`ROUTE_DIR=off`) | 22.9 / 19.0 | 17.2 / 13.1 | 5.19 / 1.26 | 5.18 / 1.28 | as dflt |
| eager (`CUDA_MODULE_LOADING=EAGER`, extra) | 22.8 / 10.4 | 22.4 / 1.6 | 22.3 / 1.6 | - | 133 / 307 / 428 files: never settles |

The cache holds 326 MB at most, far below the cap, and a 4 GiB cap changes nothing; the route record changes nothing either. **No default.** EAGER
is worse (every run 22 s).

Trace of run 2's cost (`diag.py`: a diagnostic edit of a built tree, not committed to turbo/; `DIAG_LOADS=1` prints each card module load with an
FNV-1a hash of the bytes the driver gets; data `docs/wmapdef-r33-data/diag/`): all 27 loads are patched sm_120 cubins (the simulator's addresses
written in), **the same 27 hashes in runs 1, 2 and 3**, all made during the prefill. Run 1 finalizes 19 of them (0.3-3.5 s each) and returns
fast from the other 8 (the 41 MB image 14 in 0.26 s, images 21-27 in 0.003-0.12 s). Run 2 hits the cache for the 19 and finalizes those 8 (5.36,
1.46, 1.68, 0.26, 3.09, 0.56, 0.15 s: the 12.7 s), and adds 12 cache files. Run 3 hits all 27. So the key is stable and the bytes are the same; the
driver does not finalize, or does not write, 8 of the images in the first process. Why is not known: a per-process budget for finalization, or
work finished on a driver thread that is dropped at exit, are guesses [not traced]. Nothing on turbo's side makes run 1 write them, so there
is no patch 0121.

Follow-up (not done): load the 8 images again in a short child process after a run that finalized anything (or at the end of the first run),
then check whether the next run hits the cache for all of them. It is worth ~12 s on the second run of a Blackwell profile under ALL. It needs a
stand-alone check first (scripts/r32-cutfix/ldlog.cpp style: load the 27 dumped images in order in one process, count cache files, run again).

## 4. Proofs

- Step 0 on base: unit lists 125/125 (turbo) and 11/11 (host_gpu); all ten stand-in suites PASS (`docs/wmapdef-r33-data/step0-checks.out`).
- fin (scripts/r30-fold/proofs.sh fin base, `proofs.out`): apply.sh rc 0; `check.sh`: the layer reproduces public (615 files); unit lists 125/125 and
  11/11 (the new cases included); stand-in suites 16 ok, 0 failed (CI's standin-suites.sh).
- 140-file proof, base against fin, no card seen: with DEFAULTS=0 files=140 different=0. With the switches unset the first pass gave
  files=140 different=2: `heat2d.simple.d2h` and `heat2d.turbo.d2h` of fin, which differed from each other as well as from base. Simple mode
  cannot read the switch, and read_wmap does not run without a card. heat2d was then run by hand 4 more times per build and mode (prove.sh's
  variables, with the hash library): one hash on all 16 runs. That hash is not the one prove.sh records for heat2d, so the hand runs differ
  from prove.sh's somewhere (not found); they show base and fin agree, not which run was wrong. The full proof was then rerun (`proofs/prove2.out`): files=140 different=0, rc_nonzero=0 on both sides.
  So the first pass's heat2d result is a one-off that was not reproduced; its cause was not found.

## 5. Recommendation

Keep `VGPU_HOST_GPU_WMAPSCAN` on by default (this branch). Leave `CUDA_CACHE_MAXSIZE` alone.

## Not tested

- The A10G and other cards; the cross-generation profile (only the card's own profile was simulated).
- First-run ROUTE_DIR=off rows of qwen3.5:4b and llama3.1:8b (prefill2-r32 has them on the same switch).
- Why the driver skips 8 of 27 finalizations in the first process (section 3).
