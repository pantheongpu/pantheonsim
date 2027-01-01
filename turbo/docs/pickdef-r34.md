# Round 34 parts C and L: VGPU_HOST_GPU_PARSEAHEAD as a default

Branches: `r34-pickdef` (part C: the default flip, unit cases, scripts; folded into r34-pr) and `r34-pickdef2` (part L: the rows part C did not
finish, this write-up, `scripts/r34-pickdef/settle.sh`). Builds (scripts/r29-ergo2/build.sh, Release, LTO off): `base` = origin/main 95d6eb761
(PARSEAHEAD off when not set), `fin` = 4f249269e (on when not set; part L used the same tree: its commits add scripts and docs only).
Rigs: g7e.4xlarge eu-central-1, RTX PRO 6000 Blackwell Server Edition (sm_120), 16 vCPU Xeon 8559C, driver 620.70.10, simulated card
`nvidia/rtx-pro-6000-server`; g5.2xlarge, A10G (sm_86), 8 vCPU EPYC 7R32, simulated card `nvidia/a10g`. CUDA 13.0 toolkit, torch 2.14.1+cu130,
Ollama 0.40.21 (`OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`) and 0.21.0 (granite). Part C ran on one rig of each kind on 2026-12-17/18 (its rigs
were stopped before it wrote this file; its tables are in `docs/pickdef-r34-data/C/`); part L on two fresh rigs on 2026-12-19.

**Answer.** On the rows part C left open nothing is worse by more than 1% for real except one request: gpt-oss:20b's 483a
prefill on the RTX PRO 6000, which a build x switch cross (section 3a) shows is the switch: -4.2% pooled, about 5 ms, while the same run is
0.65-0.7 s (5.4-6.3%) faster and its 66a request +15%. The cause is known (under `_PICK` the 20 picked fatbins are not kept for the card's fill,
which decompresses them again at first use); the proposed fix is a small follow-up to patch 0122, so the default stays ON on every profile. On
the A10G the switch is neutral (no request or whole run outside its A/A; part C's gemma4 dips did not repeat). The 140-file proof is 0
different with the defaults on (twice per rig) and with DEFAULTS=0: part C's single `heat2d.turbo.d2h` difference was not reproduced in 3 runs
of each build on each rig (one hash, the same on both rigs).

## 1. The change (no patch file)

Patch 0122 (round 33 part B, turbo/docs/parseahead-r33.md) already reads `VGPU_HOST_GPU_PARSEAHEAD` through `r28_env`, so the default is one entry in
`kR28DefaultOn` (`turbo/files/include/vgpu/host_gpu_r28_defaults.hpp`). Only the picked-image extract (`_PICK`) is on; its worker pool
(`VGPU_HOST_GPU_PARSEAHEAD_POOL`) stays off and is read by getenv, not `r28_env`. `VGPU_HOST_GPU_PARSEAHEAD=0`/`off` or
`VGPU_HOST_GPU_DEFAULTS=0` give round 33's behaviour. Unit cases: `round34_parseahead_default` in `test_turbo_defaults_r28.cpp` (on when not set,
`_STATS` and `_POOL` are not defaults, "0"/"off" win, DEFAULTS=0 turns it off, a set "1" still wins) and the switch case in
`test_turbo_parseahead_r33.cpp` (now on unless turned off). No patch number used.

## 2. Part C's rows (harvested, 2026-12-17/18)

Medians of 5 kept runs after 2 warm [min, max], order rotated and reversed per round (scripts/r30-ollbig/decide.sh, scripts/r30-fold/ab.sh, through
`scripts/r34-pickdef/run.sh`). Variants: `base` (base build, its defaults), `dflt` and `dflt2` (fin, its defaults: the A/A pair), `d0` (fin,
`VGPU_HOST_GPU_DEFAULTS=0`, the control), all `ROUTE_DIR=off`; `baselat` / `dlat`: base / fin with a route directory of the model's own (LOAD's
record and the router's table, filled by one untimed run: the "saved route directory" rows). Every simulator row has
`VGPU_HOST_GPU_PARSEAHEAD_STATS=1` on both arms. "vs" is against base (baselat for dlat). Full tables: `docs/pickdef-r34-data/C/`.

### 2a. RTX PRO 6000, Ollama (main pass 7 rounds, 5 kept; extra passes 11 rounds, 9 kept)

First run (prefill tok/s per request; whole run s; the parse-ahead extract s and images picked from `host_gpu_parseahead:`):

| model | variant | 66a | 66b | 483a | 1899a | whole s | extract s | picked |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| gemma4:e4b | base | 51.0 | 1032 [1029, 1039] | 1531 [1522, 1552] | 5981 | 9.63 | 0.814 | 0 |
| | **dflt** | **68.5 (+34.2%)** | 985 [975, 1042] (-4.5%) | 1502 [1493, 1559] (-1.8%) | 5954 (-0.4%) | **8.57 (-11.1%)** | 0.036 | 23 |
| | dflt2 | 69.2 (+35.6%) | 1033 (+0.2%) | 1532 (+0.1%) | 5937 (-0.7%) | 8.58 (-10.9%) | 0.035 | 23 |
| | d0 | 26.7 | 498.9 | 1127 | 2502 | 13.1 | - | 0 |
| | baselat / dlat | 74.0 / 73.5 (-0.6%) | 2029 / 2021 (-0.4%) | 1753 / 1763 (+0.6%) | 9053 / 9030 (-0.3%) | 7.28 / 7.30 (+0.2%) | 0 / 0 | 0 / 0 |
| gemma4:e4b, extra pass | base | 50.7 | 1029 | 1514 | 5969 | 9.23 | 0.820 | 0 |
| | dflt | 68.9 (+36.1%) | 1034 (+0.5%) | 1548 (+2.2%) | 5977 (+0.1%) | 8.61 (-6.7%) | 0.035 | 23 |
| | dflt2 | 69.6 (+37.3%) | 1029 (+0.0%) | 1535 (+1.4%) | 5949 (-0.3%) | 8.57 (-7.1%) | 0.035 | 23 |
| gpt-oss:20b | base | 66.1 | 1009 | 4025 [3937, 4092] | 6246 | 11.9 | 0.633 | 0 |
| | **dflt** | **76.1 (+15.2%)** | 1012 (+0.3%) | 3973 [3741, 4013] (-1.3%) | 6246 (-0.0%) | **11.1 (-6.9%)** | 0.032 | 20 |
| | dflt2 | 76.1 (+15.2%) | 1012 (+0.4%) | 3933 [3874, 3986] (-2.3%) | 6240 (-0.1%) | 11.1 (-6.8%) | 0.032 | 19 |
| | d0 | 26.1 | 86.5 | 18.6 | 215 | 47.7 | - | 0 |
| | baselat / dlat | 79.8 / 79.4 (-0.4%) | 1986 / 1980 (-0.3%) | 4637 / 4675 (+0.8%) | 8049 / 8115 (+0.8%) | 7.58 / 7.56 (-0.3%) | 0 / 0 | 0 / 0 |
| gpt-oss:20b, extra pass | base | 66.2 | 1021 | 4049 [3847, 4164] | 6245 | 11.5 | 0.619 | 0 |
| | dflt | 76.1 (+14.9%) | 1009 (-1.2%) | 3896 [3696, 3992] (-3.8%) | 6253 (+0.1%) | 11.1 (-3.0%) | 0.032 | 20 |
| | dflt2 | 76.2 (+15.0%) | 1018 (-0.4%) | 3932 [3776, 3981] (-2.9%) | 6214 (-0.5%) | 11.3 (-1.8%) | 0.033 | 20 |
| llama3.1:8b | baselat / dlat | 170.0 / 167.5 (-1.5%) | 570.0 / 566.2 (-0.7%) | 1544 / 1583 (+2.5%) | 8745 / 8740 (-0.1%) | 5.12 / 5.13 (+0.1%) | 0 / 0 | 0 / 0 |
| llama3.1:8b, extra pass | baselat / dlat | 172.7 / 171.0 (-1.0%) | 582.9 / 569.8 (-2.2%) | 1593 / 1560 (-2.1%) | 8780 / 8779 (-0.0%) | 5.10 / 5.11 (+0.2%) | 0 / 0 | 0 / 0 |
| qwen3.5:4b | baselat / dlat | 108.3 / 107.4 (-0.8%) | 685.2 / 670.7 [534, 708] (-2.1%) | 1108 / 1093 [1035, 1143] (-1.4%) | 6010 / 5957 [4648, 6109] (-0.9%) | 5.78 / 5.86 [5.75, 6.71] (+1.5%) | 0 / 0 | 0 / 0 |
| qwen3.5:4b, extra pass | baselat / dlat | 110.5 / 109.2 (-1.1%) | 717.5 / 681.4 [528, 694] (-5.0%) | 1149 / 1142 (-0.6%) | 6112 / 6036 [4631, 6081] (-1.3%) | 5.72 / 5.78 (+1.0%) | 0 / 0 | 0 / 0 |

Warm (thin_oll.py: 10 warm prefills tok/s; then a 256-token decode ms/token; run s):

| model | base | dflt (vs base) | dflt2 | d0 | baselat / dlat |
|---|---|---|---|---|---|
| gemma4:e4b | 3834 / 11.1 [6.4, 14.1] / 20.1 | 3835 (+0.0%) / 11.1 [6.3, 14.2] / 18.3 (-8.8%) | 3831 / 14.0 [6.3, 14.3] / 19.0 | 1476 / 6.79 / 25.2 | 5091 / 5130 (+0.8%), 5.16 / 5.14, 13.6 / 13.7 |
| gpt-oss:20b | 4386 / 4.83 / 24.3 | 4372 (-0.3%) / 4.83 / 23.0 (-5.7%) | 4373 / 4.85 / 23.2 | 115 / 5.66 / 50.4 | 5925 / 5914 (-0.2%), 4.69 / 4.72, 14.6 / 14.6 |
| llama3.1:8b | - | - | - | - | 3978 / 3979 (+0.0%), 4.94 / 4.92, 10.3 / 10.2 |
| qwen3.5:4b | - | - | - | - | 2755 / 2742 (-0.5%), 5.85 / 5.87, 11.2 / 11.2 |

(gemma4's warm decode is two-valued, ~6.3 or ~14 ms/token, on every turbo variant: dflt2's +26.7% is that.)

The parse-ahead line shows what the switch does: the first run's PTX extract drops from 0.6-0.8 s to 0.03 s (19-23 images picked), which is
where 66a and the whole run gain. With a saved route directory the extract is already 0 s on both arms (LOAD's record), so the switch has nothing
to do there and the route-directory rows can only differ by noise: they move both ways between passes (llama 483a +2.5% then -2.1%; qwen 66b
-2.1% / -5.0% with dlat minimum outliers in both passes, whole run +1.5% / +1.0%). Single-arm dips that the A/A arm does not repeat (gemma4 66b
-4.5% on dflt, +0.2% on dflt2) are noise too. The only row worse on BOTH A/A arms in both passes is gpt-oss:20b 483a (-1.3% / -2.3%, then
-3.8% / -2.9%, overlapping ranges): section 3a settles it.

Texts (RTX): one text per variant on every row; native's on gemma4 (7/7, base and dflt alike; the extra passes ran no native arm), llama and
qwen. gpt-oss's first-run text differs from native's on base too (as in turbo/docs/ollbig-r30.md); dflt's is base's. gpt-oss with a saved route
directory: 2 texts over 7 runs on baselat and 3 on dlat, none native's: it varies run to run on both arms. gemma4's warm 256-token decode
varies run to run on every arm (native's in 4/7 runs of base, 6/7 of dflt, 6/7 of dflt2), as in turbo/docs/wmapdef-r33.md.

### 2b. RTX PRO 6000, mini rows and granite (scripts/r30-fold/ab.sh, vCPUs 0-7; `r29` there is the base build)

| row | base whole s | dflt whole s | vs base | dflt2 (A/A) | old (DEFAULTS=0) | base decode tok/s | dflt decode tok/s | verify (worst abs / largest logit) | ids = native |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| granite3.1-moe:1b | 3.95 [3.94, 3.96] | 3.94 [3.93, 3.95] | -0.3% | 3.98 | 6.96 | 546.8 | 549.8 (+0.5%) | text = native 5/5 on both | - |
| mini-B | 6.45 [6.30, 8.78] | 6.43 [6.23, 14.57] | -0.3% | 6.41 | 6.99 | 14.2 | 14.2 (+0.5%) | 1.402e-3 / 1.168e-3 | yes |
| mini-h2048 | 3.76 [3.74, 4.50] | 3.75 [3.73, 4.50] | -0.3% | 3.75 | 3.86 | 31.4 | 31.6 (+0.6%) | 8.128e-3 on both | yes |

### 2c. A10G (g5.2xlarge), Ollama first run and warm (5 kept), mini rows and granite

Part C's g5 pass (`scripts/r34-pickdef/run.sh` with `GPU=nvidia/a10g CPUS=0-7`, MALL = gemma4:e4b llama3.1:8b qwen3.5:4b: gpt-oss:20b was not run
on the 24 GB card). Tables: `docs/pickdef-r34-data/C/a10g/`.

First run (prefill tok/s, 5 kept):

| model | variant | 66a | 66b | 483a | 1899a | whole s | images picked |
|---|---|---:|---:|---:|---:|---:|---:|
| gemma4:e4b | base | 43.9 | 505.6 | 725.0 | 3378 | 14.3 | 0 |
| | dflt | 44.0 (+0.2%) | 496.4 (-1.8%) | 713.5 (-1.6%) | 3345 (-1.0%) | 14.4 (+0.3%) | 4 |
| | dflt2 | 43.9 (-0.0%) | 497.6 (-1.6%) | 715.1 (-1.4%) | 3320 (-1.7%) | 14.4 (+0.2%) | 4 |
| | d0 | 16.4 | 280.8 | 204.9 | 1129 | 23.1 | 0 |
| | baselat / dlat | 47.2 / 47.1 | 1131 / 1130 | 820.6 / 821.0 | 5169 / 5168 | 11.2 / 11.2 | 0 / 0 |
| llama3.1:8b | base | 65.5 [63.7, 84.5] | 231.5 | 765.0 | 2835 | 11.9 | 0 |
| | dflt | 67.6 [62.0, 81.7] (+3.3%) | 232.8 (+0.6%) | 758.2 (-0.9%) | 2833 (-0.1%) | 12.1 [11.7, 12.3] (+1.7%) | 2 |
| | dflt2 | 62.6 [61.7, 75.1] (-4.3%) | 230.7 (-0.3%) | 759.7 (-0.7%) | 2857 (+0.8%) | 11.8 [11.5, 11.9] (-0.5%) | 2 |
| | d0 | 25.4 | 211.2 | 738.0 | 997 | 15.8 | 0 |
| | baselat / dlat | 90.8 / 91.2 | 252.1 / 254.0 | 796.5 / 799.0 | 3479 / 3471 | 8.70 / 8.70 | 0 / 0 |
| qwen3.5:4b | base | 49.1 [43.4, 53.6] | 350.4 | 540.7 | 2773 | 11.8 | 0 |
| | dflt | 45.2 [45.0, 49.0] (-7.9%) | 349.5 (-0.3%) | 540.3 (-0.1%) | 2758 (-0.5%) | 11.7 (-0.8%) | 2 |
| | dflt2 | 45.2 [42.8, 46.2] (-7.9%) | 350.3 (-0.0%) | 540.4 (-0.0%) | 2780 (+0.3%) | 11.7 (-1.2%) | 2 |
| | d0 | 16.8 | 262.2 | 504.8 | 2298 | 16.0 | 0 |
| | baselat / dlat | 64.1 / 64.0 | 493.5 / 496.3 | 575.6 / 574.8 | 3572 / 3561 | 8.94 / 8.96 (+0.2%) | 0 / 0 |

Warm (thin_oll.py: 10 warm prefills tok/s, then a 256-token decode ms/token, run s):

| model | base prefill / decode / run | dflt (vs base) | dflt2 | d0 | baselat / dlat prefill, run |
|---|---|---|---|---|---|
| gemma4:e4b | 2160 / 9.73 / 27.1 | 2162 (+0.1%) / 9.73 / 26.8 (-0.9%) | 2175 / 9.71 / 27.0 | 1249 / 12.3 / 37.5 | 3021 / 3014 (-0.2%), 21.0 / 21.3 (+1.3%) |
| llama3.1:8b | 1860 / 69.2 [61.4, 69.4] / 36.2 | 1861 (+0.1%) / 61.4 [61.3, 69.3] / 34.5 (-4.7%) | 1875 / 69.1 / 36.6 (+1.0%) | 1717 / 70.3 / 41.7 | 2038 / 2034 (-0.2%), 15.3 / 15.2 (-0.8%) |
| qwen3.5:4b | 1665 / 11.7 / 21.9 | 1663 (-0.1%) / 11.7 / 21.8 (-0.1%) | 1668 / 11.7 / 21.7 | 881 / 12.9 / 30.1 | 1849 / 1849 (+0.0%), 16.2 / 16.2 (+0.2%) |

(llama's A10G decode is two-valued, ~61 or ~69 ms/token, on every turbo variant; dflt's -11% decode is that, not the switch.)

Mini rows and granite (vCPUs 0-7, simulated `nvidia/a10g`):

| row | base whole s | dflt whole s | vs base | dflt2 (A/A) | old (DEFAULTS=0) | base decode tok/s | dflt decode tok/s | verify (worst abs / largest logit) | ids = native |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| granite3.1-moe:1b | 6.28 [6.24, 6.35] | 6.29 [6.25, 6.32] | +0.2% | 6.30 | 10.65 | 350.2 | 351.8 (+0.5%) | text = native 5/5 on both | - |
| mini-B | 7.24 [7.21, 7.76] | 7.27 [6.85, 7.83] | +0.4% | 7.28 | 9.48 | 15.0 | 15.1 (+0.7%) | 1.286e-3 on both | yes |
| mini-h2048 | 6.00 [5.59, 6.56] | 5.99 [5.96, 6.56] | -0.2% | 5.97 | 6.46 | 25.0 | 24.6 (-1.6%; A/A 0.0%, ranges [12.4, 25.2] / [11.9, 24.9]) | 1.010e-2 on both | yes |

Texts on the A10G: one text per variant on every Ollama row (d0 on gemma/qwen excepted, the control), native's on every row (7/7 runs); granite
5/5 native's; mini ids = native's on every variant.

## 3. Part L: the rows part C left open

`scripts/r34-pickdef/settle.sh` (sync `base`/`fin` with sync.sh, lay the rig out with setup.sh, then `settle.sh <tag> oll proof heat`, and
`settle.sh <tag> x2`). First run only, `ROUTE_DIR=off`, 13 rounds (2 warm + 11 kept), order rotated and reversed per round. Variants: `base`
(base build), `pa0` (fin build, `VGPU_HOST_GPU_PARSEAHEAD=0`: the same binary as dflt with the switch off, so base/pa0 is an OFF A/A pair and
dflt/pa0 is the switch alone), `dflt` / `dflt2` (fin, its defaults: the ON A/A pair), `d0` (fin, `VGPU_HOST_GPU_DEFAULTS=0`, the control);
x2 adds `bon` (base build with `VGPU_HOST_GPU_PARSEAHEAD=1`). "paired" = the median over the 11 kept rounds of the per-round ratio (both arms
ran in the same round, minutes apart). Data: `docs/pickdef-r34-data/L/` (tables, every run's JSON, proofs).

### 3a. RTX PRO 6000: gpt-oss:20b 483a, noise or real? Real, about -3 to -4%, about 5 ms.

Pass 1 (`rtx-l/oll`, prefill tok/s, median [min, max] of 11):

| variant | 66a | 66b | 483a | 1899a | whole s |
|---|---:|---:|---:|---:|---:|
| base | 66.1 | 1015 | 4060 [3959, 4152] | 6242 | 11.7 [11.4, 12.0] |
| pa0 (fin, switch off) | 66.0 | 1013 | 3910 [3778, 4139] (-3.7%) | 6231 | 11.8 (+0.9%) |
| dflt | 75.8 (+14.8%) | 1004 (-1.1%) | 3933 [3714, 4015] (-3.1%) | 6244 | 11.1 (-5.3%) |
| dflt2 | 76.0 (+15.0%) | 1004 (-1.1%) | 3817 [3704, 3992] (-6.0%) | 6254 | 11.3 (-3.3%) |
| d0 | 26.2 | 86.1 | 18.6 | 211.5 | 47.9 |

Pass 1 alone did not settle it: the OFF pair disagreed with itself (pa0/base paired -3.4% on 483a) as much as ON did with OFF (dflt/pa0
-0.4%, dflt2/pa0 -2.4%; ON A/A dflt2/dflt -2.6%). Since pa0 and base differ only by the build (the switch off in both), pass 2 crossed build
and switch (`x2`, 13 rounds, 11 kept):

| variant | build | switch | 66a | 483a | whole s | paired 483a | paired whole |
|---|---|---|---:|---:|---:|---:|---:|
| base | base | off | 66.2 | 4013 [3833, 4174] | 11.8 | - | - |
| bon | base | **on** | 76.9 (+16.1%) | 3854 [3752, 3989] (-4.0%) | 11.1 (-6.0%) | bon/base -3.1% [-8.9, +1.5] | -5.9% [-7.3, -3.7] |
| pa0 | fin | off | 65.9 | 4064 [3811, 4179] (+1.3%) | 11.9 | pa0/base +2.2% [-6.5, +8.2] | +0.7% |
| dflt | fin | **on** | 76.0 (+14.8%) | 3913 [3695, 3996] (-2.5%) | 11.2 (-5.4%) | dflt/pa0 -3.9% [-9.1, +0.1] | -6.3% [-7.5, -2.1] |

Pooled, switch on (bon + dflt, 22 runs) against off (base + pa0, 22 runs): 483a 3874 against 4042 tok/s, **-4.2%**; the two builds agree with
each other at equal switch (dflt/bon +0.1%, pa0/base +2.2%, both inside the request's spread). So it is the switch, not the build or noise:
the 483-token prefill is 4-5 ms slower (0.1247 against 0.1195 s) while the whole run is 0.65-0.7 s faster (-5.4% to -6.3% paired, every round
faster: worst round -2.1%). The 66b request (the second, 66 tokens) is the only other one on the worse side:
pooled -1.0% in pass 1 (dflt/pa0 -0.8% [-1.9, -0.1]) and -0.3% in pass 2 (bon/base -0.6%, dflt/pa0 +0.1%): at most 1%, about 0.6 ms.
Every number above, per request: `docs/pickdef-r34-data/L/rtx/oll/paired.txt`, `x2/paired.txt` (`scripts/r34-pickdef/paired.py`).

Why (from the runs' `host_gpu_*` lines, medians of the 11 kept runs, switch on against off): the extract falls from 0.62-0.63 s to 0.03 s,
but `host_gpu_parse1: kept=` falls from 173 to 153 (exactly the 20 picked fatbins: under `_PICK` nothing is kept for the card's fill, as the
patch says, so the fill decompresses those 20 for itself when it first needs them), and the parse-ahead timers grow by the same kind of
work: load 0.190 -> 0.202 s, parse 0.261 -> 0.278 s, `host_gpu_cold: text_s` 0.085 -> 0.096 s (~40 ms in all, spread over first uses).
Some of those first uses fall in the 483a request (kernels first launched at that length). `host_gpu_cold: last_ready_s` is 2.24 s against
2.43-2.46 s and `host_gpu_route2: busy_s` 5.87 against 6.41 s, which is where the whole run gains.

**Proposal** (not done in this part: data/doc only): keep the default on (the request loses ~5 ms, the run gains ~0.7 s on this row, +15% on
66a). Fixing the cause is a small follow-up to patch 0122: under `_PICK`, when `parse1_keeping()`, keep the picked image for the fill
(`parse1_keep_ptx(fatCubin, {best})` before moving its text out) or let the fill take the picked text, so the 20 fills do not decompress
again. Measure it on this row (gpt-oss:20b 483a, x2 layout) and on gemma4:e4b (23 picks).

### 3b. A10G (g5.2xlarge, simulated `nvidia/a10g`, vCPUs 0-7): gemma4:e4b, qwen3.5:4b, llama3.1:8b

Part C's A10G pass had three rows on the worse side: gemma4 66b/483a/1899a -1.0 to -1.8% on both A/A arms, qwen3.5 66a -7.9% on both arms
(base's range [43.4, 53.6]), llama whole run +1.7% on dflt (dflt2 -0.5%). Rerun with 11 kept rounds and the pa0 arm
(`a10g-l/oll`, prefill tok/s, median [min, max]):

| model | variant | 66a | 66b | 483a | 1899a | whole s | extract s | picked |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| gemma4:e4b | base | 45.0 | 497.7 | 729.3 | 3370 | 14.6 [14.3, 15.1] | 0.246 | 0 |
| | pa0 | 45.0 | 500.2 | 729.6 | 3359 | 14.5 | 0.252 | 0 |
| | dflt | 45.1 | 502.0 | 730.1 | 3374 | 14.6 [14.3, 14.9] | 0.014 | 4 |
| | dflt2 | 45.1 | 505.0 | 728.5 | 3382 | 14.6 | 0.013 | 4 |
| | d0 | 16.5 | 284.3 | 281.8 | 1129 | 22.5 | - | 0 |
| qwen3.5:4b | base | 43.7 [42.2, 51.5] | 351.2 | 541.8 | 2761 | 11.5 [11.5, 12.0] | 0.250 | 0 |
| | pa0 | 48.5 [43.0, 55.8] | 351.9 | 537.9 | 2772 | 11.7 [11.2, 12.1] | 0.252 | 0 |
| | dflt | 45.4 [42.2, 57.8] | 351.3 | 536.9 | 2755 | 11.6 [11.4, 11.9] | 0.010 | 2 |
| | dflt2 | 46.7 [42.7, 53.2] | 349.4 | 538.4 | 2745 | 11.8 [11.4, 12.0] | 0.013 | 2 |
| | d0 | 16.8 | 263.5 | 505.5 | 2294 | 16.0 | - | 0 |
| llama3.1:8b | base | 67.1 [63.8, 83.6] | 234.9 | 763.2 | 2842 | 11.8 [11.4, 12.2] | 0.255 | 0 |
| | pa0 | 64.5 [58.6, 85.5] | 230.5 | 765.5 | 2852 | 11.7 [11.3, 12.0] | 0.258 | 0 |
| | dflt | 66.3 [58.7, 81.2] | 234.5 | 759.3 | 2847 | 11.9 [11.5, 12.2] | 0.013 | 2 |
| | dflt2 | 63.0 [61.4, 83.6] | 231.6 | 759.6 | 2857 | 11.7 [11.5, 12.2] | 0.011 | 2 |
| | d0 | 25.4 | 211.0 | 736.6 | 992 | 15.8 | 0.627 | 0 |

Paired against the same build with the switch off (dflt/pa0, dflt2/pa0), and the A/A pairs:

| model | request | dflt/pa0 | dflt2/pa0 | OFF A/A pa0/base | ON A/A dflt2/dflt | pooled on/off |
|---|---|---:|---:|---:|---:|---:|
| gemma4:e4b | 66b / 483a / 1899a | +0.8% / +0.0% / +0.6% | +1.4% / -0.2% / +0.7% | +0.3% / +0.5% / -0.5% | +0.8% / -0.4% / +0.4% | +0.9% / +0.0% / +0.3% |
| | whole | -0.0% | +0.3% | +0.2% | +1.3% | +0.1% |
| qwen3.5:4b | 66a | -1.3% | -0.6% | +4.5% | +4.4% | +2.0% |
| | whole | -0.3% | +0.9% | +0.3% | +1.8% | +1.4% |
| llama3.1:8b | 66a | -1.9% | -3.8% | -4.2% | -3.5% | -1.6% |
| | whole | +0.6% | +0.6% | -0.9% | -1.1% | +1.4% |

(whole: + is slower; requests: + is faster.) Part C's gemma4 dips are gone (all four arms within 1% on every request). qwen's and llama's 66a
move ±4% between arms that run the same code (both A/A pairs), with 58-86 tok/s ranges on every arm: the first request on the 8-vCPU box is that
noisy, and no switch-only pair moves beyond its A/A. The whole run is within +0.9% paired of the same build with the switch off on all three
models (inside each model's ON A/A of 1.1-1.8%); the pooled +1.4% on qwen/llama is the OFF arms' spread (base 11.5 / pa0 11.7 s on qwen). So:
**no A10G row is worse for real; nor does the switch gain there.** It saves the same ~0.24 s of extract (2-4 images picked: on sm_86 the
fatbins carry SASS for most kernels), but that work is off the critical path on this rig. Texts: one text per variant on every row and model
(d0 on gemma4 excepted: 3 texts, the control, as in part C), dflt's = base's in every round; part C's pass on this rig type showed base's text is
native's (7/7).

The A10G mini rows (mini-B, mini-h2048, granite) and the warm/route-directory rows were already finished by part C (section 2c: within
+0.4% whole run, same ids and verify error as base): not rerun.

## 4. Proofs

`scripts/r34-pickdef/settle.sh proof` runs `scripts/r28-libs2/prove.sh` (16 whole programs and the 19 bench_turbo kernels, simple and turbo,
D2H hash and counters, no card seen; base build against fin build) twice with the switches unset (fin: PARSEAHEAD on) and once with
`VGPU_HOST_GPU_DEFAULTS=0`, on each rig.

| rig | unset, run 1 | unset, run 2 | DEFAULTS=0 | heat2d.turbo.d2h over the 3 runs x 2 builds |
|---|---|---|---|---|
| RTX PRO 6000 | 140 files, 0 different, rc != 0: 0 / 0 | 140, 0 different, 0 / 0 | 140, 0 different, 0 / 0 | one hash (344f521e699a08bb), base and fin |
| A10G | 140, 0 different, 0 / 0 | 140, 0 different, 0 / 0 | 140, 0 different, 0 / 0 | the same hash (344f521e699a08bb), base and fin |

Part C's proof (RTX, `docs/pickdef-r34-data/C/rtx/proofs.out`) gave `different=1` (`heat2d.turbo.d2h`) in both its unset and its DEFAULTS=0
run. With DEFAULTS=0 the two builds run the same code (the only difference is the default list), so that file cannot be the switch; it did not
come back in 6 more runs per build here (3 per rig), so it is counted as a one-off in that rig's runs (its hashes were not harvested to say which build
moved). Part C's checks on the fin build (same rig): apply.sh rc 0, check.sh 615 files, unit lists 132/132 and 11/11, stand-in suites 16 ok
(stub included). This part's step 0 (both rigs, base build): CHECKS PASS, unit 132/132 and 11/11 (`L/*/` logs on the rigs). The A10G pass
first ran the proof with `GPU=nvidia/a10g` exported, which `r6prove/prove.sh` reads as the simulated card for its sm_90 binaries (48 programs
rc != 0 on both builds, no kernel image): settle.sh now unsets GPU/ARCH for the proof and that run was discarded.

## 5. Not tested

- The fix proposed in 3a (keep the picked image for the card's fill under `_PICK`): not written or measured.
- Warm (thin_oll) and saved-route-directory rows were not rerun in part L: part C covered them on both rigs (sections 2a, 2c), all within the A/A.
- gpt-oss:20b on the A10G (24 GB) and the A10G gpt-oss 483a request: not run. gemma4:e4b's 23 picks on the RTX make it the next candidate
  for the 3a effect; its 483a was +0.1% (main pass, dflt2) and +2.2% / +1.4% (extra pass), so it does not show there.
- Mini rows / granite were not rerun (part C: within 1% on both rigs, same ids and verify error as base). No native arm in part L's passes
  (texts compared with base's, which part C showed is native's on the same rows, gpt-oss excepted as in ollbig-r30).
- `_POOL` (the parse workers) stays off and was not measured here.
