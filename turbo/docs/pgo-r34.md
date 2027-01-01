# Round 34 part P: a profile-guided (PGO) build of the turbo product

Branch `r34-pgo` off origin/r34-pr 2fcfdb396. No engine change and no patch (0136 is not used): the engine has had `VGPU_PGO=generate|use` since
round sp39 (`engine/CMakeLists.txt`, `engine/docs/pgo.md`). What this part adds:

* `cmake/pantheonsim.cmake` passes `VGPU_PGO`, `VGPU_PGO_DIR`, `VGPU_PGO_STRICT`, `VGPU_PGO_PARTIAL` (on: `-fprofile-partial-training`) and
  `VGPU_BOLT_RELOCS` (`-Wl,--emit-relocs`) to the engine build. All are empty or off by default. A plain build gets the same compiler and linker
  flags as before; only `-DVGPU_PGO=` (empty, the engine's own default) is added to the engine's configure line.
* `scripts/turbo-pgo.sh`: the whole build in one build directory: `generate` (instrumented), `train`, `use`, and the optional `bolt`.
  * It drops the profile of the engine's three layout-fixed hot units (`src/sass/exec.cpp`, `src/simd/simd.cpp`, `src/simd/lanes.cpp`) unless
    `--keep-hot-profile` is given.
  * It builds strict (`-Werror=coverage-mismatch`).
  * It checks that the `vgpu` beside the wrapper is the one it just built.
* `scripts/turbo-pgo/train.sh` is the fixed training set; `scripts/turbo-pgo/stub.cu` is its CPU-only program; `scripts/turbo-pgo/bolt.sh` is
  the BOLT step.
* `scripts/r34-pgo/` holds the rig scripts: `setup.sh`, `sync.sh`, `cpu.sh` + `cpuab.py` (CPU rows), `minitab.py`, `card.sh` (card rows) and
  `variant.sh` (another optimised build from the same profile with some units' profiles left out). Tables and raw JSON lines are in
  `docs/pgo-r34-data/`.

Rig: AWS g5.4xlarge, us-east-1.
* Hardware: A10G, driver 620.70.10, AMD EPYC 7R32, 16 vCPUs = 8 cores x 2.
* Software: Deep Learning AMI, Ubuntu 24.04, GCC 13.3, CUDA 13.0.
* Every build uses `-DVGPU_LTO=OFF`, as the round builds do. The plain build ("base") is origin/r34-pr built by `scripts/r29-ergo2/build.sh`.

## Answer

* **PGO is not a clear win, so it stays opt-in.** I do not propose it for the release workflow.
* **The full profile makes the simulator 6-24% faster on what the training resembles and 6-18% slower on programs it does not.**
  * Faster: the stub, rcp, ex2, cvt, wmma.
  * Slower, all held out: conv_f16, ml_mix, hfma2_f16, gemm_ldsm_f16.
* **Why (perf).** With the profile, GCC lays out and inlines the SASS executor (`src/sass/exec.cpp` with its `tier_ops.inc` handlers) for the
  trained instruction mix.
  * In conv_f16, the packed-half helper `tier_pk` stops being inlined into `h_hop2`. It shows up as a separate function with 11.3% of the
    samples, and `h_global` goes from 14.5% to 18.4%.
  * Wider training does not fix this. The v2 stub runs packed-half and wmma code, yet conv_f16 is still 8-11% slower.
  * exec.cpp is a unit the engine already keeps out of LTO because unrelated edits moved its speed by 3-14%.
* **The recipe: PGO for everything except the three hot units.**
  * No row has a large loss: held-out rows run from 0.90x (ex2) to 1.022x (median ratios, 5 kept runs each), most within 0.97-1.01x, and the
    trained stub is 0.96-0.97x.
  * The DEFAULTS=0 control shows nothing (0.994-1.008).
  * Two rows are more than 1% slower, in both passes that measured them: bench_turbo `ml_mix` (+2.1-2.2%) and attention_f16 in turbo
    (+1.2-1.6%).
  * perf on ml_mix shows the extra time spread over unprofiled code, including the benchmark's own host function `w_ml_mix` (164 -> 299 samples
    in an identical binary). That is the code and data layout sensitivity parts E and G saw, not a PGO decision.
* **PGO does not take the layout swings away.** The rows still move by about +-2-3% from layout alone, and the A/A pair stays within 0.2%.
* **Card rows (A10G, turbo defaults):**
  * mini-B 3.5% faster, mini-h2048 2.1% faster (both trained);
  * granite 0.9% slower whole run, resnet50 the same (both held out);
  * every verify equals native as the plain build does.
* **Same bits:** the 140-file proof is equal to the plain build with the switches unset and with DEFAULTS=0. The unit lists and the stand-in
  suites pass.
* **BOLT on top makes it worse:** the trained stub gets 4% faster, but conv_f16 is +10% and ml_mix and wmma_f16 are +5-9%. Not kept.
* **A plain build is unchanged.** The engine's configure line from the top-level build differs from origin/r34-pr only by `-DVGPU_PGO=`
  (empty, the engine's own default). This was checked from the ExternalProject's `pantheonsim_open-cfgcmd.txt` of both trees.

## CPU-only rows (the "decides" measurement)

Method (`scripts/r34-pgo/cpu.sh`, `cpuab.py`):
* Each run is one process, `VGPU_THREADS=1`, pinned with `taskset` (turbo on vCPU 2, simple on vCPU 4; different physical cores).
* Rounds rotate and reverse the variant order. 2 warm rounds are not kept; 5 rounds are kept.
* The time is the process CPU time (user+sys).
* Ratio = the median over rounds of variant / base in the same round.
* Programs are run with `LD_LIBRARY_PATH=<build>/shim` and `VGPU_ENTERPRISE_MODE`, `VGPU_HOST_GPU=off` (turbo, no card), `VGPU_MEMO=0`,
  `VGPU_HOST_GPU_ROUTE_DIR=off`.
* Rows:
  * `scripts/bench-programs` gemm_f16 / gemm_ldsm_f16 / attention_f16 / conv_f16 (sm_86, nvidia/a10g);
  * the stub at scale 8 (trained);
  * bench_turbo wmma_f16 / hfma2_f16 / cvt / rcp / ex2 / ml_mix `full` (sm_90, nvidia/h100, as turbo/docs/build-performance.md did).
  * Everything except the stub is held out.

Variants (final pass `dec3b`, every build in the same alternation):
* `base` and `base2`: the plain build twice (the A/A).
* `base_d0`: plain with `VGPU_HOST_GPU_DEFAULTS=0`, the control.
* `v2all`: PGO, training set v2, full profile (simd/lanes dropped, as before).
* `v1nx`: training set v1 (the first stub, card rows once), without exec.cpp's profile.
* `v2nx`: **the recipe**: training set v2, without exec.cpp's profile. It is what `scripts/turbo-pgo.sh` builds now.

turbo, VGPU_HOST_GPU=off (ratios to base; median CPU s of base with its range):

| row | plain s (range) | A/A | plain, DEFAULTS=0 | PGO, full profile | PGO v1 training, no exec.cpp | **PGO (recipe)** |
| --- | --- | --- | --- | --- | --- | --- |
| gemm_f16 | 0.521 (0.519-0.522) | 1.002 | 1.002 | 0.947 | 0.972 | 0.993 |
| gemm_ldsm_f16 | 0.442 (0.442-0.445) | 1.001 | 1.000 | 1.007 | 0.991 | 0.989 |
| attention_f16 | 1.035 (1.034-1.037) | 1.000 | 0.999 | 0.972 | 1.002 | 1.012 |
| conv_f16 | 5.758 (5.740-5.778) | 1.002 | 0.998 | 1.080 | 0.936 | 0.972 |
| stub (trained) | 5.585 (5.574-5.608) | 1.000 | 1.008 | 0.853 | 0.966 | 0.968 |
| wmma_f16 | 0.173 (0.172-0.174) | 0.997 | 0.994 | 0.936 | 0.956 | 0.941 |
| hfma2_f16 | 2.110 (2.104-2.116) | 1.000 | 1.000 | 0.975 | 1.002 | 0.985 |
| cvt | 8.633 (8.603-8.647) | 0.999 | 1.000 | 0.930 | 0.977 | 0.978 |
| rcp | 1.522 (1.520-1.537) | 1.002 | 1.000 | 0.863 | 1.004 | 1.000 |
| ex2 | 1.669 (1.659-1.673) | 0.999 | 0.998 | 0.760 | 0.911 | 0.898 |
| ml_mix | 1.815 (1.811-1.818) | 1.000 | 0.999 | 1.160 | 1.027 | 1.022 |

simple:

| row | plain s (range) | A/A | PGO, full profile | PGO v1 training, no exec.cpp | **PGO (recipe)** |
| --- | --- | --- | --- | --- | --- |
| gemm_f16 | 0.970 (0.968-0.971) | 1.001 | 0.983 | 0.990 | 1.001 |
| gemm_ldsm_f16 | 0.912 (0.911-0.914) | 0.999 | 1.011 | 0.992 | 1.000 |
| attention_f16 | 2.214 (2.212-2.220) | 1.000 | 0.986 | 0.998 | 1.004 |
| conv_f16 | 7.454 (7.446-7.472) | 1.001 | 1.115 | 0.953 | 0.981 |
| stub (trained) | 7.004 (7.000-7.024) | 0.998 | 0.901 | 0.968 | 0.962 |

mini-B with no card (`VGPU_HOST_GPU=off`, through the wrapper, scripts/r26/ab26.py, vCPUs 0-7, wall and prefill seconds, 5 kept after 2 warm;
`dec3b/minib.md`):

| variant | wall s | vs base | prefill s | vs base | decode tok/s | same ids (sha) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| base | 10.12 (10.10-10.27) | 1.000 | 2.043 (2.031-2.065) | 1.000 | 8.75 | ea4ff02a27 |
| base2 (A/A) | 10.18 (9.88-10.21) | 1.006 | 2.045 (2.033-2.056) | 1.001 | 8.65 | ea4ff02a27 |
| base_d0 (control) | 10.28 (10.17-10.44) | 1.016 | 2.102 (2.096-2.112) | 1.029 | 8.45 | ea4ff02a27 |
| v2all | 9.82 (9.78-9.91) | 0.970 | 1.913 (1.907-1.916) | 0.936 | 9.30 | ea4ff02a27 |
| v1nx | 10.04 (10.01-10.09) | 0.992 | 2.010 (2.006-2.023) | 0.984 | 8.98 | ea4ff02a27 |
| **v2nx (recipe)** | 9.90 (9.78-9.99) | 0.978 | 1.969 (1.960-1.984) | 0.964 | 8.95 | ea4ff02a27 |

How it got there:

1. **First build** (`dec1`). Training set v1: the stub once per mode, sgemm, mini-B and mini-h2048 once each; simd/lanes dropped.
   * conv_f16 1.161 (turbo) / 1.132 (simple); ml_mix 1.157; hfma2_f16 1.136; gemm_ldsm_f16 1.058.
   * rcp 0.817; ex2 0.768; the stub 0.937.
   * perf (`perf record -e cycles:u`, which this rig allows) on conv_f16 showed the `tier_pk` / `h_hop2` change described in the Answer.
2. **Same profile, units dropped** (`dec2`, `scripts/r34-pgo/variant.sh`).
   * Without exec.cpp: every held-out program row is within 0.94-1.00, but ml_mix is 1.024 and most of the stub's gain is gone (0.987).
   * Also without `src/core/memory.cpp`: no better.
3. **Training set v2** (`dec3b`). The stub also runs packed-half (HFMA2/HADD2/HMUL2/HMNMX2) and wmma tiles, and every card row runs twice (cold,
   then warm caches).
   * With the full profile, conv_f16 is still 1.08 / 1.115: wider training does not save exec.cpp.
   * Without exec.cpp's profile (the recipe): the table above.

Two traps found on the way, both fixed:

* **The use stage left the instrumented `vgpu` beside the wrapper.** The top-level build copies `engine-build/vgpu` next to `vgpu-enterprise` in
  the wrapper's POST_BUILD step, which runs only when the wrapper relinks; it does not relink in the use stage. Every `vgpu-enterprise run`
  then went through an instrumented `vgpu`: its ELF reader (`read_dynamic`, reading the program's file through `istreambuf_iterator`) took 0.47 s
  instead of 14 ms, and mini-B's wall was 3% slower (dec2 mini-B rows; dec2b after the fix). `turbo-pgo.sh` now deletes the wrapper before
  building it and checks `cmp engine-build/vgpu vgpu`.
* **A missing shim directory runs the program on the real card without complaint.** After a build tree was renamed, its absolute `shim` link
  pointed nowhere. The programs loaded the system's CUDA runtime and ran on the A10G in 0.3 s (pass `dec3`, discarded and not in the data
  directory). `cpuab.py` now refuses a variant whose shim directory has no `libcudart`.

Same bits on the CPU rows: the stub's checksum is the same for every build (turbo `1a9405942cadd42f`, simple `b4bf2843e3095aa8`, dec3b), and
mini-B gives the same token ids (sha `ea4ff02a2774dc0c`) in every variant.

## Card rows (A10G, turbo defaults, the card used)

`scripts/r34-pgo/card.sh crd1`. The rows use `scripts/r30-fold/ab.sh` with B=base and T=pgo (the recipe build), on vCPUs 0-7 with 2 warm and 5
kept rounds, the order rotated, and every variant from its own empty route directory. Variants:
* `native`: the real card.
* `r29`: the **plain** build under its defaults.
* `dflt`: the **PGO** build under its defaults; `dflt2` is the same again (the A/A).
* `old`: PGO with `VGPU_HOST_GPU_DEFAULTS=0` (the control).
Then `scripts/r30-fold/verify.sh`: final logits against native's. Data: `docs/pgo-r34-data/crd1/`.

| row | plain (r29) whole s | PGO (dflt) whole s | PGO / plain | A/A (dflt2 / dflt) | other | verify |
| --- | --- | --- | ---: | ---: | --- | --- |
| granite (Ollama 0.21, held out) | 6.33 [6.32, 6.35] | 6.39 [6.37, 6.40] | 1.009 | 1.000 | decode 356.3 vs 355.7 tok/s; prefill 7016 vs 7157 tok/s | text = native 5/5 in both |
| mini-B (trained) | 7.72 [7.57, 8.16] | 7.45 [7.31, 7.78] | 0.965 | 0.997 | decode 15.7 vs 17.3 tok/s; prefill 0.840 vs 0.828 s | ids = native; worst abs / largest 1.169e-3 vs 1.286e-3 |
| mini-h2048 (trained) | 6.62 [6.56, 6.96] | 6.48 [6.38, 7.06] | 0.979 | 0.995 | decode 25.3 vs 28.6 tok/s; prefill 0.754 vs 0.732 s | ids = native; 1.010e-2 in both |
| resnet50 (torch, held out) | 2.62 [2.59, 2.64] | 2.62 [2.57, 2.64] | 1.003 | 0.995 | median call 17.9 vs 17.2 ms | one out hash, equal in both |

Library calls (`scripts/r26/lib_bench.cpp` through `scripts/r26/ab26.py`, 400 calls, 2 warm + 5 kept, `VGPU_HOST_GPU_ROUTE_DIR=off`):

* `sgemm_512` (trained), median per-call ms: plain 0.2625 (0.2577-0.2660); A/A 1.029; PGO 1.005; PGO with DEFAULTS=0 1.009. Wall: plain 0.486 s,
  PGO 1.006.
* `gemm_bf16_256` (held out) cannot be read. In every variant some runs take 0.55 ms a call and others 11.4 ms (slow runs: plain 2/5, A/A 2/5,
  PGO 3/5, PGO DEFAULTS=0 2/5), and the slow mode follows the round, not the build.
* The `native` lib rows failed to start: lib_bench was linked against the shim's cuBLASLt, and the real one lacks a symbol version. They are not
  needed for the comparison.

On the card rows PGO gives:
* mini-B 3.5% and mini-h2048 2.1% faster whole runs (both trained);
* granite 0.9% slower whole run (held out; decode the same, prefill 2% faster);
* resnet50 the same.
* Every verify matches native as the plain build does.
* The card rows are noisier than the CPU rows: mini-B's plain range is 7.57-8.16.

## Proofs

`scripts/r30-fold/proofs.sh pgo base` on the recipe build (tree `pgo`, built by `scripts/turbo-pgo.sh`, training set v2 without the hot units'
profiles). Output: `docs/pgo-r34-data/proofs/proofs.out`.

* `turbo/tools/apply.sh`: rc 0. `turbo/tools/check.sh`: the turbo layer reproduces public resolved (615 files).
* Unit tests, the `turbo` workflow's lists, built in the PGO build tree: turbo list 135/135 and host_gpu list 11/11 pass.
* Stand-in (stub) suites, as CI runs them, against the PGO build: 16 ok, 0 failed.
* **140-file proof**, base (plain) against pgo (PGO), switches unset: `files=140 different=0`, no empty hashes, no nonzero exit. With
  `VGPU_HOST_GPU_DEFAULTS=0` on both: `files=140 different=0`.
* The base build passed the same unit lists and stand-in suites at step 0.

## BOLT

**Not kept: BOLT overfits the same way PGO did.** `scripts/turbo-pgo.sh --bolt-relocs use bolt` on the recipe build:
* Tool: `bolt-18` from Ubuntu.
* Profile: `perf record -e cycles:u` of the whole training set. There is no LBR on this EPYC 7R32 VM, so `perf2bolt -nl` is used.
* Libraries rewritten: the two that held more than 2% of the samples, `libcudart.so.13.0` (29.5%) and `libcublas.so.13.0` (18.8%), with
  `-reorder-blocks=ext-tsp -reorder-functions=cdsort -split-functions -split-all-cold`.
* In libcudart, 574 of 9,580 functions have a profile, and BOLT re-laid out 383 of them.
* Some `.cold` parts could not be patched and were left alone (GCC's split functions; "support is limited in relocation mode").
* libcudart grows from 15.0 MB to 20.8 MB.

Same alternation as above (`dec4`). `v2nxr` is the recipe relinked with `--emit-relocs` and no BOLT: the control for the relink. It equals
`v2nx` within 1% on every row. Ratios to plain:

| row (turbo, no card) | PGO (recipe) | + emit-relocs | + BOLT |
| --- | ---: | ---: | ---: |
| gemm_f16 | 0.994 | 0.993 | 0.992 |
| gemm_ldsm_f16 | 0.989 | 0.988 | 0.995 |
| attention_f16 | 1.016 | 1.015 | 1.014 |
| conv_f16 | 0.970 | 0.971 | **1.072** |
| stub (trained) | 0.963 | 0.964 | 0.921 |
| wmma_f16 | 0.948 | 0.958 | **1.038** |
| hfma2_f16 | 0.988 | 0.984 | 0.989 |
| cvt | 0.977 | 0.978 | 1.012 |
| rcp | 0.995 | 0.997 | 0.937 |
| ex2 | 0.902 | 0.897 | 0.908 |
| ml_mix | 1.021 | 1.024 | **1.071** |

| row (simple) | PGO (recipe) | + emit-relocs | + BOLT |
| --- | ---: | ---: | ---: |
| gemm_f16 | 1.003 | 0.992 | 1.028 |
| gemm_ldsm_f16 | 1.002 | 0.993 | 1.010 |
| attention_f16 | 1.005 | 1.002 | 1.025 |
| conv_f16 | 0.981 | 0.981 | **1.106** |
| stub (trained) | 0.961 | 0.962 | 0.945 |

mini-B with no card (wall / prefill against plain): recipe 0.983 / 0.963, + emit-relocs 0.976 / 0.960, + BOLT 0.999 / 0.990. The A/A here is
0.989 / 0.999, the DEFAULTS=0 control 1.006 / 1.027, and the ids are the same in every variant (`dec4/minib.md`).

The A/A (base2) is within 0.2% on every CPU row. BOLT makes the trained stub 4% faster on top of PGO and a few held-out programs 4-13% slower. The
held-out set loses, so BOLT is not part of the recipe. `bolt.sh` stays in the branch for later experiments, and `bolt.sh <src> <build> undo`
puts the original libraries back.

This pass also repeats the recipe's numbers from `dec3b` within 0.5% (e.g. conv_f16 0.970 against 0.972, attention_f16 1.016 against 1.012,
ml_mix 1.021 against 1.022). attention_f16's +1.2-1.6% in turbo is therefore real, not noise.

## Build cost

The plain build takes 10 min, the instrumented build 12 min, the training 2-3 min (v2: 171 s) and the optimised build 10 min, all on 16 vCPUs.
So the PGO build costs about 2.4x the plain one. Rebuilding from the same profile with a different drop list only recompiles the dropped units
and relinks (about 1 min). The profile is 172 files, 6.2 MB, and it is not committed:
* GCC ties it to the compiler version and to the absolute source and object paths. A copy of the tree at another path fails the strict build
  with "source locations for function ... have changed" (`-Werror=coverage-mismatch`).
* The training needs the card rows (an NVIDIA card) to train the card path; `--no-card` trains only the stub.

## Recommendation

* Keep `VGPU_PGO` off by default. The script and the CMake options are there for anyone who wants to run it.
* Do not put it in the release workflow. The gain on held-out programs is 0-3% (6-10% on wmma and ex2) and a few rows lose 1-2%. That is the same
  size as the layout swings PGO was meant to remove, and it needs the instrumented build, a training run on a card machine and 2.4x the build
  time.
* The lead worth following is the layout sensitivity itself. The full profile moves the SASS executor's speed by -24% to +18%, depending only
  on which handlers it treats as hot. So handler placement and inlining in `exec.cpp`/`tier_ops.inc` is the engine work that could give the
  stub-like 6-15% to every program. That is engine work, outside this part.
